// Closure nodes of a shader graph (M5 step 4, docs/PLAN.md 3.10): Diffuse,
// Translucent, Transparent, Glossy, Refraction, Glass, Metallic, Toon,
// Sheen, Subsurface Scattering, Emission, Background, Holdout and Ray
// Portal BSDFs, plus the Principled BSDF's weight in a tree of Mix and Add
// Shader nodes. The compiler turns the tree into one weight per closure
// node (Cycles' mix_weight: products of Mix factors); each K_SVM_CLOSURE op
// then appends its closure to the ClosureList, or for Transparent, Ray
// Portal, Emission and Subsurface accumulates into SvmClosureOut.
//
// Ported from Cycles 5.3 kernel/svm/closure.h (svm_node_closure_bsdf,
// Apache-2.0) and the setups of kernel/closure/bsdf_*.h it calls; included
// by kernel/svm/svm.h.

#ifndef PARHELION_KERNEL_SVM_CLOSURE_H
#define PARHELION_KERNEL_SVM_CLOSURE_H

// Included inside kernel/svm/svm.h's namespace, after SvmResult.

// Cycles' __CAUSTICS_TRICKS__ for closure nodes: whether reflective or
// refractive lobes are dropped at this vertex.
K_INLINE bool svm_no_reflective(uint caustics_off)
{
    return K_HAS(K_FEAT_CAUSTICS) && (caustics_off & K_CAUSTICS_NO_REFLECTIVE) != 0u;
}
K_INLINE bool svm_no_refractive(uint caustics_off)
{
    return K_HAS(K_FEAT_CAUSTICS) && (caustics_off & K_CAUSTICS_NO_REFRACTIVE) != 0u;
}

K_INLINE Closure svm_closure_begin(float3 weight, uint type, uint fresnel, float3 N)
{
    Lobe l = lobe_none();
    l.weight = weight;
    l.sample_weight = lobe_alloc_weight(l.weight);
    return closure_from_lobe(l, type, fresnel, N);
}

// Lambert, marked diffuse for the denoising passes (alpha 1).
K_INLINE Closure svm_closure_lambert(float3 weight, float3 N, uint type)
{
    Closure c = svm_closure_begin(weight, type, K_FR_NONE, N);
    c.alpha = 1.0f;
    c.alpha_y = 1.0f;
    return c;
}

// Diffuse (Lambert) or, with roughness >= 1e-5, Oren-Nayar (Cycles'
// diffuse_roughness_is_almost_zero), as the Diffuse node and Principled.
K_INLINE void svm_push_diffuse(K_OUT(ClosureList) L, float3 weight, float3 N, float roughness, float3 color,
                               float3 wi)
{
    if (!K_HAS(K_FEAT_CL_EXTRA) || roughness < 1e-5f)
        bsdf_push(L, svm_closure_lambert(weight, N, K_CL_LAMBERT));
    else
        bsdf_push(L, closure_oren_nayar(weight, N, roughness, color, wi));
}

// Cycles' bsdf_thin_subsurface_setup: diffuse reflection and translucent
// transmission, split by the anisotropy.
K_INLINE void svm_push_thin_subsurface(K_OUT(ClosureList) L, float3 weight, float3 N, float anisotropy,
                                       float roughness, float3 color, float3 wi)
{
    float3 rw = weight * saturatef(0.5f * (1.0f - anisotropy));
    float3 tw = weight * saturatef(0.5f * (1.0f + anisotropy));
    if (roughness < 1e-5f) {
        bsdf_push(L, svm_closure_lambert(rw, N, K_CL_LAMBERT));
        bsdf_push(L, svm_closure_lambert(tw, N, K_CL_TRANSLUCENT));
        return;
    }
    bsdf_push(L, closure_oren_nayar(rw, N, roughness, color, wi));
    Closure t = closure_oren_nayar(tw, N, roughness, color, wi);
    t.type = K_CL_ROUGH_TRANSLUCENT;
    t.N = -N;
    bsdf_push(L, t);
}

// Cycles' bsdf_thin_glass_setup (OpenPBR thin-walled dielectric): a GGX
// reflection lobe and a transmission lobe mirrored through the surface,
// weighted by the geometric series of internal reflections.
// `pass`: the ray is not a camera ray (Cycles' PATH_RAY_VISIBILITY_CAMERA
// unset: it scattered somewhere, or it is a shadow ray). Cycles 5.3 then
// makes almost specular transmission a Transparent closure
// (bsdf_thin_glass_transmission_setup): K_CL_TRANSPARENT_PASS here.
K_INLINE void svm_push_thin_glass(const K_GLOBAL float* lut, K_OUT(ClosureList) L, bool refl, bool refr,
                                  float3 reflection_tint, float3 transmission_tint, float3 weight, float3 N,
                                  float alpha, float ior, float film, float film_ior, float3 wi, bool pass)
{
    float cos_i = dot(N, wi);
    Closure f = svm_closure_begin(one3(), K_CL_GGX_GLASS, K_FR_SCHLICK_IOR, N);
    f.ior = ior;
    f.f0 = reflection_tint * F0_from_ior(ior);
    f.trans_tint = refr ? one3() : zero3();
    f.refl_tint = refl ? 1.0f : 0.0f;
    f.film_thickness = film;
    f.film_ior = film_ior;
    float cos_t = 0.0f;
    float3 r1, t1;
    microfacet_fresnel(lut, f, cos_i, cos_t, r1, t1);
    if (!K_HAS(K_FEAT_CAUSTICS))
        r1 = refl ? r1 : zero3();
    if (is_zero3(r1) && is_zero3(t1))
        return;
    float3 r2 = r1, t2 = t1;
    if (closure_has_film(f)) {
        f.ior = 1.0f / ior;
        f.film_ior = film_ior / ior;
        float unused = 0.0f;
        microfacet_fresnel(lut, f, -cos_t, unused, r2, t2);
        if (!K_HAS(K_FEAT_CAUSTICS))
            r2 = refl ? r2 : zero3();
    }
    float3 c = cos_t == 0.0f ? zero3()
                             : make_float3(pow(transmission_tint.x, -1.0f / cos_t), pow(transmission_tint.y, -1.0f / cos_t),
                                           pow(transmission_tint.z, -1.0f / cos_t));
    float3 rc = r2 * c;
    float3 den = one3() - rc * rc;
    float3 num = c * t1 * t2;
    float3 T = make_float3(den.x != 0.0f ? num.x / den.x : 0.0f, den.y != 0.0f ? num.y / den.y : 0.0f,
                           den.z != 0.0f ? num.z / den.z : 0.0f);
    float3 R = r1 + T * rc;
    float a = saturatef(alpha);
    if (!is_zero3(R)) {
        Closure g = svm_closure_begin(R * weight, K_CL_GGX, K_FR_NONE, N);
        g.alpha = a;
        g.alpha_y = a;
        if (g.sample_weight > 0.0f) {
            microfacet_preserve_energy(lut, g, wi, reflection_tint);
            bsdf_push(L, g);
        }
    }
    if (!is_zero3(T)) {
        float eta = ior;
        // Cycles 5.3's bsdf_thin_glass_transmission_alpha: Kulla and Conty's
        // mapping applied to alpha directly (5.2 took its square root).
        float at = saturatef(a * 3.4f * (eta - 1.0f) * sqr(eta - 0.5f) / (sqr(eta) * eta));
        if (pass && roughness_is_almost_specular(at, at)) {
            Closure t = svm_closure_begin(T * weight, K_CL_TRANSPARENT_PASS, K_FR_NONE, -N);
            if (t.sample_weight > 0.0f)
                bsdf_push(L, t);
            return;
        }
        Closure t = svm_closure_begin(T * weight, K_CL_THIN_GLASS_T, K_FR_NONE, -N);
        t.alpha = at;
        t.alpha_y = at;
        if (t.sample_weight > 0.0f) {
            Closure e = t;
            e.N = N; // the energy terms at reflect(wi, N) about -N: cos(N, wi)
            microfacet_preserve_energy(lut, e, wi, one3());
            t.energy_scale = e.energy_scale;
            bsdf_push(L, t);
        }
    }
}

// Microfiber sheen (Cycles' bsdf_sheen_setup): LTC and albedo at
// (cos(N, wi), roughness). Returns false when Cycles allocates none.
K_INLINE bool svm_sheen_setup(const K_GLOBAL float* lut, K_OUT(Closure) c, float3 wi, float roughness)
{
    float sr = kclamp(saturatef(roughness), 1e-3f, 1.0f);
    float mu = dot(c.N, wi);
    float A = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC, 32, 32);
    float B = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC + 32 * 32, 32, 32);
    float E = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC + 2 * 32 * 32, 32, 32);
    if (!(fabs(A) >= 1e-5f && E >= 1e-5f))
        return false;
    c.weight = c.weight * E;
    c.sample_weight *= E;
    c.alpha = A;
    c.alpha_y = B;
    return true;
}

// Average single-scattering Fresnel of an n + ik conductor (Cycles'
// fresnel_conductor_Fss: the F82 model fitted at 0 and ~82 degrees).
K_INLINE float3 svm_conductor_Fss(float3 n, float3 k)
{
    float F0[3], F82[3];
    for (int i = 0; i < 3; i++) {
        float Rs, Rp;
        float2 ps, pp;
        fresnel_conductor_polarized(1.0f, 1.0f, f3_get(n, i), f3_get(k, i), -1.0f, Rs, Rp, ps, pp);
        F0[i] = 0.5f * (Rs + Rp);
        fresnel_conductor_polarized(1.0f / 7.0f, 1.0f, f3_get(n, i), f3_get(k, i), -1.0f, Rs, Rp, ps, pp);
        F82[i] = 0.5f * (Rs + Rp);
    }
    float3 f0 = make_float3(F0[0], F0[1], F0[2]);
    float3 B = make_float3(fresnel_f82_B_from_F82(F0[0], F82[0]), fresnel_f82_B_from_F82(F0[1], F82[1]),
                           fresnel_f82_B_from_F82(F0[2], F82[2]));
    return saturate3(fresnel_f82_Fss(f0, B));
}

// Distribution and alpha clamp of a microfacet closure (Cycles'
// bsdf_microfacet_*_setup and bsdf_ashikhmin_shirley_setup).
K_INLINE void svm_microfacet_dist(K_OUT(Closure) c, uint dist)
{
    if (dist == K_CLD_ASHIKHMIN_SHIRLEY) {
        c.type = K_CL_ASHIKHMIN_SHIRLEY;
        c.alpha = kclamp(c.alpha, 1e-4f, 1.0f);
        c.alpha_y = kclamp(c.alpha_y, 1e-4f, 1.0f);
        return;
    }
    c.dist = dist == K_CLD_BECKMANN ? K_DIST_BECKMANN : K_DIST_GGX;
    c.alpha = saturatef(c.alpha);
    c.alpha_y = saturatef(c.alpha_y);
}

// One K_SVM_CLOSURE op at pc (the op word). `build`: append BSDFs to L
// (false for light and shadow rays, which only need emission and
// transparency). Returns the op's length in words.
K_INLINE uint svm_closure(SvmProg pr, uint pc, K_THREAD float* stack, Surface s, float3 wi, const K_GLOBAL float* lut,
                          bool build, uint caustics_off, K_OUT(SvmResult) r, K_OUT(ClosureList) L)
{
    uint op = pr.p[pc];
    uint kind = (op >> 8u) & 0xFFu;
    uint opt = op >> 16u;
    uint w1 = pr.p[pc + 1u];
    uint w2 = pr.p[pc + 2u];
    float mix_w = svm_lo(w1) == K_SVM_NONE ? 1.0f : svm_load(pr, stack, svm_lo(w1));
    // Cycles' svm_node_closure_bsdf skips closures of weight 0.
    uint len = kind == K_CLN_PRINCIPLED || kind == K_CLN_HOLDOUT                                        ? 2u
               : kind == K_CLN_GLOSSY || kind == K_CLN_GLASS || kind == K_CLN_SSS                     ? 5u
               : kind == K_CLN_METALLIC                                                               ? 6u
               : kind == K_CLN_REFRACTION || kind == K_CLN_TOON || kind == K_CLN_PORTAL               ? 4u
                                                                                                      : 3u;
    if (kind == K_CLN_PRINCIPLED) {
        r.c.pw += mix_w;
        return len;
    }
    if (mix_w == 0.0f)
        return len;
    if (kind == K_CLN_HOLDOUT) { // Cycles: closure_weight * mix_weight
        r.c.holdout += one3() * mix_w;
        return len;
    }
    float3 a = svm_load3(pr, stack, svm_lo(w2)); // colour (or base) operand
    float3 N = s.ns;
    if (svm_hi(w1) != K_SVM_NONE)
        N = svm_safe_normalize_fallback(from_blender(svm_load3(pr, stack, svm_hi(w1))), s.ns);
    switch (kind) {
    case K_CLN_EMISSION:
        r.c.emission += a * (svm_load(pr, stack, svm_hi(w2)) * mix_w);
        return len;
    case K_CLN_TRANSPARENT: {
        float3 w = a * mix_w;
        if (fabs(avg3(w)) >= 1e-5f)
            r.c.transparent += w;
        return len;
    }
    case K_CLN_PORTAL: {
        float3 w = a * mix_w;
        if (!(fabs(avg3(w)) >= 1e-5f))
            return len;
        r.c.portal += w;
        uint w3 = pr.p[pc + 3u];
        r.c.portal_P = svm_hi(w2) == K_SVM_NONE ? s.p : from_blender(svm_load3(pr, stack, svm_hi(w2)));
        float3 D = from_blender(svm_load3(pr, stack, svm_lo(w3)));
        r.c.portal_D = is_zero3(D) ? -wi : svm_safe_normalize_fallback(D, -wi);
        return len;
    }
    case K_CLN_SSS: {
        if (!K_HAS(K_FEAT_SSS))
            return len;
        uint w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u];
        r.c.sss_weight = a * mix_w;
        r.c.sss_albedo = a;
        float3 radius = svm_load3(pr, stack, svm_lo(w3)) * svm_load(pr, stack, svm_hi(w2));
        r.c.sss_radius = make_float3(max(radius.x, 0.0f), max(radius.y, 0.0f), max(radius.z, 0.0f));
        r.c.sss_ior = svm_load(pr, stack, svm_hi(w3));
        r.c.sss_alpha = saturatef(svm_load(pr, stack, svm_lo(w4)));
        r.c.sss_aniso = svm_load(pr, stack, svm_hi(w4));
        r.c.sss_N = maybe_valid_specular_N(s.mflags, s.ng, wi, N);
        r.c.sss_method = opt;
        return len;
    }
    default:
        break;
    }
    if (!build)
        return len;
    bool refl = !svm_no_reflective(caustics_off);
    bool refr = !svm_no_refractive(caustics_off);

    switch (kind) {
    case K_CLN_DIFFUSE:
        svm_push_diffuse(L, a * mix_w, N, svm_load(pr, stack, svm_hi(w2)), saturate3(a), wi);
        break;
    case K_CLN_TRANSLUCENT:
        if (K_HAS(K_FEAT_CL_EXTRA))
            bsdf_push(L, svm_closure_lambert(a * mix_w, maybe_valid_specular_N(s.mflags, s.ng, wi, N), K_CL_TRANSLUCENT));
        break;
    case K_CLN_GLOSSY: {
        if (!refl)
            break;
        uint w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u];
        Closure c = svm_closure_begin(a * mix_w, K_CL_GGX, K_FR_NONE, maybe_valid_specular_N(s.mflags, s.ng, wi, N));
        if (!(c.sample_weight > 0.0f))
            break;
        float rough = sqr(saturatef(svm_load(pr, stack, svm_hi(w2))));
        float aniso = kclamp(svm_load(pr, stack, svm_lo(w3)), -0.99f, 0.99f);
        c.alpha = rough;
        c.alpha_y = rough;
        if (svm_lo(w4) != K_SVM_NONE && fabs(aniso) > 1e-4f) {
            float3 T = from_blender(svm_load3(pr, stack, svm_lo(w4)));
            float rot = svm_load(pr, stack, svm_hi(w3));
            if (rot != 0.0f)
                T = rotate_around_axis(T, c.N, rot * 2.0f * K_PI);
            c.T = T;
            if (aniso < 0.0f) {
                c.alpha = rough / (1.0f + aniso);
                c.alpha_y = rough * (1.0f + aniso);
            } else {
                c.alpha = rough * (1.0f - aniso);
                c.alpha_y = rough / (1.0f - aniso);
            }
        }
        svm_microfacet_dist(c, opt);
        if (opt == K_CLD_MULTI_GGX)
            microfacet_preserve_energy(lut, c, wi, make_float3(max(a.x, 0.0f), max(a.y, 0.0f), max(a.z, 0.0f)));
        bsdf_push(L, c);
        break;
    }
    case K_CLN_REFRACTION: {
        if (!refr || !K_HAS(K_FEAT_CL_EXTRA))
            break;
        uint w3 = pr.p[pc + 3u];
        Closure c = svm_closure_begin(a * mix_w, K_CL_GGX_REFRACTION, K_FR_NONE, maybe_valid_specular_N(s.mflags, s.ng, wi, N));
        float eta = max(svm_load(pr, stack, svm_lo(w3)), 1e-5f);
        c.ior = s.backfacing ? 1.0f / eta : eta;
        float rough = sqr(svm_load(pr, stack, svm_hi(w2)));
        c.alpha = rough;
        c.alpha_y = rough;
        svm_microfacet_dist(c, opt);
        bsdf_push(L, c);
        break;
    }
    case K_CLN_GLASS: {
        if (!K_HAS(K_FEAT_GLASS) || !(refl || refr))
            break;
        uint w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u];
        // Cycles tints reflection and transmission by the colour; the
        // colour goes into the weight instead (the same product).
        float3 color = make_float3(max(a.x, 0.0f), max(a.y, 0.0f), max(a.z, 0.0f));
        Closure c = svm_closure_begin(color * mix_w, K_CL_GGX_GLASS, K_FR_SCHLICK_IOR,
                                      maybe_valid_specular_N(s.mflags, s.ng, wi, N));
        if (!(c.sample_weight > 0.0f))
            break;
        float ior = max(svm_load(pr, stack, svm_lo(w3)), 1e-5f);
        c.ior = s.backfacing ? 1.0f / ior : ior;
        float rough = sqr(saturatef(svm_load(pr, stack, svm_hi(w2))));
        c.alpha = rough;
        c.alpha_y = rough;
        float film_ior = max(svm_load(pr, stack, svm_lo(w4)), 1e-5f);
        c.film_thickness = K_HAS(K_FEAT_THIN_FILM) ? svm_load(pr, stack, svm_hi(w3)) : 0.0f;
        c.film_ior = s.backfacing ? film_ior / ior : film_ior;
        c.f0 = saturate3(one3() * F0_from_ior(ior));
        c.trans_tint = refr ? one3() : zero3();
        c.refl_tint = refl ? 1.0f : 0.0f;
        svm_microfacet_dist(c, opt);
        c.sample_weight *= avg3(microfacet_estimate_albedo(lut, c, wi));
        if (opt == K_CLD_MULTI_GGX) {
            float3 Fss = color;
            if (!refr) {
                float F0r = F0_from_ior(c.ior);
                float sf = saturatef((fresnel_dielectric_Fss(c.ior) - F0r) / (1.0f - F0r));
                Fss = color * mix3(c.f0, one3(), sf);
            }
            microfacet_preserve_energy(lut, c, wi, Fss);
        }
        bsdf_push(L, c);
        break;
    }
    case K_CLN_METALLIC: {
        if (!refl)
            break;
        uint w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u], w5 = pr.p[pc + 5u];
        bool physical = (opt & 4u) != 0u;
        uint dist = opt & 3u;
        if (physical ? !K_HAS(K_FEAT_CL_EXTRA) : !K_HAS(K_FEAT_METAL))
            break;
        Closure c = svm_closure_begin(make_float3(mix_w, mix_w, mix_w), K_CL_GGX, physical ? K_FR_CONDUCTOR : K_FR_F82,
                                      maybe_valid_specular_N(s.mflags, s.ng, wi, N));
        if (!(c.sample_weight > 0.0f))
            break;
        float aniso = saturatef(svm_load(pr, stack, svm_hi(w3)));
        float rough = saturatef(svm_load(pr, stack, svm_lo(w3)));
        c.alpha = sqr(rough);
        c.alpha_y = c.alpha;
        if (aniso > 0.0f && svm_hi(w4) != K_SVM_NONE) {
            float3 T = from_blender(svm_load3(pr, stack, svm_hi(w4)));
            float aspect = sqrt(1.0f - aniso * 0.9f);
            c.alpha /= aspect;
            c.alpha_y *= aspect;
            float rot = svm_load(pr, stack, svm_lo(w4));
            if (rot != 0.0f)
                T = rotate_around_axis(T, N, rot * 2.0f * K_PI);
            c.T = T;
        }
        c.film_thickness = K_HAS(K_FEAT_THIN_FILM) ? max(svm_load(pr, stack, svm_lo(w5)), 1e-5f) : 0.0f;
        c.film_ior = max(svm_load(pr, stack, svm_hi(w5)), 1e-5f);
        svm_microfacet_dist(c, dist);
        float3 e = svm_load3(pr, stack, svm_hi(w2));
        float3 Fss;
        if (physical) {
            c.f0 = make_float3(max(a.x, 0.0f), max(a.y, 0.0f), max(a.z, 0.0f));
            c.b = make_float3(max(e.x, 0.0f), max(e.y, 0.0f), max(e.z, 0.0f));
            Fss = dist == K_CLD_MULTI_GGX ? svm_conductor_Fss(c.f0, c.b) : one3();
        } else {
            c.f0 = saturate3(a);
            float3 tint = saturate3(e);
            c.b = is_one3(tint) ? zero3() : fresnel_f82tint_B(c.f0, tint);
            Fss = fresnel_f82_Fss(c.f0, c.b);
        }
        c.sample_weight *= avg3(microfacet_estimate_albedo(lut, c, wi));
        if (dist == K_CLD_MULTI_GGX)
            microfacet_preserve_energy(lut, c, wi, Fss);
        bsdf_push(L, c);
        break;
    }
    case K_CLN_TOON: {
        if (!K_HAS(K_FEAT_CL_EXTRA))
            break;
        bool glossy = opt != 0u;
        if (glossy && !refl)
            break;
        uint w3 = pr.p[pc + 3u];
        Closure c = svm_closure_begin(a * mix_w, glossy ? K_CL_GLOSSY_TOON : K_CL_DIFFUSE_TOON, K_FR_NONE, N);
        c.alpha = kclamp(svm_load(pr, stack, svm_hi(w2)), 1e-5f, 1.0f) * (0.5f * K_PI);
        c.alpha_y = saturatef(svm_load(pr, stack, svm_lo(w3))) * (0.5f * K_PI);
        bsdf_push(L, c);
        break;
    }
    case K_CLN_SHEEN: {
        float rough = saturatef(svm_load(pr, stack, svm_hi(w2)));
        if (opt != 0u) {
            if (!K_HAS(K_FEAT_CL_EXTRA))
                break;
            Closure c = svm_closure_begin(a * mix_w, K_CL_VELVET, K_FR_NONE, N);
            c.alpha = 1.0f / sqr(max(rough, 0.01f));
            bsdf_push(L, c);
        } else {
            if (!K_HAS(K_FEAT_SHEEN))
                break;
            Closure c = svm_closure_begin(a * mix_w, K_CL_SHEEN, K_FR_NONE, N);
            if (c.sample_weight > 0.0f && svm_sheen_setup(lut, c, wi, rough))
                bsdf_push(L, c);
        }
        break;
    }
    default:
        break;
    }
    return len;
}

#endif
