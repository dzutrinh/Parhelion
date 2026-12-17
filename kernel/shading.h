// Material evaluation at a surface point: textures, normal map, alpha and
// the Principled BSDF closure setup, ported from Cycles 5.2 and updated to
// Cycles 5.3 (docs/PLAN.md D20: coat, layering)
// (svm/closure.h, svm/tex_coord.h, svm/image.h, closure/bsdf_util.h,
// closure/bssrdf.h).
//
// Sheen is Cycles' LTC microfiber model with its fitted table (kernel/bsdf.h,
// kernel/lut.h). Subsurface is the random walk (kernel/subsurface.h); not
// implemented: Christensen-Burley subsurface, thin-wall glass and
// subsurface, diffuse roughness (Oren-Nayar).
// Emission is attenuated by alpha and coat when shaded from a path hit; when
// an emissive triangle is sampled as a light only texture and alpha apply.

#ifndef PARHELION_KERNEL_SHADING_H
#define PARHELION_KERNEL_SHADING_H

#include "bsdf.h"
#include "spectral.h"
#include "geometry.h"
#include "bssrdf.h"
#include "texture.h"
#include "svm/svm.h"

K_NAMESPACE_BEGIN

// Coverage in [0, 1]. glTF OPAQUE ignores alpha entirely.
K_INLINE float material_alpha(KernelScene sc, KMaterial m, float2 uv)
{
    if (!K_HAS(K_FEAT_ALPHA) || (m.flags & (K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) == 0u)
        return 1.0f;
    float a = m.base_color.w;
    if (K_HAS(K_FEAT_TEX_BASE) && m.tex_base_color != K_NO_TEXTURE)
        a *= texture_lookup(sc, m.tex_base_color, uv, false).w;
    if ((m.flags & K_MATF_ALPHA_MASK) != 0u)
        return a >= m.alpha_cutoff ? 1.0f : 0.0f;
    return saturatef(a);
}

// Emission factor times the (sRGB) emission texture, before attenuation.
K_INLINE float3 material_emission(KernelScene sc, KMaterial m, float2 uv)
{
    float3 e = m.emission.xyz;
    if (K_HAS(K_FEAT_TEX_EMISSION) && m.tex_emission != K_NO_TEXTURE && max3(e) > 0.0f)
        e *= srgb_to_linear3(texture_lookup(sc, m.tex_emission, uv, true).xyz);
    return e;
}

// Tangent-space normal map (Cycles' Normal Map node), world space, on the
// side of the incoming ray. Falls back to the smooth normal.
K_INLINE float3 normal_map(KernelScene sc, KMaterial m, Surface s)
{
    if (dot(s.t_obj, s.t_obj) <= 0.0f)
        return s.ns;
    float4 t = texture_lookup(sc, m.tex_normal, s.uv, false);
    float3 c = (t.xyz - make_float3(0.5f, 0.5f, 0.5f)) * 2.0f;
    float str = m.normal_scale;
    c.x *= str;
    c.y *= str;
    c.z = 1.0f + (c.z - 1.0f) * saturatef(str);
    float3 Nb = s.n_obj;
    float3 Bt = cross(Nb, s.t_obj) * s.t_sign;
    float3 N = s.t_obj * c.x + Bt * c.y + Nb * c.z;
    float l = length(N);
    if (!(l > 0.0f))
        return s.ns;
    N = xform_normal(instance_at(sc, s.instance, s.time), N / l);
    l = length(N);
    if (!(l > 0.0f) || !isfinite(l))
        return s.ns;
    N = N / l;
    return s.backfacing ? -N : N;
}

// Cycles' closure_layering_weight: the weight left for the layers below a
// layer with albedo `albedo` (a single scalar factor for all channels).
K_INLINE float3 layering_weight(float3 albedo, float3 w)
{
    // Cycles 5.3 (closure/bsdf_util.h): per channel, clamp(w - albedo, 0, w).
    return make_float3(kclamp(w.x - albedo.x, 0.0f, max(w.x, 0.0f)), kclamp(w.y - albedo.y, 0.0f, max(w.y, 0.0f)),
                       kclamp(w.z - albedo.z, 0.0f, max(w.z, 0.0f)));
}

// A microfacet lobe with weight `w` (if significant) as a Closure ready for
// Fresnel setup. sample_weight 0 means the lobe is absent.
K_INLINE Closure lobe_begin(float3 w, uint type, uint fresnel, float3 N, float ax, float ay, float ior)
{
    Lobe l = lobe_none();
    l.sample_weight = lobe_alloc_weight(w);
    l.weight = w;
    l.alpha = ax;
    l.alpha_y = ay;
    l.ior = ior;
    return closure_from_lobe(l, type, fresnel, N);
}

// Cycles' Tangent node in UV-map mode: the interpolated mesh tangent in
// world space, made orthogonal to the smooth normal. Zero if the mesh has
// no tangents.
K_INLINE float3 surface_tangent(KernelScene sc, Surface s)
{
    if (!(dot(s.t_obj, s.t_obj) > 0.0f))
        return zero3();
    float3 t = xform_normal(instance_at(sc, s.instance, s.time), s.t_obj);
    float3 c = cross(t, s.ns);
    float l = length(c);
    return l > 0.0f ? cross(s.ns, c / l) : zero3();
}

// ---------------------------------------------------------------- flakes
// Cycles' Voronoi texture, F1, 3D, Euclidean, randomness 1 (svm/voronoi.h,
// util/hash.h): the random colour of the cell nearest to p.

// hash_int3_to_float3: kernel/svm/hash.h (via svm/svm.h).

K_INLINE float3 voronoi_f1_color(float3 p)
{
    float3 cf = make_float3(floor(p.x), floor(p.y), floor(p.z));
    float3 lp = p - cf;
    int cx = int(cf.x), cy = int(cf.y), cz = int(cf.z);
    float best = 3.4e38f;
    int bx = 0, by = 0, bz = 0;
    for (int k = -1; k <= 1; k++)
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                float3 pp = make_float3(float(i), float(j), float(k)) + hash_int3_to_float3(cx + i, cy + j, cz + k);
                float3 d = pp - lp;
                float dist = dot(d, d);
                if (dist < best) {
                    best = dist;
                    bx = i;
                    by = j;
                    bz = k;
                }
            }
    return hash_int3_to_float3(cx + bx, cy + by, cz + bz);
}

// World position to object space (Cycles' "Object" texture coordinates).
K_INLINE float3 object_position(KInstance in, float3 p)
{
    float3 d = p - make_float3(in.xform[0].w, in.xform[1].w, in.xform[2].w);
    // nxform is the inverse transpose, so its transpose inverts the 3x3 part.
    return in.nxform[0].xyz * d.x + in.nxform[1].xyz * d.y + in.nxform[2].xyz * d.z;
}

// The material at s: the packed one, or what its node graph computes
// there (n gets the normals the graph links). wi points to the viewer.
// For a closure tree (K_MATF_SVM_CLOSURE) its BSDF closures are appended
// to L when `build`, and co gets the rest (kernel/svm/closure.h).
template <uint NM = K_NODE_MASK_ALL>
K_INLINE KMaterial material_eval(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_OUT(SvmNormals) n,
                                 K_OUT(SvmClosureOut) co, K_OUT(ClosureList) L, bool build, uint caustics_off)
{
    KMaterial m = sc.materials[s.material];
    n = svm_normals_none();
    co = svm_closure_out_none();
    if (K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM) != 0u) {
        SvmResult r;
        r.m = m;
        svm_eval<NM>(KG_ARGS, cam, s, wi, sp, r, L, build, caustics_off);
        n = r.n;
        co = r.c;
        return r.m;
    }
    return m;
}

// material_eval as a call, for the graph evaluations off the main path
// (lights and the world met by rays, shadow-ray transparency): one copy of
// the interpreter for all of them. Inlined at each of those sites, the
// generic Metal k_render took 433 s to compile (M5 step 8; 56 s with this
// and the surface hit and light samples inlined).
template <uint NM = K_NODE_MASK_ALL>
K_NOINLINE KMaterial material_eval_call(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_OUT(SvmNormals) n,
                                        K_OUT(SvmClosureOut) co, K_OUT(ClosureList) L)
{
    return material_eval<NM>(KG_ARGS, cam, s, wi, sp, n, co, L, false, 0u);
}

// The world's node graph (K_FEAT2_WORLD, M5 step 7) for a ray leaving
// in direction d: Cycles' shader_setup_from_background, the shading point
// is the direction with no object, N = Ng = I = -d; the result is its
// Background (and Emission) closures. sp: the path, for Light Path.
// ro: the ray's origin when it is a camera ray (camera_ray), which an
// orthographic camera's Window coordinates take (kept in t_obj, marked by
// t_sign 0: the world has no tangent).
K_INLINE float3 world_eval(KG_PARAMS, Camera cam, float3 d, SvmPath sp, uint world, float3 ro, bool camera_ray)
{
    Surface s;
    s.curve = false;
    s.time = 0.5f;
    s.p = d;
    s.ng = -d;
    s.ns = -d;
    s.n_obj = -d;
    s.t_obj = make_float3(0.0f, 0.0f, 0.0f);
    s.t_sign = 1.0f;
    if (camera_ray && camera_is_ortho(cam)) {
        s.t_obj = ro;
        s.t_sign = 0.0f;
    }
    s.instance = 0u;
    s.uv = make_float2(0.0f, 0.0f);
    s.backfacing = false;
    s.material = world;
    s.mflags = 0u;
    s.prim = 0u;
    s.bu = 0.0f;
    s.bv = 0.0f;
    s.p_err = 0.0f;
    SvmNormals n;
    SvmClosureOut co;
    ClosureList L;
    L.n = 0u;
    KMaterial m = material_eval_call(KG_ARGS, cam, s, -d, sp, n, co, L);
    return material_emission(sc, m, s.uv) * co.pw + co.emission;
}

// The shading point for a light's node graph (M5 step 8) at p on the light
// with normal ng: Cycles' shader_setup_from_sample for a lamp. inst: the
// light's frame (object coordinates).
K_INLINE Surface lamp_surface(uint mat, uint inst, float3 p, float3 ng)
{
    Surface s;
    s.curve = false;
    s.time = 0.5f;
    s.p = p;
    s.ng = ng;
    s.ns = ng;
    s.n_obj = ng;
    s.t_obj = make_float3(0.0f, 0.0f, 0.0f);
    s.t_sign = 1.0f;
    s.instance = inst;
    s.uv = make_float2(0.0f, 0.0f);
    s.backfacing = false;
    s.material = mat;
    s.mflags = 0u;
    s.prim = 0u;
    s.bu = 0.0f;
    s.bv = 0.0f;
    s.p_err = 0.0f;
    return s;
}

K_INLINE bool material_is_closure_tree(KMaterial m)
{
    return K_HAS(K_FEAT_SVM_CLOSURE) && (m.flags & K_MATF_SVM_CLOSURE) != 0u;
}

// Builds the Principled lobes for view direction wi (towards the previous
// vertex) and returns the emitted radiance (attenuated by the coat; the
// caller applies alpha). Lobe weights do not include alpha. ov: normals
// from the material's node graph.
// `caustics_off`: K_CAUSTICS_NO_* bits that apply at this vertex (the ray
// arrived by a diffuse bounce and the toggle is off). Reflective drops the
// coat, metal and specular lobes and glass reflection; refractive drops
// glass refraction. Layering weights stay as if the lobes were there, as in
// Cycles' svm_node_closure_bsdf (__CAUSTICS_TRICKS__).
// `w0`: the Principled weight (closure trees: mix weight times alpha), 1
// otherwise. L may already hold closures of the material's tree; principled
// extras (Oren-Nayar diffuse, thin walls) are appended.
// `pass`: not a camera ray (bounce > 0, or a shadow ray): smooth thin walls
// become K_CL_TRANSPARENT_PASS (svm_push_thin_glass).
K_INLINE float3 principled_setup(KernelScene sc, KMaterial m, Surface s, float3 wi, SvmNormals ov, K_OUT(Bsdf) b,
                                 K_OUT(ClosureList) L, uint caustics_off, float w0, bool pass)
{
    bool refl = !K_HAS(K_FEAT_CAUSTICS) || (caustics_off & K_CAUSTICS_NO_REFLECTIVE) == 0u;
    bool refr = !K_HAS(K_FEAT_CAUSTICS) || (caustics_off & K_CAUSTICS_NO_REFRACTIVE) == 0u;
    const K_GLOBAL float* lut = sc.lut;
    bool multi = K_HAS(K_FEAT_MULTISCATTER) && (m.flags & K_MATF_MULTISCATTER) != 0u;
    b.coat = lobe_none();
    b.sheen = lobe_none();
    b.T = zero3();
    b.film_thickness = 0.0f;
    b.lut = lut;
    b.metal = lobe_none();
    b.glass = lobe_none();
    b.spec = lobe_none();
    b.glass_refl = 1.0f;
    b.diffuse_weight = zero3();
    b.diffuse_sample_weight = 0.0f;
    b.N_smooth = s.ns;
    b.term_freq = s.curve || !K_HAS2(K_FEAT2_TERMINATOR) ? 1.0f : terminator_frequency(sc.instances[s.instance].pad2);
    b.Ng = s.ng;
    b.curve = K_HAS2(K_FEAT2_HAIR) && s.curve;
    b.bump_corr = (s.mflags & K_MATF_NO_BUMP_CORR) == 0u;
    b.dispersion = false;
    b.sss_weight = zero3();
    b.sss_sample_weight = 0.0f;
    b.sss_albedo = zero3();
    b.sss_radius = zero3();
    b.sss_aniso = 0.0f;
    b.sss_ior = 1.0f;
    b.sss_alpha = 1.0f;
    b.sss_method = K_SSS_METHOD_RANDOM_WALK;

    float3 base = m.base_color.xyz;
    if (K_HAS(K_FEAT_TEX_BASE) && m.tex_base_color != K_NO_TEXTURE) {
        bool linked = (m.flags & (K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) != 0u;
        float4 t = texture_lookup(sc, m.tex_base_color, s.uv, true);
        float3 c = t.xyz;
        if (linked && t.w != 0.0f && t.w != 1.0f)
            c = c / t.w; // NODE_IMAGE_ALPHA_UNASSOCIATE
        base *= srgb_to_linear3(c);
    }
    base = make_float3(max(base.x, 0.0f), max(base.y, 0.0f), max(base.z, 0.0f));
    float3 clamped_base = make_float3(min(base.x, 1.0f), min(base.y, 1.0f), min(base.z, 1.0f));

    float metallic = m.metallic;
    float roughness = m.roughness;
    if (K_HAS(K_FEAT_TEX_MR) && m.tex_metal_rough != K_NO_TEXTURE) {
        float4 t = texture_lookup(sc, m.tex_metal_rough, s.uv, false);
        roughness *= t.y;
        metallic *= t.z;
    }
    // Car-paint flakes: inside a flake cell the surface is metal with the
    // flake's colour, roughness and normal; the coat keeps the smooth normal.
    bool flakes = K_HAS(K_FEAT_FLAKES) && m.flake_scale > 0.0f;
    bool in_flake = false;
    float3 flake_n = s.ns;
    if (flakes) {
        // The cell lattice and the random offsets use Z-up axes (Blender's,
        // glTF y = Blender z), so a Blender node setup gives the same flakes.
        float3 po = object_position(instance_at(sc, s.instance, s.time), s.p);
        float3 c = voronoi_f1_color(make_float3(po.x, -po.z, po.y) * m.flake_scale);
        if (c.x < m.flake_color.w) {
            in_flake = true;
            float3 d = c * 2.0f - one3();
            flake_n = normalize(s.ns + make_float3(d.x, d.z, -d.y) * m.flake_spread);
            metallic = 1.0f;
            roughness = m.flake_roughness;
            base = make_float3(max(m.flake_color.x, 0.0f), max(m.flake_color.y, 0.0f), max(m.flake_color.z, 0.0f));
            clamped_base = make_float3(min(base.x, 1.0f), min(base.y, 1.0f), min(base.z, 1.0f));
        }
    }
    metallic = saturatef(metallic);
    roughness = saturatef(roughness);
    float alpha = roughness * roughness;
    float ior = max(m.ior, 1e-5f);
    float transmission = saturatef(m.transmission);
    float spec_level = max(m.specular_tint.w, 0.0f);
    float3 spec_tint = make_float3(max(m.specular_tint.x, 0.0f), max(m.specular_tint.y, 0.0f),
                                   max(m.specular_tint.z, 0.0f));

    float3 N = K_HAS(K_FEAT_TEX_NORMAL) && m.tex_normal != K_NO_TEXTURE ? normal_map(sc, m, s) : s.ns;
    if (K_HAS(K_FEAT_SVM) && (ov.flags & K_SVMR_N) != 0u)
        N = ov.N;
    if (in_flake)
        N = flake_n;
    float3 Nv = maybe_valid_specular_N(s.mflags, s.ng, wi, N);
    b.N = N;
    b.Nv = Nv;
    // Coat normal: Cycles links an unlinked Coat Normal socket to the
    // geometry's normal (SocketType::LINK_NORMAL), so a bump or normal map
    // on Normal leaves the coat smooth; flakes keep it smooth too. The sheen
    // normal leans to it by the coat weight (Cycles' sheen_N).
    float3 coat_N = s.ns;
    if (K_HAS(K_FEAT_SVM) && (ov.flags & K_SVMR_COAT_N) != 0u)
        coat_N = ov.coat_N;
    b.Nc = maybe_valid_specular_N(s.mflags, s.ng, wi, coat_N);
    float coat_weight = max(m.coat_tint.w, 0.0f);
    b.N_sheen = normalize(N + (coat_N - N) * saturatef(coat_weight));

    // Anisotropy (metal and specular; Cycles leaves glass isotropic) and
    // the thin film (metal, glass, specular).
    float ax = alpha, ay = alpha;
    float anisotropic = saturatef(m.anisotropic);
    if (K_HAS(K_FEAT_ANISO) && anisotropic > 0.0f) {
        float3 T = surface_tangent(sc, s);
        if (K_HAS(K_FEAT_SVM) && (ov.flags & K_SVMR_T) != 0u)
            T = ov.T;
        if (!is_zero3(T)) {
            float aspect = sqrt(1.0f - anisotropic * 0.9f);
            ax = min(alpha / aspect, 1.0f);
            ay = alpha * aspect;
            if (m.anisotropic_rotation != 0.0f)
                T = rotate_around_axis(T, N, m.anisotropic_rotation * 2.0f * K_PI);
            b.T = T;
        }
    }
    float film = K_HAS(K_FEAT_THIN_FILM) ? m.thin_film_thickness : 0.0f;
    float film_ior = film > K_THIN_FILM_CUTOFF ? max(m.thin_film_ior, 1e-5f) : 0.0f;
    b.film_thickness = film;

    float3 w = make_float3(w0, w0, w0);

    // Sheen: the top layer.
    float sheen_weight = max(m.sheen_tint.w, 0.0f);
    if (K_HAS(K_FEAT_SHEEN) && sheen_weight > 1e-5f) {
        float3 tint = make_float3(max(m.sheen_tint.x, 0.0f), max(m.sheen_tint.y, 0.0f), max(m.sheen_tint.z, 0.0f));
        float3 sw3 = w * tint * sheen_weight;
        float sw = lobe_alloc_weight(sw3);
        if (sw > 0.0f) {
            // Cycles' bsdf_sheen_setup: the LTC and albedo at (cos(N, wi), roughness).
            float sr = kclamp(saturatef(m.sheen_roughness), 1e-3f, 1.0f);
            float mu = dot(b.N_sheen, wi);
            float A = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC, 32, 32);
            float B = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC + 32 * 32, 32, 32);
            float E = lut_read_2d(lut, mu, sr, K_LUT_SHEEN_LTC + 2 * 32 * 32, 32, 32);
            if (fabs(A) >= 1e-5f && E >= 1e-5f) {
                b.sheen.weight = sw3 * E;
                b.sheen.sample_weight = sw * E;
                b.sheen.alpha = A;
                b.sheen.alpha_y = B;
                w = layering_weight(sw3 * E, w);
            }
        }
    }

    // Coat: Cycles 5.3's bsdf_coat_setup (closure/bsdf_microfacet.h):
    // isotropic single-scattering GGX with real Fresnel (no energy
    // compensation since 5.3), the tint at the viewing angle (OpenPBR
    // slab_color_at_angle), and the layers below get
    // clamp(w - (1 - tint (1 - albedo)) coat_weight w, 0, w).
    if (K_HAS(K_FEAT_COAT) && coat_weight > 1e-5f) {
        float coat_ior = max(m.coat_ior, 1.0f);
        float3 coat_tint = make_float3(max(m.coat_tint.x, 0.0f), max(m.coat_tint.y, 0.0f),
                                       max(m.coat_tint.z, 0.0f));
        if (!is_one3(coat_tint)) {
            float cosNI = dot(wi, b.Nc);
            float e = coat_ior / sqrt(sqr(coat_ior) - (1.0f - sqr(cosNI)));
            coat_tint = make_float3(pow(coat_tint.x, e), pow(coat_tint.y, e), pow(coat_tint.z, e));
        }
        float cr = saturatef(m.coat_roughness);
        float3 cw = w * coat_weight;
        float3 albedo = zero3();
        Closure c = lobe_begin(cw, K_CL_GGX, K_FR_DIELECTRIC, b.Nc, cr * cr, cr * cr, coat_ior);
        if (c.sample_weight > 0.0f && refl) {
            albedo = microfacet_estimate_albedo(lut, c, wi);
            c.sample_weight *= avg3(albedo);
            b.coat = lobe_from_closure(c);
        }
        w = layering_weight((one3() - coat_tint * (one3() - albedo)) * cw, w);
    }

    float3 emission = material_emission(sc, m, s.uv) * w;

    // Metal: F82-tint Fresnel.
    if (K_HAS(K_FEAT_METAL) && metallic > 1e-5f) {
        Closure c = lobe_begin(w * metallic, K_CL_GGX, K_FR_F82, Nv, ax, ay, 1.0f);
        c.T = b.T;
        c.film_thickness = film;
        c.film_ior = film_ior;
        if (c.sample_weight > 0.0f && refl) {
            c.f0 = clamped_base;
            float3 tint = make_float3(min(spec_tint.x, 1.0f), min(spec_tint.y, 1.0f), min(spec_tint.z, 1.0f));
            c.b = is_one3(tint) ? zero3() : fresnel_f82tint_B(clamped_base, tint);
            c.sample_weight *= avg3(microfacet_estimate_albedo(lut, c, wi));
            if (multi)
                microfacet_preserve_energy(lut, c, wi, fresnel_f82_Fss(c.f0, c.b));
            b.metal = lobe_from_closure(c);
        }
        w *= 1.0f - metallic;
    }

    // Transmission: GGX glass with the real-Fresnel-remapped Schlick model.
    bool thin_wall = K_HAS(K_FEAT_CL_EXTRA) && m.thin_wall != 0.0f;
    if (K_HAS(K_FEAT_GLASS) && transmission > 1e-5f && thin_wall) {
        // Thin Walled: Cycles' bsdf_thin_glass_setup, into the list.
        if (refl || refr)
            svm_push_thin_glass(lut, L, refl, refr, spec_tint, clamped_base, w * transmission, Nv, alpha, ior, film,
                                film_ior, wi, pass);
        w *= 1.0f - transmission;
    } else if (K_HAS(K_FEAT_GLASS) && transmission > 1e-5f) {
        Closure c = lobe_begin(w * transmission, K_CL_GGX_GLASS, K_FR_SCHLICK_IOR, Nv, alpha, alpha,
                               s.backfacing ? 1.0f / ior : ior);
        if ((s.mflags & K_MATF_DISPERSION) != 0u && m.inv_abbe != 0.0f) { // Cycles' bsdf_glass_ior
            c.ior = glass_ior_dispersed(c.ior, m.inv_abbe, s.backfacing, s.rand_wavelength);
            b.dispersion = true;
        }
        c.film_thickness = film;
        c.film_ior = s.backfacing ? film_ior * c.ior : film_ior; // adjust_thin_film_ior_at_backface
        if (c.sample_weight > 0.0f && (refl || refr)) {
            c.f0 = saturate3(spec_tint * F0_from_ior(ior));
            c.trans_tint = refr ? make_float3(sqrt(clamped_base.x), sqrt(clamped_base.y), sqrt(clamped_base.z))
                                : zero3();
            c.refl_tint = refl ? 1.0f : 0.0f;
            b.glass_refl = c.refl_tint;
            c.sample_weight *= avg3(microfacet_estimate_albedo(lut, c, wi));
            if (multi) {
                // Cycles: the transmission tint, or for a purely reflective
                // lobe the reflection's single-scatter Fresnel.
                float3 Fss = c.trans_tint;
                if (is_zero3(Fss)) {
                    float F0r = F0_from_ior(c.ior);
                    float sf = saturatef((fresnel_dielectric_Fss(c.ior) - F0r) / (1.0f - F0r));
                    Fss = mix3(c.f0, one3(), sf) * c.refl_tint;
                }
                microfacet_preserve_energy(lut, c, wi, Fss);
            }
            b.glass = lobe_from_closure(c);
        }
        w *= 1.0f - transmission;
    }

    // Dielectric specular over diffuse.
    float eta = ior;
    float f0 = F0_from_ior(ior);
    if (spec_level != 0.5f) {
        f0 *= 2.0f * spec_level;
        eta = ior_from_F0(f0);
        if (ior < 1.0f)
            eta = 1.0f / eta;
    }
    if (K_HAS(K_FEAT_SPECULAR) && (eta != 1.0f || film > K_THIN_FILM_CUTOFF) && refl) {
        Closure c = lobe_begin(w, K_CL_GGX, K_FR_SCHLICK_IOR, Nv, ax, ay, eta);
        c.T = b.T;
        c.film_thickness = film;
        c.film_ior = film_ior;
        if (c.sample_weight > 0.0f) {
            c.f0 = saturate3(spec_tint * f0);
            float3 est = microfacet_estimate_albedo(lut, c, wi);
            c.sample_weight *= avg3(est);
            if (multi) {
                float F0r = F0_from_ior(eta);
                float sf = saturatef((fresnel_dielectric_Fss(eta) - F0r) / (1.0f - F0r));
                microfacet_preserve_energy(lut, c, wi, mix3(c.f0, one3(), sf));
            }
            // Cycles 5.3's closure_layer_albedo: weight * max(albedo).
            w = layering_weight(c.weight * max3(est), w);
            b.spec = lobe_from_closure(c);
        }
    }

    // Subsurface: replaces that fraction of the diffuse layer. Channels
    // with a negligible radius stay diffuse (Cycles' bssrdf_setup).
    float sss_weight = K_HAS(K_FEAT_SSS) ? saturatef(m.subsurface.w) : 0.0f;
    float3 dw = base * w * (1.0f - sss_weight);
    if (K_HAS(K_FEAT_SSS) && sss_weight > 1e-5f && thin_wall) {
        // Thin Walled: diffuse reflection and transmission (Cycles'
        // bsdf_thin_subsurface_setup).
        svm_push_thin_subsurface(L, clamped_base * w * sss_weight, N, m.subsurface_anisotropy,
                                 saturatef(m.diffuse_roughness), clamped_base, wi);
    } else if (K_HAS(K_FEAT_SSS) && sss_weight > 1e-5f) {
        float3 cw = clamped_base * w * sss_weight;
        if (lobe_alloc_weight(cw) > 0.0f) {
            float3 radius = make_float3(max(m.subsurface.x, 0.0f), max(m.subsurface.y, 0.0f),
                                        max(m.subsurface.z, 0.0f));
            float3 to_diffuse = zero3();
            float channels = 3.0f;
            if (radius.x < K_SSS_MIN_RADIUS) { to_diffuse.x = cw.x; cw.x = 0.0f; radius.x = 0.0f; channels -= 1.0f; }
            if (radius.y < K_SSS_MIN_RADIUS) { to_diffuse.y = cw.y; cw.y = 0.0f; radius.y = 0.0f; channels -= 1.0f; }
            if (radius.z < K_SSS_MIN_RADIUS) { to_diffuse.z = cw.z; cw.z = 0.0f; radius.z = 0.0f; channels -= 1.0f; }
            dw += to_diffuse;
            if (channels > 0.0f) {
                bool skin = m.subsurface_method == K_SSS_METHOD_SKIN;
                bool legacy = m.subsurface_method == K_SSS_METHOD_LEGACY;
                b.sss_weight = cw;
                b.sss_sample_weight = fabs(avg3(cw)) * channels;
                b.sss_albedo = clamped_base;
                b.sss_method = skin ? K_SSS_METHOD_SKIN : legacy ? K_SSS_METHOD_LEGACY : K_SSS_METHOD_RANDOM_WALK;
                b.sss_aniso = kclamp(m.subsurface_anisotropy, -0.99f, skin || legacy ? 0.9f : 0.99f);
                b.sss_ior = kclamp(skin ? m.subsurface_ior : eta, 1.01f, 3.8f);
                b.sss_alpha = skin ? 1.0f : alpha;
                b.sss_radius = skin ? bssrdf_skin_radius(radius, clamped_base, b.sss_ior)
                             : legacy ? bssrdf_burley_radius(radius) : radius;
                if (K_HAS(K_FEAT_BURLEY) && m.subsurface_method == K_SSS_METHOD_BURLEY) {
                    b.sss_method = K_SSS_METHOD_BURLEY;
                    b.sss_radius = bssrdf_burley_radius(radius);
                }
            }
        }
    }

    // Diffuse (Lambert; base colour unclamped above), or with a diffuse
    // roughness Oren-Nayar, in the list.
    float diffuse_roughness = K_HAS(K_FEAT_CL_EXTRA) ? saturatef(m.diffuse_roughness) : 0.0f;
    if (K_HAS(K_FEAT_CL_EXTRA) && diffuse_roughness >= 1e-5f) {
        bsdf_push(L, closure_oren_nayar(dw, N, diffuse_roughness, base, wi));
        dw = zero3();
    }
    b.diffuse_sample_weight = lobe_alloc_weight(dw);
    b.diffuse_weight = dw;
    if (K_HAS(K_FEAT_CLOSURE_LIST) && (m.flags & K_MATF_CLOSURE_LIST) != 0u)
        bsdf_move_lobes_to_list(b, L);
    return emission;
}

// Transmittance of the surface for a shadow ray: 1 - alpha, or for a
// closure tree its transparent closures (Cycles' closure_transparent_extinction;
// Ray Portals block shadows), plus, for K_MATF_THIN_GLASS, smooth thin walls
// (Cycles 5.3 makes them Transparent off camera rays). Runs the graph only
// when K_MATF_SVM_ALPHA or K_MATF_THIN_GLASS.
// sp: the shadow ray (K_LP_SHADOW) and its segment length.
// NM: the node mask (K_NODE_MASK_SHADOW in k_wf_shadow_shade; the
// megakernel shares the full interpreter, whose shadow rays skip the same nodes).
template <uint NM = K_NODE_MASK_ALL>
K_INLINE float3 material_transmittance_at(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp)
{
    KMaterial m = sc.materials[s.material];
    // Transparent Shadows off: opaque to shadow rays (Cycles leaves
    // SD_HAS_TRANSPARENT_SHADOW unset, unless the material has a volume).
    if ((m.flags & (K_MATF_OPAQUE_SHADOW | K_MATF_VOLUME)) == K_MATF_OPAQUE_SHADOW)
        return zero3();
    bool thin = K_HAS(K_FEAT_CL_EXTRA) && K_HAS(K_FEAT_GLASS) && (m.flags & K_MATF_THIN_GLASS) != 0u;
    SvmNormals n = svm_normals_none();
    ClosureList L;
    L.n = 0u;
    float3 T = zero3();
    float w0 = 1.0f;
    if (K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM) != 0u && ((m.flags & K_MATF_SVM_ALPHA) != 0u || thin)) {
        SvmClosureOut co;
        m = material_eval_call<NM>(KG_ARGS, cam, s, wi, sp, n, co, L);
        if (material_is_closure_tree(m)) {
            if (!is_zero3(co.portal))
                return zero3();
            float a = material_alpha(sc, m, s.uv);
            T = co.transparent + one3() * (co.pw * (1.0f - a));
            w0 = co.pw * a;
            thin = thin && w0 > 0.0f;
        } else {
            float t = 1.0f - material_alpha(sc, m, s.uv);
            T = make_float3(t, t, t);
            w0 = 1.0f - t;
        }
    } else {
        float t = 1.0f - material_alpha(sc, m, s.uv);
        T = make_float3(t, t, t);
        w0 = 1.0f - t;
    }
    if (thin && w0 > 0.0f) {
        Bsdf b;
        uint n0 = L.n;
        principled_setup(sc, m, s, wi, n, b, L, 0u, w0, true);
        for (uint k = n0; k < L.n; k++)
            if (L.cl[k].type == K_CL_TRANSPARENT_PASS)
                T += L.cl[k].weight;
    }
    return T;
}

// The Subsurface Scattering node's BSSRDF (Cycles' bssrdf_setup) in the
// fixed subsurface lobe, when the Principled BSDF has none; channels with
// a negligible radius become Lambert.
K_INLINE void svm_subsurface_setup(SvmClosureOut co, K_OUT(Bsdf) b, K_OUT(ClosureList) L, bool principled)
{
    if (!K_HAS(K_FEAT_SSS) || b.sss_sample_weight > 0.0f)
        return;
    float3 cw = co.sss_weight;
    if (!(lobe_alloc_weight(cw) > 0.0f))
        return;
    float3 radius = co.sss_radius;
    float3 to_diffuse = zero3();
    float channels = 3.0f;
    if (radius.x < K_SSS_MIN_RADIUS) { to_diffuse.x = cw.x; cw.x = 0.0f; radius.x = 0.0f; channels -= 1.0f; }
    if (radius.y < K_SSS_MIN_RADIUS) { to_diffuse.y = cw.y; cw.y = 0.0f; radius.y = 0.0f; channels -= 1.0f; }
    if (radius.z < K_SSS_MIN_RADIUS) { to_diffuse.z = cw.z; cw.z = 0.0f; radius.z = 0.0f; channels -= 1.0f; }
    if (channels < 3.0f)
        bsdf_push(L, svm_closure_lambert(to_diffuse, co.sss_N, K_CL_LAMBERT));
    if (channels > 0.0f) {
        bool skin = co.sss_method == K_SSS_METHOD_SKIN;
        bool legacy = co.sss_method == K_SSS_METHOD_LEGACY;
        b.sss_weight = cw;
        b.sss_sample_weight = fabs(avg3(cw)) * channels;
        b.sss_albedo = co.sss_albedo;
        b.sss_method = skin ? K_SSS_METHOD_SKIN : legacy ? K_SSS_METHOD_LEGACY : K_SSS_METHOD_RANDOM_WALK;
        b.sss_aniso = kclamp(co.sss_aniso, -0.99f, co.sss_method == K_SSS_METHOD_RANDOM_WALK ? 0.99f : 0.9f);
        b.sss_ior = kclamp(co.sss_ior, 1.01f, 3.8f);
        b.sss_alpha = skin ? 1.0f : co.sss_alpha;
        b.sss_radius = skin ? bssrdf_skin_radius(radius, co.sss_albedo, b.sss_ior)
                     : legacy ? bssrdf_burley_radius(radius) : radius;
        if (K_HAS(K_FEAT_BURLEY) && co.sss_method == K_SSS_METHOD_BURLEY) {
            b.sss_method = K_SSS_METHOD_BURLEY;
            b.sss_radius = bssrdf_burley_radius(radius);
        }
        if (!principled) // the walk enters along b.Nv
            b.Nv = co.sss_N;
    }
}

// The exit vertex of a subsurface walk: a white Lambert surface (Cycles'
// subsurface_shader_data_setup). With a normal map, its normal is the
// subsurface lobe's (the mapped normal, raised for valid reflection).
K_INLINE void subsurface_exit_setup(KernelScene sc, KMaterial m, Surface s, float3 wi, SvmNormals ov, K_OUT(Bsdf) b,
                                    K_OUT(ClosureList) L)
{
    b.coat = lobe_none();
    b.sheen = lobe_none();
    b.metal = lobe_none();
    b.glass = lobe_none();
    b.spec = lobe_none();
    b.glass_refl = 1.0f;
    b.T = zero3();
    b.film_thickness = 0.0f;
    b.lut = sc.lut;
    b.N_smooth = s.ns;
    b.term_freq = s.curve || !K_HAS2(K_FEAT2_TERMINATOR) ? 1.0f : terminator_frequency(sc.instances[s.instance].pad2);
    b.Ng = s.ng;
    b.curve = K_HAS2(K_FEAT2_HAIR) && s.curve;
    b.bump_corr = (s.mflags & K_MATF_NO_BUMP_CORR) == 0u;
    b.dispersion = false;
    b.sss_weight = zero3();
    b.sss_sample_weight = 0.0f;
    b.sss_albedo = zero3();
    b.sss_radius = zero3();
    b.sss_aniso = 0.0f;
    b.sss_ior = 1.0f;
    b.sss_alpha = 1.0f;
    b.sss_method = K_SSS_METHOD_RANDOM_WALK;
    L.n = 0u;
    float3 N = s.ns;
    if (K_HAS(K_FEAT_TEX_NORMAL) && m.tex_normal != K_NO_TEXTURE)
        N = maybe_valid_specular_N(s.mflags, s.ng, wi, normal_map(sc, m, s));
    if (K_HAS(K_FEAT_SVM) && (ov.flags & K_SVMR_N) != 0u)
        N = maybe_valid_specular_N(s.mflags, s.ng, wi, ov.N);
    b.N = N;
    b.Nv = N;
    b.Nc = N;
    b.N_sheen = N;
    b.diffuse_weight = one3();
    b.diffuse_sample_weight = 1.0f;
}

K_NAMESPACE_END

#endif
