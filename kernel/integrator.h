// Unidirectional path tracer with the Principled BSDF (kernel/shading.h).
//
// - Next-event estimation at every vertex with a non-delta lobe: one light
//   chosen from the environment (env_select_prob) or, through the light tree
//   (kernel/light_tree.h), from emissive triangles, point, spot and sun
//   lights. Area and environment samples are combined with BSDF
//   sampling by multiple importance sampling (power heuristic); point, spot
//   and sun lights are delta lights, reached by NEE only.
// - Alpha (glTF BLEND / MASK): a path passes straight through with
//   probability 1 - alpha. Pass-throughs do not count as bounces; more than
//   max_transparent_bounces of them end the path. Shadow rays are attenuated
//   by 1 - alpha of every transparent surface they cross; glass is opaque to
//   shadow rays, as in Cycles.
// - Bounce counting follows Cycles: vertex b adds emission, stops if
//   b > max_bounces, otherwise samples lights and scatters. So max_bounces = 0
//   is direct lighting only.
// - Subsurface (kernel/subsurface.h): when the Principled subsurface lobe is
//   picked, the path walks through the object and the vertex where it leaves
//   is shaded next, as a white Lambert surface, without tracing a ray to it
//   (K_PATH_SSS_EXIT; the walk's exit hit is handed back in `hit`). Entry
//   and exit together count as one bounce. path_shade only starts the walk
//   (K_PATH_SSS_WALK); path_subsurface walks it, in one call or, in the
//   wavefront integrator, a few bounces per call.
//
// Requires KG_PARAMS (naming the scene `sc`), KG_ARGS, intersect_closest and
// intersect_any (see scene_data.h).

#ifndef HELIOS_KERNEL_INTEGRATOR_H
#define HELIOS_KERNEL_INTEGRATOR_H

#include "env.h"
#include "light_tree.h"
#include "volume.h"
#include "rng.h"
#include "passes.h"
#include "shading.h"
#include "subsurface.h"

K_NAMESPACE_BEGIN

// Power heuristic a^2 / (a^2 + b^2), written as a ratio so a pdf that
// overflowed to infinity at a grazing angle gives 0 or 1, not inf / inf.
K_INLINE float mis_power(float a, float b)
{
    if (!(a > 0.0f))
        return 0.0f;
    float r = b / a;
    return 1.0f / (1.0f + r * r);
}

// Solid-angle pdf of NEE choosing a point on an emissive triangle of area
// `area` with selection probability p_select, at distance^2 `dist2` and
// cosine `cos_l`.
K_INLINE float light_pdf(float p_select, float area, float dist2, float cos_l)
{
    if (!(p_select > 0.0f) || !(area > 0.0f) || cos_l <= 0.0f)
        return 0.0f;
    return p_select * dist2 / (cos_l * area);
}

// Unit vector <-> 2 x 16-bit octahedral encoding (PathState::mis_n; the
// wavefront state has one spare 32-bit slot for it).
K_INLINE float oct_sign(float v) { return v >= 0.0f ? 1.0f : -1.0f; }

K_INLINE uint oct_pack(float3 n)
{
    float l1 = fabs(n.x) + fabs(n.y) + fabs(n.z);
    float x = n.x / l1, y = n.y / l1;
    if (n.z < 0.0f) {
        float ox = (1.0f - fabs(y)) * oct_sign(x);
        float oy = (1.0f - fabs(x)) * oct_sign(y);
        x = ox;
        y = oy;
    }
    uint qx = uint(int(rint(kclamp(x, -1.0f, 1.0f) * 32767.0f)) & 0xFFFF);
    uint qy = uint(int(rint(kclamp(y, -1.0f, 1.0f) * 32767.0f)) & 0xFFFF);
    return qx | (qy << 16u);
}

K_INLINE float3 oct_unpack(uint v)
{
    int ix = int(v & 0xFFFFu), iy = int(v >> 16u);
    ix = ix >= 32768 ? ix - 65536 : ix;
    iy = iy >= 32768 ? iy - 65536 : iy;
    float x = float(ix) * (1.0f / 32767.0f), y = float(iy) * (1.0f / 32767.0f);
    float z = 1.0f - fabs(x) - fabs(y);
    if (z < 0.0f) {
        float ox = (1.0f - fabs(y)) * oct_sign(x);
        float oy = (1.0f - fabs(x)) * oct_sign(y);
        x = ox;
        y = oy;
    }
    return normalize(make_float3(x, y, z));
}

#define K_LS_NONE 0u
#define K_LS_ENV 1u   // direction, shadow ray to infinity
#define K_LS_AREA 2u  // point on an emitting triangle
#define K_LS_POINT 3u // delta light at a position
#define K_LS_SUN 4u   // delta light at infinity

struct LightSample {
    float3 wi;  // from the shading point towards the light
    float3 le;  // radiance (ENV, AREA) or irradiance at the point (POINT, SUN)
    float pdf;  // ENV, AREA: solid angle, incl. selection. POINT, SUN: selection
    uint kind;  // K_LS_*
    float3 q;   // AREA, POINT: light position
    float3 nq;  // AREA: unit normal
};

K_INLINE float smoothstep01(float x)
{
    if (x <= 0.0f)
        return 0.0f;
    if (x >= 1.0f)
        return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

// Whether NEE uses the light tree (else light_cdf, by power).
K_INLINE bool use_light_tree(KernelParams kp) { return K_HAS(K_FEAT_LIGHT_TREE) && kp.num_light_nodes > 0u; }

// Chooses the light for NEE at shading point p with normal n (facing the
// incoming ray; `transmits`: the BSDF may transmit): the environment if
// u0 < env_select_prob (returns K_NO_LIGHT), else one by the light tree or
// by power, or K_NO_LIGHT if none can contribute. p_select includes
// 1 - env_select_prob.
K_INLINE uint select_light(KernelScene sc, KernelParams kp, float3 p, float3 n, bool transmits, float u0,
                           K_OUT(float) p_select)
{
    p_select = 0.0f;
    if (kp.num_lights == 0u || (K_HAS(K_FEAT_ENV) && u0 < kp.env_select_prob))
        return K_NO_LIGHT;
    float us = min((u0 - kp.env_select_prob) / (1.0f - kp.env_select_prob), 0.99999994f);
    uint li;
    float p_light;
    if (use_light_tree(kp)) {
        if (!ltree_sample(sc, us, p, n, transmits, li, p_light))
            return K_NO_LIGHT;
    } else {
        li = cdf_search(sc.light_cdf, kp.num_lights, us);
        p_light = sc.light_cdf[li + 1u] - sc.light_cdf[li];
    }
    p_select = (1.0f - kp.env_select_prob) * p_light;
    return li;
}

// Samples the light chosen by select_light (li, p_select), or the
// environment if u0 < env_select_prob.
K_INLINE LightSample sample_light(KernelScene sc, KernelParams kp, float3 p, uint li, float p_select, float u0,
                                  float u1, float u2)
{
    LightSample ls;
    ls.wi = make_float3(0.0f, 0.0f, 1.0f);
    ls.le = zero3();
    ls.pdf = 0.0f;
    ls.kind = K_LS_NONE;
    ls.q = zero3();
    ls.nq = make_float3(0.0f, 0.0f, 1.0f);

    if (K_HAS(K_FEAT_ENV) && u0 < kp.env_select_prob) {
        float pdf = 0.0f;
        ls.wi = env_sample(sc, kp, u1, u2, pdf);
        ls.pdf = pdf * kp.env_select_prob;
        ls.le = env_lookup(sc, kp, ls.wi);
        ls.kind = K_LS_ENV;
        return ls;
    }
    if (li == K_NO_LIGHT)
        return ls;
    KLight l = sc.lights[li];
    int type = K_FLOAT_AS_INT(l.p0.w);

    if (K_HAS(K_FEAT_PUNCTUAL) && type == K_LIGHT_SUN) {
        ls.wi = l.e1.xyz;
        ls.le = l.emission.xyz;
        ls.pdf = p_select;
        ls.kind = K_LS_SUN;
        return ls;
    }
    if (K_HAS(K_FEAT_PUNCTUAL) && (type == K_LIGHT_POINT || type == K_LIGHT_SPOT)) {
        float3 d = l.p0.xyz - p;
        float dist2 = dot(d, d);
        if (!(dist2 > 0.0f))
            return ls;
        ls.wi = d / sqrt(dist2);
        float atten = 1.0f;
        if (type == K_LIGHT_SPOT) {
            float c = dot(-ls.wi, l.e1.xyz) - l.e1.w;
            atten = l.e2.x > 0.0f ? smoothstep01(c / l.e2.x) : (c > 0.0f ? 1.0f : 0.0f);
        }
        ls.le = l.emission.xyz * (atten / dist2);
        ls.pdf = p_select;
        ls.q = l.p0.xyz;
        ls.kind = K_LS_POINT;
        return ls;
    }

    // Emissive triangle, sampled uniformly by area.
    float s = sqrt(u1);
    float b1 = s * (1.0f - u2), b2 = s * u2;
    float3 q = l.p0.xyz + l.e1.xyz * b1 + l.e2.xyz * b2;
    float3 d = q - p;
    float dist2 = dot(d, d);
    if (!(dist2 > 0.0f))
        return ls;
    ls.wi = d / sqrt(dist2);
    ls.nq = normalize(cross(l.e1.xyz, l.e2.xyz));
    ls.q = q;
    ls.kind = K_LS_AREA;
    ls.pdf = light_pdf(p_select, l.emission.w, dist2, fabs(dot(ls.nq, ls.wi)));
    ls.le = l.emission.xyz;
    uint inst = uint(K_FLOAT_AS_INT(l.e1.w));
    uint prim = uint(K_FLOAT_AS_INT(l.e2.w));
    KInstance in = sc.instances[inst];
    KMesh mesh = sc.meshes[in.mesh];
    KMaterial m = sc.materials[sc.tri_material[mesh.first_triangle + prim]];
    bool textured = (K_HAS(K_FEAT_TEX_EMISSION) && m.tex_emission != K_NO_TEXTURE) ||
                    (K_HAS(K_FEAT_ALPHA) && (m.flags & (K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) != 0u);
    bool graph = K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM_LIGHT) != 0u;
    if (graph || (textured && (mesh.flags & K_MESH_HAS_UVS) != 0u)) {
        Hit h;
        h.t = 0.0f;
        h.instance = inst;
        h.prim = prim;
        h.u = b1;
        h.v = b2;
        Surface sq = surface_from_hit(sc, h, ls.wi);
        SvmNormals n;
        if (graph)
            m = material_eval(sc, kp.cam, sq, -ls.wi, n);
        ls.le = material_emission(sc, m, sq.uv) * material_alpha(sc, m, sq.uv);
    }
    return ls;
}

// Fraction of light that reaches `o + dir * tmax` from `o`: 0 if opaque
// geometry is in the way, otherwise the product of 1 - alpha over the
// transparent surfaces crossed (at most `budget` of them). Without alpha
// geometry in the scene this is one any-hit query.
K_INLINE float shadow_transmittance(KG_PARAMS, Camera cam, float3 o, float3 dir, float tmax, uint budget, bool has_alpha)
{
    if (intersect_any(KG_ARGS, o, dir, tmax, has_alpha ? K_MASK_OPAQUE : K_MASK_ALL))
        return 0.0f;
    if (!has_alpha)
        return 1.0f;
    float T = 1.0f;
    for (uint i = 0u;; i++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, dir, tmax, K_MASK_ALPHA, h))
            return T;
        if (i >= budget)
            return 0.0f;
        Surface s = surface_from_hit(sc, h, dir);
        T *= 1.0f - material_alpha_at(sc, cam, s, -dir);
        if (!(T > 0.0f))
            return 0.0f;
        o = offset_surface(s, -s.ng);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            return T;
    }
}

// Shadow ray for a light sample from surface point s. The origin is offset
// to the side of the surface the light is on. For triangle lights the
// sample point is offset too and the ray aims between the two offset points
// (Pharr et al., PBRT 4 ch. 6.8.6): aiming along wi from an offset origin
// instead makes grazing rays strike the emitter's own plane short of the
// sample. Returns false if there is no ray to trace.
K_INLINE bool light_shadow_ray(Surface s, LightSample ls, K_OUT(float3) o, K_OUT(float3) dir, K_OUT(float) tmax)
{
    o = offset_surface(s, dot(ls.wi, s.ng) >= 0.0f ? s.ng : -s.ng);
    if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN) {
        dir = ls.wi;
        tmax = K_RAY_INF;
        return true;
    }
    float3 target = ls.q;
    if (ls.kind == K_LS_AREA) {
        float3 side = dot(ls.nq, s.p - ls.q) > 0.0f ? ls.nq : -ls.nq;
        target = offset_ray(ls.q, side);
    }
    float3 d = target - o;
    float len = length(d);
    if (!(len > 0.0f))
        return false;
    dir = d / len;
    tmax = len;
    return true;
}

// ---------------------------------------------------------------- path stages
//
// One path is advanced in stages so that the single-kernel integrator
// (render_sample) and the wavefront integrator (kernel/wavefront.h) run
// the same code: path_init, then per vertex: trace the ray, path_shade,
// trace the shadow ray it asks for, path_add_shadow. The random number
// stream does not depend on how the stages are scheduled.

#define K_PATH_PREV_DELTA 1u // camera ray or singular lobe: no MIS on emission
#define K_PATH_FEATURES 2u   // still writing denoising features (kernel/passes.h)
#define K_PATH_DATA_DONE 4u  // data passes written for this path
#define K_PATH_SSS_EXIT 8u   // the next vertex is a subsurface exit, already found
#define K_PATH_MIS_TRANSMITS 16u // the BSDF at mis_origin has a transmission lobe (light tree pdf)
#define K_PATH_SSS_WALK 32u  // in a subsurface walk: ro/rd/throughput are the walk's (SssWalk)

struct PathState {
    float3 ro;
    float3 rd;
    float3 throughput;
    float3 radiance;
    float3 mis_origin; // last scattering vertex (pass-throughs keep it)
    uint mis_n;        // its normal (oct_pack), for the light tree's pdf
    float prev_pdf;    // solid-angle pdf of the BSDF sample that made rd
    float3 feat_tp;    // denoising feature throughput (passes only)
    Rng rng;
    uint bounce;
    uint transparent;
    uint flags; // K_PATH_*
    // Volumes (kernel/volume.h): the media the ray is in, volume scatter
    // events and volume-only boundaries crossed.
    uint vs0;
    uint vs1;
    uint vbounce;
    uint vbounds;
};

// A next-event shadow ray and what it adds to the path if unblocked.
struct ShadowRay {
    float3 o;
    float3 dir;
    float tmax;
    float3 contrib; // zero: no shadow ray
    uint budget;    // transparent surfaces it may cross
    uint vs0;       // volume stack at the origin
    uint vs1;
    uint seed;      // ratio tracking's random numbers
};

// Whether the scene has volumes (and this kernel their code).
K_INLINE bool has_volumes(KernelParams kp) { return K_HAS(K_FEAT_VOLUME) && kp.has_volumes != 0u; }

// A seed for a shadow ray's own random numbers, from the path's stream.
K_INLINE uint shadow_seed(K_OUT(Rng) rng)
{
    uint h = uint(rng_next(rng) * 4294967040.0f) ^ 0x9E3779B9u;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    return h;
}

K_INLINE PathState path_init(KernelParams kp, uint px, uint py, uint sample)
{
    PathState ps;
    ps.rng = rng_init(px, py, sample, kp.seed);
    float jx = rng_next(ps.rng);
    float jy = rng_next(ps.rng);
    float sx = 2.0f * ((float(px) + jx) / float(kp.width)) - 1.0f;
    float sy = 1.0f - 2.0f * ((float(py) + jy) / float(kp.height));
    ps.ro = kp.cam.origin.xyz;
    ps.rd = normalize(kp.cam.forward.xyz + kp.cam.right.xyz * sx + kp.cam.up.xyz * sy);
    ps.throughput = one3();
    ps.radiance = zero3();
    ps.mis_origin = ps.ro;
    ps.mis_n = oct_pack(make_float3(0.0f, 0.0f, 1.0f));
    ps.prev_pdf = 0.0f;
    ps.bounce = 0u;
    ps.transparent = 0u;
    ps.vs0 = K_VOL_STACK_EMPTY;
    ps.vs1 = K_VOL_STACK_EMPTY;
    ps.vbounce = 0u;
    ps.vbounds = 0u;
    ps.flags = K_PATH_PREV_DELTA | (K_HAS(K_FEAT_PASSES) && (kp.passes & K_PASS_DENOISE) != 0u ? K_PATH_FEATURES : 0u);
    ps.feat_tp = one3();
    return ps;
}

// A real scattering event in a medium at ps.ro + ps.rd * t (kernel/volume.h),
// in medium `vm`: next-event estimation with the phase function, then a
// phase-sampled direction. Beyond the bounce limits the path ends here,
// which in expectation equals Cycles' absorption-only continuation.
K_INLINE bool volume_scatter(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float t, uint vm,
                             K_OUT(ShadowRay) sh)
{
    if (ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces)
        return false;
    float3 p = ps.ro + ps.rd * t;
    float g = hg_clamp(sc.materials[vm].vol_extinction.w);
    ps.flags &= ~K_PATH_FEATURES;

    float u0 = rng_next(ps.rng);
    float u1 = rng_next(ps.rng);
    float u2 = rng_next(ps.rng);
    float p_select = 0.0f;
    uint light = select_light(sc, kp, p, -ps.rd, true, u0, p_select);
    if (kp.env_width > 0u || kp.num_lights > 0u) {
        LightSample ls = sample_light(sc, kp, p, light, p_select, u0, u1, u2);
        if (ls.pdf > 0.0f) {
            float f = hg_eval(g, ps.rd, ls.wi);
            bool delta = ls.kind == K_LS_POINT || ls.kind == K_LS_SUN;
            float w = delta ? 1.0f : mis_power(ls.pdf, f);
            float3 contrib = ps.throughput * ls.le * (f * w / ls.pdf);
            if (max3(contrib) > 0.0f) {
                sh.o = p;
                bool ok = true;
                if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN) {
                    sh.dir = ls.wi;
                    sh.tmax = K_RAY_INF;
                } else {
                    float3 target = ls.q;
                    if (ls.kind == K_LS_AREA)
                        target = offset_ray(ls.q, dot(ls.nq, p - ls.q) > 0.0f ? ls.nq : -ls.nq);
                    float3 d = target - p;
                    float len = length(d);
                    ok = len > 0.0f;
                    sh.dir = ok ? d / len : ls.wi;
                    sh.tmax = len;
                }
                if (ok) {
                    sh.contrib = contrib;
                    sh.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
                    sh.vs0 = ps.vs0;
                    sh.vs1 = ps.vs1;
                }
            }
        }
    }
    sh.seed = shadow_seed(ps.rng);

    float pdf;
    float3 wo = hg_sample(g, ps.rd, rng_next(ps.rng), rng_next(ps.rng), pdf);
    ps.prev_pdf = pdf;
    ps.flags = (ps.flags & ~K_PATH_PREV_DELTA) | K_PATH_MIS_TRANSMITS;
    ps.mis_origin = p;
    ps.mis_n = oct_pack(-ps.rd);
    ps.ro = p;
    ps.rd = wo;
    if (ps.bounce >= K_RR_START_BOUNCE) {
        float q = min(max3(ps.throughput), 0.95f);
        if (rng_next(ps.rng) >= q)
            return false;
        ps.throughput *= 1.0f / q;
    }
    ps.bounce++;
    ps.vbounce++;
    return true;
}

// Shades the vertex where ray (ps.ro, ps.rd) ended (`found`: at `hit`,
// otherwise in the environment). Adds emission, sets `sh` to the vertex's
// shadow ray (contrib zero if none) and ps.ro/rd to the next ray. Returns
// false when the path ends; `sh` is still valid then. `po` receives what
// this vertex adds to the render passes (all zero unless kp.passes).
// When the subsurface lobe is picked, ps.flags gets K_PATH_SSS_WALK and
// `walk` the walk's state: the caller runs path_subsurface next. After the
// walk ps.flags has K_PATH_SSS_EXIT and `hit` is the exit: the caller
// shades it next without tracing (found = true).
K_INLINE bool path_shade(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, bool found, K_OUT(Hit) hit,
                         K_OUT(ShadowRay) sh, K_OUT(PassSample) po, K_OUT(SssWalk) walk)
{
    pass_clear(po);
    bool passes = K_HAS(K_FEAT_PASSES) && kp.passes != 0u;
    sh.contrib = zero3();
    sh.o = zero3();
    sh.dir = make_float3(0.0f, 0.0f, 1.0f);
    sh.tmax = 0.0f;
    sh.budget = 0u;
    sh.vs0 = K_VOL_STACK_EMPTY;
    sh.vs1 = K_VOL_STACK_EMPTY;
    sh.seed = 0u;
    bool prev_delta = (ps.flags & K_PATH_PREV_DELTA) != 0u;
    bool volumes = has_volumes(kp);

    // The media along the ray up to the hit: emission, and maybe a
    // scattering event before it.
    if (volumes && !vstack_empty(ps.vs0, ps.vs1) && (ps.flags & K_PATH_SSS_EXIT) == 0u) {
        float t;
        uint vm;
        if (volume_track(sc, ps.vs0, ps.vs1, ps.ro, ps.rd, found ? hit.t : K_RAY_INF, ps.rng, ps.throughput,
                         ps.radiance, t, vm))
            return volume_scatter(kp, KG_ARGS, ps, t, vm, sh);
        if (!(max3(ps.throughput) > 0.0f))
            return false;
    }

    if (!found) {
        // Background seen from the camera: Cycles clears Depth/Position.
        if (passes && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u &&
            (kp.passes & (K_PASS_DEPTH | K_PASS_POSITION)) != 0u) {
            po.pos_depth = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            po.has_pos_depth = 1u;
        }
        if (K_HAS(K_FEAT_ENV) && kp.env_width > 0u) {
            float3 le = env_lookup(sc, kp, ps.rd);
            float w = 1.0f;
            if (!prev_delta && kp.env_select_prob > 0.0f)
                w = mis_power(ps.prev_pdf, kp.env_select_prob * env_pdf(sc, kp, ps.rd));
            float3 c = ps.throughput * le * w;
            ps.radiance += c;
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }
        return false;
    }

    Surface s = surface_from_hit(sc, hit, ps.rd);
    KMaterial mat = sc.materials[s.material];
    float3 wi = -ps.rd;
    SvmNormals svm_n = svm_normals_none();
    Bsdf bsdf;
    ClosureList closures;

    // Volume-only boundary: enter or leave its medium and go straight on.
    if (volumes && (mat.flags & K_MATF_NO_SURFACE) != 0u) {
        if ((mat.flags & K_MATF_VOLUME) != 0u)
            vstack_update(ps.vs0, ps.vs1, s.material, !s.backfacing);
        ps.vbounds++;
        if (ps.vbounds > K_VOL_MAX_BOUNDS)
            return false;
        ps.ro = offset_surface(s, -s.ng);
        return true;
    }
    bool beyond_limits = ps.bounce > kp.max_bounces || (volumes && ps.vbounce > kp.max_volume_bounces);
    if (K_HAS(K_FEAT_SVM) && (mat.flags & K_MATF_SVM) != 0u)
        mat = material_eval(sc, kp.cam, s, wi, svm_n);

    // Choose the NEE light before the BSDF is built: the tree traversal
    // then runs while little else is live (it costs registers in the whole
    // kernel otherwise). The numbers are drawn in the same order as before:
    // u_alpha, then u0..u2 only if the path scatters here.
    bool sss_exit = K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u;
    float a = 1.0f, u_alpha = 0.0f;
    if (!sss_exit) {
        a = material_alpha(sc, mat, s.uv);
        u_alpha = rng_next(ps.rng);
    }
    bool scatters = sss_exit || (!(K_HAS(K_FEAT_ALPHA) && u_alpha >= a) && !beyond_limits);
    bool transmits = !sss_exit && K_HAS(K_FEAT_GLASS) && saturatef(mat.transmission) > 1e-5f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, p_select = 0.0f;
    uint light = K_NO_LIGHT;
    if (scatters) {
        u0 = rng_next(ps.rng);
        u1 = rng_next(ps.rng);
        u2 = rng_next(ps.rng);
        light = select_light(sc, kp, s.p, s.ns, transmits, u0, p_select);
    }

    if (sss_exit) {
        // Subsurface exit: no emission, alpha or passes; the entry vertex
        // already passed the bounce limit.
        ps.flags &= ~K_PATH_SSS_EXIT;
        subsurface_exit_setup(sc, mat, s, wi, svm_n, bsdf, closures);
    } else {
        float3 le = principled_setup(sc, mat, s, wi, svm_n, bsdf, closures);

        // Emission (two-sided), attenuated by alpha.
        if (max3(le) > 0.0f && a > 0.0f) {
            float w = 1.0f;
            uint loff = sc.instances[hit.instance].light_offset;
            uint li = loff != K_NO_LIGHT ? sc.tri_lights[loff + hit.prim] : K_NO_LIGHT;
            if (!prev_delta && li != K_NO_LIGHT) {
                // As likely as NEE from the previous vertex would have chosen it.
                float3 d = s.p - ps.mis_origin;
                float p_light = use_light_tree(kp) ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n),
                                                               (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, li)
                                                   : sc.light_cdf[li + 1u] - sc.light_cdf[li];
                float p_select = (1.0f - kp.env_select_prob) * p_light;
                w = mis_power(ps.prev_pdf, light_pdf(p_select, sc.lights[li].emission.w, dot(d, d), fabs(dot(s.ng, ps.rd))));
            }
            float3 c = ps.throughput * le * (a * w);
            ps.radiance += c;
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }

        // Data passes: surfaces seen from the camera, through alpha only.
        if (passes && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u) {
            if ((kp.passes & (K_PASS_DEPTH | K_PASS_POSITION)) != 0u) {
                po.pos_depth = make_float4(s.p.x, s.p.y, s.p.z, dot(s.p - kp.cam.origin.xyz, normalize(kp.cam.forward.xyz)));
                po.has_pos_depth = 1u;
            }
            if (a >= K_PASS_ALPHA_THRESHOLD) {
                if ((kp.passes & K_PASS_NORMAL) != 0u)
                    po.normal = pass_average_normal(bsdf, closures);
                ps.flags |= K_PATH_DATA_DONE;
            }
        }

        // Pass straight through with probability 1 - alpha.
        if (K_HAS(K_FEAT_ALPHA) && u_alpha >= a) {
            ps.transparent++;
            if (ps.transparent > kp.max_transparent_bounces)
                return false;
            ps.ro = offset_surface(s, -s.ng);
            return true;
        }

        if (passes && (ps.flags & K_PATH_FEATURES) != 0u && !pass_denoise_surface(kp.cam, bsdf, closures, ps.feat_tp, po))
            ps.flags &= ~K_PATH_FEATURES;

        if (beyond_limits)
            return false;
    }

    // Next-event estimation (u0..u2 and the light were drawn above, always
    // three numbers so the sample stream does not depend on the lights).
    if (kp.env_width > 0u || kp.num_lights > 0u) {
        LightSample ls = sample_light(sc, kp, s.p, light, p_select, u0, u1, u2);
        if (ls.pdf > 0.0f) {
            float bsdf_pdf = 0.0f;
            float3 f = bsdf_eval(bsdf, closures, wi, ls.wi, bsdf_pdf);
            bool delta = ls.kind == K_LS_POINT || ls.kind == K_LS_SUN;
            float w = delta ? 1.0f : mis_power(ls.pdf, bsdf_pdf);
            float3 contrib = ps.throughput * f * ls.le * (w / ls.pdf);
            if (max3(contrib) > 0.0f && light_shadow_ray(s, ls, sh.o, sh.dir, sh.tmax)) {
                sh.contrib = contrib;
                sh.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
                sh.vs0 = ps.vs0;
                sh.vs1 = ps.vs1;
                // Towards the far side of a surface with a volume: its medium.
                if (volumes && (mat.flags & K_MATF_VOLUME) != 0u && dot(sh.dir, s.ng) < 0.0f)
                    vstack_update(sh.vs0, sh.vs1, s.material, !s.backfacing);
            }
        }
    }
    if (volumes)
        sh.seed = shadow_seed(ps.rng);

    // BSDF sampling.
    float u3 = rng_next(ps.rng);
    float u4 = rng_next(ps.rng);
    float u5 = rng_next(ps.rng);

    // Subsurface: start the walk to the exit (path_subsurface), which the
    // next call shades. Only the pick probability enters the weight (the
    // lobe is not evaluated).
    if (K_HAS(K_FEAT_SSS) && bsdf_picks_subsurface(bsdf, closures, u3)) {
        float3 wo;
        if (!subsurface_entry_bounce(bsdf, wi, u4, u5, wo) || dot(s.ng, wo) >= 0.0f)
            return false;
        float3 tp = ps.throughput * bsdf.sss_weight * (bsdf_sum_sample_weight(bsdf, closures) / bsdf.sss_sample_weight);
        if (!subsurface_walk_setup(bsdf, s.p, offset_surface(s, -s.ng), wo, hit.instance, ps.ro, ps.rd, tp, walk))
            return false;
        ps.throughput = tp;
        ps.flags |= K_PATH_SSS_WALK;
        return true;
    }

    float3 f, wo;
    float pdf;
    bool singular;
    if (!bsdf_sample(bsdf, closures, wi, u3, u4, u5, f, wo, pdf, singular) || !(pdf > 0.0f))
        return false;
    ps.throughput *= f * (1.0f / pdf);
    if (!(max3(ps.throughput) > 0.0f) || !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
        return false;
    ps.prev_pdf = pdf;
    ps.flags = (ps.flags & ~K_PATH_PREV_DELTA) | (singular ? K_PATH_PREV_DELTA : 0u);
    ps.mis_origin = s.p;
    ps.mis_n = oct_pack(s.ns);
    ps.flags = (ps.flags & ~K_PATH_MIS_TRANSMITS) | (transmits ? K_PATH_MIS_TRANSMITS : 0u);
    ps.rd = wo;
    ps.ro = offset_surface(s, dot(wo, s.ng) >= 0.0f ? s.ng : -s.ng);
    // Refraction into or out of a surface's own medium.
    if (volumes && (mat.flags & K_MATF_VOLUME) != 0u && dot(wo, s.ng) < 0.0f)
        vstack_update(ps.vs0, ps.vs1, s.material, !s.backfacing);

    if (ps.bounce >= K_RR_START_BOUNCE) {
        float q = min(max3(ps.throughput), 0.95f);
        float u = rng_next(ps.rng);
        if (u >= q)
            return false;
        ps.throughput *= 1.0f / q;
    }
    ps.bounce++;
    return true;
}

K_INLINE bool shadow_ray_valid(ShadowRay sh) { return max3(sh.contrib) > 0.0f; }

// Transmittance of a shadow ray through media, volume-only boundaries
// (which update its stack) and alpha surfaces (at most sh.budget).
K_INLINE float3 shadow_transmittance_volumes(KG_PARAMS, Camera cam, ShadowRay sh)
{
    if (intersect_any(KG_ARGS, sh.o, sh.dir, sh.tmax, K_MASK_OPAQUE))
        return zero3();
    Rng rng;
    rng.state = sh.seed;
    uint s0 = sh.vs0, s1 = sh.vs1, alpha_crossed = 0u;
    float3 o = sh.o, T = one3();
    float tmax = sh.tmax;
    for (uint i = 0u; i <= K_VOL_MAX_BOUNDS + sh.budget; i++) {
        Hit h;
        bool hit = intersect_closest(KG_ARGS, o, sh.dir, tmax, K_MASK_ALPHA | K_MASK_VOLUME, h);
        T *= volume_transmittance(sc, s0, s1, o, sh.dir, hit ? h.t : tmax, rng);
        if (!hit || !(max3(T) > 0.0f))
            return T;
        Surface s = surface_from_hit(sc, h, sh.dir);
        KMaterial m = sc.materials[s.material];
        if ((m.flags & K_MATF_NO_SURFACE) != 0u) {
            if ((m.flags & K_MATF_VOLUME) != 0u)
                vstack_update(s0, s1, s.material, !s.backfacing);
        } else {
            if (alpha_crossed >= sh.budget)
                return zero3();
            alpha_crossed++;
            T *= 1.0f - material_alpha_at(sc, cam, s, -sh.dir);
            if (!(max3(T) > 0.0f))
                return zero3();
        }
        o = offset_surface(s, -s.ng);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            return T;
    }
    return zero3();
}

// Traces a shadow ray from path_shade and returns what it adds.
K_INLINE float3 shadow_ray_trace(KernelParams kp, KG_PARAMS, ShadowRay sh)
{
    if (has_volumes(kp))
        return sh.contrib * shadow_transmittance_volumes(KG_ARGS, kp.cam, sh);
    float T = shadow_transmittance(KG_ARGS, kp.cam, sh.o, sh.dir, sh.tmax, sh.budget,
                                   K_HAS(K_FEAT_ALPHA) && kp.has_alpha != 0u);
    return T > 0.0f ? sh.contrib * T : zero3();
}

// Adds one path_shade call's pass values to a path's total. The last
// position/depth written wins (Cycles overwrites them per vertex).
K_INLINE void pass_accumulate(K_OUT(PassSample) total, PassSample v)
{
    total.albedo += v.albedo;
    total.dnormal += v.dnormal;
    total.normal += v.normal;
    if (v.has_pos_depth != 0u) {
        total.pos_depth = v.pos_depth;
        total.has_pos_depth = 1u;
    }
}

// Continues the subsurface walk path_shade started (K_PATH_SSS_WALK) for
// at most `budget` bounces. Returns false if the path ends. Otherwise
// either the walk goes on (K_PATH_SSS_WALK still set) or it reached the
// exit: K_PATH_SSS_EXIT is set, `hit` is the exit and ps.rd points at it.
K_INLINE bool path_subsurface(KG_PARAMS, K_OUT(PathState) ps, K_OUT(SssWalk) walk, uint budget, K_OUT(Hit) hit)
{
    uint r = subsurface_walk_steps(KG_ARGS, ps.rng, walk, ps.ro, ps.rd, ps.throughput, budget, hit);
    if (r == K_SSS_RUNNING)
        return true;
    ps.flags &= ~K_PATH_SSS_WALK;
    if (r != K_SSS_EXIT || !(max3(ps.throughput) > 0.0f) ||
        !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
        return false;
    // As if arriving from outside the exit point.
    ps.rd = -ps.rd;
    ps.flags |= K_PATH_SSS_EXIT;
    return true;
}

// Radiance for one sample of pixel (px, py). `sample` is the global sample
// index, so splitting the work across dispatches does not change the result.
// `passes` receives the sample's pass values.
K_INLINE float3 render_sample(KernelParams kp, KG_PARAMS, uint px, uint py, uint sample, K_OUT(PassSample) passes)
{
    PathState ps = path_init(kp, px, py, sample);
    pass_clear(passes);
    Hit hit;
    for (;;) {
        bool found = (ps.flags & K_PATH_SSS_EXIT) != 0u ||
                     (kp.num_instances > 0u && intersect_closest(KG_ARGS, ps.ro, ps.rd, K_RAY_INF, K_MASK_ALL, hit));
        ShadowRay sh;
        PassSample po;
        SssWalk walk;
        bool alive = path_shade(kp, KG_ARGS, ps, found, hit, sh, po, walk);
        if (K_HAS(K_FEAT_SSS) && alive && (ps.flags & K_PATH_SSS_WALK) != 0u)
            alive = path_subsurface(KG_ARGS, ps, walk, K_SSS_MAX_BOUNCES, hit);
        if (K_HAS(K_FEAT_PASSES) && kp.passes != 0u)
            pass_accumulate(passes, po);
        if (shadow_ray_valid(sh))
            ps.radiance += shadow_ray_trace(kp, KG_ARGS, sh);
        if (!alive)
            break;
    }
    return ps.radiance;
}

K_NAMESPACE_END

#endif
