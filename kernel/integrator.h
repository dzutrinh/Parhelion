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

#ifndef PARHELION_KERNEL_INTEGRATOR_H
#define PARHELION_KERNEL_INTEGRATOR_H

#include "env.h"
#include "light_tree.h"
#include "volume.h"
#include "lights.h"
#include "rng.h"
#include "sample_pattern.h"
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
#define K_LS_LAMP 5u    // point on a light with a size (kernel/lights.h): solid-angle pdf, exact target
#define K_LS_DISTANT 6u // direction within a sun's disk: solid-angle pdf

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
// The tree for surface NEE and emission-hit MIS (--light-tree), and for
// media segments (built whenever the scene has media).
K_INLINE bool use_light_tree(KernelParams kp)
{
    return K_HAS(K_FEAT_LIGHT_TREE) && kp.num_light_nodes > 0u && kp.light_tree_nee != 0u;
}
K_INLINE bool use_light_tree_segment(KernelParams kp) { return K_HAS(K_FEAT_LIGHT_TREE) && kp.num_light_nodes > 0u; }

// Chooses the light for NEE at shading point p with normal n (facing the
// incoming ray; `transmits`: the BSDF may transmit): the environment if
// u0 < env_select_prob (returns K_NO_LIGHT), else one by the light tree or
// by power, or K_NO_LIGHT if none can contribute. p_select includes
// 1 - env_select_prob.
// With `seg_t` > 0, p and n are the start and unit direction of a ray
// segment of that length in a medium, and the light tree picks for the
// whole segment (Cycles' light_sample_from_volume_segment).
K_INLINE uint select_light(KernelScene sc, KernelParams kp, float3 p, float3 n, bool transmits, float u0,
                           K_OUT(float) p_select, float seg_t = 0.0f)
{
    p_select = 0.0f;
    if (kp.num_lights == 0u || (K_HAS(K_FEAT_ENV) && u0 < kp.env_select_prob))
        return K_NO_LIGHT;
    float us = min((u0 - kp.env_select_prob) / (1.0f - kp.env_select_prob), 0.99999994f);
    uint li;
    float p_light;
    if (seg_t > 0.0f ? use_light_tree_segment(kp) : use_light_tree(kp)) {
        if (!ltree_sample(sc, us, p, n, seg_t, seg_t > 0.0f, transmits, li, p_light))
            return K_NO_LIGHT;
    } else {
        li = cdf_search(sc.light_cdf, kp.num_lights, us);
        p_light = sc.light_cdf[li + 1u] - sc.light_cdf[li];
    }
    p_select = (1.0f - kp.env_select_prob) * p_light;
    return li;
}

// Radiance arriving from the environment along d: the world's node graph
// (K_FEAT2_WORLD; sp: the path, for Light Path) or the environment map.
K_INLINE float3 env_radiance(KG_PARAMS, KernelParams kp, float3 d, SvmPath sp)
{
    if (K_HAS2(K_FEAT2_WORLD) && kp.world_material != K_NO_WORLD)
        return world_eval(KG_ARGS, kp.cam, d, sp, kp.world_material);
    return env_lookup(sc, kp, d);
}

// Samples the light chosen by select_light (li, p_select), or the
// environment if u0 < env_select_prob. sp: the path at p, for a light's
// node graph (Light Path sees an emission evaluation).
// A light from the manifest (K_FEAT2_LIGHTS): sized lights sampled by
// kernel/lights.h, punctual ones as before. q, ng, t: the point for the
// light's node graph (sample_light evaluates it).
K_INLINE LightSample sample_lamp(KLight l, uint lflags, float3 p, float3 n, bool transmits,
                                 float p_select, float u1, float u2, K_OUT(float3) q, K_OUT(float3) ng, K_OUT(float) t)
{
    LightSample ls;
    ls.wi = make_float3(0.0f, 0.0f, 1.0f);
    ls.le = zero3();
    ls.pdf = 0.0f;
    ls.kind = K_LS_NONE;
    ls.q = zero3();
    ls.nq = make_float3(0.0f, 0.0f, 1.0f);
    q = zero3();
    ng = ls.nq;
    t = 0.0f;
    int type = K_FLOAT_AS_INT(l.p0.w);
    bool sized = type == K_LIGHT_AREA || (type == K_LIGHT_SUN ? l.e1.w > 0.0f : l.e2.y > 0.0f);
    if (sized) {
        LampSample lm;
        if (!lamp_sample(l, lflags, p, n, transmits, make_float2(u1, u2), lm))
            return ls;
        ls.wi = lm.wi;
        ls.pdf = p_select * lm.pdf;
        ls.le = l.emission.xyz * lm.eval_fac;
        ls.kind = type == K_LIGHT_SUN ? K_LS_DISTANT : K_LS_LAMP;
        ls.q = lm.q;
        ls.nq = lm.ng;
        q = type == K_LIGHT_SUN ? -lm.wi : lm.q;
        ng = lm.ng;
        t = lm.t;
    } else if (type == K_LIGHT_SUN) {
        ls.wi = l.e1.xyz;
        ls.le = l.emission.xyz;
        ls.pdf = p_select;
        ls.kind = K_LS_SUN;
        q = -ls.wi;
        ng = -ls.wi;
        t = K_RAY_INF;
    } else {
        float3 d = l.p0.xyz - p;
        float dist2 = dot(d, d);
        if (!(dist2 > 0.0f))
            return ls;
        t = sqrt(dist2);
        ls.wi = d / t;
        float atten = type == K_LIGHT_SPOT ? lamp_spot_atten(l, -ls.wi) : 1.0f;
        ls.le = l.emission.xyz * (atten / dist2);
        ls.pdf = p_select;
        ls.q = l.p0.xyz;
        ls.kind = K_LS_POINT;
        q = l.p0.xyz;
        ng = -ls.wi;
    }
    return ls;
}

K_INLINE LightSample sample_light(KG_PARAMS, KernelParams kp, float3 p, float3 n, bool transmits, uint li,
                                  float p_select, float u0, float u1, float u2, SvmPath sp)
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
        if (K_HAS2(K_FEAT2_WORLD)) {
            // Cycles evaluates the background for a light sample with
            // visibility NONE (PATH_RAY_EMISSION).
            sp.vis = K_LP_EMISSION;
            sp.ray_length = 3.4e38f;
            sp.dP = 0.0f;
        }
        ls.le = env_radiance(KG_ARGS, kp, ls.wi, sp);
        ls.kind = K_LS_ENV;
        return ls;
    }
    if (li == K_NO_LIGHT)
        return ls;
    KLight l = sc.lights[li];
    int type = K_FLOAT_AS_INT(l.p0.w);

    // Lights from the manifest, and emissive triangles with a graph or
    // texture, end at one shared graph evaluation below.
    Surface sq;
    KMaterial m;
    bool graph, lamp = false;
    float ray_length;
    if (K_HAS2(K_FEAT2_LIGHTS) && type != K_LIGHT_TRIANGLE && lamp_frame(l) != 0u) {
        uint fi = lamp_frame(l) - 1u;
        KInstance fr = sc.instances[fi];
        float3 q, ng;
        ls = sample_lamp(l, fr.pad2, p, n, transmits, p_select, u1, u2, q, ng, ray_length);
        if (fr.pad1 == K_NO_SVM || !(max3(ls.le) > 0.0f))
            return ls;
        sq = lamp_surface(fr.pad1, fi, q, ng);
        m = sc.materials[fr.pad1];
        graph = true;
        lamp = true;
    } else {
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
    m = sc.materials[sc.tri_material[mesh.first_triangle + prim]];
    bool textured = (K_HAS(K_FEAT_TEX_EMISSION) && m.tex_emission != K_NO_TEXTURE) ||
                    (K_HAS(K_FEAT_ALPHA) && (m.flags & (K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) != 0u);
    graph = K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM_LIGHT) != 0u;
    if (!graph && !(textured && (mesh.flags & K_MESH_HAS_UVS) != 0u))
        return ls;
    Hit h;
    h.t = 0.0f;
    h.instance = inst;
    h.prim = prim;
    h.u = b1;
    h.v = b2;
    sq = surface_from_hit(sc, h, p, ls.wi);
    ray_length = sqrt(dist2);
    }
    SvmNormals svn;
    SvmClosureOut co = svm_closure_out_none();
    if (graph) {
        ClosureList L;
        L.n = 0u;
        sp.vis = K_LP_EMISSION; // Cycles: visibility NONE, so every "Is X" output is 0
        sp.ray_length = ray_length;
        sp.dP = 0.0f;
        // Inlined: emissive graphs are sampled at every vertex (as a call,
        // nodes_context and nodes_textures ran 8% slower).
        m = material_eval(KG_ARGS, kp.cam, sq, -ls.wi, sp, svn, co, L, false, 0u);
    }
    if (lamp) {
        ls.le *= material_is_closure_tree(m) ? material_emission(sc, m, sq.uv) * co.pw + co.emission
                                             : material_emission(sc, m, sq.uv);
        return ls;
    }
    float a = material_alpha(sc, m, sq.uv);
    if (material_is_closure_tree(m))
        ls.le = material_emission(sc, m, sq.uv) * (a * co.pw) + co.emission;
    else
        ls.le = material_emission(sc, m, sq.uv) * a;
    return ls;
}

// Fraction of light that reaches `o + dir * tmax` from `o`: 0 if opaque
// geometry is in the way, otherwise the product of 1 - alpha over the
// transparent surfaces crossed (at most `budget` of them). Without alpha
// geometry in the scene this is one any-hit query.
K_INLINE float3 shadow_transmittance(KG_PARAMS, Camera cam, float3 o, float3 dir, float tmax, uint budget, bool has_alpha)
{
    if (intersect_any(KG_ARGS, o, dir, tmax, has_alpha ? K_MASK_OPAQUE : K_MASK_ALL))
        return zero3();
    if (!has_alpha)
        return one3();
    float3 T = one3();
    for (uint i = 0u;; i++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, dir, tmax, K_MASK_ALPHA, h))
            return T;
        if (i >= budget)
            return zero3();
        Surface s = surface_from_hit(sc, h, o, dir);
        T *= material_transmittance_at(KG_ARGS, cam, s, -dir, svm_path_shadow(h.t));
        if (!(max3(T) > 0.0f))
            return zero3();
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
    if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN || ls.kind == K_LS_DISTANT) {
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
#define K_PATH_DIFFUSE_RAY 64u // the ray left its last vertex by a diffuse lobe (caustics toggles)
#define K_PATH_DIFFUSE_ANCESTOR 128u // a diffuse bounce happened earlier (Christensen-Burley falls back to diffuse)
#define K_PATH_VOL_DONE 256u // the media up to the next hit are done (a homogeneous segment's direct light went out
                             // as this vertex's shadow ray); the wavefront keeps it in vol.w
#define K_PATH_LAMP_SHIFT 16u // bits 16-31: 1 + the light (K_FEAT2_LIGHTS) the ray just went through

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
    uint sobol; // Sobol sequence index (kernel/sample_pattern.h); the wavefront recomputes it
    uint bounce;
    uint transparent;
    uint flags; // K_PATH_*
    // Volumes (kernel/volume.h): the media the ray is in, volume scatter
    // events and volume-only boundaries crossed.
    uint vs0;
    uint vs1;
    uint vbounce;
    uint vbounds;
    float min_ray_pdf; // smallest BSDF or phase pdf so far (Filter Glossy, Bevel); K_FLT_BIG at first
    // Node inputs (M5 step 6; kept by the wavefront only with K_FEAT2_CTX):
    uint depths; // K_FEAT2_LIGHT_PATH: diffuse | glossy << 8 | transmission << 16 | portal << 24 bounces
    uint lp;     // K_FEAT2_LIGHT_PATH: K_LP_* type of the current ray
    float dP;    // K_FEAT2_DIFF: compact ray differentials (Cycles' ray.dP, ray.dD)
    float dD;
    float tofs;  // K_FEAT2_LIGHT_PATH: distance from Cycles' ray origin to ro. Cycles goes on through
                 // transparent and volume-only surfaces by raising tmin, so Ray Length counts from
                 // the last real bounce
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
    uint indirect;  // 1: from a vertex after the first (Clamp Indirect applies)
};

#define K_FLT_BIG 3.4e38f

// Cycles' film_clamp_light: scales contribution c so the sum of its
// channels' magnitudes is at most the direct or indirect limit (0 = none).
K_INLINE float3 clamp_light(KernelParams kp, float3 c, bool indirect)
{
    if (!K_HAS(K_FEAT_CAUSTICS))
        return c;
    float limit = indirect ? kp.clamp_indirect : kp.clamp_direct;
    float sum = fabs(c.x) + fabs(c.y) + fabs(c.z);
    return limit > 0.0f && sum > limit ? c * (limit / sum) : c;
}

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

// Sampler dimensions (Cycles' PRNG_* layout): set 0 is the pixel filter, 1
// the lens; then 16 sets per path vertex (bounce + transparent + volume
// boundaries, which grows by one each vertex), of which the upper 8 serve a
// subsurface exit, which shares its entry's count. Sets used only with the
// Sobol sampler; the PCG sampler draws the same numbers in sequence.
#define K_DIM_FILTER 0u
#define K_DIM_LENS 1u
#define K_DIM_LIGHT 0u     // 3D: light pick and position
#define K_DIM_BSDF 1u      // 3D: lobe pick and direction
#define K_DIM_TERMINATE 2u // 1D: Russian roulette
#define K_DIM_ALPHA 3u     // 1D: alpha and transparency
#define K_DIM_PHASE 4u     // 2D: phase function direction
// 5, 6: Ambient Occlusion and Bevel nodes (kernel/svm); 7 free.
// A homogeneous volume segment's dimensions (path_vol_dim): the sampler only
// hashes a dimension, so these sit apart from the vertex's (and leave the
// sequences of scenes without media as they were).
#define K_DIM_VOL_LIGHT 0u    // 3D: light for the segment's direct light
#define K_DIM_VOL_DIRECT 1u   // 3D: its scatter point (method and channel, distance, medium)
#define K_DIM_VOL_INDIRECT 2u // 3D: scatter or transmit (channel, decision and distance, medium)

K_INLINE uint path_dim_base(PathState ps)
{
    return 2u + (ps.bounce + ps.transparent + ps.vbounds) * 16u + ((ps.flags & K_PATH_SSS_EXIT) != 0u ? 8u : 0u);
}

K_INLINE uint path_vol_dim(PathState ps, uint k) { return 0x80000000u + path_dim_base(ps) * 4u + k; }

// The path at a vertex, for node graphs (kernel/svm/svm.h). dP: the
// shading point's differential; t: the ray length.
K_INLINE SvmPath path_svm_path(KernelParams kp, PathState ps, uint dim, float t, float dP)
{
    SvmPath sp;
    sp.sobol = ps.sobol;
    sp.sobol_len = kp.sobol_length;
    sp.rng = ps.rng.state;
    sp.dim = dim;
    sp.bounce = ps.bounce;
    sp.transparent = ps.transparent + ps.vbounds;
    sp.depths = ps.depths;
    sp.vis = ps.lp | K_LP_TRACE;
    sp.ray_length = t + ps.tofs;
    sp.dP = dP;
    sp.min_ray_pdf = ps.min_ray_pdf;
    return sp;
}

K_INLINE float path_rng_1d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_length != 0u)
        return sobol_burley_1d(ps.sobol, dim, 0u);
    return rng_next(ps.rng);
}

K_INLINE float2 path_rng_2d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_length != 0u)
        return sobol_burley_2d(ps.sobol, dim, 0u);
    float a = rng_next(ps.rng);
    float b = rng_next(ps.rng);
    return make_float2(a, b);
}

K_INLINE float3 path_rng_3d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_length != 0u)
        return sobol_burley_3d(ps.sobol, dim, 0u);
    float a = rng_next(ps.rng);
    float b = rng_next(ps.rng);
    float c = rng_next(ps.rng);
    return make_float3(a, b, c);
}

K_INLINE uint path_sobol_index(KernelParams kp, uint px, uint py, uint sample)
{
    return kp.sobol_length != 0u ? sobol_pixel_index(px, py, sample, kp.seed, kp.sobol_length) : 0u;
}

// A point on the unit aperture: disk, or a regular polygon with `blades`
// corners (Cycles' camera_sample_aperture and regular_polygon_sample).
K_INLINE float2 camera_sample_aperture(KernelParams kp, float2 r)
{
    float blades = kp.cam.right.w;
    float2 b;
    if (blades == 0.0f) {
        b = sample_disk(r.x, r.y);
    } else {
        float u = r.x, v = r.y;
        float corner = floor(u * blades);
        u = u * blades - corner;
        u = sqrt(u);
        v = v * u;
        u = 1.0f - u;
        float angle = K_PI / blades;
        float2 p = make_float2((u + v) * cos(angle), (u - v) * sin(angle));
        float rot = kp.cam.up.w + corner * 2.0f * angle;
        float cr = cos(rot), sr = sin(rot);
        b = make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
    }
    b.x *= kp.lens_inv_ratio;
    return b;
}

// lut: the scene's tables, for the pixel filter (Cycles' camera_sample:
// offsets from the importance table of its filter, per axis).
K_INLINE PathState path_init(KernelParams kp, const K_GLOBAL float* lut, uint px, uint py, uint sample)
{
    PathState ps;
    ps.rng = rng_init(px, py, sample, kp.seed);
    ps.sobol = path_sobol_index(kp, px, py, sample);
    float2 jf = path_rng_2d(kp, ps, K_DIM_FILTER);
    float jx = jf.x;
    float jy = jf.y;
    if (kp.filter != 0u) {
        jx = lut_read(lut, jf.x, K_LUT_FILTER, K_LUT_FILTER_SIZE);
        jy = lut_read(lut, jf.y, K_LUT_FILTER, K_LUT_FILTER_SIZE);
    }
    float sx = 2.0f * ((float(px) + jx) / float(kp.width)) - 1.0f;
    float sy = 1.0f - 2.0f * ((float(py) + jy) / float(kp.height));
    float3 d = kp.cam.forward.xyz + kp.cam.right.xyz * sx + kp.cam.up.xyz * sy; // unit depth along forward
    ps.depths = 0u;
    ps.lp = K_LP_CAMERA;
    ps.dP = 0.0f;
    ps.dD = 0.0f;
    ps.tofs = 0.0f;
    if (K_HAS2(K_FEAT2_DIFF)) {
        // Cycles' camera_sample_perspective: the change in direction per
        // pixel, from the pinhole direction (also with depth of field).
        float3 dn = normalize(d);
        float3 ddx = kp.cam.right.xyz * (2.0f / float(kp.width));
        float3 ddy = kp.cam.up.xyz * (2.0f / float(kp.height));
        ps.dD = 0.5f * (length(normalize(d + ddx) - dn) + length(normalize(d - ddy) - dn));
    }
    ps.ro = kp.cam.origin.xyz;
    ps.rd = normalize(d);
    if (kp.cam.origin.w > 0.0f) {
        // Thin lens (Cycles' camera_sample_perspective): from a point on the
        // aperture through this pixel's point on the plane of focus.
        float2 b = camera_sample_aperture(kp, path_rng_2d(kp, ps, K_DIM_LENS)) * kp.cam.origin.w;
        float3 lens = normalize(kp.cam.right.xyz) * b.x + normalize(kp.cam.up.xyz) * b.y;
        ps.ro = kp.cam.origin.xyz + lens;
        ps.rd = normalize(d * kp.cam.forward.w - lens);
    }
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
    ps.min_ray_pdf = K_FLT_BIG;
    ps.flags = K_PATH_PREV_DELTA | (K_HAS(K_FEAT_PASSES) && (kp.passes & K_PASS_DENOISE) != 0u ? K_PATH_FEATURES : 0u);
    ps.feat_tp = one3();
    return ps;
}

// Next-event estimation in media (VolNee): a light sample from point p with
// throughput tp, medium vm's phase function; light, p_select and ul come
// from the segment (vol_direct_setup).
struct VolNee {
    float3 p;
    float3 tp;
    float t; // distance from ps.ro
    uint vm;
    uint light;
    float p_select;
    float3 ul;
    uint ok;
};

// A real scattering event in a medium at ps.ro + ps.rd * t (kernel/volume.h),
// in medium `vm` (`scat`), and/or the next-event estimation `vn`: sets `sh`
// to vn's shadow ray, then for a scattering event samples the phase
// function. Beyond the bounce limits the path ends at a scattering event,
// which in expectation equals Cycles' absorption-only continuation. Without
// `scat` only `sh` is set (returns true).
K_INLINE bool volume_scatter(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float t, uint vm,
                             K_OUT(ShadowRay) sh, VolNee vn, bool scat)
{
    if (scat && (ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces))
        return false;
    float3 p = ps.ro + ps.rd * t;
    uint dim = path_dim_base(ps);
    LightSample ls;
    ls.pdf = 0.0f;
    if (vn.ok != 0u && (kp.env_width > 0u || kp.num_lights > 0u))
        ls = sample_light(KG_ARGS, kp, vn.p, -ps.rd, true, vn.light, vn.p_select, vn.ul.x, vn.ul.y, vn.ul.z,
                          path_svm_path(kp, ps, dim, vn.t, 0.0f));
    // A medium with a node graph: its phase closures (Cycles picks one by
    // sample weight to sample, and light samples use the mixture), at the
    // light sample's point (pass 0) and the scattering point (pass 1),
    // which may differ (equiangular sampling) or be one (distance
    // sampling). One call site, so the graph is inlined once.
    bool graph_n = ls.pdf > 0.0f && vol_is_graph(sc.materials[vn.vm]);
    bool graph = scat && vol_is_graph(sc.materials[vm]);
    bool same = graph_n && graph && vn.vm == vm && vn.t == t;
    float f_n = 0.0f;
    VolClosure vc;
    for (uint k = 0u; k < 2u; k++) {
        if (!(k == 0u ? graph_n : graph && !same))
            continue;
        uint mid = k == 0u ? vn.vm : vm;
        vc = svm_eval_volume(KG_ARGS, sc.materials[mid], mid, k == 0u ? vn.p : p, ps.rd);
        if (k == 0u)
            f_n = vol_phase_eval(vc, ps.rd, ls.wi);
    }

    if (ls.pdf > 0.0f) {
        {
            float f = graph_n ? f_n : hg_eval(hg_clamp(sc.materials[vn.vm].vol_extinction.w), ps.rd, ls.wi);
            bool delta = ls.kind == K_LS_POINT || ls.kind == K_LS_SUN;
            // The MIS weight takes the light-tree selection pdf at vn.p,
            // as an emission hit from a scattering point there does; the
            // estimate divides by the pdf the light was actually picked
            // with (from the segment). Weights that add up to one keep the
            // sum unbiased whatever picked the light.
            float p_mis = ls.pdf;
            if (vn.light != K_NO_LIGHT && vn.p_select > 0.0f) {
                float p_point = use_light_tree(kp) ? ltree_pdf(sc, vn.p, -ps.rd, 0.0f, false, true, vn.light)
                                                   : sc.light_cdf[vn.light + 1u] - sc.light_cdf[vn.light];
                p_mis *= (1.0f - kp.env_select_prob) * p_point / vn.p_select;
            }
            float w = delta ? 1.0f : mis_power(p_mis, f);
            float3 contrib = vn.tp * ls.le * (f * w / ls.pdf);
            if (max3(contrib) > 0.0f) {
                sh.o = vn.p;
                bool ok = true;
                if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN || ls.kind == K_LS_DISTANT) {
                    sh.dir = ls.wi;
                    sh.tmax = K_RAY_INF;
                } else {
                    float3 target = ls.q;
                    if (ls.kind == K_LS_AREA)
                        target = offset_ray(ls.q, dot(ls.nq, vn.p - ls.q) > 0.0f ? ls.nq : -ls.nq);
                    float3 d = target - vn.p;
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
                    sh.indirect = ps.bounce > 0u ? 1u : 0u;
                }
            }
        }
    }
    sh.seed = shadow_seed(ps.rng);
    if (!scat)
        return true;
    ps.flags &= ~K_PATH_FEATURES;

    float pdf;
    float2 uph = path_rng_2d(kp, ps, dim + K_DIM_PHASE);
    float g = hg_clamp(sc.materials[vm].vol_extinction.w);
    float3 wo = graph ? vol_phase_sample(vc, ps.rd, uph, pdf) : hg_sample(g, ps.rd, uph.x, uph.y, pdf);
    if (graph && !(pdf > 0.0f))
        return false;
    ps.prev_pdf = pdf;
    ps.flags = (ps.flags & ~(K_PATH_PREV_DELTA | K_PATH_DIFFUSE_RAY)) | K_PATH_MIS_TRANSMITS;
    if (K_HAS(K_FEAT_CAUSTICS) || K_HAS2(K_FEAT2_TRACE))
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
    if (K_HAS2(K_FEAT2_LIGHT_PATH)) {
        ps.lp = K_LP_VOLUME;
        ps.tofs = 0.0f;
    }
    if (K_HAS2(K_FEAT2_DIFF))
        ps.dP += t * ps.dD;
    ps.mis_origin = p;
    ps.mis_n = oct_pack(-ps.rd);
    ps.ro = p;
    ps.rd = wo;
    if (ps.bounce >= K_RR_START_BOUNCE) {
        float q = min(max3(ps.throughput), 0.95f);
        if (path_rng_1d(kp, ps, dim + K_DIM_TERMINATE) >= q)
            return false;
        ps.throughput *= 1.0f / q;
    }
    ps.bounce++;
    ps.vbounce++;
    return true;
}

// ------------------------------------------------- homogeneous volume segment
// Cycles 5.2 (integrator/shade_volume.h: volume_integrate_homogeneous,
// volume_equiangular_sample, volume_direct_scatter_mis; D17). A ray segment
// through media that are all homogeneous is integrated analytically, with
// two scatter points instead of delta tracking's one:
// - direct: a point for next-event estimation, always taken when there is
//   light to sample. Distance sampling or, for lights with a position,
//   equiangular sampling (Kulla and Fajardo 2012) around the sampled light
//   point, one picked with probability 1/2 and weighted by the power
//   heuristic (one-sample MIS). Its shadow ray is this vertex's; when the
//   path goes on to the surface, the surface is shaded in the next call
//   (K_PATH_VOL_DONE), as Cycles queues it after the volume;
// - indirect: scatter with probability 1 - T(segment) per channel (one
//   channel picked by throughput * (albedo * (1 - T) + T)) at a distance
//   from the exponential, else go on to the surface with weight T / P.
// Cycles also guides the scatter probability of camera rays (VSPG) from
// denoised passes; that changes the noise, not the expectation.

K_INLINE float3 vol_T(float3 st, float t)
{
    if (t >= K_RAY_INF)
        return make_float3(st.x > 0.0f ? 0.0f : 1.0f, st.y > 0.0f ? 0.0f : 1.0f, st.z > 0.0f ? 0.0f : 1.0f);
    return make_float3(exp(-st.x * t), exp(-st.y * t), exp(-st.z * t));
}

K_INLINE float vol_chan(float3 v, uint c) { return c == 0u ? v.x : (c == 1u ? v.y : v.z); }

// Picks a channel with probability proportional to w (uniform if w is 0);
// `u` is reused (rescaled). Returns the channel; pdf receives all three.
K_INLINE uint vol_pick_channel(float3 w, K_OUT(float) u, K_OUT(float3) pdf)
{
    float s = w.x + w.y + w.z;
    pdf = s > 0.0f ? w * (1.0f / s) : make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
    if (u < pdf.x) {
        u = u / pdf.x;
        return 0u;
    }
    if (u < pdf.x + pdf.y || pdf.z <= 0.0f) {
        u = saturatef((u - pdf.x) / max(pdf.y, 1e-30f));
        return 1u;
    }
    u = saturatef((u - pdf.x - pdf.y) / pdf.z);
    return 2u;
}

// Exponential distance in [a, b) with rate sigma, and its pdf per channel.
K_INLINE float vol_sample_exp(float u, float sigma, float a, float b)
{
    if (!(sigma > 0.0f))
        return b >= K_RAY_INF ? a : a + u * (b - a);
    float span = b >= K_RAY_INF ? 1.0f : 1.0f - exp(-sigma * (b - a));
    return a - log(max(1.0f - u * span, 1e-30f)) / sigma;
}

K_INLINE float vol_pdf_exp(float t, float sigma, float a, float b)
{
    if (!(sigma > 0.0f))
        return b >= K_RAY_INF ? 0.0f : 1.0f / (b - a);
    float span = b >= K_RAY_INF ? 1.0f : 1.0f - exp(-sigma * (b - a));
    return span > 0.0f ? sigma * exp(-sigma * (t - a)) / span : 0.0f;
}

K_INLINE float vol_pdf_exp3(float t, float3 st, float3 cpdf, float a, float b)
{
    return cpdf.x * vol_pdf_exp(t, st.x, a, b) + cpdf.y * vol_pdf_exp(t, st.y, a, b) +
           cpdf.z * vol_pdf_exp(t, st.z, a, b);
}

// Equiangular distance in [a, b] on ray o + d t around point c, and its pdf.
K_INLINE float vol_sample_equiangular(float3 o, float3 d, float3 c, float a, float b, float u, K_OUT(float) pdf)
{
    float delta = dot(c - o, d);
    float D = length(c - o - d * delta);
    pdf = 0.0f;
    if (!(D > 0.0f))
        return a;
    float th_a = atan2(a - delta, D);
    float th_b = b >= K_RAY_INF ? 0.5f * K_PI : atan2(b - delta, D);
    float th_d = th_b - th_a;
    if (th_d < 1e-6f) {
        if (b >= K_RAY_INF)
            return a;
        pdf = 1.0f / max(b - a, 1e-30f);
        return a + u * (b - a);
    }
    float x = D * tan(u * th_b + (1.0f - u) * th_a);
    pdf = D / (th_d * (D * D + x * x));
    return kclamp(delta + x, a, b);
}

K_INLINE float vol_pdf_equiangular(float3 o, float3 d, float3 c, float a, float b, float t)
{
    float delta = dot(c - o, d);
    float D = length(c - o - d * delta);
    if (!(D > 0.0f))
        return 0.0f;
    float th_a = atan2(a - delta, D);
    float th_b = b >= K_RAY_INF ? 0.5f * K_PI : atan2(b - delta, D);
    float th_d = th_b - th_a;
    if (th_d < 1e-6f)
        return b >= K_RAY_INF ? 0.0f : 1.0f / max(b - a, 1e-30f);
    float x = t - delta;
    return D / (th_d * (D * D + x * x));
}

// Part of ray o + d t (d unit) inside the cone {x: dot(x - apex, axis) >=
// cos_a |x - apex|} (Cycles' ray_cone_intersect): narrows [a, b]; false
// when the ray misses it.
K_INLINE bool vol_cone_range(float3 o, float3 d, float3 apex, float3 axis, float cos_a, K_OUT(float) a,
                             K_OUT(float) b)
{
    float3 P = o - apex;
    float c2 = cos_a * cos_a;
    float AD = dot(axis, d), AP = dot(axis, P);
    float qa = AD * AD - c2, qb = 2.0f * (AD * AP - c2 * dot(d, P)), qc = AP * AP - c2 * dot(P, P);
    float t0 = 0.0f, t1 = K_RAY_INF;
    bool valid;
    if (fabs(qa) < 1e-12f) {
        valid = qb != 0.0f;
        if (valid)
            t0 = t1 = -qc / qb;
    } else {
        float disc = qb * qb - 4.0f * qa * qc;
        valid = disc >= 0.0f;
        if (valid) {
            float s = sqrt(disc);
            float q = qb < 0.0f ? -0.5f * (qb - s) : -0.5f * (qb + s);
            t0 = q / qa;
            t1 = q != 0.0f ? qc / q : t0;
            if (t0 > t1) {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
        }
    }
    // Keep the nappe the cone opens into (Cycles' hemisphere test).
    bool v0 = AP + t0 * AD > 0.0f, v1 = AP + t1 * AD > 0.0f;
    valid = valid && (v0 || v1);
    if (!v1) {
        t1 = t0;
        t0 = 0.0f;
    } else if (!v0) {
        t0 = t1;
        t1 = K_RAY_INF;
    }
    a = max(a, t0);
    b = min(b, t1);
    return valid && a < b;
}

// The medium whose phase function serves a scattering event in a
// homogeneous segment, picked in proportion to avg(w * sigma_s,i) from the
// stack's media (ids, their sigma_s); ss_w receives its sigma_s divided by
// the pick probability (one medium: its sigma_s).
K_INLINE uint vol_pick_medium(K_THREAD const uint* ids, K_THREAD const float3* ss_m, float3 w, float u,
                              K_OUT(float3) ss_w)
{
    float tot = 0.0f;
    for (uint i = 0u; i < K_VOL_STACK; i++)
        if (ids[i] != K_VOL_EMPTY)
            tot += avg3(w * ss_m[i]);
    ss_w = zero3();
    if (!(tot > 0.0f))
        return K_VOL_EMPTY;
    u *= tot;
    uint pick = K_VOL_EMPTY;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        if (ids[i] == K_VOL_EMPTY)
            continue;
        float a = avg3(w * ss_m[i]);
        if (!(a > 0.0f))
            continue;
        pick = ids[i];
        ss_w = ss_m[i] * (tot / a);
        if (u < a)
            break;
        u -= a;
    }
    return pick;
}

// Direct light for a medium segment (stages A and B): one light for the
// whole segment (vn.ul, vn.light, vn.p_select), a point to centre
// equiangular sampling on, and the part [ea, eb] of the ray it can light.
// have 0: no light to sample. distant: the light has no position.
struct VolDirect {
    float3 centre;
    float ea;
    float eb;
    uint have;
    uint distant;
};

K_INLINE VolDirect vol_direct_setup(KernelParams kp, KG_PARAMS, PathState ps, float L, K_OUT(VolNee) vn)
{
    VolDirect vd;
    vd.centre = ps.ro;
    vd.ea = 0.0f;
    vd.eb = L;
    vd.have = 0u;
    vd.distant = 0u;
    float3 o = ps.ro, d = ps.rd;
    // The light is picked for
    // the whole segment; equiangular sampling centres on a point of it (a
    // triangle: the point the light sample will take; other lights: their
    // position; any point keeps the estimate unbiased). No sample_light
    // here: its graph evaluation would be inlined once more.
    if (kp.env_width > 0u || kp.num_lights > 0u) {
        vn.ul = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_LIGHT));
        vn.light = select_light(sc, kp, o, d, true, vn.ul.x, vn.p_select, max(L, 1e-6f));
        bool env_pick = K_HAS(K_FEAT_ENV) && vn.ul.x < kp.env_select_prob;
        bool have = env_pick || vn.light != K_NO_LIGHT;
        bool distant = env_pick;
        float3 centre = o;
        if (!env_pick && vn.light != K_NO_LIGHT) {
            KLight lc = sc.lights[vn.light];
            int type = K_FLOAT_AS_INT(lc.p0.w);
            distant = type == K_LIGHT_SUN;
            if (type == K_LIGHT_TRIANGLE) {
                float s = sqrt(vn.ul.y);
                centre = lc.p0.xyz + lc.e1.xyz * (s * (1.0f - vn.ul.z)) + lc.e2.xyz * (s * vn.ul.z);
            } else {
                centre = lc.p0.xyz;
            }
        }
        // Equiangular sampling only where a spot light's cone meets the
        // ray (Cycles' volume_valid_direct_ray_segment); a ray that misses
        // it gets nothing from the light. Distance sampling still covers
        // [0, L], so the clip only moves samples.
        float ea = 0.0f, eb = L;
        bool lit = true;
        if (have && !env_pick && vn.light != K_NO_LIGHT) {
            KLight l = sc.lights[vn.light];
            if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_SPOT) {
                // A light with a size: the cone through its rim (apex
                // moved back by r / sin of the half angle).
                float r = K_HAS2(K_FEAT2_LIGHTS) && lamp_frame(l) != 0u ? l.e2.y : 0.0f;
                float sin_a = sqrt(max(1.0f - l.e1.w * l.e1.w, 0.0f));
                float3 apex = l.p0.xyz - l.e1.xyz * (r > 0.0f ? r / max(sin_a, 1e-4f) : 0.0f);
                lit = vol_cone_range(o, d, apex, l.e1.xyz, l.e1.w, ea, eb);
            }
        }
        vd.centre = centre;
        vd.ea = ea;
        vd.eb = eb;
        vd.have = have && lit ? 1u : 0u;
        vd.distant = distant ? 1u : 0u;
    }
    return vd;
}

// Integrates the homogeneous media along ps.ro + ps.rd t, t in [0, L):
// emission goes into ps.radiance, the direct light's scatter point into vn
// (vn.ok 0: none). Returns true when the path scatters (then t_scatter and
// scatter_mat are set and ps.throughput includes the weight), false when it
// goes on to L (throughput * T / P; zero if absorbed).
K_INLINE bool volume_homogeneous_segment(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float L, float vlimit,
                                         VolDirect vd, K_OUT(float) t_scatter, K_OUT(uint) scatter_mat,
                                         K_OUT(VolNee) vn)
{
    t_scatter = 0.0f;
    scatter_mat = K_VOL_EMPTY;
    vn.ok = 0u;
    float3 o = ps.ro, d = ps.rd, tp = ps.throughput;
    // The media's coefficients: constants, or a graph without spatial
    // variation (K_MATF_VOL_CONST) run once, at the segment's start.
    float3 ss = zero3(), st = zero3(), se = zero3();
    uint ids[K_VOL_STACK];
    float3 ss_m[K_VOL_STACK];
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(ps.vs0, ps.vs1, i);
        ids[i] = id;
        ss_m[i] = zero3();
        if (id == K_VOL_EMPTY)
            continue;
        VolPoint v = vol_point(KG_ARGS, id, o, d);
        ss_m[i] = v.ss;
        ss += v.ss;
        st += v.st;
        se += v.se;
    }
    float3 T = vol_T(st, L);

    // Emission: E (1 - T) / sigma_t per channel (E L where sigma_t is 0).
    if (max3(se) > 0.0f && L < K_RAY_INF) {
        float3 e = make_float3(st.x > 0.0f ? (1.0f - T.x) / st.x : L, st.y > 0.0f ? (1.0f - T.y) / st.y : L,
                               st.z > 0.0f ? (1.0f - T.z) / st.z : L);
        float3 em = tp * se * e;
        float em_sum = fabs(em.x) + fabs(em.y) + fabs(em.z);
        if (vlimit > 0.0f && em_sum > vlimit)
            em = em * (vlimit / em_sum);
        ps.radiance += em;
    }

    bool beyond = ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces;
    if (beyond || !(max3(ss) > 0.0f)) {
        ps.throughput = tp * T;
        return false;
    }
    float3 alb = make_float3(st.x > 0.0f ? ss.x / st.x : 0.0f, st.y > 0.0f ? ss.y / st.y : 0.0f,
                             st.z > 0.0f ? ss.z / st.z : 0.0f);

    // Direct light from a point on the segment (vol_direct_setup).
    {
        bool distant = vd.distant != 0u;
        float3 centre = vd.centre;
        float ea = vd.ea, eb = vd.eb;
        if (vd.have != 0u) {
            float3 ud = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_DIRECT));
            bool equi = !distant && ud.x >= 0.5f;
            float uc = distant ? ud.x : (ud.x < 0.5f ? 2.0f * ud.x : 2.0f * ud.x - 1.0f);
            float3 cpdf;
            uint ch = vol_pick_channel(tp * alb * (one3() - T), uc, cpdf);
            float td, p_this, p_other = 0.0f;
            if (equi) {
                td = vol_sample_equiangular(o, d, centre, ea, eb, ud.y, p_this);
                p_other = vol_pdf_exp3(td, st, cpdf, 0.0f, L);
            } else {
                td = vol_sample_exp(ud.y, vol_chan(st, ch), 0.0f, L);
                p_this = vol_pdf_exp3(td, st, cpdf, 0.0f, L);
                if (!distant)
                    p_other = td >= ea && td <= eb ? vol_pdf_equiangular(o, d, centre, ea, eb, td) : 0.0f;
            }
            if (p_this > 0.0f && td < L) {
                float mis = distant ? 1.0f : 2.0f * mis_power(p_this, p_other);
                float3 ss_w;
                vn.vm = vol_pick_medium(ids, ss_m, tp, ud.z, ss_w);
                vn.tp = tp * ss_w * vol_T(st, td) * (mis / p_this);
                vn.p = o + d * td;
                vn.t = td;
                vn.ok = vn.vm != K_VOL_EMPTY && max3(vn.tp) > 0.0f ? 1u : 0u;
            }
        }
    }

    // Scatter or go on.
    float3 ui = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_INDIRECT));
    float uc = ui.x;
    float3 cpdf;
    float3 P = one3() - T;
    uint ch = vol_pick_channel(tp * (alb * P + T), uc, cpdf);
    float pc = vol_chan(P, ch);
    float sig = vol_chan(st, ch);
    if (ui.y < pc && sig > 0.0f) {
        // Exponential truncated to [0, L): P_c pdf_c(t) = sigma_c exp(-sigma_c t).
        float t = -log(max(1.0f - ui.y, 1e-30f)) / sig;
        float3 Tt = vol_T(st, t);
        float pdf = dot(cpdf, st * Tt);
        float3 ss_w;
        uint vm = vol_pick_medium(ids, ss_m, tp, ui.z, ss_w);
        if (!(t < L) || vm == K_VOL_EMPTY || !(pdf > 0.0f)) {
            ps.throughput = zero3();
            return false;
        }
        ps.throughput = tp * ss_w * Tt * (1.0f / pdf);
        t_scatter = t;
        scatter_mat = vm;
        return true;
    }
    float q = dot(cpdf, T);
    ps.throughput = q > 0.0f ? tp * T * (1.0f / q) : zero3();
    return false;
}

// ----------------------------------------------- heterogeneous volume segment
// Cycles 5.3 (integrator/shade_volume.h: volume_integrate_heterogeneous,
// volume_integrate_step_scattering, volume_equiangular_direct_scatter,
// volume_direct_scatter_mis, volume_russian_roulette_termination; D17),
// without volume scattering probability guiding. Weighted delta tracking
// (Kutz et al. 2017) along the segment with one scalar majorant per
// majorant-grid segment (kernel/volume.h). At each tentative collision the
// emission is added, then a real (scatter) or null event is picked with
// the spectral-tracking probabilities; tracking goes on past the indirect
// scatter point while the direct light's equiangular point is still ahead.
// Direct light: as stage A, the light of vol_direct_setup with distance or
// equiangular sampling picked with probability 1/2 and the power
// heuristic; the pdfs are those of the null-scattering path integral
// (Miller et al. 2019): distance sampling's is the product of the null
// events' probabilities times the majorant and the scatter probability,
// equiangular sampling's its own pdf (the shared exponential terms cancel).

// Probability of a real scattering event at a tentative collision (Cycles
// volume_scatter_probability): sigma_s / (sigma_s + sigma_n) averaged over
// channels picked by throughput times albedo.
K_INLINE float vol_scatter_prob(float3 ss, float3 st, float3 sn, float3 tp)
{
    float3 alb = make_float3(st.x > 0.0f ? ss.x / st.x : 1.0f, st.y > 0.0f ? ss.y / st.y : 1.0f,
                             st.z > 0.0f ? ss.z / st.z : 1.0f);
    float3 w = abs3(tp * alb);
    float sw = w.x + w.y + w.z;
    float3 cpdf = (1.0f - sw) < 1.0f ? w * (1.0f / sw) : make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
    float3 sc_ = ss + sn;
    float3 r = make_float3(sc_.x > 0.0f ? ss.x / sc_.x : 0.0f, sc_.y > 0.0f ? ss.y / sc_.y : 0.0f,
                           sc_.z > 0.0f ? ss.z / sc_.z : 0.0f);
    return dot(r, cpdf);
}

// The stack's coefficients at p, and one medium picked in proportion to
// avg(|w| sigma_s,i) with u (one number, rescaled per medium); ss_w is its
// sigma_s divided by the pick probability.
K_INLINE void vol_coeffs_pick(KG_PARAMS, uint s0, uint s1, float3 p, float3 d, float3 w, float u, K_OUT(float3) ss,
                              K_OUT(float3) st, K_OUT(float3) se, K_OUT(uint) pick, K_OUT(float3) ss_w)
{
    ss = zero3();
    st = zero3();
    se = zero3();
    pick = K_VOL_EMPTY;
    float tot = 0.0f, a_pick = 0.0f;
    float3 s_pick = zero3();
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, i);
        if (id == K_VOL_EMPTY)
            continue;
        VolPoint v = vol_point(KG_ARGS, id, p, d);
        ss += v.ss;
        st += v.st;
        se += v.se;
        float a = avg3(abs3(w * v.ss));
        if (a > 0.0f) {
            tot += a;
            float pr = a / tot;
            if (u < pr) {
                pick = id;
                s_pick = v.ss;
                a_pick = a;
                u = u / pr;
            } else {
                u = (u - pr) / (1.0f - pr);
            }
            u = saturatef(u);
        }
    }
    ss_w = pick != K_VOL_EMPTY ? s_pick * (tot / a_pick) : zero3();
}

// Integrates the media along ps.ro + ps.rd t, t in [0, L), when not all are
// homogeneous; same contract as volume_homogeneous_segment.
K_INLINE bool volume_heterogeneous_segment(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float L, float vlimit,
                                           VolDirect vd, K_OUT(float) t_scatter, K_OUT(uint) scatter_mat,
                                           K_OUT(VolNee) vn)
{
    t_scatter = 0.0f;
    scatter_mat = K_VOL_EMPTY;
    vn.ok = 0u;
    float3 o = ps.ro, d = ps.rd;
    // Beyond the bounce limits: absorption and emission only (null events).
    bool beyond = ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces;
    float3 ud = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_DIRECT));
    float3 ui = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_INDIRECT));

    // Direct light: 0 none, 1 distance sampling, 2 equiangular.
    uint method = 0u;
    bool mis = false;
    float direct_t = 0.0f, eq_pdf = 0.0f;
    if (!beyond && vd.have != 0u) {
        mis = vd.distant == 0u;
        method = mis && ud.x >= 0.5f ? 2u : 1u;
        if (method == 2u) {
            direct_t = vol_sample_equiangular(o, d, vd.centre, vd.ea, vd.eb, ud.y, eq_pdf);
            if (!(eq_pdf > 0.0f) || !(direct_t < L))
                method = 0u;
        }
    }

    float3 tp_ind = ps.throughput;                         // transmitted path
    float3 tp_dir = method != 0u ? tp_ind : zero3();       // direct light's point
    float3 thr = zero3();                                  // scattered path
    float3 E = zero3(), E_scatter = zero3();
    bool dir_found = method == 0u, ind_found = false, dir_eval = false, tracking = true;
    float t = 0.0f, dt = 0.0f, trans = 1.0f, rr_scale = 1.0f;
    float dist_pdf = 0.0f, sig_dir = 0.0f, sample_dt = K_RAY_INF, t_ind = 0.0f;
    uint vm_ind = K_VOL_EMPTY, vm_dir = K_VOL_EMPTY;
    float rscat = ui.x, rres = ui.y;
    float maj, mnr, seg_a = 0.0f;
    VolLook look = vol_look_none();
    float seg_b = vol_majorant_segment(sc, ps.vs0, ps.vs1, o, d, 0.0f, L, maj, mnr, look);
    uint steps = 0u;
    for (;;) {
        float t_eval = 0.0f;
        float3 w = zero3();
        float u_pick = 0.0f;
        if (tracking) {
            // Next tentative collision: an exponential step at the
            // segment's majorant; past the segment, the random number is
            // rescaled by the residual optical depth and reused in the next
            // (Cycles volume_integrate_advance).
            bool end = false;
            for (;;) {
                float resid = (seg_b - t) * maj;
                if (maj > 0.0f) {
                    dt = -log(max(1.0f - rscat, 1e-30f)) / maj;
                    t += dt;
                    if (method == 2u && !dir_found && direct_t >= seg_a && direct_t <= seg_b && t > direct_t) {
                        // Stepped past the equiangular point: its throughput
                        // is the ratio-tracking transmittance to it.
                        dir_found = true;
                        tp_dir = tp_ind * (trans * rr_scale);
                        sample_dt = direct_t - t + dt;
                        dist_pdf = trans * maj;
                        sig_dir = maj;
                    }
                    if (t <= seg_b)
                        break;
                }
                if (seg_b >= L) {
                    end = true;
                    break;
                }
                t = seg_a = seg_b;
                seg_b = vol_majorant_segment(sc, ps.vs0, ps.vs1, o, d, t, L, maj, mnr, look);
                rscat = saturatef(1.0f - (1.0f - rscat) * exp(resid));
            }
            if (end) {
                tracking = false;
            } else if (++steps > K_VOL_MAX_STEPS) {
                tracking = false;
                tp_ind = zero3();
                if (!dir_found)
                    tp_dir = zero3();
            } else {
                // Russian roulette on low throughput, only where the other
                // estimate does not depend on it (Cycles
                // volume_russian_roulette_termination).
                float thresh = max3(abs3(tp_ind));
                if (thresh <= 0.05f) {
                    bool equi_pending = method == 2u && !dir_found;
                    if (beyond || (ind_found && !equi_pending)) {
                        if (rres > thresh) {
                            tp_ind = zero3();
                            if (equi_pending || method == 1u)
                                tp_dir = zero3();
                            tracking = false;
                        } else {
                            rres = saturatef(rres / thresh);
                            tp_ind *= 1.0f / thresh;
                        }
                    }
                    if (tracking && equi_pending) {
                        if (rres > thresh) {
                            dir_found = true;
                            tp_dir = zero3();
                            rres = (rres - thresh) / (1.0f - thresh);
                        } else {
                            rres /= thresh;
                            rr_scale /= thresh;
                        }
                        rres = saturatef(rres);
                    }
                }
            }
            t_eval = t;
            w = tp_ind;
            u_pick = ui.z;
        }
        if (!tracking) {
            // Last: the equiangular point's coefficients, if it was reached.
            if (dir_eval || !(method == 2u && dir_found && max3(abs3(tp_dir)) > 0.0f))
                break;
            dir_eval = true;
            t_eval = direct_t;
            w = tp_dir;
            u_pick = ud.z;
        }

        float3 ss, st, se, ss_w;
        uint pick;
        vol_coeffs_pick(KG_ARGS, ps.vs0, ps.vs1, o + d * t_eval, d, w, u_pick, ss, st, se, pick, ss_w);

        if (dir_eval) {
            // Cycles volume_equiangular_direct_scatter.
            if (pick == K_VOL_EMPTY) {
                tp_dir = zero3();
                break;
            }
            float majd = max(max3(st), sig_dir);
            float3 sn = make_float3(majd, majd, majd) - st;
            if (sample_dt < K_RAY_INF && majd != sig_dir)
                tp_dir *= exp((sig_dir - majd) * sample_dt);
            dist_pdf *= vol_scatter_prob(ss, st, sn, tp_dir);
            tp_dir *= ss_w * (1.0f / eq_pdf);
            vm_dir = pick;
            break;
        }

        // Tentative collision (Cycles volume_integrate_step_scattering).
        // Where sigma_t exceeds the majorant, the weight is corrected as
        // Cycles does (not exactly unbiased; the cells' bounds keep it rare).
        float majp = max(max3(st), maj);
        float3 sn = make_float3(majp, majp, majp) - st;
        if (majp != maj)
            tp_ind *= exp((maj - majp) * dt) / maj;
        else
            tp_ind *= 1.0f / majp;
        E += tp_ind * se;
        if (beyond || !(ss.x + ss.y + ss.z > 0.0f)) {
            // Absorption only: a null event, deterministically.
            tp_ind *= sn;
            rscat = rng_next(ps.rng);
            continue;
        }
        float prob_s = vol_scatter_prob(ss, st, sn, tp_ind);
        if (!ind_found) {
            if (rres <= prob_s) {
                rres = saturatef(rres / prob_s);
                ind_found = true;
                t_ind = t;
                thr = tp_ind * ss_w * (1.0f / prob_s);
                vm_ind = pick;
                E_scatter = E;
                if (method == 1u) {
                    // Distance sampling: the direct light's point too.
                    dir_found = true;
                    direct_t = t;
                    tp_dir = thr;
                    dist_pdf = trans * prob_s * maj;
                    vm_dir = pick;
                }
            } else {
                rres = saturatef((rres - prob_s) / (1.0f - prob_s));
            }
        }
        float prob_n = 1.0f - prob_s;
        tp_ind = prob_n > 0.0f ? tp_ind * sn * (1.0f / prob_n) : zero3();
        trans *= prob_n;
        if (ind_found && dir_found)
            tracking = false;
        rscat = rng_next(ps.rng);
    }

    // Emission up to the scatter point (Cycles keeps the candidate's).
    float3 em = ind_found ? E_scatter : E;
    float em_sum = fabs(em.x) + fabs(em.y) + fabs(em.z);
    if (vlimit > 0.0f && em_sum > vlimit)
        em = em * (vlimit / em_sum);
    ps.radiance += em;

    // Direct light's point, with the MIS weight.
    if (method != 0u && dir_found && vm_dir != K_VOL_EMPTY && max3(abs3(tp_dir)) > 0.0f) {
        float mw = 1.0f;
        if (mis) {
            if (method == 1u) {
                float pe = direct_t >= vd.ea && direct_t <= vd.eb
                               ? vol_pdf_equiangular(o, d, vd.centre, vd.ea, vd.eb, direct_t)
                               : 0.0f;
                mw = 2.0f * mis_power(dist_pdf, pe);
            } else {
                mw = 2.0f * mis_power(eq_pdf, dist_pdf);
            }
        }
        vn.tp = tp_dir * mw;
        vn.p = o + d * direct_t;
        vn.t = direct_t;
        vn.vm = vm_dir;
        vn.ok = max3(vn.tp) > 0.0f ? 1u : 0u;
    }

    if (ind_found) {
        ps.throughput = thr;
        t_scatter = t_ind;
        scatter_mat = vm_ind;
        return max3(abs3(thr)) > 0.0f;
    }
    ps.throughput = tp_ind;
    return false;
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
// ------------------------------------------------- lights hit by rays (K_FEAT2_LIGHTS)

// Cycles' light visibility: camera rays skip lights hidden from the camera,
// other rays skip lights without multiple importance sampling.
K_INLINE bool lamp_visible(uint lflags, PathState ps)
{
    return ps.bounce == 0u ? (lflags & K_LF_NO_CAMERA) == 0u : (lflags & K_LF_NO_MIS) == 0u;
}

// The nearest point, spot or area light on the ray with 0 < t < tmax,
// other than light skip - 1 (the one the ray just went through).
K_INLINE bool lamp_next(KernelScene sc, KernelParams kp, PathState ps, uint skip, float tmax, K_OUT(uint) li,
                        K_OUT(float) t)
{
    bool any = false;
    float best = tmax;
    for (uint i = 0u; i < kp.num_lamps; i++) {
        uint id = sc.lamps[i];
        if (id + 1u == skip)
            continue;
        KLight l = sc.lights[id];
        if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_SUN)
            continue;
        uint fl = sc.instances[lamp_frame(l) - 1u].pad2;
        if (!lamp_visible(fl, ps))
            continue;
        float tt;
        if (lamp_intersect(l, fl, ps.ro, ps.rd, 0.0f, best, tt)) {
            best = tt;
            li = id;
            any = true;
        }
    }
    t = best;
    return any;
}

// Probability that NEE from the path's last vertex picks light li.
K_INLINE float lamp_select_pdf(KernelScene sc, KernelParams kp, PathState ps, uint li)
{
    float p_light = use_light_tree(kp) ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n), 0.0f, false,
                                                   (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, li)
                                       : sc.light_cdf[li + 1u] - sc.light_cdf[li];
    return (1.0f - kp.env_select_prob) * p_light;
}

// Radiance the ray brings back from light li, which it meets at t (sun:
// t = K_RAY_INF), weighted against NEE (Cycles' integrate_light_forward
// and integrate_sun_lights).
K_INLINE float3 lamp_hit_radiance(KG_PARAMS, KernelParams kp, PathState ps, uint li, float t, uint dim, bool prev_delta)
{
    KLight l = sc.lights[li];
    uint fi = lamp_frame(l) - 1u;
    KInstance fr = sc.instances[fi];
    float ef = 0.0f, pdf = 0.0f;
    float3 ng, q;
    if (t >= K_RAY_INF) {
        if (!lamp_sun_hit(l, ps.rd, ef, pdf))
            return zero3();
        q = -ps.rd;
        ng = -ps.rd;
    } else {
        lamp_eval_hit(l, fr.pad2, ps.ro, ps.rd, t, oct_unpack(ps.mis_n), (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, ef,
                      pdf, ng);
        q = ps.ro + ps.rd * t;
    }
    if (!(ef > 0.0f))
        return zero3();
    float3 le = l.emission.xyz * ef;
    if (fr.pad1 != K_NO_SVM) {
        SvmPath sp = path_svm_path(kp, ps, dim, t, 0.0f);
        sp.vis = K_LP_EMISSION;
        sp.ray_length = t;
        sp.dP = 0.0f;
        Surface sq = lamp_surface(fr.pad1, fi, q, ng);
        SvmNormals sn;
        SvmClosureOut co = svm_closure_out_none();
        ClosureList L;
        L.n = 0u;
        KMaterial m = material_eval_call(KG_ARGS, kp.cam, sq, -ps.rd, sp, sn, co, L);
        le *= material_is_closure_tree(m) ? material_emission(sc, m, sq.uv) * co.pw + co.emission
                                          : material_emission(sc, m, sq.uv);
    }
    float w = prev_delta ? 1.0f : mis_power(ps.prev_pdf, lamp_select_pdf(sc, kp, ps, li) * pdf);
    return le * w;
}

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
    sh.indirect = 0u;
    bool prev_delta = (ps.flags & K_PATH_PREV_DELTA) != 0u;
    uint dim = path_dim_base(ps);
    // Cycles counts light reaching the first hit (camera ray or its
    // vertex's scattered ray) as direct for clamping.
    bool clamp_indirect = ps.bounce > 1u;
    bool volumes = has_volumes(kp);
    bool in_medium = volumes && !vstack_empty(ps.vs0, ps.vs1) && (ps.flags & K_PATH_SSS_EXIT) == 0u;
    float vlimit = K_HAS(K_FEAT_CAUSTICS) ? (clamp_indirect ? kp.clamp_indirect : kp.clamp_direct) : 0.0f;
    float t_surf = found ? hit.t : K_RAY_INF;

    // A light with a size in front of the surface (K_FEAT2_LIGHTS): as in
    // Cycles (shade_light), the media are tracked up to it, its emission
    // is added, and the ray goes on past it as a transparent bounce (the
    // next call skips that light, which Cycles does by raising tmin).
    uint skip_lamp = ps.flags >> K_PATH_LAMP_SHIFT;
    ps.flags &= (1u << K_PATH_LAMP_SHIFT) - 1u;
    uint lamp_li = 0u;
    float t_seg = t_surf;
    bool lamp_hit = K_HAS2(K_FEAT2_LIGHTS) && kp.num_lamps > 0u && (ps.flags & K_PATH_SSS_EXIT) == 0u &&
                    lamp_next(sc, kp, ps, skip_lamp, t_surf, lamp_li, t_seg);

    // The media along the ray up to the hit (or that light): emission, and
    // maybe a scattering event before it.
    if (in_medium) {
        float t = 0.0f;
        uint vm = K_VOL_EMPTY;
        VolNee vn;
        vn.ok = 0u;
        bool scat = false;
        if ((ps.flags & K_PATH_VOL_DONE) == 0u) {
            // The light for the segment's direct light, then the media:
            // analytic if all are homogeneous (stage A), else tracked.
            VolDirect vd = vol_direct_setup(kp, KG_ARGS, ps, t_seg, vn);
            if (vol_homogeneous(sc, ps.vs0, ps.vs1))
                scat = volume_homogeneous_segment(kp, KG_ARGS, ps, t_seg, vlimit, vd, t, vm, vn);
            else
                scat = volume_heterogeneous_segment(kp, KG_ARGS, ps, t_seg, vlimit, vd, t, vm, vn);
        }
        ps.flags &= ~K_PATH_VOL_DONE;
        if (scat || vn.ok != 0u) {
            bool alive = volume_scatter(kp, KG_ARGS, ps, t, vm, sh, vn, scat);
            if (scat)
                return alive;
        }
        if (!(max3(ps.throughput) > 0.0f))
            return false;
        // The segment's shadow ray is this call's: the hit is shaded in
        // the next call (the caller finds it again).
        if (max3(sh.contrib) > 0.0f) {
            ps.flags |= K_PATH_VOL_DONE | (skip_lamp << K_PATH_LAMP_SHIFT);
            return true;
        }
    }

    // Light met by the ray, or on a miss the suns with an angular diameter
    // (Cycles' integrate_sun_lights); one call site, so the light's graph
    // is inlined once.
    if (K_HAS2(K_FEAT2_LIGHTS) && (lamp_hit || !found)) {
        uint n = lamp_hit ? 1u : kp.num_lamps;
        for (uint i = 0u; i < n; i++) {
            uint id = lamp_li;
            float t = t_seg;
            if (!lamp_hit) {
                id = sc.lamps[i];
                t = K_RAY_INF;
                KLight l = sc.lights[id];
                if (K_FLOAT_AS_INT(l.p0.w) != K_LIGHT_SUN || !(l.e1.w > 0.0f) ||
                    !lamp_visible(sc.instances[lamp_frame(l) - 1u].pad2, ps))
                    continue;
            }
            float3 c = clamp_light(kp, ps.throughput * lamp_hit_radiance(KG_ARGS, kp, ps, id, t, dim, prev_delta),
                                   clamp_indirect);
            ps.radiance += c;
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }
        if (lamp_hit) {
            ps.transparent++;
            if (ps.transparent >= kp.max_transparent_bounces)
                return false;
            ps.ro = ps.ro + ps.rd * t_seg;
            if (K_HAS2(K_FEAT2_DIFF))
                ps.dP = ps.dP + t_seg * ps.dD;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                ps.tofs += t_seg;
            ps.flags |= (lamp_li + 1u) << K_PATH_LAMP_SHIFT;
            return true;
        }
    }

    if (!found) {
        // Background seen from the camera: Cycles clears Depth/Position.
        if (passes && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u &&
            (kp.passes & (K_PASS_DEPTH | K_PASS_POSITION)) != 0u) {
            po.pos_depth = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            po.has_pos_depth = 1u;
        }
        if (K_HAS(K_FEAT_ENV) && kp.env_width > 0u) {
            // Cycles' background: ray length FLT_MAX, dP the ray's dD, and
            // the path's flags plus PATH_RAY_EMISSION (Ray Depth + 1).
            SvmPath bsp = path_svm_path(kp, ps, dim, 3.4e38f, K_HAS2(K_FEAT2_DIFF) ? ps.dD : 0.0f);
            bsp.vis |= K_LP_EMISSION;
            float3 le = env_radiance(KG_ARGS, kp, ps.rd, bsp);
            float w = 1.0f;
            if (!prev_delta && kp.env_select_prob > 0.0f)
                w = mis_power(ps.prev_pdf, kp.env_select_prob * env_pdf(sc, kp, ps.rd));
            float3 c = clamp_light(kp, ps.throughput * le * w, clamp_indirect);
            ps.radiance += c;
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }
        return false;
    }

    Surface s = surface_from_hit(sc, hit, ps.ro, ps.rd);
    KMaterial mat = sc.materials[s.material];
    float3 wi = -ps.rd;
    // Cycles' differential_transfer_compact: the hit's footprint.
    float s_dP = K_HAS2(K_FEAT2_DIFF) ? ps.dP + hit.t * ps.dD : 0.0f;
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
        ps.dP = s_dP;
        if (K_HAS2(K_FEAT2_LIGHT_PATH))
            ps.tofs += hit.t;
        return true;
    }
    bool beyond_limits = ps.bounce > kp.max_bounces || (volumes && ps.vbounce > kp.max_volume_bounces);
    // Cycles' per-type limits (path_state_next; its host adds 1 to each).
    if (K_HAS2(K_FEAT2_BOUNCES))
        beyond_limits = beyond_limits || (ps.depths & 0xFFu) > (kp.bounce_limits & 0x3FFu) ||
                        ((ps.depths >> 8u) & 0xFFu) > ((kp.bounce_limits >> 10u) & 0x3FFu) ||
                        ((ps.depths >> 16u) & 0xFFu) > ((kp.bounce_limits >> 20u) & 0x3FFu);
    uint caustics_off = K_HAS(K_FEAT_CAUSTICS) && (ps.flags & K_PATH_DIFFUSE_RAY) != 0u ? kp.caustics : 0u;
    closures.n = 0u;
    SvmClosureOut co = svm_closure_out_none();
    if (K_HAS(K_FEAT_SVM) && (mat.flags & K_MATF_SVM) != 0u)
        mat = material_eval(KG_ARGS, kp.cam, s, wi, path_svm_path(kp, ps, dim, hit.t, s_dP), svm_n, co, closures, true,
                            caustics_off);
    bool cl_tree = material_is_closure_tree(mat);

    // Choose the NEE light before the BSDF is built: the tree traversal
    // then runs while little else is live (it costs registers in the whole
    // kernel otherwise). The numbers are drawn in the same order as before:
    // u_alpha, then u0..u2 only if the path scatters here.
    bool sss_exit = K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u;
    float a = 1.0f, u_alpha = 0.0f;
    // Closure trees: the Principled alpha a_p, and the transparent closures
    // (with Principled's 1 - alpha) picked with probability p_t against
    // the others' sample weights (Principled's estimated by its weight).
    float a_p = 1.0f, p_t = 0.0f;
    float3 T_cl = zero3();
    if (!sss_exit) {
        a = material_alpha(sc, mat, s.uv);
        if (cl_tree) {
            a_p = a;
            T_cl = co.transparent + co.portal + one3() * (co.pw * (1.0f - a_p));
            float t = max(avg3(T_cl), 0.0f);
            float sw = co.pw * a_p + avg3(co.sss_weight);
            for (uint k = 0u; k < closures.n; k++)
                sw += closures.cl[k].sample_weight;
            p_t = t > 0.0f ? t / (t + sw) : 0.0f;
            a = 1.0f - p_t;
        }
        u_alpha = path_rng_1d(kp, ps, dim + K_DIM_ALPHA);
    }
    bool scatters = sss_exit || (!(K_HAS(K_FEAT_ALPHA) && u_alpha >= a) && !beyond_limits);
    bool transmits = !sss_exit && ((K_HAS(K_FEAT_GLASS) && saturatef(mat.transmission) > 1e-5f) || cl_tree);
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, p_select = 0.0f;
    uint light = K_NO_LIGHT;
    if (scatters) {
        float3 ul = path_rng_3d(kp, ps, dim + K_DIM_LIGHT);
        u0 = ul.x;
        u1 = ul.y;
        u2 = ul.z;
        light = select_light(sc, kp, s.p, s.ns, transmits, u0, p_select);
    }

    if (sss_exit) {
        // Subsurface exit: no emission, alpha or passes; the entry vertex
        // already passed the bounce limit.
        ps.flags &= ~K_PATH_SSS_EXIT;
        subsurface_exit_setup(sc, mat, s, wi, svm_n, bsdf, closures);
    } else {
        // Camera rays are those that only crossed transparency (Cycles'
        // PATH_RAY_VISIBILITY_CAMERA): bounce 0.
        float3 le = principled_setup(sc, mat, s, wi, svm_n, bsdf, closures, caustics_off, cl_tree ? co.pw * a_p : 1.0f,
                                     ps.bounce > 0u);
        float ea = a; // emission factor: alpha (closure trees: in le)
        if (cl_tree) {
            svm_subsurface_setup(co, bsdf, closures, co.pw > 0.0f);
            le += co.emission;
            ea = 1.0f;
        }
        // Christensen-Burley after a diffuse bounce: diffuse instead, as
        // in Cycles (disk probes then mostly miss, and the look is lost).
        if (K_HAS(K_FEAT_BURLEY) && bsdf.sss_method == K_SSS_METHOD_BURLEY && bsdf.sss_sample_weight > 0.0f &&
            (ps.flags & K_PATH_DIFFUSE_ANCESTOR) != 0u) {
            bsdf_push(closures, svm_closure_lambert(bsdf.sss_weight, bsdf.Nv, K_CL_LAMBERT));
            bsdf.sss_weight = zero3();
            bsdf.sss_sample_weight = 0.0f;
        }

        // Emission (two-sided), attenuated by alpha.
        if (max3(le) > 0.0f && ea > 0.0f) {
            float w = 1.0f;
            uint loff = sc.instances[hit.instance].light_offset;
            uint li = loff != K_NO_LIGHT ? sc.tri_lights[loff + hit.prim] : K_NO_LIGHT;
            if (!prev_delta && li != K_NO_LIGHT) {
                // As likely as NEE from the previous vertex would have chosen it.
                float3 d = s.p - ps.mis_origin;
                float p_light = use_light_tree(kp) ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n), 0.0f, false,
                                                               (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, li)
                                                   : sc.light_cdf[li + 1u] - sc.light_cdf[li];
                float p_select = (1.0f - kp.env_select_prob) * p_light;
                w = mis_power(ps.prev_pdf, light_pdf(p_select, sc.lights[li].emission.w, dot(d, d), fabs(dot(s.ng, ps.rd))));
            }
            float3 c = clamp_light(kp, ps.throughput * le * (ea * w), clamp_indirect);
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
            if (cl_tree) {
                // Transparent or Ray Portal, in proportion to their weights.
                float tt = avg3(T_cl), tp = max(avg3(co.portal), 0.0f);
                float q = tt > 0.0f ? min(tp / tt, 1.0f) : 0.0f;
                if ((u_alpha - a) < p_t * q) {
                    // Cycles' integrate_surface_ray_portal (no MIS after it).
                    if (K_HAS2(K_FEAT2_LIGHT_PATH) && (ps.depths >> 24u) < 0xFFu)
                        ps.depths += 1u << 24u;
                    ps.dP = s_dP;
                    ps.tofs = 0.0f;
                    ps.throughput *= co.portal * (1.0f / (p_t * q));
                    float3 d = co.portal_P - s.p;
                    ps.ro = dot(d, d) > 1e-9f ? co.portal_P
                                              : offset_surface(s, dot(co.portal_D, s.ng) >= 0.0f ? s.ng : -s.ng);
                    ps.rd = co.portal_D;
                    ps.flags |= K_PATH_PREV_DELTA;
                    return true;
                }
                ps.throughput *= (T_cl - co.portal) * (1.0f / (p_t * (1.0f - q)));
            }
            ps.ro = offset_surface(s, -s.ng);
            ps.dP = s_dP;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                if (K_HAS2(K_FEAT2_LIGHT_PATH))
            ps.tofs += hit.t;
            return true;
        }
        if (cl_tree && p_t > 0.0f)
            ps.throughput *= 1.0f / (1.0f - p_t);

        if (passes && (ps.flags & K_PATH_FEATURES) != 0u && !pass_denoise_surface(kp.cam, bsdf, closures, ps.feat_tp, po))
            ps.flags &= ~K_PATH_FEATURES;

        if (beyond_limits) {
            // Past the bounce limit Cycles keeps only Transparent closures
            // (PATH_RAY_TERMINATE_AFTER_TRANSPARENT): the path goes on
            // through smooth thin walls, weighted by their transmittance.
            float3 T_pass = zero3();
            if (K_HAS(K_FEAT_CL_EXTRA))
                for (uint k = 0u; k < closures.n; k++)
                    if (closures.cl[k].type == K_CL_TRANSPARENT_PASS)
                        T_pass += closures.cl[k].weight;
            if (!(max3(T_pass) > 0.0f))
                return false;
            ps.transparent++;
            if (ps.transparent > kp.max_transparent_bounces)
                return false;
            ps.throughput *= T_pass;
            if (volumes && (mat.flags & K_MATF_VOLUME) != 0u)
                vstack_update(ps.vs0, ps.vs1, s.material, !s.backfacing);
            ps.ro = offset_surface(s, -s.ng);
            ps.dP = s_dP;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                ps.tofs += hit.t;
            return true;
        }
    }

    // Filter Glossy (Cycles' surface_shader_prepare_closures): blur the
    // microfacet lobes of paths that are unlikely to have come this way.
    if (K_HAS(K_FEAT_CAUSTICS) && kp.filter_glossy > 0.0f) {
        float blur_pdf = kp.filter_glossy * ps.min_ray_pdf;
        if (blur_pdf < 1.0f)
            bsdf_blur(bsdf, closures, sqrt(1.0f - blur_pdf) * 0.5f);
    }

    // Next-event estimation (u0..u2 and the light were drawn above, always
    // three numbers so the sample stream does not depend on the lights).
    if (kp.env_width > 0u || kp.num_lights > 0u) {
        LightSample ls = sample_light(KG_ARGS, kp, s.p, s.ns, transmits, light, p_select, u0, u1, u2,
                                      path_svm_path(kp, ps, dim, 0.0f, 0.0f));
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
                sh.indirect = ps.bounce > 0u ? 1u : 0u;
                // Towards the far side of a surface with a volume: its medium.
                if (volumes && (mat.flags & K_MATF_VOLUME) != 0u && dot(sh.dir, s.ng) < 0.0f)
                    vstack_update(sh.vs0, sh.vs1, s.material, !s.backfacing);
            }
        }
    }
    if (volumes)
        sh.seed = shadow_seed(ps.rng);

    // BSDF sampling.
    float3 ub = path_rng_3d(kp, ps, dim + K_DIM_BSDF);
    float u3 = ub.x;
    float u4 = ub.y;
    float u5 = ub.z;

    // Subsurface: start the walk to the exit (path_subsurface), which the
    // next call shades. Only the pick probability enters the weight (the
    // lobe is not evaluated).
    if (K_HAS(K_FEAT_SSS) && bsdf_picks_subsurface(bsdf, closures, u3)) {
        float3 tp = ps.throughput * bsdf.sss_weight * (bsdf_sum_sample_weight(bsdf, closures) / bsdf.sss_sample_weight);
        if (K_HAS(K_FEAT_BURLEY) && bsdf.sss_method == K_SSS_METHOD_BURLEY) {
            // Christensen-Burley: a disk probe from the entry point.
            subsurface_disk_setup(s.p, s.ng, bsdf.sss_radius, hit.instance, s.backfacing, walk);
            ps.ro = s.p;
            ps.rd = -s.ng;
            ps.throughput = tp;
            ps.flags |= K_PATH_SSS_WALK;
            return true;
        }
        float3 wo;
        if (!subsurface_entry_bounce(bsdf, wi, u4, u5, wo) || dot(s.ng, wo) >= 0.0f)
            return false;
        if (!subsurface_walk_setup(bsdf, s.p, offset_surface(s, -s.ng), wo, hit.instance, ps.ro, ps.rd, tp, walk))
            return false;
        ps.throughput = tp;
        ps.flags |= K_PATH_SSS_WALK;
        return true;
    }

    float3 f, wo;
    float pdf;
    bool singular, diffuse, pass;
    uint label = 0u;
    if (!bsdf_sample(bsdf, closures, wi, u3, u4, u5, f, wo, pdf, singular, diffuse, pass, label) || !(pdf > 0.0f))
        return false;
    if (K_HAS(K_FEAT_CL_EXTRA) && pass) {
        // A Transparent closure (Cycles' LABEL_TRANSPARENT, path_state_next):
        // the ray goes on unchanged, as after alpha; no bounce, MIS state,
        // ray type or Russian roulette update.
        ps.transparent++;
        if (ps.transparent > kp.max_transparent_bounces)
            return false;
        ps.throughput *= f * (1.0f / pdf);
        if (!(max3(ps.throughput) > 0.0f) || !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
            return false;
        if (volumes && (mat.flags & K_MATF_VOLUME) != 0u)
            vstack_update(ps.vs0, ps.vs1, s.material, !s.backfacing);
        ps.ro = offset_surface(s, -s.ng);
        ps.dP = s_dP;
        if (K_HAS2(K_FEAT2_LIGHT_PATH))
            ps.tofs += hit.t;
        return true;
    }
    if (K_HAS(K_FEAT_CAUSTICS)) {
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
        ps.flags = (ps.flags & ~K_PATH_DIFFUSE_RAY) | (diffuse ? K_PATH_DIFFUSE_RAY : 0u);
    } else if (K_HAS2(K_FEAT2_TRACE))
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
    if (K_HAS2(K_FEAT2_LIGHT_PATH | K_FEAT2_BOUNCES)) {
        // Cycles' path_state_next: the per-type depth.
        bool reflect = label != 0u ? label == 1u : dot(wo, s.ng) >= 0.0f; // s.ng faces wi
        uint sh_d = reflect ? (diffuse ? 0u : 8u) : 16u;
        if (((ps.depths >> sh_d) & 0xFFu) < 0xFFu)
            ps.depths += 1u << sh_d;
    }
    if (K_HAS2(K_FEAT2_LIGHT_PATH)) {
        // ... and the new ray's type.
        bool reflect = label != 0u ? label == 1u : dot(wo, s.ng) >= 0.0f;
        ps.lp = (diffuse ? K_LP_DIFFUSE : K_LP_GLOSSY) | (reflect ? K_LP_REFLECT : K_LP_TRANSMIT) |
                (singular ? K_LP_SINGULAR : 0u);
        ps.tofs = 0.0f;
    }
    ps.dP = s_dP;
    if (K_HAS(K_FEAT_BURLEY) && diffuse)
        ps.flags |= K_PATH_DIFFUSE_ANCESTOR;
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
        float u = path_rng_1d(kp, ps, dim + K_DIM_TERMINATE);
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
        T *= volume_transmittance(KG_ARGS, s0, s1, o, sh.dir, hit ? h.t : tmax, rng);
        if (!hit || !(max3(abs3(T)) > 0.0f)) // the media's estimate may be negative
            return T;
        Surface s = surface_from_hit(sc, h, o, sh.dir);
        KMaterial m = sc.materials[s.material];
        if ((m.flags & K_MATF_NO_SURFACE) != 0u) {
            if ((m.flags & K_MATF_VOLUME) != 0u)
                vstack_update(s0, s1, s.material, !s.backfacing);
        } else {
            if (alpha_crossed >= sh.budget)
                return zero3();
            alpha_crossed++;
            T *= material_transmittance_at(KG_ARGS, cam, s, -sh.dir, svm_path_shadow(h.t));
            if (!(max3(abs3(T)) > 0.0f))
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
        return clamp_light(kp, sh.contrib * shadow_transmittance_volumes(KG_ARGS, kp.cam, sh), sh.indirect != 0u);
    // Alpha materials, and thin walls (K_FEAT_CL_EXTRA; K_MATF_THIN_GLASS
    // meshes carry K_MESH_HAS_ALPHA too).
    float3 T = shadow_transmittance(KG_ARGS, kp.cam, sh.o, sh.dir, sh.tmax, sh.budget,
                                    (K_HAS(K_FEAT_ALPHA) || K_HAS(K_FEAT_CL_EXTRA)) && kp.has_alpha != 0u);
    return max3(T) > 0.0f ? clamp_light(kp, sh.contrib * T, sh.indirect != 0u) : zero3();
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
    uint r = K_HAS(K_FEAT_BURLEY) && walk.disk != 0u
                 ? subsurface_disk(KG_ARGS, ps.rng, walk, ps.ro, ps.rd, ps.throughput, hit)
                 : subsurface_walk_steps(KG_ARGS, ps.rng, walk, ps.ro, ps.rd, ps.throughput, budget, hit);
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
    PathState ps = path_init(kp, sc.lut, px, py, sample);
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
