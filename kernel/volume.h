// Participating media: Cycles' Principled Volume inside closed meshes.
//
// Coefficients (Cycles svm_node_principled_volume), per unit density:
//   sigma_s = Color
//   sigma_t = Color + max(1 - Color, 0) * max(1 - sqrt(Absorption Color), 0)
//   emission = Emission Strength * Emission Color (not scaled by density)
// Density is the material's Density times a grid value for heterogeneous
// volumes (KGrid, trilinear). Phase: Henyey-Greenstein.
// A medium with a node graph (KMaterial::vol_svm, K_FEAT2_VOLUME; M5 step
// 7) instead runs its graph at each point (vol_point): coefficients,
// emission and phase closures (kernel/svm/volume.h, kernel/phase.h). Its
// majorant is a bound the host found by evaluating the graph over the
// object's bounds (scene/pack.cpp).
//
// Which media a ray is in is a small volume stack (up to K_VOL_STACK
// material ids, 16 bits each in two uints), updated when a ray enters or
// leaves a closed mesh with a volume: through a volume-only boundary
// (K_MATF_NO_SURFACE), or by refraction through a surface. Overlapping
// media add up. Paths start with the world's medium, plus those around the
// camera when K_VOL_CAMERA_INSIDE is set (path_volume_stack_init).
//
// Estimators (as Cycles 5.3, integrator/shade_volume.h):
//   - homogeneous media: analytic segments (kernel/integrator.h,
//     volume_homogeneous_segment; stage A);
//   - other media: null-scattering delta tracking over a majorant grid,
//     with equiangular / distance MIS for direct light (kernel/integrator.h,
//     volume_heterogeneous_segment; stage B);
//   - shadow rays: exact transmittance in homogeneous media, otherwise a
//     debiased ray-marching estimator (volume_transmittance below).
// Cycles also guides the scatter probability of camera rays (VSPG); that
// changes the noise, not the expectation.

#ifndef PARHELION_KERNEL_VOLUME_H
#define PARHELION_KERNEL_VOLUME_H

#include "bsdf.h"
#include "grid.h"
#include "phase.h"
#include "rng.h"
#include "scene_data.h"
#include "svm/svm.h"

K_NAMESPACE_BEGIN

#define K_VOL_STACK 6u // entries, world medium included (Cycles sizes its stack per scene)
#define K_VOL_EMPTY 0xFFFFu
#define K_VOL_STACK_EMPTY 0xFFFFFFFFu // each stack word when empty
#define K_VOL_MAX_STEPS 4096u        // tentative collisions per segment (then the path is dropped)

K_INLINE float3 max0(float3 v) { return make_float3(max(v.x, 0.0f), max(v.y, 0.0f), max(v.z, 0.0f)); }

// ------------------------------------------------------------------ stack

K_INLINE uint vstack_get(uint s0, uint s1, uint s2, uint i)
{
    uint w = i < 2u ? s0 : i < 4u ? s1 : s2;
    return (w >> ((i & 1u) * 16u)) & 0xFFFFu;
}

K_INLINE void vstack_set(K_OUT(uint) s0, K_OUT(uint) s1, K_OUT(uint) s2, uint i, uint id)
{
    uint shift = (i & 1u) * 16u;
    uint mask = ~(0xFFFFu << shift);
    if (i < 2u)
        s0 = (s0 & mask) | (id << shift);
    else if (i < 4u)
        s1 = (s1 & mask) | (id << shift);
    else
        s2 = (s2 & mask) | (id << shift);
}

K_INLINE bool vstack_empty(uint s0, uint s1, uint s2)
{
    return s0 == K_VOL_STACK_EMPTY && s1 == K_VOL_STACK_EMPTY && s2 == K_VOL_STACK_EMPTY;
}

// How direct light is sampled in the stack's media (Cycles'
// volume_stack_sample_method): 1 distance, 2 equiangular, 3 both with MIS
// (Volume Sampling; Multiple Importance is the default). Media that differ
// give MIS.
K_INLINE uint vstack_sample_method(KernelScene sc, uint s0, uint s1, uint s2)
{
    uint method = 0u;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id == K_VOL_EMPTY)
            continue;
        uint f = sc.materials[id].flags;
        method |= (f & K_MATF_VOL_EQUIANGULAR) != 0u ? 2u : (f & K_MATF_VOL_DISTANCE) != 0u ? 1u : 3u;
    }
    return method == 0u ? 3u : method;
}

// Enters (adds) or leaves (removes) the medium of material `id`.
K_INLINE void vstack_update(K_OUT(uint) s0, K_OUT(uint) s1, K_OUT(uint) s2, uint id, bool enter)
{
    uint found = K_VOL_STACK, free_slot = K_VOL_STACK;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint v = vstack_get(s0, s1, s2, i);
        if (v == id && found == K_VOL_STACK)
            found = i;
        if (v == K_VOL_EMPTY && free_slot == K_VOL_STACK)
            free_slot = i;
    }
    if (enter && found == K_VOL_STACK && free_slot < K_VOL_STACK)
        vstack_set(s0, s1, s2, free_slot, id);
    else if (!enter && found < K_VOL_STACK)
        vstack_set(s0, s1, s2, found, K_VOL_EMPTY);
}

// --------------------------------------------------------------- coefficients

K_INLINE float vol_density(KernelScene sc, KMaterial m, float3 p)
{
    float d = m.vol_scatter.w;
    if (m.vol_grid >= 0)
        d *= grid_sample(sc, uint(m.vol_grid), p, (m.flags & K_MATF_VOL_CUBIC) != 0u);
    return d;
}

// Sum of the stack's majorants (each >= its sigma_t in every channel).
K_INLINE float vol_majorant(KernelScene sc, uint s0, uint s1, uint s2)
{
    float maj = 0.0f;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id != K_VOL_EMPTY)
            maj += sc.materials[id].vol_emission.w;
    }
    return maj;
}

// Whether the medium runs a node graph.
K_INLINE bool vol_is_graph(KMaterial m) { return K_HAS2(K_FEAT2_VOLUME) && m.vol_svm != K_NO_SVM; }

// Whether every medium in the stack is homogeneous.
K_INLINE bool vol_homogeneous(KernelScene sc, uint s0, uint s1, uint s2)
{
    bool h = true;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id != K_VOL_EMPTY)
            h = h && sc.materials[id].vol_grid < 0 &&
                (!vol_is_graph(sc.materials[id]) || (sc.materials[id].flags & K_MATF_VOL_CONST) != 0u);
    }
    return h;
}

// sigma_s, sigma_t and emission of medium `id` at p, on a ray along d.
struct VolPoint {
    float3 ss;
    float3 st;
    float3 se;
};

K_INLINE VolPoint vol_point(KG_PARAMS, uint id, float3 p, float3 d, Camera vcam, SvmPath vsp)
{
    KMaterial m = sc.materials[id];
    VolPoint v;
    if (vol_is_graph(m)) {
        VolClosure c = svm_eval_volume(KG_ARGS, m, id, p, d, vcam, vsp);
        v.ss = c.ss;
        v.st = c.st;
        v.se = c.se;
    } else {
        float dens = vol_density(sc, m, p);
        v.ss = m.vol_scatter.xyz * dens;
        v.st = m.vol_extinction.xyz * dens;
        v.se = m.vol_emission.xyz;
    }
    return v;
}

// sigma_t of the stack's media at p.
K_INLINE float3 vol_extinction(KG_PARAMS, uint s0, uint s1, uint s2, float3 p, float3 d, Camera vcam, SvmPath vsp)
{
    float3 st = zero3();
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id == K_VOL_EMPTY)
            continue;
        KMaterial m = sc.materials[id];
        if (vol_is_graph(m))
            st += vol_point(KG_ARGS, id, p, d, vcam, vsp).st;
        else // one expression, as before step 7: the same rounding (FMA)
            st += m.vol_extinction.xyz * vol_density(sc, m, p);
    }
    return st;
}

// ------------------------------------------------------------ Henyey-Greenstein

K_INLINE float hg_clamp(float g) { return (g < 0.0f ? -1.0f : 1.0f) * min(fabs(g), 1.0f - 1e-3f); }

// Phase function value (= pdf) for propagation direction d and new
// direction wo.
K_INLINE float hg_eval(float g, float3 d, float3 wo)
{
    float c = dot(d, wo);
    float k = 1.0f + g * g - 2.0f * g * c;
    return (1.0f - g * g) / (4.0f * K_PI * k * sqrt(k));
}

K_INLINE float3 hg_sample(float g, float3 d, float u1, float u2, K_OUT(float) pdf)
{
    float c;
    if (fabs(g) < 1e-3f) {
        c = 1.0f - 2.0f * u1;
    } else {
        float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        c = kclamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
    }
    float sn = sqrt(max(1.0f - c * c, 0.0f));
    float phi = 2.0f * K_PI * u2;
    float3 a, b;
    make_basis(d, a, b);
    float3 wo = normalize(d * c + (a * cos(phi) + b * sin(phi)) * sn);
    pdf = hg_eval(g, d, wo);
    return wo;
}

// --------------------------------------------------------------- estimators

// ------------------------------------------------- majorant grid (stage B)
// Each medium's KVolMajorant (scene/world_bake.cpp volume_majorant_grid):
// cells over its objects' bounds with the max and min of max-channel
// extinction (and emission). The cell is found from the position, so
// overlapping media need no traversal state.

K_INLINE float vol_nudge(float v) { return v > 0.0f ? 1e-4f : (v < 0.0f ? -1e-4f : 0.0f); }

// Distance (in units of t) to the face a ray leaves cell c through, along
// one axis in cell coordinates q with slope dq.
K_INLINE float vol_cell_exit(float q, float dq, float c)
{
    if (dq > 0.0f)
        return (c + 1.0f - q) / dq;
    if (dq < 0.0f)
        return (c - q) / dq;
    return K_RAY_INF;
}

// The stack's majorant and minorant over [t, t1) along o + d t: the sum of
// the media's bounds in the cells there. Returns t1 (at most tmax): the
// nearest cell face, or where the ray enters a grid it is outside of.
K_INLINE float vol_majorant_cell(K_THREAD_REF(KernelScene) sc, uint s0, uint s1, uint s2, float3 o, float3 d, float t,
                                 float tmax, K_OUT(float) maj, K_OUT(float) mnr)
{
    maj = 0.0f;
    mnr = 0.0f;
    float t1 = tmax;
    float3 p = o + d * t;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id == K_VOL_EMPTY)
            continue;
        KVolMajorant g = sc.vol_majorants[id];
        if (g.res.x == 0u) {
            maj += g.lo.w;
            mnr += g.scale.w;
            continue;
        }
        float3 q = (p - g.lo.xyz) * g.scale.xyz;
        float3 dq = d * g.scale.xyz;
        float rx = float(g.res.x), ry = float(g.res.y), rz = float(g.res.z);
        // The cell the ray is in, or enters when on a face.
        float cx = floor(q.x + vol_nudge(dq.x)), cy = floor(q.y + vol_nudge(dq.y)), cz = floor(q.z + vol_nudge(dq.z));
        if (cx >= 0.0f && cy >= 0.0f && cz >= 0.0f && cx < rx && cy < ry && cz < rz) {
            float2 v = sc.vol_cells[g.res.w + (uint(cz) * g.res.y + uint(cy)) * g.res.x + uint(cx)];
            maj += v.x;
            mnr += v.y;
            float te = min(vol_cell_exit(q.x, dq.x, cx), min(vol_cell_exit(q.y, dq.y, cy), vol_cell_exit(q.z, dq.z, cz)));
            t1 = min(t1, t + max(te, 0.0f));
        } else {
            maj += g.lo.w;
            mnr += g.scale.w;
            // Where the ray enters the grid's box [0, res], if ahead.
            float tn = 0.0f, tf = K_RAY_INF;
            bool miss = false;
            float qa[3] = {q.x, q.y, q.z}, da[3] = {dq.x, dq.y, dq.z}, ra[3] = {rx, ry, rz};
            for (int a = 0; a < 3; a++) {
                if (da[a] != 0.0f) {
                    float ta = -qa[a] / da[a], tb = (ra[a] - qa[a]) / da[a];
                    tn = max(tn, min(ta, tb));
                    tf = min(tf, max(ta, tb));
                } else if (qa[a] < 0.0f || qa[a] > ra[a]) {
                    miss = true;
                }
            }
            if (!miss && tn < tf && tn > 0.0f)
                t1 = min(t1, t + tn);
        }
    }
    // Always move on (a face at t from rounding).
    if (!(t1 > t))
        t1 = min(t + 1e-6f * max(1.0f, fabs(t)), tmax);
    return t1;
}

#define K_VOL_MERGE 1.25f // neighbouring cells whose majorants are within this ratio make one segment

// vol_majorant_cell, extended over the following cells while their
// majorants stay within K_VOL_MERGE of each other: the segment's majorant
// is their largest, its minorant their smallest. Uniform regions (empty
// space, a grid as dense everywhere) then cost one segment, as a node of
// Cycles' octree would, instead of one per cell.
// The cell after a segment, which vol_majorant_segment evaluated to decide
// where the segment ends: the next call, starting at t0, reuses it.
struct VolLook {
    float t0, t1, maj, mnr;
};

K_INLINE VolLook vol_look_none()
{
    VolLook l;
    l.t0 = -1.0f;
    l.t1 = l.maj = l.mnr = 0.0f;
    return l;
}

K_INLINE float vol_majorant_segment(K_THREAD_REF(KernelScene) sc, uint s0, uint s1, uint s2, float3 o, float3 d, float t,
                                    float tmax, K_OUT(float) maj, K_OUT(float) mnr, K_OUT(VolLook) look)
{
    float t1;
    if (look.t0 == t) {
        t1 = look.t1;
        maj = look.maj;
        mnr = look.mnr;
    } else {
        t1 = vol_majorant_cell(sc, s0, s1, s2, o, d, t, tmax, maj, mnr);
    }
    look.t0 = -1.0f;
    float lo_maj = maj;
    for (uint i = 0u; i < 256u && t1 < tmax && t1 < K_RAY_INF; i++) {
        float m2, n2;
        float t2 = vol_majorant_cell(sc, s0, s1, s2, o, d, t1, tmax, m2, n2);
        float hi = max(maj, m2), lo = min(lo_maj, m2);
        if (hi > K_VOL_MERGE * lo || (t2 >= K_RAY_INF && hi > 0.0f)) {
            look.t0 = t1;
            look.t1 = t2;
            look.maj = m2;
            look.mnr = n2;
            break;
        }
        maj = hi;
        lo_maj = lo;
        mnr = min(mnr, n2);
        t1 = t2;
    }
    return t1;
}

// ------------------------------------------------------------- transmittance

#define K_VOL_MAX_MARCH 1024 // evaluations of the biased estimator per interval (Cycles VOLUME_MAX_STEPS)

// Transmittance over [a, b) along o + d t (Misso et al. 2022, "Unbiased
// and consistent rendering using biased estimators", as Cycles 5.3's
// volume_transmittance): T_k from k jittered evaluations, k the expected
// number of residual-tracking steps sigma_c (b - a), plus one debiasing
// term T_{j+1} - T_j of a random order (geometric, r = 0.9, cut off at 4),
// both from N = 2^j interleaved sets of k evaluations.
K_INLINE float3 vol_transmittance_march(KG_PARAMS, uint s0, uint s1, uint s2, float3 o, float3 d, float a, float b,
                                        float sigma_c, K_OUT(Rng) rng, Camera vcam, SvmPath vsp)
{
    const float r = 0.9f;
    const int cut_off = 4;
    float len = b - a;
    int k = int(kclamp(floor(sigma_c * len + 0.5f), 1.0f, float(K_VOL_MAX_MARCH)));
    float pmf = 1.0f;
    int N = 1;
    if (sigma_c > 0.0f) {
        float u = max(rng_next(rng), 1e-30f);
        int j = min(int(floor(log(u) / log(1.0f - r))), cut_off);
        pmf = j == cut_off ? pow(1.0f - r, float(j)) : r * pow(1.0f - r, float(j));
        N = 1 << j;
    }
    int samples = N * k;
    float offset = rng_next(rng);
    float step = len / float(samples);
    if (N == 1) {
        float3 tau = zero3();
        for (int i = 0; i < k; i++)
            tau += vol_extinction(KG_ARGS, s0, s1, s2, o + d * min(b, a + (offset + float(i)) * step), d, vcam, vsp);
        return max3(tau) > 0.0f ? make_float3(exp(-tau.x * step), exp(-tau.y * step), exp(-tau.z * step)) : one3();
    }
    float3 tau_j0 = zero3(), tau_j1 = zero3(), tau_j_1 = zero3(), T_k = zero3();
    for (int n = 0; n < N; n++) {
        float3 tau_k = zero3();
        for (int i = 0; i < k; i++) {
            int st_i = i * N + n;
            float3 tau = vol_extinction(KG_ARGS, s0, s1, s2, o + d * min(b, a + (offset + float(st_i)) * step), d, vcam, vsp) * step;
            tau_k += tau * float(N);
            if ((st_i & 1) == 0)
                tau_j0 += tau * 2.0f;
            else
                tau_j1 += tau * 2.0f;
            tau_j_1 += tau;
        }
        T_k += make_float3(exp(-tau_k.x), exp(-tau_k.y), exp(-tau_k.z));
    }
    float3 T_j_1 = make_float3(exp(-tau_j_1.x), exp(-tau_j_1.y), exp(-tau_j_1.z));
    float3 T_j = 0.5f * (make_float3(exp(-tau_j0.x), exp(-tau_j0.y), exp(-tau_j0.z)) +
                         make_float3(exp(-tau_j1.x), exp(-tau_j1.y), exp(-tau_j1.z)));
    return T_k * (1.0f / float(N)) + (T_j_1 - T_j) * (1.0f / pmf);
}

// Transmittance along o + d t, t in [0, tmax), through the stack's media:
// exact if all are homogeneous, else the estimator above over majorant
// segments merged until their density range times length reaches one (a
// longer interval needs fewer evaluations; Cycles'
// volume_octree_advance_shadow). Not clamped to [0, 1]: the debiasing
// term may make one estimate negative.
// cam: for media graphs (Camera Data); their Light Path sees a shadow ray of length tmax.
K_INLINE float3 volume_transmittance(KG_PARAMS, uint s0, uint s1, uint s2, float3 o, float3 d, float tmax,
                                     K_OUT(Rng) rng, Camera vcam)
{
    const SvmPath vsp = svm_path_shadow(tmax);
    if (vstack_empty(s0, s1, s2))
        return one3();
    if (vol_homogeneous(sc, s0, s1, s2)) {
        float3 st = vol_extinction(KG_ARGS, s0, s1, s2, o, d, vcam, vsp);
        return tmax >= K_RAY_INF ? (max3(st) > 0.0f ? zero3() : one3())
                                 : make_float3(exp(-st.x * tmax), exp(-st.y * tmax), exp(-st.z * tmax));
    }
    float3 T = one3();
    float t = 0.0f;
    VolLook look = vol_look_none();
    for (uint seg = 0u; seg < K_VOL_MAX_STEPS && t < tmax;) {
        float a = t, hi = 0.0f, lo = K_RAY_INF;
        do {
            float maj, mnr;
            float t1 = vol_majorant_segment(sc, s0, s1, s2, o, d, t, tmax, maj, mnr, look);
            if (t1 >= K_RAY_INF && maj > 0.0f)
                return zero3(); // an unbounded medium
            hi = max(hi, maj);
            lo = min(lo, mnr);
            t = t1;
            seg++;
        } while (t < tmax && (hi - lo) * (t - a) < 1.0f && seg < K_VOL_MAX_STEPS);
        if (!(hi > 0.0f))
            continue; // empty interval
        T *= vol_transmittance_march(KG_ARGS, s0, s1, s2, o, d, a, t, max(hi - lo, 0.0f), rng, vcam, vsp);
        if (!(max3(abs3(T)) > 1e-6f))
            return zero3();
    }
    return T;
}

K_NAMESPACE_END

#endif
