// Participating media: Cycles' Principled Volume inside closed meshes.
//
// Coefficients (Cycles svm_node_principled_volume), per unit density:
//   sigma_s = Color
//   sigma_t = Color + max(1 - Color, 0) * max(1 - sqrt(Absorption Color), 0)
//   emission = Emission Strength * Emission Color (not scaled by density)
// Density is the material's Density times a grid value for heterogeneous
// volumes (KGrid, trilinear). Phase: Henyey-Greenstein.
//
// Which media a ray is in is a small volume stack (up to K_VOL_STACK
// material ids, 16 bits each in two uints), updated when a ray enters or
// leaves a closed mesh with a volume: through a volume-only boundary
// (K_MATF_NO_SURFACE), or by refraction through a surface. Overlapping
// media add up. Paths start with an empty stack: the camera must be
// outside every volume.
//
// Estimators (unbiased; Cycles 5.2 uses a majorant octree, equiangular
// sampling and guiding, so the noise differs but not the expectation):
//   - distance sampling: weighted delta tracking against the sum of the
//     media's majorants, choosing real or null collisions with the
//     throughput-weighted probabilities of spectral tracking (Kutz et al.
//     2017), so coloured media need no hero wavelength;
//   - emission: added at every tentative collision (throughput *
//     emission / majorant);
//   - shadow rays: exact transmittance in homogeneous media, ratio
//     tracking otherwise.

#ifndef HELIOS_KERNEL_VOLUME_H
#define HELIOS_KERNEL_VOLUME_H

#include "bsdf.h"
#include "rng.h"
#include "scene_data.h"

K_NAMESPACE_BEGIN

#define K_VOL_STACK 4u
#define K_VOL_EMPTY 0xFFFFu
#define K_VOL_STACK_EMPTY 0xFFFFFFFFu // both stack words when empty
#define K_VOL_MAX_STEPS 4096u        // tentative collisions per segment (then the path is dropped)

K_INLINE float3 max0(float3 v) { return make_float3(max(v.x, 0.0f), max(v.y, 0.0f), max(v.z, 0.0f)); }

// ------------------------------------------------------------------ stack

K_INLINE uint vstack_get(uint s0, uint s1, uint i)
{
    uint w = i < 2u ? s0 : s1;
    return (w >> ((i & 1u) * 16u)) & 0xFFFFu;
}

K_INLINE void vstack_set(K_OUT(uint) s0, K_OUT(uint) s1, uint i, uint id)
{
    uint shift = (i & 1u) * 16u;
    uint mask = ~(0xFFFFu << shift);
    if (i < 2u)
        s0 = (s0 & mask) | (id << shift);
    else
        s1 = (s1 & mask) | (id << shift);
}

K_INLINE bool vstack_empty(uint s0, uint s1) { return s0 == K_VOL_STACK_EMPTY && s1 == K_VOL_STACK_EMPTY; }

// Enters (adds) or leaves (removes) the medium of material `id`.
K_INLINE void vstack_update(K_OUT(uint) s0, K_OUT(uint) s1, uint id, bool enter)
{
    uint found = K_VOL_STACK, free_slot = K_VOL_STACK;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint v = vstack_get(s0, s1, i);
        if (v == id && found == K_VOL_STACK)
            found = i;
        if (v == K_VOL_EMPTY && free_slot == K_VOL_STACK)
            free_slot = i;
    }
    if (enter && found == K_VOL_STACK && free_slot < K_VOL_STACK)
        vstack_set(s0, s1, free_slot, id);
    else if (!enter && found < K_VOL_STACK)
        vstack_set(s0, s1, found, K_VOL_EMPTY);
}

// --------------------------------------------------------------- coefficients

K_INLINE float grid_value(KernelScene sc, KGrid g, int x, int y, int z)
{
    if (x < 0 || y < 0 || z < 0 || uint(x) >= g.dims.x || uint(y) >= g.dims.y || uint(z) >= g.dims.z)
        return 0.0f;
    return sc.grid_data[g.dims.w + (uint(z) * g.dims.y + uint(y)) * g.dims.x + uint(x)];
}

// Trilinear between the values at integer index coordinates.
K_INLINE float grid_sample(KernelScene sc, uint gi, float3 p)
{
    KGrid g = sc.grids[gi];
    float3 q = make_float3(dot(g.to_index[0].xyz, p) + g.to_index[0].w, dot(g.to_index[1].xyz, p) + g.to_index[1].w,
                           dot(g.to_index[2].xyz, p) + g.to_index[2].w);
    float fx = floor(q.x), fy = floor(q.y), fz = floor(q.z);
    float tx = q.x - fx, ty = q.y - fy, tz = q.z - fz;
    int x = int(fx), y = int(fy), z = int(fz);
    float c00 = grid_value(sc, g, x, y, z) * (1.0f - tx) + grid_value(sc, g, x + 1, y, z) * tx;
    float c10 = grid_value(sc, g, x, y + 1, z) * (1.0f - tx) + grid_value(sc, g, x + 1, y + 1, z) * tx;
    float c01 = grid_value(sc, g, x, y, z + 1) * (1.0f - tx) + grid_value(sc, g, x + 1, y, z + 1) * tx;
    float c11 = grid_value(sc, g, x, y + 1, z + 1) * (1.0f - tx) + grid_value(sc, g, x + 1, y + 1, z + 1) * tx;
    float c0 = c00 * (1.0f - ty) + c10 * ty;
    float c1 = c01 * (1.0f - ty) + c11 * ty;
    return max(c0 * (1.0f - tz) + c1 * tz, 0.0f);
}

K_INLINE float vol_density(KernelScene sc, KMaterial m, float3 p)
{
    float d = m.vol_scatter.w;
    if (m.vol_grid >= 0)
        d *= grid_sample(sc, uint(m.vol_grid), p);
    return d;
}

// Sum of the stack's majorants (each >= its sigma_t in every channel).
K_INLINE float vol_majorant(KernelScene sc, uint s0, uint s1)
{
    float maj = 0.0f;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, i);
        if (id != K_VOL_EMPTY)
            maj += sc.materials[id].vol_emission.w;
    }
    return maj;
}

// Whether every medium in the stack is homogeneous.
K_INLINE bool vol_homogeneous(KernelScene sc, uint s0, uint s1)
{
    bool h = true;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, i);
        if (id != K_VOL_EMPTY)
            h = h && sc.materials[id].vol_grid < 0;
    }
    return h;
}

// sigma_t (and sigma_s, emission) of the stack's media at p.
K_INLINE float3 vol_extinction(KernelScene sc, uint s0, uint s1, float3 p)
{
    float3 st = zero3();
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, i);
        if (id != K_VOL_EMPTY) {
            KMaterial m = sc.materials[id];
            st += m.vol_extinction.xyz * vol_density(sc, m, p);
        }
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

// Delta tracking along o + d t, t in [0, tmax), through the stack's media.
// `tp` (in/out) is the path throughput; emission is added to `radiance`.
// Returns true at a real scattering event: then `t` is its distance, `tp`
// includes the scattering weight and `scatter_mat` is the medium whose
// phase function to use. False: the segment end was reached (or the path
// was absorbed: tp = 0).
K_INLINE bool volume_track(KernelScene sc, uint s0, uint s1, float3 o, float3 d, float tmax, K_OUT(Rng) rng,
                           K_OUT(float3) tp, K_OUT(float3) radiance, K_OUT(float) t, K_OUT(uint) scatter_mat)
{
    t = 0.0f;
    scatter_mat = K_VOL_EMPTY;
    float maj = vol_majorant(sc, s0, s1);
    if (!(maj > 0.0f))
        return false;
    for (uint step = 0u; step < K_VOL_MAX_STEPS; step++) {
        t -= log(1.0f - rng_next(rng)) / maj;
        if (t >= tmax)
            return false;
        float3 p = o + d * t;
        float3 ss = zero3(), st = zero3(), se = zero3();
        for (uint i = 0u; i < K_VOL_STACK; i++) {
            uint id = vstack_get(s0, s1, i);
            if (id != K_VOL_EMPTY) {
                KMaterial m = sc.materials[id];
                float dens = vol_density(sc, m, p);
                ss += m.vol_scatter.xyz * dens;
                st += m.vol_extinction.xyz * dens;
                se += m.vol_emission.xyz;
            }
        }
        radiance += tp * se * (1.0f / maj);
        float3 sn = max0(make_float3(maj, maj, maj) - st);
        float ps = avg3(tp * ss), pn = avg3(tp * sn);
        if (!(ps + pn > 0.0f)) {
            tp = zero3();
            return false;
        }
        float p_scatter = ps / (ps + pn);
        if (rng_next(rng) < p_scatter) {
            // The medium whose phase function scatters, picked by its share
            // a_i = avg(tp * sigma_s,i) of ps; the weight divides by that
            // probability (one medium: tp *= sigma_s / (maj p_scatter)).
            float u = rng_next(rng) * ps;
            float3 s_pick = ss;
            float a_pick = ps;
            for (uint i = 0u; i < K_VOL_STACK; i++) {
                uint id = vstack_get(s0, s1, i);
                if (id == K_VOL_EMPTY)
                    continue;
                KMaterial m = sc.materials[id];
                float3 s_i = m.vol_scatter.xyz * vol_density(sc, m, p);
                float a_i = avg3(tp * s_i);
                if (a_i > 0.0f && (scatter_mat == K_VOL_EMPTY || u < a_i)) {
                    // The first medium with a share, replaced while u is
                    // still ahead of the running total.
                    if (scatter_mat == K_VOL_EMPTY || u < a_i) {
                        scatter_mat = id;
                        s_pick = s_i;
                        a_pick = a_i;
                    }
                }
                if (u < a_i)
                    break;
                u -= a_i;
            }
            tp *= s_pick * (ps / (a_pick * maj * p_scatter));
            return true;
        }
        tp *= sn * (1.0f / (maj * (1.0f - p_scatter)));
    }
    tp = zero3();
    return false;
}

// Transmittance along o + d t, t in [0, tmax), through the stack's media:
// exact if all are homogeneous, else ratio tracking.
K_INLINE float3 volume_transmittance(KernelScene sc, uint s0, uint s1, float3 o, float3 d, float tmax,
                                     K_OUT(Rng) rng)
{
    if (vstack_empty(s0, s1))
        return one3();
    if (vol_homogeneous(sc, s0, s1)) {
        float3 st = vol_extinction(sc, s0, s1, o);
        return tmax >= K_RAY_INF ? (max3(st) > 0.0f ? zero3() : one3())
                                 : make_float3(exp(-st.x * tmax), exp(-st.y * tmax), exp(-st.z * tmax));
    }
    float maj = vol_majorant(sc, s0, s1);
    if (!(maj > 0.0f))
        return one3();
    float3 T = one3();
    float t = 0.0f;
    for (uint step = 0u; step < K_VOL_MAX_STEPS; step++) {
        t -= log(1.0f - rng_next(rng)) / maj;
        if (t >= tmax)
            return T;
        float3 st = vol_extinction(sc, s0, s1, o + d * t);
        T *= max0(one3() - st * (1.0f / maj));
        if (!(max3(T) > 0.0f))
            return zero3();
    }
    return zero3();
}

K_NAMESPACE_END

#endif
