// Volume closure nodes of a shader graph (M5 step 7): Principled Volume,
// Volume Absorption, Volume Scatter, Volume Coefficients and Emission in a
// material's Volume output, plus Attribute nodes reading the medium's
// grids. Each K_SVM_VOLUME op adds to SvmResult::v (kernel/phase.h
// VolClosure): extinction, emission and phase closures. Mix and Add Shader
// become one weight per op, as for surface closures (kernel/svm/closure.h).
//
// Ported from Cycles 5.2 kernel/svm/closure.h (svm_node_closure_volume,
// svm_node_volume_coefficients, svm_node_principled_volume,
// svm_node_closure_emission; Apache-2.0); included by kernel/svm/svm.h.
// Object density (object_volume_density) is 1: PARHELION media are meshes.

#ifndef PARHELION_KERNEL_SVM_VOLUME_H
#define PARHELION_KERNEL_SVM_VOLUME_H

// Included inside kernel/svm/svm.h's namespace, after SvmResult.

// The op's length in words.
K_INLINE uint svm_volume_len(uint kind)
{
    return kind == K_VCL_PRINCIPLED ? 9u
           : kind == K_VCL_ATTR      ? 2u
           : kind == K_VCL_SCATTER || kind == K_VCL_COEFFICIENTS ? 4u
                                                                 : 3u; // EMISSION, ABSORPTION, ATTR3
}

K_INLINE float svm_volume_grid(KernelScene sc, uint gi, Surface s)
{
    return gi == K_SVM_NONE ? 0.0f : grid_sample(sc, gi, s.p, (s.mflags & K_MATF_VOL_CUBIC) != 0u);
}

// Principled Volume blackbody emission (Stefan-Boltzmann, Cycles'
// svm_node_principled_volume) at temperature T >= 0.
K_INLINE float3 svm_volume_blackbody(float T, float blackbody)
{
    float T4 = (T * T) * (T * T);
    float sigma = 5.670373e-8f * 1e-6f / K_PI;
    float intensity = sigma * (1.0f + (T4 - 1.0f) * blackbody);
    return intensity > 0.0f ? svm_blackbody_rec709(T) * intensity : make_float3(0.0f, 0.0f, 0.0f);
}

// The same with the temperature scaled by grid gi at p. Cycles reads volume
// grids with one stochastic trilinear tap (kernel_image_interp_3d,
// stochastic): its emission is on average the emission of the 8 voxels
// around p with trilinear weights, which this computes exactly. Cubic
// (K_MATF_VOL_CUBIC): one stochastic tricubic tap, the 64 voxels around p
// with B-spline weights.
K_INLINE float3 svm_volume_blackbody_grid(KernelScene sc, uint gi, float3 p, float temp, float blackbody, bool cubic)
{
    KGrid g = sc.grids[gi];
    float3 q = grid_index(g, p);
    if (cubic) {
        float fx = floor(q.x), fy = floor(q.y), fz = floor(q.z);
        float wx[4], wy[4], wz[4];
        grid_cubic_weights(q.x - fx, wx);
        grid_cubic_weights(q.y - fy, wy);
        grid_cubic_weights(q.z - fz, wz);
        int x = int(fx) - 1, y = int(fy) - 1, z = int(fz) - 1;
        float3 sum = make_float3(0.0f, 0.0f, 0.0f);
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 4; j++)
                for (int i = 0; i < 4; i++) {
                    float w = wx[i] * wy[j] * wz[k];
                    if (w <= 0.0f)
                        continue;
                    float T = max(temp * max(grid_value(sc, g, x + i, y + j, z + k), 0.0f), 0.0f);
                    sum += svm_volume_blackbody(T, blackbody) * w;
                }
        return sum;
    }
    float fx = floor(q.x), fy = floor(q.y), fz = floor(q.z);
    float tx = q.x - fx, ty = q.y - fy, tz = q.z - fz;
    int x = int(fx), y = int(fy), z = int(fz);
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (uint c = 0u; c < 8u; c++) {
        uint dx = c & 1u, dy = (c >> 1u) & 1u, dz = c >> 2u;
        float w = (dx != 0u ? tx : 1.0f - tx) * (dy != 0u ? ty : 1.0f - ty) * (dz != 0u ? tz : 1.0f - tz);
        if (w <= 0.0f)
            continue;
        float T = max(temp * max(grid_value(sc, g, x + int(dx), y + int(dy), z + int(dz)), 0.0f), 0.0f);
        sum += svm_volume_blackbody(T, blackbody) * w;
    }
    return sum;
}

// Runs one K_SVM_VOLUME op at s.p (glTF world).
K_INLINE uint svm_volume(KernelScene sc, SvmProg pr, uint pc, K_THREAD float* stack, Surface s, K_OUT(SvmResult) r)
{
    uint op = pr.p[pc];
    uint kind = (op >> 8u) & 0xFFu;
    uint phase = (op >> 16u) & 0xFFu;
    uint len = svm_volume_len(kind);
    uint w1 = pr.p[pc + 1u];
    if (kind == K_VCL_ATTR) {
        // Attribute of a medium: a grid by name (missing: K_SVM_NONE, zero).
        // Output: 0 colour, 1 vector, 2 factor, 3 alpha (1 where found).
        float v = svm_volume_grid(sc, svm_lo(w1), s);
        if (phase == 3u)
            svm_store(stack, svm_hi(w1), svm_lo(w1) == K_SVM_NONE ? 0.0f : 1.0f);
        else if (phase == 2u)
            svm_store(stack, svm_hi(w1), v);
        else
            svm_store3(stack, svm_hi(w1), make_float3(v, v, v));
        return len;
    }
    if (kind == K_VCL_ATTR3) {
        // A vector or colour grid (Cycles' primitive_volume_attribute<float3>): Fac the average.
        uint w2 = pr.p[pc + 2u];
        float3 v = make_float3(svm_volume_grid(sc, svm_lo(w1), s), svm_volume_grid(sc, svm_lo(w2), s),
                               svm_volume_grid(sc, svm_hi(w2), s));
        if (phase == 2u)
            svm_store(stack, svm_hi(w1), (v.x + v.y + v.z) * (1.0f / 3.0f));
        else
            svm_store3(stack, svm_hi(w1), v);
        return len;
    }
    float mix_w = svm_lo(w1) == K_SVM_NONE ? 1.0f : svm_load(pr, stack, svm_lo(w1));
    if (mix_w == 0.0f)
        return len;
    uint w2 = pr.p[pc + 2u];
    float3 a = svm_load3(pr, stack, svm_hi(w1)); // colour, or scatter coefficients
    switch (kind) {
    case K_VCL_EMISSION:
        r.v.se += a * (svm_load(pr, stack, svm_lo(w2)) * mix_w);
        break;
    case K_VCL_ABSORPTION: {
        float density = mix_w * max(svm_load(pr, stack, svm_lo(w2)), 0.0f);
        r.v.st += (make_float3(1.0f, 1.0f, 1.0f) - a) * density;
        break;
    }
    case K_VCL_SCATTER: {
        uint w3 = pr.p[pc + 3u];
        float density = mix_w * max(svm_load(pr, stack, svm_lo(w2)), 0.0f);
        float3 weight = a * density;
        vol_push_scatter(r.v, weight, phase, svm_load(pr, stack, svm_hi(w2)), svm_load(pr, stack, svm_lo(w3)));
        r.v.st += weight;
        break;
    }
    case K_VCL_COEFFICIENTS: {
        uint w3 = pr.p[pc + 3u];
        if (a.x != 0.0f || a.y != 0.0f || a.z != 0.0f)
            vol_push_scatter(r.v, a * mix_w, phase, svm_load(pr, stack, svm_lo(w3)), svm_load(pr, stack, svm_hi(w3)));
        r.v.st += (a + svm_load3(pr, stack, svm_lo(w2))) * mix_w;
        float3 e = svm_load3(pr, stack, svm_hi(w2));
        if (e.x != 0.0f || e.y != 0.0f || e.z != 0.0f)
            r.v.se += e * mix_w;
        break;
    }
    default: { // K_VCL_PRINCIPLED
        uint w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u], w5 = pr.p[pc + 5u], w6 = pr.p[pc + 6u];
        float density = mix_w * max(svm_load(pr, stack, svm_lo(w2)), 0.0f);
        if (density > 0.0f && svm_lo(w6) != K_SVM_NONE)
            density = max(density * svm_volume_grid(sc, svm_lo(w6), s), 0.0f);
        if (density > 0.0f) {
            // Color Attribute: the scattering colour times the grid (a scalar grid as grey).
            uint w7 = pr.p[pc + 7u], w8 = pr.p[pc + 8u];
            if (svm_lo(w7) != K_SVM_NONE) {
                float gx = svm_volume_grid(sc, svm_lo(w7), s);
                a *= svm_hi(w7) == K_SVM_NONE ? make_float3(gx, gx, gx)
                                              : make_float3(gx, svm_volume_grid(sc, svm_hi(w7), s),
                                                            svm_volume_grid(sc, svm_lo(w8), s));
            }
            vol_push_phase(r.v, a * density, K_PHASE_HG,
                           make_float4(phase_clamp_g(svm_load(pr, stack, svm_hi(w2))), 0.0f, 0.0f, 0.0f));
            float3 ac = svm_load3(pr, stack, svm_lo(w3));
            ac = make_float3(sqrt(max(ac.x, 0.0f)), sqrt(max(ac.y, 0.0f)), sqrt(max(ac.z, 0.0f)));
            float3 absorption = make_float3(max(1.0f - a.x, 0.0f) * max(1.0f - ac.x, 0.0f),
                                            max(1.0f - a.y, 0.0f) * max(1.0f - ac.y, 0.0f),
                                            max(1.0f - a.z, 0.0f) * max(1.0f - ac.z, 0.0f));
            r.v.st += (a + absorption) * density;
        }
        float emission = svm_load(pr, stack, svm_hi(w3));
        float blackbody = svm_load(pr, stack, svm_hi(w4));
        if (emission > 0.0f)
            r.v.se += svm_load3(pr, stack, svm_lo(w4)) * (emission * mix_w);
        if (blackbody > 0.0f) {
            float T = svm_load(pr, stack, svm_hi(w5));
            float3 bb = svm_hi(w6) != K_SVM_NONE ? svm_volume_blackbody_grid(sc, svm_hi(w6), s.p, T, blackbody, (s.mflags & K_MATF_VOL_CUBIC) != 0u)
                                                 : svm_volume_blackbody(max(T, 0.0f), blackbody);
            // Rec.709 (svm_blackbody_rec709) into the working space: Cycles' rec709_to_rgb.
            r.v.se += svm_load3(pr, stack, svm_lo(w5)) * ws_rec709_to_rgb(sc.lut, bb) * mix_w;
        }
        break;
    }
    }
    return len;
}

#endif
