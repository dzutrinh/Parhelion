// Dense scalar grids (KGrid): heterogeneous volume densities and the
// grids volume node graphs read by name (kernel/volume.h, kernel/svm/volume.h).

#ifndef PARHELION_KERNEL_GRID_H
#define PARHELION_KERNEL_GRID_H

#include "scene_data.h"

K_NAMESPACE_BEGIN

K_INLINE float grid_value(KernelScene sc, KGrid g, int x, int y, int z)
{
    if (x < 0 || y < 0 || z < 0 || uint(x) >= g.dims.x || uint(y) >= g.dims.y || uint(z) >= g.dims.z)
        return 0.0f;
    return sc.grid_data[g.dims.w + (uint(z) * g.dims.y + uint(y)) * g.dims.x + uint(x)];
}

// Cubic B-spline weights of the voxels at floor - 1 .. floor + 2 (Cycles'
// fill_cubic_weights, kernel/util/image_3d.h; Apache-2.0).
K_INLINE void grid_cubic_weights(float t, K_THREAD float* w)
{
    w[0] = (((-1.0f / 6.0f) * t + 0.5f) * t - 0.5f) * t + (1.0f / 6.0f);
    w[1] = ((0.5f * t - 1.0f) * t) * t + (2.0f / 3.0f);
    w[2] = ((-0.5f * t + 0.5f) * t + 0.5f) * t + (1.0f / 6.0f);
    w[3] = (1.0f / 6.0f) * t * t * t;
}

K_INLINE float3 grid_index(KGrid g, float3 p)
{
    return make_float3(dot(g.to_index[0].xyz, p) + g.to_index[0].w, dot(g.to_index[1].xyz, p) + g.to_index[1].w,
                       dot(g.to_index[2].xyz, p) + g.to_index[2].w);
}

// Tricubic B-spline over the 4^3 voxels around p (Cycles'
// kernel_image_interp_tricubic_nanovdb, for a material whose Volume
// Interpolation is Cubic: SD_VOLUME_CUBIC).
K_INLINE float grid_sample_cubic(KernelScene sc, KGrid g, float3 q)
{
    float fx = floor(q.x), fy = floor(q.y), fz = floor(q.z);
    float wx[4], wy[4], wz[4];
    grid_cubic_weights(q.x - fx, wx);
    grid_cubic_weights(q.y - fy, wy);
    grid_cubic_weights(q.z - fz, wz);
    int x = int(fx) - 1, y = int(fy) - 1, z = int(fz) - 1;
    float r = 0.0f;
    for (int k = 0; k < 4; k++) {
        float col = 0.0f;
        for (int j = 0; j < 4; j++)
            col += wy[j] * (wx[0] * grid_value(sc, g, x, y + j, z + k) + wx[1] * grid_value(sc, g, x + 1, y + j, z + k) +
                            wx[2] * grid_value(sc, g, x + 2, y + j, z + k) + wx[3] * grid_value(sc, g, x + 3, y + j, z + k));
        r += wz[k] * col;
    }
    return max(r, 0.0f);
}

// Trilinear between the values at integer index coordinates, or tricubic.
K_INLINE float grid_sample(KernelScene sc, uint gi, float3 p, bool cubic)
{
    KGrid g = sc.grids[gi];
    float3 q = grid_index(g, p);
    if (cubic)
        return grid_sample_cubic(sc, g, q);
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

K_NAMESPACE_END

#endif
