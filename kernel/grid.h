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

K_NAMESPACE_END

#endif
