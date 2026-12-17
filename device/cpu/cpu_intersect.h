#pragma once

// CPU backend for the kernel: KG_* macros and the two intersection queries,
// backed by CpuBvh. Include before kernel/integrator.h.

#include "device/cpu/bvh.h"
#include "kernel/geometry.h"
#include "kernel/scene_data.h"

#define KG_PARAMS const KernelScene& sc
#define KG_ARGS sc

namespace parhelion::kernel {

// self: the curve a ray leaves is skipped (kernel/scene_data.h RaySelf).
// The CPU device has no motion blur (it renders moving instances at the
// shutter's centre and warns), so the ray's time is only passed on.
inline bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, Hit& hit, RaySelf self)
{
    hit.time = self.time;
    return static_cast<const CpuBvh*>(sc.bvh)->intersect(ro, rd, tmax, mask, hit, self.inst, ray_self_curve(sc, self));
}

// Closest hit on instance `inst` only (the BVH is flattened, so this is a
// filter rather than a separate structure).
inline bool intersect_local(KG_PARAMS, float3 ro, float3 rd, float tmax, uint inst, float time, Hit& hit)
{
    hit.time = time;
    return static_cast<const CpuBvh*>(sc.bvh)->intersect_instance(ro, rd, tmax, inst, hit);
}

inline bool intersect_any(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, RaySelf self)
{
    return static_cast<const CpuBvh*>(sc.bvh)->occluded(ro, rd, tmax, mask, self.inst, ray_self_curve(sc, self));
}

} // namespace parhelion::kernel
