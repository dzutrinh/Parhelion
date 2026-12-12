#pragma once

// CPU backend for the kernel: KG_* macros and the two intersection queries,
// backed by CpuBvh. Include before kernel/integrator.h.

#include "device/cpu/bvh.h"
#include "kernel/scene_data.h"

#define KG_PARAMS const KernelScene& sc
#define KG_ARGS sc

namespace parhelion::kernel {

inline bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, Hit& hit)
{
    return static_cast<const CpuBvh*>(sc.bvh)->intersect(ro, rd, tmax, mask, hit);
}

// Closest hit on instance `inst` only (the BVH is flattened, so this is a
// filter rather than a separate structure).
inline bool intersect_local(KG_PARAMS, float3 ro, float3 rd, float tmax, uint inst, Hit& hit)
{
    return static_cast<const CpuBvh*>(sc.bvh)->intersect_instance(ro, rd, tmax, inst, hit);
}

inline bool intersect_any(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask)
{
    return static_cast<const CpuBvh*>(sc.bvh)->occluded(ro, rd, tmax, mask);
}

} // namespace parhelion::kernel
