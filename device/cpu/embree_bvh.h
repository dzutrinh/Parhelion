#pragma once

// CPU ray queries through Embree 4 (Apache-2.0, an optional dependency found
// by CMake; owner's request, 12-Dec-26). Two levels as in Cycles' CPU
// device: one Embree scene per triangle mesh, instanced with the instance's
// transform and mask (K_MASK_*); curve segments stay world-space user
// geometry run through Cycles' curve intersector (curve_intersect.h), so
// curve hits are the built-in BVH's. Hits follow CpuBvh: instance index,
// triangle within its mesh, Metal-convention barycentrics.

#include "kernel/scene_data.h"
#include "scene/pack.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace parhelion {

// One world-space curve segment for the user geometry (CpuBvh's layout).
struct EmbreeCurveSeg {
    kernel::float4 c[4]; // Catmull-Rom control points, w = radius
    kernel::float3 lo, hi;
    uint32_t flags;    // K_MESH_CURVE_RIBBON, K_MESH_CURVE_LINEAR
    uint32_t instance; // hit.instance
    uint32_t prim;     // hit.prim (segment within its mesh)
    uint32_t mask;     // K_MASK_* of the instance
    uint32_t curve;    // index into the packed curves (rays skip the curve they leave)
};

class EmbreeBvh {
public:
    EmbreeBvh();
    ~EmbreeBvh();
    EmbreeBvh(const EmbreeBvh&) = delete;
    EmbreeBvh& operator=(const EmbreeBvh&) = delete;

    // `ps` must outlive this (its vertex and index arrays are shared).
    void build(const PackedScene& ps, std::vector<EmbreeCurveSeg> curves, int ribbon_steps);

    bool intersect(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t mask, kernel::Hit& hit,
                   uint32_t self_inst = 0, uint32_t self_curve = UINT32_MAX) const;
    bool occluded(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t mask, uint32_t self_inst = 0,
                  uint32_t self_curve = UINT32_MAX) const;
    bool intersect_instance(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t instance,
                            kernel::Hit& hit) const;

    static std::string version();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace parhelion
