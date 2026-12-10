#pragma once

// CPU reference BVH over world-space triangles (instances flattened).
// Binned SAH build, stack traversal, Möller-Trumbore triangle test whose
// barycentrics follow Metal's convention (u weights p1, v weights p2).

#include "kernel/scene_data.h"
#include "scene/pack.h"

#include <vector>

namespace helios {

class CpuBvh {
public:
    void build(const PackedScene& ps);

    // Only triangles whose instance mask (K_MASK_*) shares a bit with `mask`.
    bool intersect(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t mask, kernel::Hit& hit) const;
    bool occluded(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t mask) const;
    // Closest hit on triangles of one instance only.
    bool intersect_instance(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t instance,
                            kernel::Hit& hit) const;

    size_t node_count() const { return nodes_.size(); }

private:
    struct Tri {
        kernel::float3 p0, e1, e2;
        uint32_t instance;
        uint32_t prim;
        uint32_t mask; // K_MASK_* of the instance
    };
    struct Node {
        kernel::float3 lo, hi;
        uint32_t first; // first child (interior) or first triangle (leaf)
        uint32_t count; // 0 = interior; children are first, first + 1
    };

    void subdivide(uint32_t node, std::vector<kernel::float3>& centroids, int depth);
    template <bool AnyHit>
    bool traverse(kernel::float3 ro, kernel::float3 rd, float tmax, uint32_t mask, kernel::Hit* hit,
                  uint32_t instance = UINT32_MAX) const;

    std::vector<Tri> tris_;
    std::vector<Node> nodes_;
};

} // namespace helios
