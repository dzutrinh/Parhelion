#pragma once

#include "kernel/types.h"

#include <cstdint>
#include <vector>

namespace parhelion {

// Builds the light tree the kernel samples lights with (kernel/light_tree.h):
// a binary tree over the emitters, split by the surface area orientation
// heuristic of Conty Estevez and Kulla, "Importance Sampling of Many Lights
// with Adaptive Tree Splitting" (HPG 2018). Sun lights go in a separate
// "distant" subtree, the right child of the root, as in Cycles.
//
// Reorders `lights` so each leaf's emitters are consecutive; emitter i is
// lights[i] afterwards. The tree only changes noise, not the image.
struct LightTree {
    std::vector<kernel::KLightTreeNode> nodes;
    std::vector<kernel::KLightTreeEmitter> emitters;
};

LightTree build_light_tree(std::vector<kernel::KLight>& lights);

} // namespace parhelion
