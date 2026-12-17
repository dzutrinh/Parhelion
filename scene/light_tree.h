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
//
// Light linking (Cycles' light_tree_specialize_nodes_flatten): `sets` gives
// each light's receiver light sets (bit = set; empty: all lights light every
// set) and `receivers` the sets receivers use. Each such set gets a tree of
// its own over its lights, appended to `nodes`: subtrees whose lights all
// light the set are shared with the whole tree, nodes with one child of the
// set are dropped (their bit trail bit skipped, K_LTREE_SKIP_SHIFT), and
// leaves span their first to last light of the set. set_roots: 64 roots
// (0, the whole tree, for unused sets), empty without `receivers`.
struct LightTree {
    std::vector<kernel::KLightTreeNode> nodes;
    std::vector<kernel::KLightTreeEmitter> emitters;
    std::vector<uint32_t> set_roots;
};

LightTree build_light_tree(std::vector<kernel::KLight>& lights, const std::vector<uint64_t>& sets = {},
                           uint64_t receivers = 0);

} // namespace parhelion
