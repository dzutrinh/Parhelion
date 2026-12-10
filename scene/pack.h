#pragma once

#include "kernel/scene_data.h"
#include "scene/scene.h"

#include <vector>

namespace helios {

// The scene in the exact layout the kernel reads (kernel/scene_data.h).
// Both devices upload these arrays as they are.
namespace kernel {
// One std::vector per kernel array (K_SCENE_ARRAYS in kernel/scene_data.h).
struct SceneArrays {
#define K_DECLARE_VECTOR(T, name) std::vector<T> name;
    K_SCENE_ARRAYS(K_DECLARE_VECTOR)
#undef K_DECLARE_VECTOR
};
} // namespace kernel

// The scene in the exact layout the kernel reads (kernel/scene_data.h).
// Both devices upload these arrays as they are.
struct PackedScene : kernel::SceneArrays {
    uint32_t env_width = 0;
    uint32_t env_height = 0;
    uint32_t num_light_nodes = 0; // 0: the light tree is off (light_cdf)
    float env_select_prob = 0.0f;
    bool has_alpha = false;
    bool has_volumes = false; // some instance has a material with a volume
    // K_FEAT_* the kernel needs for this scene (kernel/features.h).
    uint32_t features = 0;
    // Distinct material feature sets (KMaterial::shade_class < this).
    uint32_t num_shade_classes = 0;
    std::vector<uint32_t> shade_class_features; // K_FEAT_* of each class
    // K_FEAT_* path_shade needs whatever material was hit: environment,
    // punctual lights, and what evaluating an emissive triangle sampled as
    // a light can reach. A class's shade pipeline uses its own features
    // plus these.
    uint32_t light_features = 0;

    // Fills the scene fields of kernel params (not camera or sampling).
    void fill_params(kernel::KernelParams& kp) const;
};

// light_tree: NEE picks lights with the light tree (scene/light_tree.cpp)
// rather than by power. Better per sample with many lights, but each
// choice costs far more, so it is off by default.
PackedScene pack_scene(const Scene& scene, bool light_tree = false);

// The K_FEAT_* set a packed scene can reach. Conservative: a flag is set
// whenever any material or light could take the code path it guards.
uint32_t scene_features(const PackedScene& ps);
// K_FEAT_* one material can reach (lights and environment not included).
uint32_t material_features(const kernel::KMaterial& m);

} // namespace helios
