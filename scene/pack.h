#pragma once

#include "kernel/scene_data.h"
#include "scene/scene.h"

#include <vector>

namespace parhelion {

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
// Everything but the kernel arrays: what a device keeps after uploading
// them (a second host copy of the arrays doubled San Miguel's memory).
struct PackedSceneInfo {
    uint32_t env_width = 0;
    uint32_t env_height = 0;
    uint32_t num_light_nodes = 0; // 0: no light tree (light_cdf only)
    bool light_tree_nee = false;  // surfaces pick lights with the tree too (else only media segments)
    float env_select_prob = 0.0f;
    float4 world_sun{0, 0, 1, 0};
    float world_sun_weight = 0.0f;
    float world_map_weight = 1.0f;
    uint32_t world_lamp = 0xFFFFu << 16; // KernelParams::world_lamp (K_LF_* of the world)
    bool has_alpha = false;
    bool has_volumes = false; // some instance has a material with a volume
    // World bounds (lo, hi pairs) of the instances with a volume, for the camera-inside test.
    std::vector<kernel::float4> volume_bounds;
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
    // K_FEAT2_* (kernel/features.h): one set for the whole scene, not per
    // shade class (it changes path state, which every class shares).
    uint32_t features2 = 0;
    // The world's node graph (Scene::world_material), else K_NO_WORLD; then
    // env_pixels is its importance map, baked by bake_world.
    uint32_t world_material = 0xFFFFFFFFu;
    uint32_t world_lightgroup = 0xFFFFFFFFu; // KernelParams::world_lgroup
    uint32_t world_volume = 0xFFFFu; // the world's medium (Scene::world_volume), else K_VOL_EMPTY
    bool use_caustics = false;       // MNEE: caustic casters, receivers and lights (kernel/mnee.h)
    uint32_t bake_instance = 0xFFFFFFFFu; // baking: Scene::bake_target's instance (KernelParams::bake_instance)
    uint32_t linking = 0;            // K_LINK_*: inst_link is filled (light/shadow linking, object AO Distance)
    // Instances with geometry come first; the rest are light frames
    // (M5 step 8: object coordinates of a light's node graph), which are
    // not in the acceleration structure.
    uint32_t num_geometry_instances = 0;
    // Ribbon curves: quads per segment in the CPU intersector (Cycles'
    // Curve Subdivisions; Metal intersects flat curves exactly).
    uint32_t curve_subdivisions = 4;
    // Each shader program in svm (M5 step 9, scene/svm_msl.cpp): its start
    // (KMaterial::svm_offset or vol_svm), the stack slots it uses, and where
    // each of its ops starts (indices into svm).
    struct SvmProgram {
        uint32_t start = 0;
        uint32_t stack = 0;
        std::vector<uint32_t> ops;
    };
    std::vector<SvmProgram> svm_programs;
};

struct PackedScene : kernel::SceneArrays, PackedSceneInfo {
    // Fills the scene fields of kernel params (not camera or sampling).
    void fill_params(kernel::KernelParams& kp) const;
};

// light_tree: NEE picks lights with the light tree (scene/light_tree.cpp)
// rather than by power. Better per sample with many lights, but each
// choice costs far more, so it is off by default.
// cycles_pick (without the tree): pick as Cycles' light distribution does
// with its tree off: emissive triangles by area in one half, the other
// lights and the world uniformly in the other. The expected image is the
// same as picking by power only while every way a light is reached sees
// the same geometry; it is not when a light sits behind an object hidden
// from shadow rays only (Cycles' visibility; the classroom's lamp globes),
// or when samples are clamped, so .blend scenes follow Cycles' choice.
// shading_only: stop once the instances are packed (no lights, light tree,
// world map or majorants): enough to run surface programs on the host
// (scene/displace.cpp).
// The kernel's tables (kernel/lut.h) for host-side evaluation outside a packed scene:
// BSDF tables, the default shutter curve and the working space's colour tables.
std::vector<float> host_lut(WorkingSpace ws);

PackedScene pack_scene(const Scene& scene, bool light_tree = false, bool cycles_pick = false,
                       bool shading_only = false);

// Evaluates the world's node graph (material `world`) at the centre of each
// texel of a w x h equirectangular map (kernel/env.h layout, row 0 = top),
// as Cycles bakes its background importance map: with emission
// visibility. Non-finite or negative values become 0. ps must be packed
// up to its materials, shader bytecode and textures.
std::vector<float3> bake_world(const PackedScene& ps, uint32_t world, const kernel::Camera& cam, uint32_t w,
                                    uint32_t h);

// Volume stage B: fills ps.vol_majorants[mat] and its cells in
// ps.vol_cells (kernel/types.h KVolMajorant) for a medium on `instances`:
// one value for homogeneous media, exact cell bounds for density grids, a
// lattice bound for graphs (as volume_majorant), tightened by the graph's
// values at every voxel of the grids it reads (`graph_grids`, indices into
// ps.grids). Returns the global majorant of sigma_t
// (KMaterial::vol_emission.w).
// The world medium's majorant (a node graph without bounds): its value at the origin, exact when it
// is constant (a varying one is warned about in app/cli.cpp).
float world_volume_majorant(PackedScene& ps, uint32_t mat);
float volume_majorant_grid(PackedScene& ps, uint32_t mat, const std::vector<uint32_t>& instances,
                           const std::vector<int32_t>& graph_grids = {});

// The K_FEAT_* set a packed scene can reach. Conservative: a flag is set
// whenever any material or light could take the code path it guards.
uint32_t scene_features(const PackedScene& ps);
// K_FEAT_* one material can reach (lights and environment not included).
uint32_t material_features(const kernel::KMaterial& m);

} // namespace parhelion
