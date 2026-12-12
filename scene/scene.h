#pragma once

#include "kernel/types.h"

#include <simd/simd.h>

#include <cstdint>
#include <optional>
#include <string>
#include <map>
#include <vector>

namespace parhelion {

using kernel::float3;
using kernel::float4;

inline float3 v3(float x, float y, float z) { return float3{x, y, z}; }

using kernel::float2;

// A per-vertex mesh attribute for node graphs, Blender's values (vectors in
// Blender axes, UVs with v up, colours linear). type is K_ATTR_FLOAT ...
// K_ATTR_RGBA (kernel/svm/types.h).
struct MeshAttribute {
    std::string name;
    uint32_t type = 0;
    std::vector<float4> data; // one per position
};

struct Mesh {
    std::string name;
    std::vector<float3> positions;
    std::vector<float3> normals;  // empty, or one per position
    std::vector<float2> uvs;      // empty, or one per position (glTF: v down)
    std::vector<float4> tangents; // empty, or one per position (w = sign)
    std::vector<uint32_t> indices;      // 3 per triangle
    std::vector<uint32_t> tri_material; // one per triangle, index into Scene::materials
    // Curves (M6 step 5): a hair mesh has curves and no triangles. Keys in
    // object space with w = radius; curve c has keys curve_first[c] up to
    // the next curve's first (or the end).
    std::vector<float4> curve_keys;
    std::vector<uint32_t> curve_first;
    std::vector<uint32_t> curve_material; // per curve, index into Scene::materials
    std::vector<float> curve_random;      // per curve (Curves Info Random); empty: 0
    bool curve_ribbon = false;            // Cycles' Rounded Ribbons (else 3D curves)
    bool curve_linear = false;            // poly curves: linear segments
    bool is_curves() const { return !curve_first.empty(); }
    // Node-graph data (tools/export_scene.py "meshes"; else Blender's
    // automatic texture space from the bounds, Blender axes).
    std::vector<MeshAttribute> attributes;
    std::string render_uv;    // attribute holding the default UV map, if any
    std::string render_color; // attribute holding the default colour attribute
    bool has_texspace = false;
    float3 texspace_location{0, 0, 0};
    float3 texspace_size{1, 1, 1};
};

// RGBA image, row 0 = top, values as stored (no colour conversion): 8-bit
// in rgba, or float (node-graph images from EXR files) in rgba_f.
struct Image {
    std::string name;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> rgba; // r in the low byte
    std::vector<float4> rgba_f;
    bool is_float() const { return !rgba_f.empty(); }
};

enum class Wrap : uint8_t { repeat, clamp, mirror };

struct Texture {
    uint32_t image = 0;
    Wrap wrap_s = Wrap::repeat;
    Wrap wrap_t = Wrap::repeat;
};

enum class AlphaMode : uint8_t { opaque, mask, blend };

struct Instance {
    simd_float4x4 xform; // object -> world
    uint32_t mesh;
    std::string name; // glTF node (Blender object) name
    // Object Info node values (tools/export_scene.py "objects").
    float4 color{1, 1, 1, 1};
    float pass_index = 0.0f;
    float random = 0.0f;
};

constexpr uint32_t kNoTexture = K_NO_TEXTURE;

// Principled BSDF inputs, Blender names and defaults except where glTF
// defaults differ (noted).
struct Material {
    std::string name;
    float3 base_color{0.8f, 0.8f, 0.8f};
    float alpha = 1.0f;
    float metallic = 0.0f;
    float roughness = 0.5f;
    float ior = 1.5f;
    float specular_ior_level = 0.5f;
    float3 specular_tint{1.0f, 1.0f, 1.0f};
    float transmission = 0.0f;
    float coat_weight = 0.0f;
    float coat_roughness = 0.03f;
    float coat_ior = 1.5f;
    float3 coat_tint{1.0f, 1.0f, 1.0f};
    float sheen_weight = 0.0f;
    float sheen_roughness = 0.5f;
    float3 sheen_tint{1.0f, 1.0f, 1.0f};
    float thin_film_thickness = 0.0f; // nm
    float thin_film_ior = 1.33f;
    float anisotropic = 0.0f;
    float anisotropic_rotation = 0.0f; // turns
    // Car-paint flakes (PARHELION extension; see KMaterial).
    float flake_scale = 0.0f;
    float flake_density = 0.5f;
    float flake_spread = 0.3f;
    float flake_roughness = 0.2f;
    float3 flake_color{0.9f, 0.9f, 0.9f};
    // Random-walk subsurface (Blender's Principled defaults).
    float subsurface_weight = 0.0f;
    float3 subsurface_radius{1.0f, 0.2f, 0.1f};
    float subsurface_scale = 0.05f;
    float subsurface_anisotropy = 0.0f;
    float subsurface_ior = 1.4f;  // Random Walk (Skin) only
    bool subsurface_skin = false; // Random Walk (Skin) instead of Random Walk
    bool subsurface_burley = false; // Christensen-Burley instead (node graphs only)
    bool subsurface_legacy = false; // Random Walk (Legacy) instead (node graphs only)
    // Principled Volume inside the (closed) mesh (kernel/volume.h).
    bool has_volume = false;
    bool volume_only = false; // no surface shader: only the boundary of the medium
    float3 volume_color{0.5f, 0.5f, 0.5f};
    float volume_density = 1.0f;
    float3 volume_absorption_color{0.0f, 0.0f, 0.0f};
    float volume_anisotropy = 0.0f;
    float3 volume_emission{0.0f, 0.0f, 0.0f}; // colour * strength
    int32_t volume_grid = -1;                  // index into Scene::grids: density multiplier
    // The medium as a node graph (M5 step 7, kernel/svm/volume.h): its
    // bytecode, and the grids its Attribute nodes and Principled Volume
    // attributes read, by name (index into Scene::grids).
    std::vector<uint32_t> svm_volume;
    std::vector<uint32_t> svm_volume_ops; // op starts in svm_volume, counted from its first op word
    uint32_t svm_volume_stack = 0;        // stack slots svm_volume uses
    uint32_t svm_volume_features = 0; // K_FEAT_SVM_* of svm_volume
    bool svm_volume_varying = true;   // some closure input is not constant (else the medium is homogeneous)
    std::map<std::string, int32_t> volume_grids;
    float3 emission{0.0f, 0.0f, 0.0f}; // radiance: colour * strength
    AlphaMode alpha_mode = AlphaMode::opaque;
    float alpha_cutoff = 0.5f;
    float normal_scale = 1.0f;
    // Cycles distribution: Multiscatter GGX (Blender's default, and what its
    // glTF importer creates) or plain GGX.
    bool multiscatter = true;
    // Shade through the kernel's closure list instead of the fixed
    // Principled lobes (--closure-list; a test of the list).
    bool closure_list = false;
    uint32_t tex_base_color = kNoTexture; // indices into Scene::textures
    uint32_t tex_metal_rough = kNoTexture;
    uint32_t tex_normal = kNoTexture;
    uint32_t tex_emission = kNoTexture;
    // Shader bytecode from the node graph (scene/svm_compiler.h); when set
    // the fields above only bound what it can produce (features, lights).
    std::vector<uint32_t> svm;
    // Where each op of svm starts, counted from its first op word (after the
    // constants), and the stack slots it uses: for generated code (M5 step 9,
    // scene/svm_msl.cpp).
    std::vector<uint32_t> svm_ops;
    uint32_t svm_stack = 0;
    uint32_t svm_features = 0; // K_FEAT_SVM_* node groups the bytecode uses
    uint32_t svm_features2 = 0; // K_FEAT2_* the bytecode needs
    bool svm_light = false;    // emission or alpha vary: light samples run the bytecode
    bool svm_alpha = false;    // alpha varies: shadow rays run the bytecode
    bool svm_closure = false;  // the bytecode is a closure tree (K_MATF_SVM_CLOSURE)
    // Principled extras (M5 step 4; graphs only).
    float diffuse_roughness = 0.0f; // Oren-Nayar diffuse when >= 1e-5
    bool thin_wall = false;         // Thin Walled: thin glass and thin subsurface

    bool can_be_transparent() const;
    // Thin Walled with transmission: shadow rays may cross it (Cycles 5.3).
    bool has_thin_glass() const { return thin_wall && transmission > 1e-5f && !volume_only; }
};

// Punctual light in kernel units (see KLight in kernel/types.h).
struct Light {
    enum class Type : uint8_t { point, spot, sun, area };
    Type type = Type::point;
    float3 position{0, 0, 0};
    float3 direction{0, -1, 0}; // spot: beam axis; sun: direction the light travels; area: emitting side
    float3 intensity{0, 0, 0};  // point/spot: W/sr; sun: W/m^2; area: radiance
    float spot_cos_outer = 0.0f;
    float spot_smooth = 0.0f; // smoothstep width, cosine units

    // Lights from the manifest (graphs.light_objects, M5 step 8); glTF
    // lights leave these at their defaults (no frame).
    bool from_manifest = false;
    float radius = 0.0f;        // point/spot
    bool sphere = true;         // point/spot: sphere (false: Soft Falloff, a disk facing the point)
    float half_angle = 0.0f;    // sun: half its angular diameter
    float3 axis_u{1, 0, 0};     // area: unit axes in the plane, cross(u, v) = direction
    float3 axis_v{0, 0, 1};
    float size_u = 0.0f;        // area: full extents along axis_u, axis_v
    float size_v = 0.0f;
    bool ellipse = false;       // area: disk or ellipse
    float spread = float(M_PI); // area: full spread angle
    bool camera = true;         // seen by camera rays
    bool mis = true;            // hit by other rays (Cycles: Multiple Importance)
    simd_float4x4 xform = matrix_identity_float4x4; // light object -> world (Object/Normal coordinates)
    int32_t material = -1;      // node graph (Scene::materials), -1: none
};

// Equirectangular radiance, already scaled by strength. Row 0 is the top.
struct Environment {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float3> pixels;

    bool empty() const { return width == 0 || height == 0; }
    static Environment constant(float3 color);
};

struct SceneCamera {
    simd_float4x4 xform; // camera -> world; looks down -Z, +Y up
    float yfov = 0.7f;   // radians
};

struct Bounds {
    float3 lo{1e30f, 1e30f, 1e30f};
    float3 hi{-1e30f, -1e30f, -1e30f};
    bool valid() const { return lo.x <= hi.x; }
    float3 center() const { return (lo + hi) * 0.5f; }
    float radius() const { return simd::length(hi - lo) * 0.5f; }
};

// Dense scalar grid: value (x, y, z) at index coordinates (x, y, z),
// trilinear between them, zero outside.
struct Grid {
    uint32_t dims[3] = {0, 0, 0};
    simd_float4x4 world_to_index;
    std::vector<float> values; // x fastest
};

struct Scene {
    // The world's node graph, compiled as a material (index into
    // materials; never on a mesh), or -1. Then `environment` only sets the
    // size of the importance map bake_world fills (scene/pack.h).
    int32_t world_material = -1;
    std::vector<Grid> grids;
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::vector<Material> materials;
    std::vector<Image> images;
    std::vector<Texture> textures;
    // Attribute names node graphs read; attribute id = index + 1 (0 is the
    // default UV map, K_ATTR_UV).
    std::vector<std::string> attribute_names;
    std::vector<Light> lights;
    Environment environment;
    std::optional<SceneCamera> camera;

    Bounds world_bounds() const;
    size_t triangle_count() const; // over instances
};

// Orbit camera; produces the kernel camera for a given aspect ratio.
struct OrbitCamera {
    float3 target{0.0f, 1.0f, 0.0f};
    float yaw = 0.35f;    // radians, about +Y
    float pitch = 0.18f;  // radians, above the horizon
    float distance = 9.0f;
    float fov_y = 0.70f;  // radians
    // The view's up hint: +Y, or a rolled scene camera's own up (for_scene),
    // which the image keeps until the view is orbited.
    float3 up{0.0f, 1.0f, 0.0f};

    // Places the camera at `origin` looking along `forward` (no roll), with
    // the orbit pivot `pivot_distance` ahead.
    static OrbitCamera look(float3 origin, float3 forward, float pivot_distance, float fov_y);
    // From the scene's camera if it has one, else framing its bounds.
    static OrbitCamera for_scene(const Scene& scene);
    // From a camera -> world matrix (SceneCamera::xform); the orbit pivot at
    // the depth of the centre of `bounds` (the scene's world bounds).
    static OrbitCamera from_xform(const simd_float4x4& m, float yfov, const Bounds& bounds);

    void orbit(float dyaw, float dpitch);
    void dolly(float factor);
    float3 origin() const;
    kernel::Camera to_kernel(uint32_t width, uint32_t height) const;
};

// Built-in scene when no file is given: spheres on a ground plane, a sky,
// one emissive sphere, one mirror sphere. All triangle meshes.
Scene make_demo_scene();

// Triangle-mesh helpers.
Mesh make_uv_sphere(float radius, uint32_t segments, uint32_t rings, uint32_t material);
Mesh make_quad(float half_x, float half_z, uint32_t material); // in XZ, normal +Y

simd_float4x4 translation(float3 t);
simd_float4x4 scaling(float3 s);

} // namespace parhelion
