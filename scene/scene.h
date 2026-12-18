#pragma once

#include "scene/colorspace.h"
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
    std::vector<float4> data; // one per position (curves: per curve key)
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
    std::vector<float3> curve_normals;    // per key, Blender's curve normals (Huang hair's ellipse); empty: none
    bool curve_ribbon = false;            // Cycles' Rounded Ribbons (else 3D curves)
    bool curve_linear = false;            // poly curves: linear segments
    bool is_curves() const { return !curve_first.empty(); }
    // Point clouds (Cycles' PointCloud, spheres): positions are the points,
    // with one radius each; indices are (i, i, i) per point and
    // tri_material its material.
    std::vector<float> point_radius;
    bool is_points() const { return !point_radius.empty(); }
    // Gaussian splats (Cycles' PointCloudType::GSplat; kernel/gsplat.h), per point in
    // Blender's object axes: scale and opacity, rotation (x y z w), radiance base and the
    // number of SH coefficients, the coefficients (quantised as Cycles stores them).
    bool gsplat = false;
    std::vector<float4> gsplat_so, gsplat_rot, gsplat_rad;
    std::vector<std::vector<float4>> gsplat_sh;
    // Node-graph data (blender/parhelion/graphs.py "meshes"; else Blender's
    // automatic texture space from the bounds, Blender axes).
    std::vector<MeshAttribute> attributes;
    std::string render_uv;    // attribute holding the default UV map, if any
    std::string render_color; // attribute holding the default colour attribute
    bool has_texspace = false;
    float3 texspace_location{0, 0, 0};
    float3 texspace_size{1, 1, 1};
    // Deformation motion blur (Cycles' motion steps of ATTR_STD_POSITION and
    // the normals): motion_steps x positions.size() each, step-major, at
    // Cycles' motion times (the centre step is the mesh itself). 0: none.
    uint32_t motion_steps = 0;
    std::vector<float3> motion_positions;
    std::vector<float3> motion_normals;
    // True displacement (scene/displace.h, Cycles' GeometryManager::displace)
    // works on Cycles' vertices, which the weld splits by normal, UV and
    // corner attributes: the vertex each position came from (empty: its
    // own), each triangle's smooth flag (empty: smooth), and whether the
    // normals were per corner (Cycles' ATTR_STD_CORNER_NORMAL; else per
    // vertex, with flat triangles taking the face normal).
    std::vector<uint32_t> source_vertex;
    std::vector<uint8_t> tri_smooth;
    bool corner_normals = false;
    // Curves: motion_steps x curve_keys.size(), step-major (Cycles' motion
    // curve keys, radius in w).
    std::vector<float4> motion_curve_keys;
    // Points: motion_steps x positions.size(), step-major (Cycles' motion
    // position and radius, radius in w).
    std::vector<float4> motion_points;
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
    std::string instancer{}; // the instancing object's name (Cycles' base_parent), empty: none
    // Object Info node values (blender/parhelion/graphs.py "objects").
    float4 color{1, 1, 1, 1};
    float pass_index = 0.0f;
    float random = 0.0f;
    // Passes (K_FEAT2_PASSES): Cryptomatte ids (Cycles' hash of the object's and its top
    // parent's names) and the object's light group (a name; Scene::light_groups gives its index).
    float crypto_object = 0.0f;
    float crypto_asset = 0.0f;
    std::string lightgroup{};
    uint32_t visibility = K_VIS_ALL; // Cycles' ray visibility (kernel/types.h K_VIS_*)
    // Cycles' Shadow Terminator Geometry Offset (Blender's Object property):
    // set from the export (apply_object_settings, Blender's default 0.1);
    // glTF scenes have none (their Cycles references use 0).
    float terminator_geometry = 0.0f;
    float terminator_shading = 0.0f; // Cycles' Shadow Terminator Shading Offset (0 to 1)
    bool holdout = false;            // Cycles' object holdout (Object or collection Holdout)
    // Cycles' object motion blur: object -> world at the motion steps, evenly
    // over the shutter (2^steps + 1 keys, the centre one is xform); empty
    // without motion.
    std::vector<simd_float4x4> motion{};
    // Object and Instancer attribute values (Scene::instance_attribute_names).
    std::vector<float4> attributes{};
    // Light and shadow linking (Cycles' Object receiver_light_set, blocker_shadow_set,
    // light_set_membership, shadow_set_membership; kernel KLink): sets 0 to 63, and as an
    // emitter the sets it lights and whose objects block its light (all ones: not linked).
    uint8_t receiver_set = 0;
    uint8_t blocker_set = 0;
    uint64_t light_membership = ~0ull;
    uint64_t shadow_membership = ~0ull;
    float ao_distance = 0.0f; // Cycles' object AO Distance (Fast GI; 0: the world's)
};

constexpr uint32_t kNoTexture = K_NO_TEXTURE;

// Principled BSDF inputs, Blender names and defaults except where glTF
// defaults differ (noted).
struct Material {
    std::string name;
    float pass_index = 0.0f; // Material Index pass (Blender's material pass_index)
    float crypto_id = 0.0f;  // Cryptomatte: Cycles' hash of the material name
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
    // Cycles' displacement method (Material.displacement_method): bump
    // only, true displacement of the mesh (scene/displace.h), or both. With
    // true displacement, the Displacement output as a program of its own
    // (Cycles' SHADER_TYPE_DISPLACEMENT): it leaves the offset (Blender
    // world space) at stack slot svm_disp_slot; a constant offset has no
    // program and is disp_value.
    enum class Displacement : uint8_t { bump, displace, both };
    Displacement displacement = Displacement::bump;
    std::vector<uint32_t> svm_disp;
    uint32_t svm_disp_slot = 0;
    float3 disp_value{0.0f, 0.0f, 0.0f};
    bool has_true_displacement() const { return displacement != Displacement::bump && (!svm_disp.empty() || simd::any(disp_value != 0.0f)); }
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
    // Cycles' material settings (K_MATF_OPAQUE_SHADOW, K_MATF_NO_BUMP_CORR,
    // K_MATF_VOL_CUBIC; volume_sampling 0: MIS, 1: distance, 2: equiangular).
    bool transparent_shadow = true;
    bool bump_map_correction = true;
    bool volume_cubic = false;
    // Cycles' material Emission Sampling (Material.cycles.emission_sampling); glTF scenes,
    // which carry none, sample every emitter from both sides.
    enum : uint8_t { kEmissionAuto, kEmissionNone, kEmissionFront, kEmissionBack, kEmissionFrontBack };
    uint8_t emission_sampling = kEmissionFrontBack;
    // Principled dispersion (Cycles' Shader::has_dispersion; K_MATF_DISPERSION): some Principled has a
    // Dispersion Scale and a Transmission Weight that may be non-zero. inv_abbe: the first's
    // saturate(scale) / max(Abbe number, 0) when constant.
    bool dispersion = false;
    float inv_abbe = 0.0f;
    // Cycles' SD_HAS_BUMP (BsdfBaseNode::has_bump, has_bump_from_displacement): a BSDF's Normal
    // linked from anything but Geometry, or a Displacement output not set to Displacement Only.
    // A Normal bake takes the shaded normal only then (init_from_bake).
    bool has_bump = false;
    uint8_t volume_sampling = 0;
    bool svm_light = false;    // emission or alpha vary: light samples run the bytecode
    bool svm_alpha = false;    // alpha varies: shadow rays run the bytecode
    bool svm_holdout = false;  // has a Holdout closure (film alpha)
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
    std::string lightgroup; // its light group's name (Scene::light_groups)
    Type type = Type::point;
    float3 position{0, 0, 0};
    float3 direction{0, -1, 0}; // spot: beam axis; sun: direction the light travels; area: emitting side
    float3 intensity{0, 0, 0};  // point/spot: W/sr; sun: W/m^2; area: radiance
    float spot_cos_outer = 0.0f;
    float spot_smooth = 0.0f; // smoothstep width, cosine units
    // A scaled light object (Cycles scene/light.cpp SpotLight::copy_to_kernel):
    // the cone is evaluated in its scaled local frame. spot_k = (|Z| / |X|)^2
    // (1: unscaled); spot_cos_spread = cos of the cone's half angle in world
    // space, which bounds sampling (> 1: spot_cos_outer).
    float spot_k = 1.0f;
    float spot_cos_spread = 2.0f;
    float spot_k_y = 0.0f;       // (|Z| / |Y|)^2 when it differs from spot_k (an elliptical cone), else 0
    float3 spot_axis_x{0, 0, 0}; // with spot_k_y: the light's X axis (unit)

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
    bool shadow = true;         // Cast Shadow
    bool caustics = false;      // Shadow Caustics (Cycles' use_caustics: MNEE, kernel/mnee.h)
    uint32_t excl = 0;          // K_EXCL_*: ray visibility Diffuse, Glossy, Transmission, Volume Scatter off
    uint32_t max_bounces = 1024; // Cycles' light Max Bounces (light sampling only, as Cycles 5.3)
    simd_float4x4 xform = matrix_identity_float4x4; // light object -> world (Object/Normal coordinates)
    int32_t material = -1;      // node graph (Scene::materials), -1: none
    uint64_t light_membership = ~0ull;  // light linking: the light sets it lights (Instance)
    uint64_t shadow_membership = ~0ull; // shadow linking: the sets whose objects block it
};

// Equirectangular radiance, already scaled by strength. Row 0 is the top.
// A light portal (an area light with Cycles' is_portal): where the world is seen from inside.
struct Portal {
    float3 centre{0, 0, 0};
    float3 extent_u{1, 0, 0}, extent_v{0, 1, 0}; // full edge vectors
    float3 dir{0, 0, -1};                        // toward the inside (the light's -Z)
    bool ellipse = false;
};

struct Environment {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float3> pixels;

    bool empty() const { return width == 0 || height == 0; }
    static Environment constant(float3 color);
};

// A camera's projection beyond a perspective field of view, and its
// clipping, as Cycles' kernel takes them (kernel/camera.h); the add-on's
// exporter computes these from Blender's settings as Cycles' camera sync
// does (blender/parhelion/export.py camera_record).
// Camera motion blur (kernel/types.h Camera::motion_*, shutter): the camera at
// shutter open and close relative to the frame's, in its own axes.
struct CameraMotion {
    bool on = false;                 // motion blur: a shutter time per path
    float4 q_pre{0, 0, 0, 1}, q_post{0, 0, 0, 1}; // rotations (quaternions x, y, z, w)
    float4 t_pre{0, 0, 0, 1}, t_post{0, 0, 0, 1}; // translations; w: the field of view's scale
    bool rolling = false;            // rolling shutter, rows from the top
    float rolling_duration = 0.0f;
    std::vector<float> shutter_curve; // Cycles' shutter curve over the shutter; empty: flat
    // The camera's Steps past one (Cycles' 2^steps + 1 camera transforms): each step's rotation
    // and translation | scale (q, t as q_pre, t_pre) from shutter open to close; else empty.
    std::vector<float4> steps;
};

struct Projection {
    uint32_t type = 0;            // K_PANO_* or K_CAM_ORTHO; 0: perspective
    float fov = 0.0f;             // fisheye field of view (radians)
    float lens = 0.0f;            // fisheye lens (mm)
    float k0 = 0.0f;              // lens polynomial k0
    float4 range{0, 0, 0, 0};     // equirectangular or central cylindrical range, or polynomial k1..k4
    float sensor_w = 36.0f, sensor_h = 24.0f; // mm, after the sensor fit
    float ortho_height = 0.0f;    // K_CAM_ORTHO: the view's height in scene units (the width follows the aspect)
    float clip_start = 0.0f;      // distance to the near clip plane (negative: behind, an orthographic view)
    float clip_end = 0.0f;        // to the far one; 0: none
    float pixel_aspect = 1.0f;    // a pixel's width over its height (Cycles' viewplane)
    float4 window{0, 0, 0, 0};    // the image window (kernel Camera::window); all 0: the type's own
    float4 stereo{0, 0, 0, 0};    // spherical stereo (kernel Camera::stereo)
    CameraMotion motion;
};

struct SceneCamera {
    simd_float4x4 xform; // camera -> world; looks down -Z, +Y up
    float yfov = 0.7f;   // radians
    Projection pano;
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
    std::string world_lightgroup;          // the world's light group name
    std::vector<std::string> light_groups; // the view layer's light groups (the render's; passes)
    int32_t world_volume = -1; // the world's medium: a volume-only material (Cycles' background volume_shader)
    // The world as Cycles' background light (blender/light.cpp:137-142):
    // light samples at deeper bounces get nothing; Cast Shadow off means
    // its shadow rays test nothing.
    uint32_t world_max_bounces = 1024;
    bool world_cast_shadow = true;
    // The working colour space (scene/colorspace.h): the scene's colours are in it.
    WorkingSpace working_space = WorkingSpace::Rec709;
    bool world_mis = true; // world.cycles.sampling_method != NONE: the world is sampled as a light
    bool world_sun_guiding = false; // one Sky Texture sun: sampled as a cone too (world_sun)
    float4 world_sun{0, 0, 1, 0};   // its direction and half angle
    std::vector<Portal> portals;    // light portals
    bool world_caustics = false; // World > Shadow Caustics (Cycles' background light use_caustics)
    bool world_visible_camera = true; // world.cycles_visibility.camera (Cycles' SHADER_EXCLUDE_CAMERA)
    uint32_t world_excl = 0;          // K_EXCL_*: its other ray types off (SHADER_EXCLUDE_*)
    std::vector<Grid> grids;
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::vector<Material> materials;
    std::vector<Image> images;
    std::vector<Texture> textures;
    // Attribute names node graphs read; attribute id = index + 1 (0 is the
    // default UV map, K_ATTR_UV).
    std::vector<std::string> attribute_names;
    // Object and Instancer attributes the graphs read ("object:NAME", "instancer:NAME"),
    // in column order (svm_object_attribute_column), and the ones the export gave
    // values for (Instance::attributes, same order as instance_attribute_names).
    std::vector<std::string> object_attribute_names;
    std::vector<std::string> instance_attribute_names;
    std::vector<Light> lights;
    // Vector pass (Cycles' MOTION_PASS: the pass on, motion blur off): instance motion keys,
    // mesh motion steps and the camera's pre/post are the frame before and after (3 steps), kept
    // for the pass, not blurred.
    bool motion_pass = false;
    // Baking (Cycles' bake; app/bake.h): the target instance (its first, as Cycles bakes one
    // object) and its texels, 2 float4 per film pixel (kernel KernelScene::bake_px). -1: a render.
    int32_t bake_target = -1;
    std::vector<float4> bake_px;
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
    Projection pano; // the scene camera's projection when panoramic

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
