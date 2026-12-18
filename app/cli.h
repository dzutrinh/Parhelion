#pragma once

// Scene and render options shared by parhelion and parhelion-view.
//
//   [scene.glb|scene.gltf]   glTF scene (default: built-in demo scene)
//   --manifest file.json     reference manifest (tests/scenes/*.json):
//                            scene, resolution, samples, bounces, world
//   --hdri file.exr          equirectangular environment
//   --hdri-strength x        environment multiplier (default 1)
//   --world r,g,b            constant world colour (replaces the environment)
//   --camera-view NAME       a stereo or multi-view render's view (a .blend's "left", "right", ...)
//   --width N --height N --spp N --bounces N --seed N --sampler sobol|pcg
//   --resolution-percentage P  scale the resolution as Blender does (W * P / 100);
//                            the tests render the references at 50 (make_reference_scenes.py)
//   --aperture R --focus-distance D --blades N --blade-rotation DEG --aperture-ratio X
//   --view agx|standard|filmic  display view for the window and PNGs (default
//                            agx, as in Blender, or the scene's; filmic: Hejl and
//                            Burgess-Dawson's curve, as Tungsten's; EXR output is always linear)
//   --exposure x             linear multiplier before the view transform
//   --filter box|gaussian|blackman-harris, --filter-width px   pixel filter (Cycles'; default 1 px box)
//   --agx-lut file.cube      AgX LUT (default: from the installed Blender)
//   --distribution ggx|multiggx  microfacet model for every material (default:
//                            the manifest's per-material value, else multiggx)
//   --light-tree, --no-light-tree  choose NEE lights with the light tree or not
//                            (default: the manifest's use_light_tree, as Cycles; by power
//                            without one; see scene/pack.h)
//   --materials auto|graph|gltf|compare
//                            where materials come from when the manifest has
//                            node graphs (scene/graph.h): auto (default) uses
//                            a material's graph when the fixed Principled path
//                            can render it, else glTF and the manifest; graph
//                            fails on any other graph; compare keeps glTF and
//                            prints how each graph material differs
//   --closure-list           shade every material through the kernel's
//                            closure list instead of the fixed Principled
//                            lobes (a test of the list; slower)
//   --denoiser NAME          denoise the final frame: oidn[:path], metalfx,
//                            plugin:lib.dylib or cmd:"command" (film/denoise.h);
//                            adds the passes it needs
//   --denoise-quality Q      high (default), balanced or fast (Cycles' Quality)
//   --denoise-prefilter P    accurate (default), fast or none (Cycles' Prefilter)
//   --denoise-guides G       albedo_normal (default), albedo or color
//                            (Cycles' Passes: the guiding passes used)
//
//   scene.blend              export the .blend through headless Blender and
//                            render it (app/blend.h); also --manifest x.blend
//   --reexport               export a .blend again even if the cache is current
//
// Later options override the manifest.

#include "device/device.h"
#include "film/denoise.h"
#include "film/view.h"
#include "scene/graph.h"
#include "scene/scene.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace parhelion {

struct BlendMeshCache; // scene/blend_data.h

struct CliOptions {
    WorkingSpace working_space = WorkingSpace::Rec709; // the manifest's "working_space"
    std::string world_lightgroup; // --world-lightgroup: the world's light group (passes)
    std::string scene_path;
    std::string camera_view; // --camera-view: the camera record's view of that name (stereo eyes)
    // Notes for the user that load_cli_scene adds (materials it could not
    // compile and rendered with their viewport colours), when set: the
    // server's load reply carries them to the add-on.
    std::vector<std::string>* load_notes = nullptr;
    std::string manifest_path;
    // Geometry from the Blender exporter (scene/blend_data.h), when the
    // manifest has "blend_data" instead of "gltf"; its directory.
    json::Value blend_data;
    std::string blend_data_dir;
    // Meshes kept between loads (the render server's "edit", app/serve.cpp); not owned.
    BlendMeshCache* blend_mesh_cache = nullptr;
    std::string hdri_path;
    float hdri_strength = 1.0f;
    std::optional<float3> world_color;
    RenderSettings render;
    uint32_t spp = 256;
    uint32_t samples_total = 0; // Sample Subset: the full render's samples (manifest samples_total); 0: spp
    uint32_t resolution_percentage = 100;
    bool light_tree = false;              // resolved: the flag, else the manifest's use_light_tree
    std::optional<bool> light_tree_flag;  // --light-tree / --no-light-tree
    // Cycles' Simplify > Texture Limit (pixels; 0 = none) and Texture
    // Resolution: images are scaled down when the scene loads.
    uint32_t texture_limit = 0;
    float texture_resolution = 1.0f;
    // The scene's Cycles has its light tree off (manifest "use_light_tree"):
    // NEE picks lights as Cycles' light distribution does (pack_scene).
    bool cycles_distribution = false;
    std::string denoiser; // empty: none
    DenoiseSettings denoise;
    View view = View::agx;
    float exposure = 1.0f;
    std::string agx_lut;
    std::string view_lut;               // View::lut: Blender's baked view LUT (manifest "view_lut")
    float view_lut_lo = 0.0f, view_lut_hi = 1.0f;
    // Per-material distribution from a manifest (name -> multiscatter), and
    // an override for every material (--distribution ggx|multiggx).
    std::map<std::string, bool> material_multiscatter;
    // Principled inputs glTF cannot carry exactly (IOR without transmission,
    // Specular IOR Level above 0.5, coat IOR and tint), from a manifest's
    // material_records, applied by material name.
    struct MaterialInputs {
        std::optional<float> ior, specular_ior_level, coat_ior, coat_roughness;
        std::optional<float3> specular_tint, coat_tint;
        std::optional<float> thin_film_thickness, thin_film_ior, anisotropic, anisotropic_rotation;
        std::optional<float> sheen_weight, sheen_roughness;
        std::optional<float3> sheen_tint;
        // "parhelion_flakes": {scale, density, spread, roughness, color}
        std::optional<float> flake_scale, flake_density, flake_spread, flake_roughness;
        std::optional<float3> flake_color;
        // Pigment under the flakes (the Principled inputs are linked through
        // the flake mask in Blender, so glTF cannot carry them).
        std::optional<float3> base_color;
        std::optional<float> metallic, roughness;
        std::optional<float> subsurface_weight, subsurface_scale, subsurface_anisotropy, subsurface_ior;
        std::optional<float3> subsurface_radius;
        std::optional<bool> subsurface_skin; // record "subsurface_method"
        std::optional<std::string> emission_sampling; // record "cycles_emission_sampling" (Cycles' enum name)
        // "parhelion_volume": Principled Volume inside the mesh (scene.h).
        struct Volume {
            bool only = false; // no surface shader
            float3 color{0.5f, 0.5f, 0.5f};
            float density = 1.0f;
            float3 absorption_color{0.0f, 0.0f, 0.0f};
            float anisotropy = 0.0f;
            float3 emission{0.0f, 0.0f, 0.0f};
            // Density grid: raw little-endian float32, x fastest.
            std::string grid_path;
            uint32_t grid_dims[3] = {0, 0, 0};
            float world_to_index[16] = {}; // row-major
            // Named grids for a volume node graph (M5 step 7): parhelion_volume
            // "grids" {name: {file, dims, world_to_index}}, same layout.
            struct NamedGrid {
                std::string name, path;
                uint32_t dims[3] = {0, 0, 0};
                float world_to_index[16] = {};
            };
            std::vector<NamedGrid> grids;
        };
        std::optional<Volume> volume;
    };
    std::map<std::string, MaterialInputs> material_inputs;
    // A volume's own material name -> the material whose graph it renders with (the exporter's
    // per-object names for shared and instanced volumes and Cycles' default volume shader).
    std::map<std::string, std::string> material_graph_of;
    // Node graphs from the manifest's "graphs" section, and how to use them.
    SceneGraphs graphs;
    enum class MaterialSource { automatic, graph, svm, gltf, compare };
    MaterialSource material_source = MaterialSource::automatic;
    bool closure_list = false;
    std::optional<bool> multiscatter;

    // Baking (Cycles' BlenderSession::bake; the add-on's engine bake): the texels' file
    // (Blender's BakePixel per film pixel, 8 float32: u, v, triangle bits, seed bits, du/dx,
    // du/dy, dv/dx, dv/dy; --bake-size wide and high), the target object, Blender's bake type
    // and pass filter (kBakeFilter*), View From Active Camera, vertex colours (seeds).
    std::string bake_file, bake_object, bake_type;
    uint32_t bake_filter = 0xFFFFFFFFu;
    bool bake_camera = false, bake_seed = false;

    // Unrecognised arguments, in order, for the caller to handle.
    std::vector<std::string> rest;
};

// Returns false and prints to stderr on a malformed option.
bool parse_cli(int argc, char** argv, CliOptions& opts);

// Builds the scene the options describe. Prints warnings to stderr.
bool load_cli_scene(const CliOptions& opts, Scene& scene);
// K_PASS_ALPHA if the loaded scene needs the film's alpha (Cycles' combined
// alpha): Film > Transparent, or a holdout (object or Holdout closure),
// whose transparency Cycles writes either way. Else 0.
uint32_t alpha_passes(const CliOptions& opts, const Scene& scene);

// The view transform the options ask for. If the AgX LUT cannot be found,
// warns and falls back to Standard.
ViewTransform make_view(const CliOptions& opts);

} // namespace parhelion
