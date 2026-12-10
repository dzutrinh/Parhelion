#pragma once

// Scene and render options shared by helios and helios-view.
//
//   [scene.glb|scene.gltf]   glTF scene (default: built-in demo scene)
//   --manifest file.json     reference manifest (tests/scenes/*.json):
//                            scene, resolution, samples, bounces, world
//   --hdri file.exr          equirectangular environment
//   --hdri-strength x        environment multiplier (default 1)
//   --world r,g,b            constant world colour (replaces the environment)
//   --width N --height N --spp N --bounces N --seed N
//   --view agx|standard      display view for the window and PNGs (default
//                            agx, as in Blender; EXR output is always linear)
//   --exposure x             linear multiplier before the view transform
//   --agx-lut file.cube      AgX LUT (default: from the installed Blender)
//   --distribution ggx|multiggx  microfacet model for every material (default:
//                            the manifest's per-material value, else multiggx)
//   --light-tree             choose NEE lights with the light tree (default:
//                            by power; see scene/pack.h)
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
//
// Later options override the manifest.

#include "device/device.h"
#include "film/view.h"
#include "scene/graph.h"
#include "scene/scene.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace helios {

struct CliOptions {
    std::string scene_path;
    std::string manifest_path;
    std::string hdri_path;
    float hdri_strength = 1.0f;
    std::optional<float3> world_color;
    RenderSettings render;
    uint32_t spp = 256;
    bool light_tree = false;
    std::string denoiser; // empty: none
    View view = View::agx;
    float exposure = 1.0f;
    std::string agx_lut;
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
        // "helios_flakes": {scale, density, spread, roughness, color}
        std::optional<float> flake_scale, flake_density, flake_spread, flake_roughness;
        std::optional<float3> flake_color;
        // Pigment under the flakes (the Principled inputs are linked through
        // the flake mask in Blender, so glTF cannot carry them).
        std::optional<float3> base_color;
        std::optional<float> metallic, roughness;
        std::optional<float> subsurface_weight, subsurface_scale, subsurface_anisotropy, subsurface_ior;
        std::optional<float3> subsurface_radius;
        std::optional<bool> subsurface_skin; // record "subsurface_method"
        // "helios_volume": Principled Volume inside the mesh (scene.h).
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
        };
        std::optional<Volume> volume;
    };
    std::map<std::string, MaterialInputs> material_inputs;
    // Node graphs from the manifest's "graphs" section, and how to use them.
    SceneGraphs graphs;
    enum class MaterialSource { automatic, graph, svm, gltf, compare };
    MaterialSource material_source = MaterialSource::automatic;
    bool closure_list = false;
    std::optional<bool> multiscatter;

    // Unrecognised arguments, in order, for the caller to handle.
    std::vector<std::string> rest;
};

// Returns false and prints to stderr on a malformed option.
bool parse_cli(int argc, char** argv, CliOptions& opts);

// Builds the scene the options describe. Prints warnings to stderr.
bool load_cli_scene(const CliOptions& opts, Scene& scene);

// The view transform the options ask for. If the AgX LUT cannot be found,
// warns and falls back to Standard.
ViewTransform make_view(const CliOptions& opts);

} // namespace helios
