#pragma once

// Shader node graphs exported from Blender (tools/export_scene.py; format in
// docs/PLAN.md 3.10). M5 step 1: graphs are parsed, and a graph that is a
// Principled BSDF with the textures the fixed path supports becomes a
// Material (principled_from_graph). Other graphs wait for the interpreter.

#include "scene/json.h"
#include "scene/scene.h"

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace parhelion {

struct ShaderNode {
    int id = -1;
    std::string type; // Blender bl_idname, e.g. ShaderNodeBsdfPrincipled
    std::string name;
    json::Value props;   // node properties (object)
    json::Value inputs;  // socket identifier -> value (object)
    json::Value outputs; // Value, RGB and Normal nodes only (object)
};

struct ShaderLink {
    int from = -1;
    std::string from_socket;
    int to = -1;
    std::string to_socket;
};

struct ShaderGraph {
    std::vector<ShaderNode> nodes;
    std::vector<ShaderLink> links;
    int output = -1;
    // AOV Output nodes (ShaderNodeOutputAOV), which Cycles runs after the shader (graph "aovs").
    std::vector<int> aov_outputs;
    // The material's Displacement method (Blender's Material.displacement_method):
    // BUMP (Bump Only, Blender's default), DISPLACEMENT or BOTH.
    std::string displacement_method = "BUMP";
    // The material's Cycles settings (Blender's Material.use_transparent_shadow and
    // material.cycles): Transparent Shadows, Bump Map Correction, Volume
    // Interpolation (LINEAR, CUBIC) and Volume Sampling (DISTANCE, EQUIANGULAR,
    // MULTIPLE_IMPORTANCE).
    bool transparent_shadow = true;
    bool bump_map_correction = true;
    std::string volume_interpolation = "LINEAR";
    std::string volume_sampling = "MULTIPLE_IMPORTANCE";
    std::string emission_sampling = "AUTO"; // material.cycles.emission_sampling
    // What the exporter's node inlining reported (Blender's inline_shader_node_tree
    // errors and warnings, which Cycles shows in the node editor).
    std::vector<std::string> notes;

    const ShaderNode* node(int id) const;
    // The link into (node, socket), or null when the input is unlinked.
    const ShaderLink* link_to(int node, std::string_view socket) const;
};

// Throws std::runtime_error on a malformed graph (bad ids, dangling links).
ShaderGraph parse_graph(const json::Value& g);

// The graphs of a manifest's "graphs" section, by material name.
struct SceneGraphs {
    std::map<std::string, ShaderGraph> materials;
    std::map<std::string, float> pass_index; // per material (Object Info)
    // Geometry data the graphs read (tools/export_scene.py): "meshes" (by
    // glTF mesh name: attribute names, default UV and colour attribute,
    // texture space) and "objects" (by glTF node name: colour, pass
    // index, random number, world matrix). Null when absent.
    json::Value meshes;
    json::Value objects;
    json::Value scene_time; // {"frame", "seconds"} (Scene Time node); null when absent
    json::Value view_layer_attributes; // {name: [r, g, b, a]} (Attribute node, View Layer); null when absent
    // The world's node graph (world.use_nodes), else empty (M5 step 7).
    std::vector<ShaderGraph> world;
    json::Value world_cycles; // the world's Cycles settings (max_bounces, use_shadows, ...); null when absent
    json::Value world_visibility; // world.cycles_visibility (camera, diffuse, glossy, transmission, scatter)
    // Light objects (M5 step 8, tools/export_scene.py light_objects): when
    // present they replace the glTF lights. Node graphs by light data name.
    json::Value light_objects;
    std::map<std::string, ShaderGraph> lights;
    std::filesystem::path base_dir; // image paths are relative to it
};
bool parse_scene_graphs(const json::Value& graphs, const std::filesystem::path& base_dir, SceneGraphs& out,
                        std::string* err);

// Names the glTF "_HX_<n>" attributes and sets texture spaces and Object
// Info values from graphs.meshes / graphs.objects.
void apply_graph_geometry(const SceneGraphs& graphs, Scene& scene);
// Per-object Cycles settings from the "objects" records (both the glTF and
// the .blend data paths): the shadow terminator geometry offset.
void apply_object_settings(const SceneGraphs& graphs, Scene& scene);
// Cycles' Texture Limit and Texture Resolution (scene/image_cache.cpp
// load_image_full): an image larger than `limit` pixels on a side, or any
// image with resolution < 1, is scaled by the largest power of two not above
// min(resolution, limit / size), with Cycles' box filter. Returns how many.
int apply_texture_limit(Scene& scene, uint32_t limit, float resolution);

// Images loaded from graph files, shared between materials.
class GraphImages {
public:
    // Index into scene.textures, or kNoTexture (with why) when the file
    // cannot be read or decoded.
    // allow_float: EXR files load as float images (node graphs).
    uint32_t texture(Scene& scene, const std::filesystem::path& file, Wrap wrap, std::string& why,
                     bool allow_float = false);

    // Decodes the image files of these graphs (any image record with a "file",
    // relative to graphs.base_dir) on all cores now; texture() then takes them
    // from here instead of decoding one at a time (a scene's 144 textures:
    // seconds of its load). Files that fail are left for texture() to report.
    void preload(const SceneGraphs& graphs);

private:
    std::map<std::string, Image> ready_;     // preloaded, by texture()'s key
    std::map<std::string, uint32_t> images_; // canonical path -> scene.images index
    std::map<std::pair<uint32_t, Wrap>, uint32_t> textures_;
};

// Builds `out` from a graph that the fixed Principled path can render:
// Material Output <- Principled BSDF (and optionally <- Principled Volume),
// with constant inputs except Base Color (+ its Alpha), Emission Color,
// Roughness and Metallic (Green and Blue of one Separate Color), Normal
// (Normal Map) and Tangent (UV tangent), fed by flat, untransformed Image
// Textures on the first UV map. Returns false and sets why otherwise.
// out.name, multiscatter and the volume grid binding are left to the caller.
bool principled_from_graph(const ShaderGraph& g, const std::filesystem::path& base_dir, Scene& scene,
                           GraphImages& images, Material& out, std::string& why);

// Field-by-field differences between two materials ("" when equal);
// textures compare by image content and wrap.
std::string material_differences(const Scene& scene, const Material& a, const Material& b);

} // namespace parhelion
