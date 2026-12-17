#pragma once

// Node graph -> shader bytecode (M5, docs/PLAN.md 3.10). The bytecode format
// is in kernel/svm/types.h; kernel/svm/svm.h runs it. Node semantics follow
// Cycles 5.2 (scene/shader_nodes.cpp, scene/shader_graph.cpp; Apache-2.0):
// implicit socket conversions, the default texture coordinates of
// unlinked Vector inputs, and the radial tangent of an unlinked Principled
// Tangent.

#include "scene/graph.h"
#include "scene/json.h"
#include "scene/scene.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace parhelion {

struct SvmCompileInputs {
    std::filesystem::path base_dir; // image paths are relative to it
    // Manifest graphs "objects" (tools/export_scene.py): world matrices of
    // objects a Texture Coordinate node names. May be null.
    const json::Value* objects = nullptr;
    float pass_index = 0.0f; // the material's pass index (Object Info)
    // Scene Time node: manifest graphs "scene_time". Defaults: frame 1 at 24 fps.
    float scene_frame = 1.0f, scene_seconds = 1.0f / 24.0f;
    // The medium's grids by name (Material::volume_grids): what Attribute
    // nodes and Principled Volume attributes read in a volume graph. May be null.
    const std::map<std::string, int32_t>* grids = nullptr;
    // Manifest graphs "view_layer_attributes": {name: [r, g, b, a]}, the values
    // Attribute nodes of type View Layer read (Cycles folds them). May be null.
    const json::Value* view_layer_attributes = nullptr;
    // Things rendered differently from Cycles without failing the material
    // (each once); the add-on shows them in Blender. May be null.
    std::vector<std::string>* notes = nullptr;
    // The view layer's AOVs in pass order: (name, colour). AOV Output nodes naming none of
    // them are dropped, as Cycles does. May be null.
    const std::vector<std::pair<std::string, bool>>* aovs = nullptr;
};

// Adds `note` to `notes` unless it is null or already there.
inline void add_note(std::vector<std::string>* notes, std::string note)
{
    if (notes && std::find(notes->begin(), notes->end(), note) == notes->end())
        notes->push_back(std::move(note));
}

// Compiles a material graph into out.svm (and its Volume output, if any,
// into out.svm_volume: M5 step 7) and sets out's Principled fields
// to bounds of what the bytecode produces (kernel features, emission for
// light sampling, alpha mode). Graph images and attribute names are added
// to scene. Returns false and sets why when a node or link is not
// supported yet; out is then unchanged.
// world: the graph is the world's (ShaderNodeOutputWorld; M5 step 7),
// evaluated per ray direction with no object.
// The world's Volume output as a volume-only material (Cycles' background volume shader); false
// with why empty when the world has none.
bool compile_svm_world_volume(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                              Material& out, std::string& why);
bool compile_svm_material(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                          Material& out, std::string& why, bool world = false);

// Attribute id of a name (kernel/svm/types.h; index + 1 in
// Scene::attribute_names, added when new).
uint32_t svm_attribute_id(Scene& scene, const std::string& name);
// The column of an Object or Instancer attribute ("object:NAME" or "instancer:NAME") in the
// instances' attribute rows (Scene::object_attribute_names).
uint32_t svm_object_attribute_column(Scene& scene, const std::string& key);

// Attribute name standing for each mesh's default colour attribute.
inline constexpr const char* kSvmRenderColor = "\x01render_color";
// The undeformed vertex positions (Blender's ORCO, object space, Blender
// axes) the add-on exports for deformed meshes: Generated coordinates.
inline constexpr const char* kOrcoAttribute = ".parhelion_orco";
// A displaced mesh's positions and normals before displacement (object
// space, glTF axes; scene/displace.cpp): Displacement and Bump evaluates
// the bump there (Cycles' ATTR_STD_POSITION_UNDISPLACED and
// ATTR_STD_NORMAL_UNDISPLACED).
inline constexpr const char* kUndisplacedPosition = ".parhelion_undisplaced_P";
inline constexpr const char* kUndisplacedNormal = ".parhelion_undisplaced_N";
// Prefix + UV map name: per-vertex tangents of that UV map (object space,
// glTF axes, w = bitangent sign), made by add_svm_tangents.
inline constexpr const char* kSvmTangentPrefix = "\x02tangent:";

// Adds the tangent attributes node graphs asked for (kSvmTangentPrefix)
// to the meshes that have the UV map.
void add_svm_tangents(Scene& scene);

} // namespace parhelion
