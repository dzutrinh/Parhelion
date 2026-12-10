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

#include <filesystem>
#include <string>

namespace helios {

struct SvmCompileInputs {
    std::filesystem::path base_dir; // image paths are relative to it
    // Manifest graphs "objects" (tools/export_scene.py): world matrices of
    // objects a Texture Coordinate node names. May be null.
    const json::Value* objects = nullptr;
    float pass_index = 0.0f; // the material's pass index (Object Info)
};

// Compiles a material graph into out.svm and sets out's Principled fields
// to bounds of what the bytecode produces (kernel features, emission for
// light sampling, alpha mode). Graph images and attribute names are added
// to scene. Returns false and sets why when a node or link is not
// supported yet; out is then unchanged.
bool compile_svm_material(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                          Material& out, std::string& why);

// Attribute id of a name (kernel/svm/types.h; index + 1 in
// Scene::attribute_names, added when new).
uint32_t svm_attribute_id(Scene& scene, const std::string& name);

// Attribute name standing for each mesh's default colour attribute.
inline constexpr const char* kSvmRenderColor = "\x01render_color";
// Prefix + UV map name: per-vertex tangents of that UV map (object space,
// glTF axes, w = bitangent sign), made by add_svm_tangents.
inline constexpr const char* kSvmTangentPrefix = "\x02tangent:";

// Adds the tangent attributes node graphs asked for (kSvmTangentPrefix)
// to the meshes that have the UV map.
void add_svm_tangents(Scene& scene);

} // namespace helios
