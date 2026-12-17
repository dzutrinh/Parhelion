#pragma once

#include "scene/json.h"
#include "scene/scene.h"

#include <map>
#include <string>
#include <vector>

namespace parhelion {

// Loads the geometry the Blender exporter wrote (blender/parhelion/export.py,
// docs/PLAN.md 3.14 step 1): `index` is its JSON index, `dir` the directory
// holding its binary file. Replaces the scene's meshes, instances, materials
// and camera, as load_gltf does, and produces the same Scene the glTF route
// gives: glTF axes ((x, y, z) -> (x, z, -y)), UVs with v down, corners welded
// into vertices where every value matches. Materials carry only their names
// and viewport colours; their node graphs, the lights and the world come from
// the manifest as before.
//
// A mesh record with a "file" of its own (the viewport's exports, step 4) is read
// from that file; with `cache`, a mesh read before from the same file (same size
// and modification time) with the same materials is reused, and the cache keeps
// only the meshes this load used.
struct BlendMeshCache {
    std::map<std::string, Mesh> meshes;
    size_t hits = 0, misses = 0; // last load
};

// A camera record (blender/parhelion/export.py camera_record; also the
// server's "update" camera): matrix, field of view, projection, clipping,
// window, stereo and motion. With `view` (--camera-view), the record's "views" entry of that
// name (a stereo or multi-view eye) replaces it. Throws on a bad record.
SceneCamera parse_camera_record(const json::Value& cam, const std::string& view = "");

// Returns false and fills `error` on failure; `warnings` collects notes.
// `render_width`/`render_height`, when set, are the size rendered (a
// --resolution-percentage override): adaptive subdivision dices for it.
bool load_blend_data(const json::Value& index, const std::string& dir, Scene& scene,
                     std::string* error = nullptr, std::vector<std::string>* warnings = nullptr,
                     BlendMeshCache* cache = nullptr, const std::string& view = "", uint32_t render_width = 0,
                     uint32_t render_height = 0);

} // namespace parhelion
