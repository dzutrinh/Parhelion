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

// Returns false and fills `error` on failure; `warnings` collects notes.
bool load_blend_data(const json::Value& index, const std::string& dir, Scene& scene,
                     std::string* error = nullptr, std::vector<std::string>* warnings = nullptr,
                     BlendMeshCache* cache = nullptr);

} // namespace parhelion
