#pragma once

#include "scene/scene.h"

#include <string>
#include <vector>

namespace parhelion {

// Loads a glTF 2.0 file (.glb, or .gltf with external or base64 buffers)
// into `scene`, replacing its meshes, instances, materials, textures,
// lights and camera.
//
// Supported: triangle primitives with POSITION, NORMAL, TEXCOORD_0 and
// TANGENT (tangents are generated when a normal-mapped mesh lacks them);
// node hierarchies (matrix or TRS); the first perspective camera;
// metallic-roughness materials mapped to Principled BSDF inputs as Blender's
// importer does, with base colour, metallic-roughness, normal and emissive
// textures (PNG/JPEG, embedded or external), alpha modes, and the
// KHR_materials_emissive_strength, _ior, _transmission, _specular,
// _clearcoat and _sheen extensions; KHR_lights_punctual.
// Ignored with a warning: other texture slots and extensions, texture
// transforms, second UV sets. Rejected: sparse accessors, quantised positions
// and normals, compressed meshes.
//
// Returns false and fills `error` on failure; `warnings` collects notes.
bool load_gltf(const std::string& path, Scene& scene, std::string* error = nullptr,
               std::vector<std::string>* warnings = nullptr);

// Loads an equirectangular EXR as the scene environment, scaled by strength.
bool load_environment(const std::string& path, float strength, Environment& env,
                      std::string* error = nullptr);

} // namespace parhelion
