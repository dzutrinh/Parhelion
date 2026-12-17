// True displacement (Cycles' Displacement Only and Displacement and Bump):
// a port of Cycles' GeometryManager::displace (scene/mesh_displace.cpp,
// Blender Foundation, Apache-2.0; D17).

#pragma once

#include "scene/scene.h"

#include <string>
#include <vector>

namespace parhelion {

// Moves the vertices of every mesh whose triangles use a material with true
// displacement (Material::has_true_displacement) by its Displacement output,
// evaluated with the kernel's interpreter on the host once per Cycles vertex
// (Mesh::source_vertex), at the first corner of the first displaced triangle
// that uses it, on the first instance of the mesh. Then recomputes normals
// as Cycles does (corner normals: the vertex normals' change added; vertex
// normals: the face normals' average for Displacement Only), splitting
// vertices whose corners now differ, and regenerates tangents. Generated
// coordinates and the automatic texture space stay the undisplaced mesh's;
// Displacement and Bump gets the undisplaced positions and normals for its
// bump. Call once the materials are compiled. `notes`: what is rendered
// differently from Cycles.
void displace_meshes(Scene& scene, std::vector<std::string>* notes);

} // namespace parhelion
