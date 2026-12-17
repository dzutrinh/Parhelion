// Adaptive subdivision: a port of Cycles' subd/ (DiagSplit, EdgeDice,
// OpenSubdiv patches and attribute interpolation) and Mesh::tessellate.
//
// Parts ported from Cycles (intern/cycles/subd, scene/mesh_subdivision.cpp,
// scene/camera.cpp world_to_raster_size):
//   SPDX-FileCopyrightText: 2011-2025 Blender Foundation
//   SPDX-License-Identifier: Apache-2.0
//
// Everything here is in Blender's axes: the control cage in object space,
// objecttoworld and the dicing camera in Blender's world.

#pragma once

#include <simd/simd.h>

#include <cstdint>
#include <string>
#include <vector>

namespace parhelion::subd {

using float2 = simd::float2;
using float3 = simd::float3;

// Whether this build has OpenSubdiv (Catmull-Clark); without it, as Cycles,
// only linear subdivision is possible.
bool has_opensubdiv();

// Cycles' dicing camera, as far as world_to_raster_size needs it: the
// camera's frame (Blender: looks down -Z, +Y up), the image plane at unit
// depth (perspective; lens shift included) or in scene units (orthographic),
// and the full render size in pixels.
struct DicingCamera {
    enum Type { perspective, orthographic, panorama } type = perspective;
    simd_float4x4 camera_to_world;
    float left = -1, right = 1, bottom = -1, top = 1;
    float width = 1, height = 1;
    float offscreen_scale = 1.0f;
    float pano_fov = 0.0f; // panorama: the horizontal field of view (radians), for an estimate

    // Cycles' Camera::world_to_raster_size: the size of a pixel (scene
    // units) at the world position P.
    float world_to_raster_size(float3 P) const;
};

enum class Scheme { linear, catmull_clark };
enum class Boundary { none, edge_only, edge_and_corner };
enum class FVar { linear_none, corners_only, corners_plus1, corners_plus2, boundaries, linear_all };

struct Attribute {
    enum Domain { point, corner, face } domain = point;
    int comps = 1;           // 1 to 4 floats per value
    bool smooth_fvar = false; // a UV map (Cycles' ATTR_SUBDIVIDE_SMOOTH_FVAR)
    bool smooth_vertex = false; // position-like (Generated, undeformed positions)
    std::vector<float> data;
};

struct Input {
    std::string name;
    std::vector<float3> verts;      // object space
    std::vector<int> face_sizes;    // corners per face
    std::vector<int> corner_verts;  // all faces' corners in order
    std::vector<uint8_t> face_smooth;
    Scheme scheme = Scheme::catmull_clark;
    Boundary boundary = Boundary::edge_and_corner;
    FVar fvar = FVar::corners_only;
    struct Crease {
        int v0, v1;
        float weight;
    };
    std::vector<Crease> edge_creases;
    std::vector<std::pair<int, float>> vert_creases;
    float dicing_rate = 1.0f; // pixels (with a camera) or scene units
    int max_level = 12;
    bool use_camera = true;   // Cycles' SUBDIVISION_ADAPTIVE_SPACE_PIXEL
    simd_float4x4 objecttoworld;
    std::vector<Attribute> attributes;
    // Deformation motion blur: the cage at each motion step (verts.size()
    // each). The dicing follows `verts`; every step is evaluated with the
    // same patches at the same (u, v), as Cycles' motion position attribute
    // (subd/interpolation.cpp).
    std::vector<std::vector<float3>> motion_verts;
};

// The diced mesh: vertices shared between triangles, three corners per
// triangle; point attributes per vertex, corner attributes per triangle
// corner (3 per triangle), face attributes untouched (tri_face maps each
// triangle to its control face).
struct Output {
    std::vector<float3> P, N;
    std::vector<int> triangles;
    std::vector<int> tri_face;
    std::vector<uint8_t> tri_smooth;
    std::vector<std::vector<float>> attributes; // as Input::attributes, resized for the domain
    std::vector<std::vector<float3>> motion_P, motion_N; // per Input::motion_verts step, as P and N
};

// Cycles' Mesh::tessellate. camera: the dicing camera (used when
// in.use_camera). Returns false with *error on a failure.
bool tessellate(const Input& in, const DicingCamera* camera, Output& out, std::string* error);

} // namespace parhelion::subd
