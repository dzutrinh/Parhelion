// Adaptive subdivision (subd/subd.h): Cycles' patches, DiagSplit, EdgeDice,
// attribute interpolation and Mesh::tessellate, ported with their structure
// and names kept so the two can be compared side by side.
//
// Ported from Cycles (intern/cycles/subd/{patch,split,dice,interpolation,
// osd}.cpp, subd/subpatch.h, scene/mesh_subdivision.cpp,
// scene/camera.cpp):
//   SPDX-FileCopyrightText: 2011-2025 Blender Foundation
//   SPDX-License-Identifier: Apache-2.0

#include "subd/subd.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <unordered_set>
#include <utility>

#ifdef PARHELION_OPENSUBDIV
#include <opensubdiv/far/patchMap.h>
#include <opensubdiv/far/patchTableFactory.h>
#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyRefinerFactory.h>
#endif

namespace parhelion::subd {

bool has_opensubdiv()
{
#ifdef PARHELION_OPENSUBDIV
    return true;
#else
    return false;
#endif
}

namespace {

// ---- Math (Cycles' util/math names) ----------------------------------------

inline float len(float3 v) { return simd::length(v); }
inline float len(float2 v) { return simd::length(v); }
inline float len_squared(float3 v) { return simd::length_squared(v); }
inline float3 normalize(float3 v) { return simd::normalize(v); }
inline float3 cross(float3 a, float3 b) { return simd::cross(a, b); }
inline float dot(float3 a, float3 b) { return simd::dot(a, b); }
template <typename T> inline T interp(T a, T b, float t) { return a + t * (b - a); }
[[maybe_unused]] inline float3 safe_normalize_fallback(float3 v, float3 fallback)
{
    float l = len(v);
    return l > 0.0f ? v / l : fallback;
}
inline float2 clamp01(float2 v) { return simd::clamp(v, float2{0, 0}, float2{1, 1}); }
inline int mod(int x, int m) { return ((x % m) + m) % m; }
inline float3 transform_point(const simd_float4x4& m, float3 p)
{
    simd::float4 r = simd_mul(m, simd::float4{p.x, p.y, p.z, 1.0f});
    return r.xyz;
}
inline float3 transform_direction(const simd_float4x4& m, float3 d)
{
    simd::float4 r = simd_mul(m, simd::float4{d.x, d.y, d.z, 0.0f});
    return r.xyz;
}

// ---- Control mesh faces (Cycles' Mesh::SubdFace) ----------------------------

struct SubdFace {
    int start_corner = 0;
    int num_corners = 0;
    int ptex_offset = 0;
    int shader = 0;
    bool smooth = true;
    bool is_quad() const { return num_corners == 4; }
};

// ---- Patches (subd/patch.h) -------------------------------------------------

class Patch {
public:
    virtual ~Patch() = default;
    virtual void eval(float3* P, float3* dPdu, float3* dPdv, float3* N, float u, float v) const = 0;
    int patch_index = 0;
    int shader = 0;
    bool smooth = true;
    bool from_ngon = false;
};

class LinearQuadPatch final : public Patch {
public:
    float3 hull[4];
    void eval(float3* P, float3* dPdu, float3* dPdv, float3* N, float u, float v) const override
    {
        const float3 d0 = interp(hull[0], hull[1], u);
        const float3 d1 = interp(hull[2], hull[3], u);
        *P = interp(d0, d1, v);
        if (N || (dPdu && dPdv)) {
            const float3 dPdu_ = interp(hull[1] - hull[0], hull[3] - hull[2], v);
            const float3 dPdv_ = interp(hull[2] - hull[0], hull[3] - hull[1], u);
            if (dPdu && dPdv) {
                *dPdu = dPdu_;
                *dPdv = dPdv_;
            }
            if (N)
                *N = normalize(cross(dPdu_, dPdv_));
        }
    }
};

// ---- OpenSubdiv (subd/osd.h, subd/osd.cpp) ----------------------------------

#ifdef PARHELION_OPENSUBDIV
namespace Far = OpenSubdiv::Far;
namespace Sdc = OpenSubdiv::Sdc;

// OsdValue<T> for N floats.
template <int N> struct OsdValue {
    float value[N];
    void Clear(void* = nullptr) { std::memset(value, 0, sizeof(value)); }
    void AddWithWeight(const OsdValue& src, float weight)
    {
        for (int i = 0; i < N; i++)
            value[i] += src.value[i] * weight;
    }
};
#endif

struct ControlMesh;

#ifdef PARHELION_OPENSUBDIV
struct OsdMesh {
    // A face-varying attribute merged per vertex and value (subd/osd.h
    // MergedFVar): values are float2.
    struct MergedFVar {
        int attr = -1;
        int channel = -1;
        std::vector<float2> values;
    };
    const ControlMesh& mesh;
    std::vector<MergedFVar> merged_fvars;
    explicit OsdMesh(const ControlMesh& m) : mesh(m) {}
    Sdc::Options sdc_options() const;
    bool use_smooth_fvar(int attr) const;
    bool use_smooth_fvar() const;
};

struct OsdData {
    std::unique_ptr<Far::TopologyRefiner> refiner;
    std::unique_ptr<Far::PatchTable> patch_table;
    std::unique_ptr<Far::PatchMap> patch_map;
    std::vector<OsdValue<3>> refined_verts;
    std::vector<std::vector<OsdValue<3>>> motion_refined; // Input::motion_verts, refined as refined_verts
    void build(OsdMesh& osd_mesh);
    void refine(const std::vector<float3>& verts, std::vector<OsdValue<3>>& dst) const;
};

// The limit surface of `verts` (OsdData::refine) on a patch.
void osd_eval(const OsdData& osd_data, const std::vector<OsdValue<3>>& verts, int patch_index, float u, float v,
              float3* P, float3* dPdu, float3* dPdv, float3* N);

struct OsdPatch final : Patch {
    const OsdData& osd_data;
    explicit OsdPatch(const OsdData& data) : osd_data(data) {}
    void eval(float3* P, float3* dPdu, float3* dPdv, float3* N, float u, float v) const override
    {
        osd_eval(osd_data, osd_data.refined_verts, patch_index, u, v, P, dPdu, dPdv, N);
    }
};

void osd_eval(const OsdData& osd_data, const std::vector<OsdValue<3>>& verts, int patch_index, float u, float v,
              float3* P, float3* dPdu, float3* dPdv, float3* N)
{
    const Far::PatchTable::PatchHandle& handle = *osd_data.patch_map->FindPatch(patch_index, double(u), double(v));
    float p_weights[20], du_weights[20], dv_weights[20];
    osd_data.patch_table->EvaluateBasis(handle, u, v, p_weights, du_weights, dv_weights);
    const Far::ConstIndexArray cv = osd_data.patch_table->GetPatchVertices(handle);
    if (P)
        *P = float3{0, 0, 0};
    float3 du{0, 0, 0}, dv{0, 0, 0};
    for (int i = 0; i < cv.size(); i++) {
        const float* pv = verts[size_t(cv[i])].value;
        const float3 p{pv[0], pv[1], pv[2]};
        if (P)
            *P += p * p_weights[i];
        du += p * du_weights[i];
        dv += p * dv_weights[i];
    }
    if (dPdu)
        *dPdu = du;
    if (dPdv)
        *dPdv = dv;
    if (N)
        *N = safe_normalize_fallback(cross(du, dv), float3{0, 0, 1});
}
#endif

// The control mesh with Cycles' per-face data.
struct ControlMesh {
    const Input& in;
    std::vector<SubdFace> faces;
    int num_ptex = 0;
    explicit ControlMesh(const Input& i) : in(i)
    {
        faces.resize(in.face_sizes.size());
        int corner = 0, ptex = 0;
        for (size_t f = 0; f < faces.size(); f++) {
            SubdFace& face = faces[f];
            face.start_corner = corner;
            face.num_corners = in.face_sizes[f];
            face.ptex_offset = ptex;
            face.shader = 0;
            face.smooth = f < in.face_smooth.size() ? in.face_smooth[f] != 0 : true;
            corner += face.num_corners;
            ptex += face.is_quad() ? 1 : face.num_corners;
        }
        num_ptex = ptex;
    }
    int num_base_verts() const { return int(in.verts.size()); }
    int num_faces() const { return int(faces.size()); }
    const int* face_corners() const { return in.corner_verts.data(); }
};

} // namespace
} // namespace parhelion::subd

#ifdef PARHELION_OPENSUBDIV
// TopologyRefinerFactory for the control mesh (Cycles' subd/osd.cpp).
namespace OpenSubdiv::OPENSUBDIV_VERSION::Far {
using parhelion::subd::OsdMesh;
using parhelion::subd::float2;

template <>
bool TopologyRefinerFactory<OsdMesh>::resizeComponentTopology(TopologyRefiner& refiner, OsdMesh const& osd_mesh)
{
    const auto& mesh = osd_mesh.mesh;
    setNumBaseVertices(refiner, mesh.num_base_verts());
    setNumBaseFaces(refiner, mesh.num_faces());
    for (int i = 0; i < mesh.num_faces(); i++)
        setNumBaseFaceVertices(refiner, i, mesh.faces[i].num_corners);
    return true;
}

template <>
bool TopologyRefinerFactory<OsdMesh>::assignComponentTopology(TopologyRefiner& refiner, OsdMesh const& osd_mesh)
{
    const auto& mesh = osd_mesh.mesh;
    const int* corners = mesh.face_corners();
    for (int i = 0; i < mesh.num_faces(); i++) {
        IndexArray face_verts = getBaseFaceVertices(refiner, i);
        const int* corner = &corners[mesh.faces[i].start_corner];
        for (int j = 0; j < mesh.faces[i].num_corners; j++, corner++)
            face_verts[j] = *corner;
    }
    return true;
}

template <>
bool TopologyRefinerFactory<OsdMesh>::assignComponentTags(TopologyRefiner& refiner, OsdMesh const& osd_mesh)
{
    const auto& in = osd_mesh.mesh.in;
    // Historical maximum crease weight used at Pixar, influencing the maximum in OpenSubDiv.
    static constexpr float CREASE_SCALE = 10.0f;
    if (in.edge_creases.empty() && in.vert_creases.empty())
        return true;
    for (const auto& crease : in.edge_creases) {
        const Index edge = findBaseEdge(refiner, crease.v0, crease.v1);
        if (edge != INDEX_INVALID)
            setBaseEdgeSharpness(refiner, edge, crease.weight * CREASE_SCALE);
    }
    std::map<int, float> vertex_creases;
    for (const auto& vc : in.vert_creases)
        vertex_creases[vc.first] = vc.second * CREASE_SCALE;
    const int num_base_verts = osd_mesh.mesh.num_base_verts();
    for (int i = 0; i < num_base_verts; i++) {
        float sharpness = 0.0f;
        auto iter = vertex_creases.find(i);
        if (iter != vertex_creases.end())
            sharpness = iter->second;
        const ConstIndexArray vert_edges = getBaseVertexEdges(refiner, i);
        if (vert_edges.size() == 2) {
            const float sharpness0 = refiner.getLevel(0).getEdgeSharpness(vert_edges[0]);
            const float sharpness1 = refiner.getLevel(0).getEdgeSharpness(vert_edges[1]);
            sharpness += std::min(sharpness0, sharpness1);
            sharpness = std::min(sharpness, CREASE_SCALE);
        }
        if (sharpness != 0.0f)
            setBaseVertexSharpness(refiner, i, sharpness);
    }
    return true;
}

template <>
bool TopologyRefinerFactory<OsdMesh>::assignFaceVaryingTopology(TopologyRefiner& refiner, OsdMesh const& osd_mesh)
{
    const auto& mesh = osd_mesh.mesh;
    auto& merged_fvars = const_cast<OsdMesh&>(osd_mesh).merged_fvars;
    const int num_base_verts = mesh.num_base_verts();
    const int* corners = mesh.face_corners();
    for (size_t a = 0; a < mesh.in.attributes.size(); a++) {
        if (!osd_mesh.use_smooth_fvar(int(a)))
            continue;
        const auto& attr = mesh.in.attributes[a];
        OsdMesh::MergedFVar merged_fvar;
        merged_fvar.attr = int(a);
        // merge_smooth_fvar<float2>: identical corner values of a vertex
        // share one value; a linked list per vertex through merged_next.
        std::vector<int> merged_next(size_t(num_base_verts), 0);
        std::vector<int> merged_face_corners;
        merged_fvar.values.resize(size_t(num_base_verts));
        const int state_uninitialized = 0, state_end = -1;
        for (int f = 0, i = 0; f < mesh.num_faces(); f++) {
            const auto& face = mesh.faces[f];
            for (int corner = 0; corner < face.num_corners; corner++) {
                int v = corners[face.start_corner + corner];
                const float2 value{attr.data[size_t(i) * 2], attr.data[size_t(i) * 2 + 1]};
                i++;
                if (merged_next[v] == state_uninitialized) {
                    merged_fvar.values[v] = value;
                    merged_next[v] = state_end;
                    merged_face_corners.push_back(v);
                } else {
                    int v_prev = v;
                    for (; v != state_end; v_prev = v, v = merged_next[v]) {
                        if (merged_fvar.values[v].x == value.x && merged_fvar.values[v].y == value.y) {
                            merged_face_corners.push_back(v);
                            break;
                        }
                    }
                    if (v == state_end) {
                        const int next = int(merged_next.size());
                        merged_fvar.values.push_back(value);
                        merged_next.push_back(state_end);
                        merged_next[v_prev] = next;
                        merged_face_corners.push_back(next);
                    }
                }
            }
        }
        merged_fvar.channel = createBaseFVarChannel(refiner, int(merged_next.size()));
        for (int f = 0, i = 0; f < mesh.num_faces(); f++) {
            Far::IndexArray dst = getBaseFaceFVarValues(refiner, f, merged_fvar.channel);
            for (int corner = 0; corner < dst.size(); corner++)
                dst[corner] = merged_face_corners[size_t(i++)];
        }
        merged_fvars.push_back(std::move(merged_fvar));
    }
    return true;
}

template <>
void TopologyRefinerFactory<OsdMesh>::reportInvalidTopology(TopologyError, char const*, OsdMesh const&)
{
}
} // namespace OpenSubdiv::OPENSUBDIV_VERSION::Far
#endif

namespace parhelion::subd {
namespace {

#ifdef PARHELION_OPENSUBDIV
Sdc::Options OsdMesh::sdc_options() const
{
    Sdc::Options options;
    switch (mesh.in.fvar) {
    case FVar::linear_none: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_NONE); break;
    case FVar::corners_only: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_CORNERS_ONLY); break;
    case FVar::corners_plus1: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_CORNERS_PLUS1); break;
    case FVar::corners_plus2: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_CORNERS_PLUS2); break;
    case FVar::boundaries: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_BOUNDARIES); break;
    case FVar::linear_all: options.SetFVarLinearInterpolation(Sdc::Options::FVAR_LINEAR_ALL); break;
    }
    switch (mesh.in.boundary) {
    case Boundary::none: options.SetVtxBoundaryInterpolation(Sdc::Options::VTX_BOUNDARY_NONE); break;
    case Boundary::edge_only: options.SetVtxBoundaryInterpolation(Sdc::Options::VTX_BOUNDARY_EDGE_ONLY); break;
    case Boundary::edge_and_corner:
        options.SetVtxBoundaryInterpolation(Sdc::Options::VTX_BOUNDARY_EDGE_AND_CORNER);
        break;
    }
    return options;
}

bool OsdMesh::use_smooth_fvar(int a) const
{
    const Attribute& attr = mesh.in.attributes[size_t(a)];
    return mesh.in.fvar != FVar::linear_all && attr.domain == Attribute::corner && attr.smooth_fvar &&
           attr.comps == 2;
}

bool OsdMesh::use_smooth_fvar() const
{
    for (size_t a = 0; a < mesh.in.attributes.size(); a++)
        if (use_smooth_fvar(int(a)))
            return true;
    return false;
}

void OsdData::build(OsdMesh& osd_mesh)
{
    refiner.reset(Far::TopologyRefinerFactory<OsdMesh>::Create(
        osd_mesh, Far::TopologyRefinerFactory<OsdMesh>::Options(Sdc::SCHEME_CATMARK, osd_mesh.sdc_options())));
    if (!refiner)
        return;
    const bool has_fvar = osd_mesh.use_smooth_fvar();
    const int max_isolation = 3; // as Cycles ("TODO: get from Blender")
    Far::TopologyRefiner::AdaptiveOptions adaptive_options(max_isolation);
    adaptive_options.considerFVarChannels = has_fvar;
    adaptive_options.useInfSharpPatch = true;
    refiner->RefineAdaptive(adaptive_options);

    Far::PatchTableFactory::Options patch_options;
    patch_options.endCapType = Far::PatchTableFactory::Options::ENDCAP_GREGORY_BASIS;
    patch_options.generateFVarTables = has_fvar;
    patch_options.generateFVarLegacyLinearPatches = false;
    patch_options.useInfSharpPatch = true;
    patch_table.reset(Far::PatchTableFactory::Create(*refiner, patch_options));

    refine(osd_mesh.mesh.in.verts, refined_verts);
    motion_refined.resize(osd_mesh.mesh.in.motion_verts.size());
    for (size_t s = 0; s < motion_refined.size(); s++)
        refine(osd_mesh.mesh.in.motion_verts[s], motion_refined[s]);
    patch_map = std::make_unique<Far::PatchMap>(*patch_table);
}

void OsdData::refine(const std::vector<float3>& verts, std::vector<OsdValue<3>>& dst) const
{
    const int num_refiner_verts = refiner->GetNumVerticesTotal();
    const int num_local_points = patch_table->GetNumLocalPoints();
    const int num_base_verts = refiner->GetLevel(0).GetNumVertices();
    dst.assign(size_t(num_refiner_verts + num_local_points), OsdValue<3>{});
    for (int i = 0; i < num_base_verts; i++) {
        const float3 p = verts[size_t(i)];
        dst[size_t(i)].value[0] = p.x;
        dst[size_t(i)].value[1] = p.y;
        dst[size_t(i)].value[2] = p.z;
    }
    OsdValue<3>* src = dst.data();
    for (int i = 0; i < refiner->GetMaxLevel(); i++) {
        OsdValue<3>* dest = src + refiner->GetLevel(i).GetNumVertices();
        Far::PrimvarRefiner(*refiner).Interpolate(i + 1, src, dest);
        src = dest;
    }
    if (num_local_points)
        patch_table->ComputeLocalPointValues(dst.data(), &dst[size_t(num_refiner_verts)]);
}
#endif

// ---- Subpatches (subd/subpatch.h) -------------------------------------------

enum {
    DSPLIT_NON_UNIFORM = -1,
    DSPLIT_MAX_DEPTH = 16,
    DSPLIT_MAX_SEGMENTS = 8,
};

struct SubEdge {
    SubEdge(int s, int e, int d) : start_vert_index(s), end_vert_index(e), depth(d) {}
    int start_vert_index;
    int end_vert_index;
    int mid_vert_index = -1;
    int T = 0;
    float length = 0.0f;
    int second_vert_index = -1;
    int depth = 0;

    int get_vert_along_edge(int n) const
    {
        assert(n >= 0 && n <= T);
        if (n == 0)
            return start_vert_index;
        if (n == T)
            return end_vert_index;
        return second_vert_index + n - 1;
    }
    bool must_split() const { return T == DSPLIT_NON_UNIFORM; }

    struct Hash {
        size_t operator()(const SubEdge& edge) const
        {
            uint64_t a = uint32_t(edge.start_vert_index), b = uint32_t(edge.end_vert_index);
            if (b > a)
                std::swap(a, b);
            return std::hash<uint64_t>()((a << 32) | b);
        }
    };
    struct Equal {
        bool operator()(const SubEdge& a, const SubEdge& b) const
        {
            return (a.start_vert_index == b.start_vert_index && a.end_vert_index == b.end_vert_index) ||
                   (a.start_vert_index == b.end_vert_index && a.end_vert_index == b.start_vert_index);
        }
    };
};

class SubPatch {
public:
    const Patch* patch = nullptr;
    int face_index = 0;
    int corner = 0;
    enum { TRIANGLE, QUAD } shape = QUAD;
    int inner_grid_vert_offset = 0;
    int triangles_offset = 0;

    struct Edge {
        SubEdge* edge = nullptr;
        bool reversed = false;
        bool own_vertex = false;
        bool own_edge = false;
        int start_vert_index() const { return reversed ? edge->end_vert_index : edge->start_vert_index; }
        int mid_vert_index() const { return edge->mid_vert_index; }
        int end_vert_index() const { return reversed ? edge->start_vert_index : edge->end_vert_index; }
        int get_vert_along_edge(int n_relative) const
        {
            assert(n_relative >= 0 && n_relative <= edge->T);
            const int n = reversed ? edge->T - n_relative : n_relative;
            return edge->get_vert_along_edge(n);
        }
    };

    float2 uvs[4] = {float2{0, 0}, float2{1, 0}, float2{1, 1}, float2{0, 1}};
    Edge edges[4] = {};

    SubPatch(const Patch* p, int f, int c = 0) : patch(p), face_index(f), corner(c) {}

    int calc_num_inner_verts() const
    {
        if (shape == TRIANGLE) {
            const int M = std::max(std::max(edges[0].edge->T, edges[1].edge->T), edges[2].edge->T);
            if (M <= 2)
                return 0;
            return M * (M - 1) / 2;
        }
        const int Mu = std::max(edges[0].edge->T, edges[2].edge->T);
        const int Mv = std::max(edges[3].edge->T, edges[1].edge->T);
        return (Mu - 1) * (Mv - 1);
    }

    int calc_num_triangles() const
    {
        if (shape == TRIANGLE) {
            const int M = std::max(std::max(edges[0].edge->T, edges[1].edge->T), edges[2].edge->T);
            if (M == 1)
                return 1;
            if (M == 2)
                return edges[0].edge->T + edges[1].edge->T + edges[2].edge->T - 2;
            const int inner_M = M - 2;
            const int inner_triangles = inner_M * inner_M;
            const int edge_triangles = edges[0].edge->T + edges[1].edge->T + edges[2].edge->T + inner_M * 3;
            return inner_triangles + edge_triangles;
        }
        const int Mu = std::max(edges[0].edge->T, edges[2].edge->T);
        const int Mv = std::max(edges[3].edge->T, edges[1].edge->T);
        if (Mu == 1)
            return edges[3].edge->T + edges[1].edge->T;
        if (Mv == 1)
            return edges[0].edge->T + edges[2].edge->T;
        const int inner_triangles = (Mu - 2) * (Mv - 2) * 2;
        const int edge_triangles = edges[0].edge->T + edges[2].edge->T + edges[3].edge->T + edges[1].edge->T +
                                   ((Mu - 2) * 2) + ((Mv - 2) * 2);
        return inner_triangles + edge_triangles;
    }

    int get_vert_along_edge(int edge, int n) const { return edges[edge].get_vert_along_edge(n); }
    int get_vert_along_edge_reverse(int edge, int n) const
    {
        return get_vert_along_edge(edge, edges[edge].edge->T - n);
    }
    int get_inner_grid_vert_triangle(int i, int j) const
    {
        const int offset = j * (j + 1) / 2 + i;
        assert(offset < calc_num_inner_verts());
        return inner_grid_vert_offset + offset;
    }
    int get_vert_along_grid_edge(int edge, int n) const
    {
        if (shape == TRIANGLE) {
            const int M = std::max(std::max(edges[0].edge->T, edges[1].edge->T), edges[2].edge->T);
            const int inner_M = M - 2;
            switch (edge) {
            case 0: return get_inner_grid_vert_triangle(n, n);
            case 1: return get_inner_grid_vert_triangle(inner_M - n, inner_M);
            case 2: return get_inner_grid_vert_triangle(0, inner_M - n);
            default: assert(0); break;
            }
            return -1;
        }
        const int Mu = std::max(edges[0].edge->T, edges[2].edge->T);
        const int Mv = std::max(edges[3].edge->T, edges[1].edge->T);
        switch (edge) {
        case 0: return inner_grid_vert_offset + n;
        case 1: return inner_grid_vert_offset + (Mu - 2) + n * (Mu - 1);
        case 2: return inner_grid_vert_offset + (Mu - 1) * (Mv - 2) + ((Mu - 2) - n);
        case 3: return inner_grid_vert_offset + ((Mv - 2) - n) * (Mu - 1);
        default: assert(0); break;
        }
        return -1;
    }

    float2 map_uv(float2 uv) const
    {
        if (shape == TRIANGLE)
            return clamp01((1.0f - uv.x - uv.y) * uvs[0] + uv.x * uvs[1] + uv.y * uvs[2]);
        const float2 d0 = interp(uvs[0], uvs[3], uv.y);
        const float2 d1 = interp(uvs[1], uvs[2], uv.y);
        return clamp01(interp(d0, d1, uv.x));
    }
};

// ---- Parameters (subd/dice.h SubdParams) ------------------------------------

struct SubdParams {
    const ControlMesh* mesh = nullptr;
    int test_steps = 3;
    int split_threshold = 1;
    float dicing_rate = 1.0f;
    int max_level = 12;
    const DicingCamera* camera = nullptr;
    simd_float4x4 objecttoworld = matrix_identity_float4x4;
};

// ---- DiagSplit (subd/split.cpp) ---------------------------------------------

class DiagSplit {
    SubdParams params;
    std::vector<SubPatch> subpatches;
    std::vector<bool> owned_verts;
    std::unordered_set<SubEdge, SubEdge::Hash, SubEdge::Equal> edges;
    int num_verts = 0;
    int num_triangles = 0;

    int alloc_verts(int num)
    {
        const int index = num_verts;
        num_verts += num;
        return index;
    }

    SubEdge* alloc_edge(int v0, int v1, int depth, bool& was_missing)
    {
        const SubEdge edge(v0, v1, depth);
        const auto it = edges.find(edge);
        was_missing = it == edges.end();
        return const_cast<SubEdge*>(was_missing ? &*(edges.emplace(edge).first) : &*it);
    }

    void alloc_edge(SubPatch::Edge* sub_edge, int v0, int v1, int depth, bool want_to_own_edge,
                    bool want_to_own_vertex)
    {
        bool was_missing;
        sub_edge->edge = v0 < v1 ? alloc_edge(v0, v1, depth, was_missing) : alloc_edge(v1, v0, depth, was_missing);
        sub_edge->own_vertex = false;
        sub_edge->own_edge = was_missing && want_to_own_edge;
        sub_edge->reversed = sub_edge->edge->start_vert_index != v0;
        if (want_to_own_vertex) {
            if (size_t(v0) < owned_verts.size()) {
                if (!owned_verts[size_t(v0)]) {
                    owned_verts[size_t(v0)] = true;
                    sub_edge->own_vertex = true;
                }
            } else {
                sub_edge->own_vertex = true;
            }
        }
    }

    void alloc_subpatch(SubPatch&& sub)
    {
        sub.inner_grid_vert_offset = alloc_verts(sub.calc_num_inner_verts());
        sub.triangles_offset = num_triangles;
        num_triangles += sub.calc_num_triangles();
        subpatches.push_back(std::move(sub));
    }

    float3 to_world(const Patch* patch, float2 uv) const
    {
        float3 P;
        patch->eval(&P, nullptr, nullptr, nullptr, uv.x, uv.y);
        if (params.camera)
            P = transform_point(params.objecttoworld, P);
        return P;
    }

    std::pair<int, float> T(const Patch* patch, float2 uv_start, float2 uv_end, int depth,
                            bool recursive_resolve = false)
    {
        if (uv_end.x < uv_start.x || uv_end.y < uv_start.y)
            std::swap(uv_start, uv_end);
        float Lsum = 0.0f, Lmax = 0.0f, Lsum_world = 0.0f;
        float3 Plast = to_world(patch, uv_start);
        for (int i = 1; i < params.test_steps; i++) {
            const float t = float(i) / float(params.test_steps - 1);
            const float3 P = to_world(patch, uv_start + t * (uv_end - uv_start));
            float L = len(P - Plast);
            Lsum_world += L;
            if (params.camera) {
                const float pixel_width = params.camera->world_to_raster_size((P + Plast) * 0.5f);
                L /= pixel_width;
            }
            Lsum += L;
            Lmax = std::max(L, Lmax);
            Plast = P;
        }
        const int tmin = int(std::ceil(Lsum / params.dicing_rate));
        const int tmax = int(std::ceil(float(params.test_steps - 1) * Lmax / params.dicing_rate));
        int res = std::max(tmax, 1);
        if (tmax - tmin > params.split_threshold) {
            if (!recursive_resolve) {
                res = DSPLIT_NON_UNIFORM;
            } else {
                const float2 uv_mid = (uv_start + uv_end) * 0.5f;
                const auto a = T(patch, uv_start, uv_mid, depth, true);
                const auto b = T(patch, uv_mid, uv_end, depth, true);
                res = a.first + b.first;
                Lsum_world = a.second + b.second;
            }
        }
        if (!recursive_resolve && res > DSPLIT_MAX_SEGMENTS)
            res = DSPLIT_NON_UNIFORM;
        res = limit_edge_factor(patch, uv_start, uv_end, res);
        if (depth >= DSPLIT_MAX_DEPTH - 3 && res == DSPLIT_NON_UNIFORM)
            res = DSPLIT_MAX_SEGMENTS;
        return {res, Lsum_world};
    }

    int limit_edge_factor(const Patch* patch, float2 uv_start, float2 uv_end, int Tv) const
    {
        const int max_t = 1 << params.max_level;
        int max_t_for_edge = int(float(max_t) * len(uv_start - uv_end));
        if (patch->from_ngon)
            max_t_for_edge >>= 1;
        return max_t_for_edge <= 1 ? 1 : std::min(Tv, max_t_for_edge);
    }

    void assign_edge_factor(SubEdge* edge, const Patch* patch, float2 uv_start, float2 uv_end,
                            bool recursive_resolve = false)
    {
        const auto result = T(patch, uv_start, uv_end, edge->depth, recursive_resolve);
        edge->T = result.first;
        edge->length = result.second;
        if (edge->depth == -1 && edge->T == 1)
            edge->T = 2;
        if (edge->T > 0)
            edge->second_vert_index = alloc_verts(edge->T - 1);
    }

    void resolve_edge_factors(const SubPatch& sub)
    {
        SubEdge* edge0 = sub.edges[0].edge;
        SubEdge* edge1 = sub.edges[1].edge;
        SubEdge* edge2 = sub.edges[2].edge;
        if (edge0->T == 0)
            assign_edge_factor(edge0, sub.patch, sub.uvs[0], sub.uvs[1], true);
        if (edge1->T == 0)
            assign_edge_factor(edge1, sub.patch, sub.uvs[1], sub.uvs[2], true);
        if (sub.shape == SubPatch::TRIANGLE) {
            if (edge2->T == 0)
                assign_edge_factor(edge2, sub.patch, sub.uvs[2], sub.uvs[0], true);
        } else {
            SubEdge* edge3 = sub.edges[3].edge;
            if (edge2->T == 0)
                assign_edge_factor(edge2, sub.patch, sub.uvs[2], sub.uvs[3], true);
            if (edge3->T == 0)
                assign_edge_factor(edge3, sub.patch, sub.uvs[3], sub.uvs[0], true);
        }
    }

    float2 split_edge(const Patch* patch, SubPatch::Edge* subedge, SubPatch::Edge* subedge_a,
                      SubPatch::Edge* subedge_b, float2 uv_start, float2 uv_end)
    {
        if (subedge->reversed)
            std::swap(uv_start, uv_end);
        SubEdge* edge = subedge->edge;
        if (edge->must_split()) {
            const float2 P = 0.5f * (uv_start + uv_end);
            if (edge->mid_vert_index == -1) {
                edge->mid_vert_index = alloc_verts(1);
                bool unused;
                SubEdge* edge_a = alloc_edge(edge->start_vert_index, edge->mid_vert_index, edge->depth + 1, unused);
                SubEdge* edge_b = alloc_edge(edge->mid_vert_index, edge->end_vert_index, edge->depth + 1, unused);
                assign_edge_factor(edge_a, patch, uv_start, P);
                assign_edge_factor(edge_b, patch, P, uv_end);
            }
            alloc_edge(subedge_a, subedge->start_vert_index(), subedge->mid_vert_index(), edge->depth + 1, false,
                       false);
            alloc_edge(subedge_b, subedge->mid_vert_index(), subedge->end_vert_index(), edge->depth + 1, false,
                       false);
            subedge_a->own_edge = subedge->own_edge;
            subedge_b->own_edge = subedge->own_edge;
            subedge_a->own_vertex = subedge->own_vertex;
            subedge_b->own_vertex = subedge->own_edge;
            return P;
        }
        const int mid = edge->T / 2;
        if (edge->mid_vert_index == -1) {
            edge->mid_vert_index = edge->second_vert_index - 1 + mid;
            bool unused;
            SubEdge* edge_a = alloc_edge(edge->start_vert_index, edge->mid_vert_index, edge->depth + 1, unused);
            SubEdge* edge_b = alloc_edge(edge->mid_vert_index, edge->end_vert_index, edge->depth + 1, unused);
            edge_a->T = mid;
            edge_b->T = edge->T - mid;
            edge_a->second_vert_index = edge->second_vert_index;
            edge_b->second_vert_index = edge->second_vert_index + edge_a->T;
        }
        alloc_edge(subedge_a, subedge->start_vert_index(), subedge->mid_vert_index(), edge->depth + 1, false, false);
        alloc_edge(subedge_b, subedge->mid_vert_index(), subedge->end_vert_index(), edge->depth + 1, false, false);
        subedge_a->own_edge = subedge->own_edge;
        subedge_b->own_edge = subedge->own_edge;
        subedge_a->own_vertex = subedge->own_vertex;
        subedge_b->own_vertex = subedge->own_edge;
        return interp(uv_start, uv_end, float(mid) / float(edge->T));
    }

    void split_quad(SubPatch&& sub)
    {
        resolve_edge_factors(sub);
        const int min_T_u = std::min(sub.edges[0].edge->T, sub.edges[2].edge->T);
        const int max_T_u = std::max(sub.edges[0].edge->T, sub.edges[2].edge->T);
        const int min_T_v = std::min(sub.edges[3].edge->T, sub.edges[1].edge->T);
        const int max_T_v = std::max(sub.edges[3].edge->T, sub.edges[1].edge->T);
        // Integer division in the ratio tests, as Cycles.
        bool split_u = sub.edges[0].edge->must_split() || sub.edges[2].edge->must_split() ||
                       (min_T_u >= 2 && min_T_v > DSPLIT_MAX_SEGMENTS && float(max_T_v / min_T_v) > 1.5f);
        bool split_v = sub.edges[3].edge->must_split() || sub.edges[1].edge->must_split() ||
                       (min_T_v >= 2 && min_T_u > DSPLIT_MAX_SEGMENTS && float(max_T_u / min_T_u) > 1.5f);
        if (split_u && split_v) {
            const float bias = 1.00012345f;
            if ((sub.edges[0].edge->length + sub.edges[2].edge->length) * bias >=
                sub.edges[1].edge->length + sub.edges[3].edge->length) {
                split_u = true;
                split_v = false;
            } else {
                split_u = false;
                split_v = true;
            }
        }
        if (!split_u && !split_v) {
            alloc_subpatch(std::move(sub));
            return;
        }
        if ((split_u && (sub.edges[0].edge->T == 1 || sub.edges[2].edge->T == 1)) ||
            (!split_u && (sub.edges[1].edge->T == 1 || sub.edges[3].edge->T == 1))) {
            split_quad_into_triangles(std::move(sub));
            return;
        }
        SubPatch sub_a(sub);
        SubPatch sub_b(sub);
        for (int i = 0; i < 4; i++) {
            sub_a.edges[i].own_edge = sub_a.edges[i].own_vertex = false;
            sub_b.edges[i].own_edge = sub_b.edges[i].own_vertex = false;
        }
        SubPatch::Edge *sub_across_0, *sub_across_1, *sub_a_across_0, *sub_a_across_1, *sub_b_across_0,
            *sub_b_across_1, *sub_a_split, *sub_b_split;
        float2 *uv_a, *uv_b, *uv_c, *uv_d;
        if (split_u) {
            sub_across_0 = &sub.edges[0];
            sub_across_1 = &sub.edges[2];
            sub_a_across_0 = &sub_a.edges[0];
            sub_a_across_1 = &sub_a.edges[2];
            sub_b_across_0 = &sub_b.edges[0];
            sub_b_across_1 = &sub_b.edges[2];
            sub_a.edges[3].own_edge = sub.edges[3].own_edge;
            sub_a.edges[3].own_vertex = sub.edges[3].own_vertex;
            sub_b.edges[1].own_edge = sub.edges[1].own_edge;
            sub_b.edges[1].own_vertex = sub.edges[1].own_vertex;
            sub_a_split = &sub_a.edges[1];
            sub_b_split = &sub_b.edges[3];
            uv_a = &sub_a.uvs[2];
            uv_b = &sub_a.uvs[1];
            uv_c = &sub_b.uvs[3];
            uv_d = &sub_b.uvs[0];
        } else {
            sub_across_0 = &sub.edges[3];
            sub_across_1 = &sub.edges[1];
            sub_a_across_0 = &sub_a.edges[3];
            sub_a_across_1 = &sub_a.edges[1];
            sub_b_across_0 = &sub_b.edges[3];
            sub_b_across_1 = &sub_b.edges[1];
            sub_a.edges[2].own_edge = sub.edges[2].own_edge;
            sub_a.edges[2].own_vertex = sub.edges[2].own_vertex;
            sub_b.edges[0].own_edge = sub.edges[0].own_edge;
            sub_b.edges[0].own_vertex = sub.edges[0].own_vertex;
            sub_a_split = &sub_a.edges[0];
            sub_b_split = &sub_b.edges[2];
            uv_a = &sub_a.uvs[1];
            uv_b = &sub_a.uvs[0];
            uv_c = &sub_b.uvs[2];
            uv_d = &sub_b.uvs[3];
        }
        const float2 uv0 = split_edge(sub.patch, sub_across_0, sub_a_across_0, sub_b_across_0, *uv_d, *uv_b);
        const float2 uv1 = split_edge(sub.patch, sub_across_1, sub_b_across_1, sub_a_across_1, *uv_a, *uv_c);
        *uv_a = uv1;
        *uv_b = uv0;
        *uv_c = uv1;
        *uv_d = uv0;
        const int split_edge_depth = split_u ? std::max(sub.edges[1].edge->depth, sub.edges[3].edge->depth)
                                             : std::max(sub.edges[0].edge->depth, sub.edges[2].edge->depth);
        alloc_edge(sub_a_split, sub_across_0->mid_vert_index(), sub_across_1->mid_vert_index(), split_edge_depth,
                   true, false);
        alloc_edge(sub_b_split, sub_across_1->mid_vert_index(), sub_across_0->mid_vert_index(), split_edge_depth,
                   true, false);
        assign_edge_factor(sub_a_split->edge, sub.patch, uv0, uv1);
        split_quad(std::move(sub_a));
        split_quad(std::move(sub_b));
    }

    void split_quad_into_triangles(SubPatch&& sub)
    {
        SubPatch sub_a(sub);
        SubPatch sub_b(sub);
        sub_a.shape = SubPatch::TRIANGLE;
        sub_b.shape = SubPatch::TRIANGLE;
        for (int i = 0; i < 4; i++) {
            sub_a.edges[i].own_edge = sub_a.edges[i].own_vertex = false;
            sub_b.edges[i].own_edge = sub_b.edges[i].own_vertex = false;
        }
        const int split_edge_depth = std::max({sub.edges[0].edge->depth, sub.edges[1].edge->depth,
                                               sub.edges[2].edge->depth, sub.edges[3].edge->depth});
        sub_a.edges[0] = sub.edges[0];
        sub_a.edges[1] = sub.edges[1];
        sub_a.uvs[0] = sub.uvs[0];
        sub_a.uvs[1] = sub.uvs[1];
        sub_a.uvs[2] = sub.uvs[2];
        alloc_edge(&sub_a.edges[2], sub.edges[2].start_vert_index(), sub.edges[0].start_vert_index(),
                   split_edge_depth, true, false);
        sub_b.edges[1] = sub.edges[2];
        sub_b.edges[2] = sub.edges[3];
        sub_b.uvs[0] = sub.uvs[0];
        sub_b.uvs[1] = sub.uvs[2];
        sub_b.uvs[2] = sub.uvs[3];
        alloc_edge(&sub_b.edges[0], sub.edges[0].start_vert_index(), sub.edges[2].start_vert_index(),
                   split_edge_depth, true, false);
        assign_edge_factor(sub_b.edges[0].edge, sub.patch, sub.uvs[0], sub.uvs[2]);
        split_triangle(std::move(sub_a));
        split_triangle(std::move(sub_b));
    }

    void split_triangle(SubPatch&& sub)
    {
        resolve_edge_factors(sub);
        const bool do_split =
            sub.edges[0].edge->must_split() || sub.edges[1].edge->must_split() || sub.edges[2].edge->must_split();
        if (!do_split) {
            alloc_subpatch(std::move(sub));
            return;
        }
        const float bias = 1.00012345f;
        float max_length = 0.0f;
        int split_index_0 = -1;
        for (int i = 0; i < 3; i++) {
            if (sub.edges[i].edge->must_split() && (split_index_0 == -1 || sub.edges[i].edge->length > max_length)) {
                split_index_0 = i;
                max_length = sub.edges[i].edge->length * bias;
            }
        }
        SubPatch sub_a(sub);
        SubPatch sub_b(sub);
        for (int i = 0; i < 4; i++) {
            sub_a.edges[i].own_edge = sub_a.edges[i].own_vertex = false;
            sub_b.edges[i].own_edge = sub_b.edges[i].own_vertex = false;
        }
        const int split_index_1 = (split_index_0 + 1) % 3;
        const int split_index_2 = (split_index_0 + 2) % 3;
        sub_a.edges[2] = sub.edges[split_index_2];
        sub_b.edges[1] = sub.edges[split_index_1];
        const float2 uv_split = split_edge(sub.patch, &sub.edges[split_index_0], &sub_a.edges[0], &sub_b.edges[0],
                                           sub.uvs[split_index_0], sub.uvs[split_index_1]);
        sub_a.uvs[0] = sub.uvs[split_index_0];
        sub_a.uvs[1] = uv_split;
        sub_a.uvs[2] = sub.uvs[split_index_2];
        sub_b.uvs[0] = uv_split;
        sub_b.uvs[1] = sub.uvs[split_index_1];
        sub_b.uvs[2] = sub.uvs[split_index_2];
        const int vsplit = sub.edges[split_index_0].mid_vert_index();
        const int vopposite = sub.edges[split_index_2].start_vert_index();
        const int split_edge_depth = sub.edges[split_index_0].edge->depth + 1;
        alloc_edge(&sub_a.edges[1], vsplit, vopposite, split_edge_depth, true, false);
        alloc_edge(&sub_b.edges[2], vopposite, vsplit, split_edge_depth, true, false);
        assign_edge_factor(sub_a.edges[1].edge, sub.patch, uv_split, sub.uvs[split_index_2]);
        split_triangle(std::move(sub_a));
        split_triangle(std::move(sub_b));
    }

    void split_quad(const SubdFace& face, int face_index, const Patch* patch)
    {
        const int* corners = params.mesh->face_corners();
        const int v0 = corners[face.start_corner + 0];
        const int v1 = corners[face.start_corner + 1];
        const int v2 = corners[face.start_corner + 2];
        const int v3 = corners[face.start_corner + 3];
        const int depth = -1;
        SubPatch subpatch(patch, face_index);
        alloc_edge(&subpatch.edges[0], v0, v1, depth, true, true);
        alloc_edge(&subpatch.edges[1], v1, v2, depth, true, true);
        alloc_edge(&subpatch.edges[2], v2, v3, depth, true, true);
        alloc_edge(&subpatch.edges[3], v3, v0, depth, true, true);
        // Forces a split in both axis for quads, needed to match split of ngons into quads.
        subpatch.edges[0].edge->T = DSPLIT_NON_UNIFORM;
        subpatch.edges[3].edge->T = DSPLIT_NON_UNIFORM;
        subpatch.edges[2].edge->T = DSPLIT_NON_UNIFORM;
        subpatch.edges[1].edge->T = DSPLIT_NON_UNIFORM;
        split_quad(std::move(subpatch));
    }

    void split_ngon(const SubdFace& face, int face_index, const Patch* patches, size_t stride)
    {
        const int* corners = params.mesh->face_corners();
        const int v2 = alloc_verts(1);
        const int depth = 0;
        std::vector<SubPatch::Edge> nedges(size_t(face.num_corners));
        for (int corner = 0; corner < face.num_corners; corner++) {
            const int v = corners[face.start_corner + corner];
            const int vnext = corners[face.start_corner + mod(corner + 1, face.num_corners)];
            alloc_edge(&nedges[size_t(corner)], v, vnext, depth, true, true);
            if (nedges[size_t(corner)].edge->mid_vert_index == -1)
                nedges[size_t(corner)].edge->mid_vert_index = alloc_verts(1);
        }
        for (int corner = 0; corner < face.num_corners; corner++) {
            const Patch* patch = reinterpret_cast<const Patch*>(reinterpret_cast<const char*>(patches) +
                                                                size_t(corner) * stride);
            SubPatch::Edge& edge3 = nedges[size_t(mod(corner + face.num_corners - 1, face.num_corners))];
            SubPatch::Edge& edge0 = nedges[size_t(corner)];
            const int v0 = edge0.start_vert_index();
            const int v1 = edge0.mid_vert_index();
            const int v3 = edge3.mid_vert_index();
            SubPatch subpatch(patch, face_index, corner);
            alloc_edge(&subpatch.edges[0], v0, v1, depth, false, false);
            alloc_edge(&subpatch.edges[1], v1, v2, depth, true, false);
            alloc_edge(&subpatch.edges[2], v2, v3, depth, true, corner == 0);
            alloc_edge(&subpatch.edges[3], v3, v0, depth, false, false);
            subpatch.edges[0].own_edge = edge0.own_edge;
            subpatch.edges[0].own_vertex = edge0.own_vertex;
            subpatch.edges[3].own_edge = edge3.own_edge;
            subpatch.edges[3].own_vertex = edge3.own_edge;
            split_quad(std::move(subpatch));
        }
    }

public:
    explicit DiagSplit(const SubdParams& p) : params(p) {}

    // Patches: one per ptex face, `stride` bytes apart (Cycles' layout).
    void split_patches(const Patch* patches, size_t stride)
    {
        num_verts = params.mesh->num_base_verts();
        num_triangles = 0;
        owned_verts.assign(size_t(num_verts), false);
        for (int f = 0; f < params.mesh->num_faces(); f++) {
            const SubdFace& face = params.mesh->faces[size_t(f)];
            const Patch* patch = reinterpret_cast<const Patch*>(reinterpret_cast<const char*>(patches) +
                                                                size_t(face.ptex_offset) * stride);
            if (face.is_quad())
                split_quad(face, f, patch);
            else
                split_ngon(face, f, patch, stride);
        }
    }
    size_t get_num_subpatches() const { return subpatches.size(); }
    const SubPatch& get_subpatch(size_t i) const { return subpatches[i]; }
    int get_num_verts() const { return num_verts; }
    int get_num_triangles() const { return num_triangles; }
};

// ---- Attribute interpolation (subd/interpolation.cpp) -----------------------

struct SubdAttribute {
    std::function<void(int patch_index, int face_index, int corner, const int* index, const float2* uv, int num)>
        interp;
    std::vector<float> refined_data;
};

class SubdAttributeInterpolation {
    const ControlMesh& mesh;
    Output& out;
#ifdef PARHELION_OPENSUBDIV
    const OsdMesh* osd_mesh;
    const OsdData* osd_data;
#endif

public:
    std::vector<SubdAttribute> vertex_attributes;
    std::vector<SubdAttribute> triangle_attributes;

#ifdef PARHELION_OPENSUBDIV
    SubdAttributeInterpolation(const ControlMesh& m, Output& o, const OsdMesh* om, const OsdData* od)
        : mesh(m), out(o), osd_mesh(om), osd_data(od)
    {
    }
#else
    SubdAttributeInterpolation(const ControlMesh& m, Output& o) : mesh(m), out(o) {}
#endif

    void setup(int num_verts, int num_triangles)
    {
        out.attributes.resize(mesh.in.attributes.size());
        // Interpolators point into their own refined data: no reallocation.
        vertex_attributes.reserve(mesh.in.attributes.size());
        triangle_attributes.reserve(mesh.in.attributes.size());
        for (size_t a = 0; a < mesh.in.attributes.size(); a++) {
            const Attribute& attr = mesh.in.attributes[a];
            std::vector<float>& dst = out.attributes[a];
            switch (attr.domain) {
            case Attribute::point:
                dst.assign(size_t(num_verts) * size_t(attr.comps), 0.0f);
#ifdef PARHELION_OPENSUBDIV
                if (osd_data && attr.smooth_vertex) {
                    setup_vertex_smooth(int(a));
                    break;
                }
#endif
                setup_vertex_linear(int(a));
                break;
            case Attribute::corner:
                dst.assign(size_t(num_triangles) * 3 * size_t(attr.comps), 0.0f);
#ifdef PARHELION_OPENSUBDIV
                if (osd_data && osd_mesh->use_smooth_fvar(int(a))) {
                    bool done = false;
                    for (const auto& mf : osd_mesh->merged_fvars)
                        if (mf.attr == int(a)) {
                            setup_corner_smooth(int(a), mf.channel, mf.values);
                            done = true;
                        }
                    if (done)
                        break;
                }
#endif
                setup_corner_linear(int(a));
                break;
            case Attribute::face:
                dst = attr.data; // per control face; the loader maps triangles by tri_face
                break;
            }
        }
    }

private:
    void setup_vertex_linear(int a)
    {
        const Attribute& attr = mesh.in.attributes[size_t(a)];
        const float* subd_data = attr.data.data();
        float* mesh_data = out.attributes[size_t(a)].data();
        const int n = attr.comps;
        const ControlMesh* m = &mesh;
        SubdAttribute sa;
        sa.interp = [m, subd_data, mesh_data, n](int, int face_index, int corner, const int* vert_index,
                                                 const float2* vert_uv, int vert_num) {
            const int* corners = m->face_corners();
            const SubdFace& face = m->faces[size_t(face_index)];
            float v0[4], v1[4], v2[4], v3[4];
            auto read = [&](float* dst, int vert) {
                for (int k = 0; k < n; k++)
                    dst[k] = subd_data[size_t(vert) * size_t(n) + size_t(k)];
            };
            if (face.is_quad()) {
                read(v0, corners[face.start_corner + 0]);
                read(v1, corners[face.start_corner + 1]);
                read(v2, corners[face.start_corner + 2]);
                read(v3, corners[face.start_corner + 3]);
                for (int i = 0; i < vert_num; i++) {
                    const float2 uv = vert_uv[i];
                    for (int k = 0; k < n; k++)
                        mesh_data[size_t(vert_index[i]) * size_t(n) + size_t(k)] =
                            interp(interp(v0[k], v1[k], uv.x), interp(v3[k], v2[k], uv.x), uv.y);
                }
            } else {
                float center[4] = {0, 0, 0, 0}, tmp[4];
                for (int j = 0; j < face.num_corners; j++) {
                    read(tmp, corners[face.start_corner + j]);
                    for (int k = 0; k < n; k++)
                        center[k] += tmp[k];
                }
                for (int k = 0; k < n; k++)
                    center[k] /= float(face.num_corners);
                float vc[4], vp[4], vn[4];
                read(vc, corners[face.start_corner + corner]);
                read(tmp, corners[face.start_corner + mod(corner - 1, face.num_corners)]);
                for (int k = 0; k < n; k++)
                    vp[k] = 0.5f * (vc[k] + tmp[k]);
                read(tmp, corners[face.start_corner + mod(corner + 1, face.num_corners)]);
                for (int k = 0; k < n; k++)
                    vn[k] = 0.5f * (vc[k] + tmp[k]);
                for (int i = 0; i < vert_num; i++) {
                    const float2 uv = vert_uv[i];
                    for (int k = 0; k < n; k++)
                        mesh_data[size_t(vert_index[i]) * size_t(n) + size_t(k)] =
                            interp(interp(vc[k], vn[k], uv.x), interp(vp[k], center[k], uv.x), uv.y);
                }
            }
        };
        vertex_attributes.push_back(std::move(sa));
    }

    void setup_corner_linear(int a)
    {
        const Attribute& attr = mesh.in.attributes[size_t(a)];
        const float* subd_data = attr.data.data();
        float* mesh_data = out.attributes[size_t(a)].data();
        const int n = attr.comps;
        const ControlMesh* m = &mesh;
        SubdAttribute sa;
        sa.interp = [m, subd_data, mesh_data, n](int, int face_index, int corner, const int* triangle_index,
                                                 const float2* triangle_uv, int triangle_num) {
            const SubdFace& face = m->faces[size_t(face_index)];
            auto read = [&](float* dst, int c) {
                for (int k = 0; k < n; k++)
                    dst[k] = subd_data[size_t(c) * size_t(n) + size_t(k)];
            };
            float v0[4], v1[4], v2[4], v3[4];
            if (face.is_quad()) {
                read(v0, face.start_corner + 0);
                read(v1, face.start_corner + 1);
                read(v2, face.start_corner + 2);
                read(v3, face.start_corner + 3);
            } else {
                float center[4] = {0, 0, 0, 0}, tmp[4];
                for (int j = 0; j < face.num_corners; j++) {
                    read(tmp, face.start_corner + j);
                    for (int k = 0; k < n; k++)
                        center[k] += tmp[k];
                }
                for (int k = 0; k < n; k++)
                    center[k] /= float(face.num_corners);
                // As the quad case: v0 corner, v1 next, v2 center, v3 prev.
                read(v0, face.start_corner + corner);
                read(tmp, face.start_corner + mod(corner + 1, face.num_corners));
                for (int k = 0; k < n; k++)
                    v1[k] = 0.5f * (v0[k] + tmp[k]);
                read(tmp, face.start_corner + mod(corner - 1, face.num_corners));
                for (int k = 0; k < n; k++)
                    v3[k] = 0.5f * (v0[k] + tmp[k]);
                for (int k = 0; k < n; k++)
                    v2[k] = center[k];
            }
            for (int i = 0; i < triangle_num; i++)
                for (int j = 0; j < 3; j++) {
                    const float2 uv = triangle_uv[i * 3 + j];
                    for (int k = 0; k < n; k++)
                        mesh_data[(size_t(triangle_index[i]) * 3 + size_t(j)) * size_t(n) + size_t(k)] =
                            interp(interp(v0[k], v1[k], uv.x), interp(v3[k], v2[k], uv.x), uv.y);
                }
        };
        triangle_attributes.push_back(std::move(sa));
    }

#ifdef PARHELION_OPENSUBDIV
    template <int N> void setup_vertex_smooth_n(int a)
    {
        const Attribute& attr = mesh.in.attributes[size_t(a)];
        const int num_refiner_verts = osd_data->refiner->GetNumVerticesTotal();
        const int num_local_points = osd_data->patch_table->GetNumLocalPoints();
        const int num_base_verts = mesh.num_base_verts();
        vertex_attributes.emplace_back();
        SubdAttribute& sa = vertex_attributes.back();
        sa.refined_data.assign(size_t(num_refiner_verts + num_local_points) * N, 0.0f);
        auto* subd_data = reinterpret_cast<OsdValue<N>*>(sa.refined_data.data());
        for (int i = 0; i < num_base_verts; i++)
            for (int k = 0; k < N; k++)
                subd_data[i].value[k] = attr.data[size_t(i) * N + size_t(k)];
        Far::PrimvarRefiner primvar_refiner(*osd_data->refiner);
        OsdValue<N>* src = subd_data;
        for (int i = 0; i < osd_data->refiner->GetMaxLevel(); i++) {
            OsdValue<N>* dest = src + osd_data->refiner->GetLevel(i).GetNumVertices();
            primvar_refiner.Interpolate(i + 1, src, dest);
            src = dest;
        }
        if (num_local_points)
            osd_data->patch_table->ComputeLocalPointValues(subd_data, subd_data + num_refiner_verts);
        float* mesh_data = out.attributes[size_t(a)].data();
        const OsdData* od = osd_data;
        const OsdValue<N>* data = subd_data;
        sa.interp = [od, data, mesh_data](int patch_index, int, int, const int* vert_index, const float2* vert_uv,
                                          int vert_num) {
            for (int i = 0; i < vert_num; i++) {
                const float2 uv = vert_uv[i];
                const Far::PatchTable::PatchHandle& handle =
                    *od->patch_map->FindPatch(patch_index, double(uv.x), double(uv.y));
                float p_weights[20], du_weights[20], dv_weights[20];
                od->patch_table->EvaluateBasis(handle, uv.x, uv.y, p_weights, du_weights, dv_weights);
                Far::ConstIndexArray cv = od->patch_table->GetPatchVertices(handle);
                float value[N] = {};
                for (int k = 0; k < cv.size(); k++)
                    for (int c = 0; c < N; c++)
                        value[c] += data[cv[k]].value[c] * p_weights[k];
                for (int c = 0; c < N; c++)
                    mesh_data[size_t(vert_index[i]) * N + size_t(c)] = value[c];
            }
        };
    }

    void setup_vertex_smooth(int a)
    {
        switch (mesh.in.attributes[size_t(a)].comps) {
        case 1: setup_vertex_smooth_n<1>(a); break;
        case 2: setup_vertex_smooth_n<2>(a); break;
        case 3: setup_vertex_smooth_n<3>(a); break;
        default: setup_vertex_smooth_n<4>(a); break;
        }
    }

    void setup_corner_smooth(int a, int channel, const std::vector<float2>& merged_values)
    {
        const int num_refiner_fvars = osd_data->refiner->GetNumFVarValuesTotal(channel);
        const int num_local_points = osd_data->patch_table->GetNumLocalPointsFaceVarying(channel);
        const int num_base_fvars = osd_data->refiner->GetLevel(0).GetNumFVarValues(channel);
        triangle_attributes.emplace_back();
        SubdAttribute& sa = triangle_attributes.back();
        sa.refined_data.assign(size_t(num_refiner_fvars + num_local_points) * 2, 0.0f);
        auto* refined = reinterpret_cast<OsdValue<2>*>(sa.refined_data.data());
        for (int i = 0; i < num_base_fvars; i++) {
            refined[i].value[0] = merged_values[size_t(i)].x;
            refined[i].value[1] = merged_values[size_t(i)].y;
        }
        Far::PrimvarRefiner primvar_refiner(*osd_data->refiner);
        OsdValue<2>* src = refined;
        for (int i = 0; i < osd_data->refiner->GetMaxLevel(); i++) {
            OsdValue<2>* dest = src + osd_data->refiner->GetLevel(i).GetNumFVarValues(channel);
            primvar_refiner.InterpolateFaceVarying(i + 1, src, dest, channel);
            src = dest;
        }
        if (num_local_points)
            osd_data->patch_table->ComputeLocalPointValuesFaceVarying(refined, refined + num_refiner_fvars, channel);
        float* mesh_data = out.attributes[size_t(a)].data();
        const OsdData* od = osd_data;
        const OsdValue<2>* data = refined;
        sa.interp = [od, data, mesh_data, channel](int patch_index, int, int, const int* triangle_index,
                                                   const float2* triangle_uv, int triangle_num) {
            for (int i = 0; i < triangle_num; i++)
                for (int j = 0; j < 3; j++) {
                    const float2 uv = triangle_uv[i * 3 + j];
                    const Far::PatchTable::PatchHandle& handle =
                        *od->patch_map->FindPatch(patch_index, double(uv.x), double(uv.y));
                    float p_weights[20], du_weights[20], dv_weights[20];
                    od->patch_table->EvaluateBasisFaceVarying(handle, uv.x, uv.y, p_weights, du_weights, dv_weights,
                                                              nullptr, nullptr, nullptr, channel);
                    Far::ConstIndexArray cv = od->patch_table->GetPatchFVarValues(handle, channel);
                    float vx = 0.0f, vy = 0.0f;
                    for (int k = 0; k < cv.size(); k++) {
                        vx += data[cv[k]].value[0] * p_weights[k];
                        vy += data[cv[k]].value[1] * p_weights[k];
                    }
                    const size_t o = (size_t(triangle_index[i]) * 3 + size_t(j)) * 2;
                    mesh_data[o] = vx;
                    mesh_data[o + 1] = vy;
                }
        };
    }
#endif
};

// ---- EdgeDice (subd/dice.cpp) -----------------------------------------------

// A diced vertex at a motion step: (patch, step, uv) -> P, N.
using MotionEval = std::function<void(const Patch*, size_t, float2, float3*, float3*)>;

class EdgeDice {
    SubdParams params;
    SubdAttributeInterpolation& interpolation;
    Output& out;
    MotionEval motion_eval;

public:
    EdgeDice(const SubdParams& p, int num_verts, int num_triangles, SubdAttributeInterpolation& i, Output& o,
             size_t motion_steps = 0, MotionEval me = {})
        : params(p), interpolation(i), out(o), motion_eval(std::move(me))
    {
        out.P.assign(size_t(num_verts), float3{0, 0, 0});
        out.N.assign(size_t(num_verts), float3{0, 0, 1});
        out.motion_P.assign(motion_steps, std::vector<float3>(size_t(num_verts), float3{0, 0, 0}));
        out.motion_N.assign(motion_steps, std::vector<float3>(size_t(num_verts), float3{0, 0, 1}));
        out.triangles.assign(size_t(num_triangles) * 3, 0);
        out.tri_face.assign(size_t(num_triangles), 0);
        out.tri_smooth.assign(size_t(num_triangles), 1);
        interpolation.setup(num_verts, num_triangles);
    }

    void dice(const DiagSplit& split)
    {
        const size_t n = split.get_num_subpatches();
        const size_t chunk = 8, blocks = (n + chunk - 1) / chunk;
        // Sides first: tessellation reads these, and each is owned by one subpatch.
        dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
          for (size_t i = b * chunk; i < std::min(n, (b + 1) * chunk); i++) {
              const SubPatch& sub = split.get_subpatch(i);
              if (sub.shape == SubPatch::TRIANGLE)
                  tri_set_sides(sub);
              else
                  quad_set_sides(sub);
          }
        });
        dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
          for (size_t i = b * chunk; i < std::min(n, (b + 1) * chunk); i++) {
              const SubPatch& sub = split.get_subpatch(i);
              if (sub.shape == SubPatch::TRIANGLE)
                  tri_dice(sub);
              else
                  quad_dice(sub);
          }
        });
    }

private:
    void set_vertex(const SubPatch& sub, int index, float2 uv)
    {
        float3 P, N;
        sub.patch->eval(&P, nullptr, nullptr, &N, uv.x, uv.y);
        out.P[size_t(index)] = P;
        out.N[size_t(index)] = N;
        for (size_t s = 0; s < out.motion_P.size(); s++)
            motion_eval(sub.patch, s, uv, &out.motion_P[s][size_t(index)], &out.motion_N[s][size_t(index)]);
        for (const SubdAttribute& attr : interpolation.vertex_attributes)
            attr.interp(sub.patch->patch_index, sub.face_index, sub.corner, &index, &uv, 1);
    }

    void set_triangle(const SubPatch& sub, int triangle_index, int v0, int v1, int v2, float2 uv0, float2 uv1,
                      float2 uv2)
    {
        out.triangles[size_t(triangle_index) * 3 + 0] = v0;
        out.triangles[size_t(triangle_index) * 3 + 1] = v1;
        out.triangles[size_t(triangle_index) * 3 + 2] = v2;
        out.tri_face[size_t(triangle_index)] = sub.face_index;
        out.tri_smooth[size_t(triangle_index)] = sub.patch->smooth ? 1 : 0;
        float2 uv[3] = {uv0, uv1, uv2};
        for (const SubdAttribute& attr : interpolation.triangle_attributes)
            attr.interp(sub.patch->patch_index, sub.face_index, sub.corner, &triangle_index, uv, 1);
    }

    void stitch(const SubPatch& sub, int& triangle_index, int edge, int inner_T, float2 inner_uv, float2 outer_uv,
                float2 inner_uv_step, float2 outer_uv_step)
    {
        const int outer_T = sub.edges[edge].edge->T;
        for (int i = 0, j = 0; i < inner_T || j < outer_T;) {
            const int v0 = sub.get_vert_along_grid_edge(edge, i);
            const int v1 = sub.get_vert_along_edge(edge, j);
            int v2;
            const float2 uv0 = sub.map_uv(inner_uv);
            const float2 uv1 = sub.map_uv(outer_uv);
            float2 uv2;
            if (j == outer_T) {
                v2 = sub.get_vert_along_grid_edge(edge, ++i);
                inner_uv += inner_uv_step;
                uv2 = sub.map_uv(inner_uv);
            } else if (i == inner_T) {
                v2 = sub.get_vert_along_edge(edge, ++j);
                outer_uv += outer_uv_step;
                uv2 = sub.map_uv(outer_uv);
            } else {
                const int v2_a = sub.get_vert_along_edge(edge, j + 1);
                const int v2_b = sub.get_vert_along_grid_edge(edge, i + 1);
                const float len_a = len_squared(out.P[size_t(v0)] - out.P[size_t(v2_a)]);
                const float len_b = len_squared(out.P[size_t(v1)] - out.P[size_t(v2_b)]);
                if (len_a < len_b) {
                    v2 = v2_a;
                    outer_uv += outer_uv_step;
                    uv2 = sub.map_uv(outer_uv);
                    j++;
                } else {
                    v2 = v2_b;
                    inner_uv += inner_uv_step;
                    uv2 = sub.map_uv(inner_uv);
                    i++;
                }
            }
            set_triangle(sub, triangle_index++, v0, v1, v2, uv0, uv1, uv2);
        }
    }

    void add_grid_triangles_and_stitch(const SubPatch& sub, int Mu, int Mv)
    {
        const float du = 1.0f / float(Mu);
        const float dv = 1.0f / float(Mv);
        const int off = sub.inner_grid_vert_offset;
        int triangle_index = sub.triangles_offset;
        for (int j = 1; j < Mv; j++) {
            for (int i = 1; i < Mu; i++) {
                const float u = float(i) * du;
                const float v = float(j) * dv;
                set_vertex(sub, off + (i - 1) + (j - 1) * (Mu - 1), sub.map_uv(float2{u, v}));
                if (i < Mu - 1 && j < Mv - 1) {
                    const int i1 = off + (i - 1) + (j - 1) * (Mu - 1);
                    const int i2 = off + i + (j - 1) * (Mu - 1);
                    const int i3 = off + i + j * (Mu - 1);
                    const int i4 = off + (i - 1) + j * (Mu - 1);
                    const float2 uv1 = sub.map_uv(float2{u, v});
                    const float2 uv2 = sub.map_uv(float2{u + du, v});
                    const float2 uv3 = sub.map_uv(float2{u + du, v + dv});
                    const float2 uv4 = sub.map_uv(float2{u, v + dv});
                    set_triangle(sub, triangle_index++, i1, i2, i3, uv1, uv2, uv3);
                    set_triangle(sub, triangle_index++, i1, i3, i4, uv1, uv3, uv4);
                }
            }
        }
        for (int edge = 0; edge < 4; edge++) {
            const int outer_T = sub.edges[edge].edge->T;
            const int inner_T = (edge % 2) == 0 ? Mu - 2 : Mv - 2;
            const float ot = 1.0f / float(outer_T);
            switch (edge) {
            case 0: stitch(sub, triangle_index, edge, inner_T, {du, dv}, {0, 0}, {du, 0}, {ot, 0}); break;
            case 1: stitch(sub, triangle_index, edge, inner_T, {1.0f - du, dv}, {1, 0}, {0, dv}, {0, ot}); break;
            case 2:
                stitch(sub, triangle_index, edge, inner_T, {1.0f - du, 1.0f - dv}, {1, 1}, {-du, 0}, {-ot, 0});
                break;
            default: stitch(sub, triangle_index, edge, inner_T, {du, 1.0f - dv}, {0, 1}, {0, -dv}, {0, -ot}); break;
            }
        }
    }

    void add_triangle_strip(const SubPatch& sub, int left_edge, int right_edge)
    {
        const int left_T = sub.edges[left_edge].edge->T;
        const int right_T = sub.edges[right_edge].edge->T;
        float2 left_uv, right_uv, left_uv_step, right_uv_step;
        if (right_edge == 0) {
            left_uv = float2{0, 1};
            right_uv = float2{0, 0};
            left_uv_step = float2{1.0f / float(left_T), 0};
            right_uv_step = float2{1.0f / float(right_T), 0};
        } else {
            left_uv = float2{0, 0};
            right_uv = float2{1, 0};
            left_uv_step = float2{0, 1.0f / float(left_T)};
            right_uv_step = float2{0, 1.0f / float(right_T)};
        }
        int triangle_index = sub.triangles_offset;
        for (int i = 0, j = 0; i < left_T || j < right_T;) {
            const int v0 = sub.get_vert_along_edge_reverse(left_edge, i);
            const int v1 = sub.get_vert_along_edge(right_edge, j);
            int v2;
            const float2 uv0 = sub.map_uv(left_uv);
            const float2 uv1 = sub.map_uv(right_uv);
            float2 uv2;
            if (j == right_T) {
                v2 = sub.get_vert_along_edge_reverse(left_edge, ++i);
                left_uv += left_uv_step;
                uv2 = sub.map_uv(left_uv);
            } else if (i == left_T) {
                v2 = sub.get_vert_along_edge(right_edge, ++j);
                right_uv += right_uv_step;
                uv2 = sub.map_uv(right_uv);
            } else {
                const int v2_a = sub.get_vert_along_edge(right_edge, j + 1);
                const int v2_b = sub.get_vert_along_edge_reverse(left_edge, i + 1);
                const float len_a = len_squared(out.P[size_t(v0)] - out.P[size_t(v2_a)]);
                const float len_b = len_squared(out.P[size_t(v1)] - out.P[size_t(v2_b)]);
                if (len_a < len_b) {
                    v2 = v2_a;
                    right_uv += right_uv_step;
                    uv2 = sub.map_uv(right_uv);
                    j++;
                } else {
                    v2 = v2_b;
                    left_uv += left_uv_step;
                    uv2 = sub.map_uv(left_uv);
                    i++;
                }
            }
            set_triangle(sub, triangle_index++, v0, v1, v2, uv0, uv1, uv2);
        }
    }

    void quad_set_sides(const SubPatch& sub)
    {
        for (int edge = 0; edge < 4; edge++) {
            const int t = sub.edges[edge].edge->T;
            const int i_start = sub.edges[edge].own_vertex ? 0 : 1;
            const int i_end = sub.edges[edge].own_edge ? t : 1;
            for (int i = i_start; i < i_end; i++) {
                const float f = float(i) / float(t);
                float2 uv;
                switch (edge) {
                case 0: uv = float2{f, 0}; break;
                case 1: uv = float2{1, f}; break;
                case 2: uv = float2{1.0f - f, 1}; break;
                default: uv = float2{0, 1.0f - f}; break;
                }
                set_vertex(sub, sub.get_vert_along_edge(edge, i), sub.map_uv(uv));
            }
        }
    }

    void quad_dice(const SubPatch& sub)
    {
        const int Mu = std::max(sub.edges[0].edge->T, sub.edges[2].edge->T);
        const int Mv = std::max(sub.edges[3].edge->T, sub.edges[1].edge->T);
        if (Mv == 1)
            add_triangle_strip(sub, 2, 0);
        else if (Mu == 1)
            add_triangle_strip(sub, 3, 1);
        else
            add_grid_triangles_and_stitch(sub, Mu, Mv);
    }

    void tri_set_sides(const SubPatch& sub)
    {
        for (int edge = 0; edge < 3; edge++) {
            const int t = sub.edges[edge].edge->T;
            const int i_start = sub.edges[edge].own_vertex ? 0 : 1;
            const int i_end = sub.edges[edge].own_edge ? t : 1;
            for (int i = i_start; i < i_end; i++) {
                const float f = float(i) / float(t);
                float2 uv;
                switch (edge) {
                case 0: uv = float2{f, 0}; break;
                case 1: uv = float2{1.0f - f, f}; break;
                default: uv = float2{0, 1.0f - f}; break;
                }
                set_vertex(sub, sub.get_vert_along_edge(edge, i), sub.map_uv(uv));
            }
        }
    }

    void tri_dice(const SubPatch& sub)
    {
        const int M = std::max(std::max(sub.edges[0].edge->T, sub.edges[1].edge->T), sub.edges[2].edge->T);
        const float d = 1.0f / float(M + 1);
        int triangle_index = sub.triangles_offset;
        if (M == 1) {
            set_triangle(sub, triangle_index++, sub.edges[0].start_vert_index(), sub.edges[1].start_vert_index(),
                         sub.edges[2].start_vert_index(), sub.map_uv({0, 0}), sub.map_uv({1, 0}), sub.map_uv({0, 1}));
            return;
        }
        if (M == 2) {
            int num_split = 0, split_0 = -1;
            for (int i = 0; i < 3; i++)
                if (sub.edges[i].edge->T == 2) {
                    num_split++;
                    if (split_0 == -1)
                        split_0 = i;
                }
            if (split_0 == 0 && sub.edges[2].edge->T == 2)
                split_0 = 2;
            const int split_1 = (split_0 + 1) % 3;
            const int split_2 = (split_0 + 2) % 3;
            const int v[3] = {sub.edges[0].start_vert_index(), sub.edges[1].start_vert_index(),
                              sub.edges[2].start_vert_index()};
            const int mid_v[3] = {sub.get_vert_along_edge(0, 1), sub.get_vert_along_edge(1, 1),
                                  sub.get_vert_along_edge(2, 1)};
            const float2 uv[3] = {sub.map_uv({0, 0}), sub.map_uv({1, 0}), sub.map_uv({0, 1})};
            const float2 mid_uv[3] = {sub.map_uv({0.5f, 0}), sub.map_uv({0.5f, 0.5f}), sub.map_uv({0, 0.5f})};
            if (num_split == 3) {
                set_triangle(sub, triangle_index++, v[0], mid_v[0], mid_v[2], uv[0], mid_uv[0], mid_uv[2]);
                set_triangle(sub, triangle_index++, v[1], mid_v[1], mid_v[0], uv[1], mid_uv[1], mid_uv[0]);
                set_triangle(sub, triangle_index++, v[2], mid_v[2], mid_v[1], uv[2], mid_uv[2], mid_uv[1]);
                set_triangle(sub, triangle_index++, mid_v[0], mid_v[1], mid_v[2], mid_uv[0], mid_uv[1], mid_uv[2]);
            } else {
                set_triangle(sub, triangle_index++, v[split_0], mid_v[split_0], v[split_2], uv[split_0],
                             mid_uv[split_0], uv[split_2]);
                if (num_split == 1) {
                    set_triangle(sub, triangle_index++, mid_v[split_0], v[split_1], v[split_2], mid_uv[split_0],
                                 uv[split_1], uv[split_2]);
                } else {
                    set_triangle(sub, triangle_index++, mid_v[split_0], v[split_1], mid_v[split_1], mid_uv[split_0],
                                 uv[split_1], mid_uv[split_1]);
                    set_triangle(sub, triangle_index++, mid_v[split_0], mid_v[split_1], v[split_2], mid_uv[split_0],
                                 mid_uv[split_1], uv[split_2]);
                }
            }
            return;
        }
        const int inner_M = M - 2;
        for (int j = 0; j < inner_M; j++) {
            for (int i = 0; i < j + 1; i++) {
                const int i_next = i + 1, j_next = j + 1;
                const float2 inner_uv{d, d};
                const int v0 = sub.get_inner_grid_vert_triangle(i, j);
                const int v1 = sub.get_inner_grid_vert_triangle(i_next, j_next);
                const int v2 = sub.get_inner_grid_vert_triangle(i, j_next);
                const float2 uv0 = sub.map_uv(inner_uv + float2{float(i), float(j - i)} * d);
                const float2 uv1 = sub.map_uv(inner_uv + float2{float(i_next), float(j - i)} * d);
                const float2 uv2 = sub.map_uv(inner_uv + float2{float(i), float(j_next - i)} * d);
                set_vertex(sub, v0, uv0);
                if (j == inner_M - 1) {
                    set_vertex(sub, v1, uv1);
                    set_vertex(sub, v2, uv2);
                }
                set_triangle(sub, triangle_index++, v0, v1, v2, uv0, uv1, uv2);
                if (i < j) {
                    const int v3 = sub.get_inner_grid_vert_triangle(i_next, j);
                    const float2 uv3 = sub.map_uv(inner_uv + float2{float(i_next), float(j - i_next)} * d);
                    set_vertex(sub, v3, uv3);
                    set_triangle(sub, triangle_index++, v0, v3, v1, uv0, uv3, uv1);
                }
            }
        }
        for (int edge = 0; edge < 3; edge++) {
            const float ot = 1.0f / float(sub.edges[edge].edge->T);
            switch (edge) {
            case 0: stitch(sub, triangle_index, edge, inner_M, {d, d}, {0, 0}, {d, 0}, {ot, 0}); break;
            case 1:
                stitch(sub, triangle_index, edge, inner_M, {1.0f - 2.0f * d, d}, {1, 0}, {-d, d}, {-ot, ot});
                break;
            default: stitch(sub, triangle_index, edge, inner_M, {d, 1.0f - 2.0f * d}, {0, 1}, {0, -d}, {0, -ot}); break;
            }
        }
    }
};

} // namespace

// ---- Camera (scene/camera.cpp world_to_raster_size) ------------------------

float DicingCamera::world_to_raster_size(float3 P) const
{
    // Cycles' camera space: +Z forward, from Blender's camera (-Z forward).
    const simd_float4x4 worldtocam_b = simd_inverse(camera_to_world);
    auto to_camera = [&](float3 p) {
        float3 c = transform_point(worldtocam_b, p);
        return float3{c.x, c.y, -c.z};
    };
    const float3 full_dx{(right - left) / width, 0, 0};
    const float3 full_dy{0, (top - bottom) / height, 0};
    float res = 1.0f;
    if (type == orthographic) {
        res = std::min(len(full_dx), len(full_dy));
        if (offscreen_scale > 1.0f) {
            const float3 p = to_camera(P);
            const float3 v1{right, top, 0}, v2{left, bottom, 0};
            float3 c;
            c.x = std::max(v2.x, std::min(v1.x, p.x));
            c.y = std::max(v2.y, std::min(v1.y, p.y));
            c.z = std::max(0.0f, p.z);
            float f_dist = len(p - c) / std::sqrt((v1.x * v1.x + v1.y * v1.y) * 0.5f);
            if (f_dist < 0.0f)
                f_dist = len(p - c) / std::sqrt((v2.x * v2.x + v2.y * v2.y) * 0.5f);
            if (f_dist > 0.0f)
                res += res * f_dist * (offscreen_scale - 1.0f);
        }
        return res;
    }
    if (type == panorama) {
        // Cycles differentiates the centre ray; an equal-angle estimate here.
        const float dist = len(to_camera(P));
        return dist * (pano_fov > 0.0f ? pano_fov : 2.0f * float(M_PI)) / width;
    }
    // Perspective: as if the point were straight ahead, with the pixel steps
    // in world space as Cycles' full_dx/full_dy (camera.cpp update).
    const float3 Pcamera{(left + right) * 0.5f, (bottom + top) * 0.5f, 1.0f};
    const float3 Ddiff = transform_direction(camera_to_world, float3{Pcamera.x, Pcamera.y, -Pcamera.z});
    const float3 wdx = transform_direction(camera_to_world, full_dx);
    const float3 wdy = transform_direction(camera_to_world, full_dy);
    const float3 dx = len_squared(wdx) < len_squared(wdy) ? wdx : wdy;
    const float3 dDdx = normalize(Ddiff + dx) - normalize(Ddiff);
    const float dist = len(to_camera(P));
    const float3 D = normalize(Ddiff);
    res = len(dist * dDdx - dot(dist * dDdx, D) * D);
    if (offscreen_scale > 1.0f) {
        const float3 p = to_camera(P);
        const float3 frustum_right_normal = normalize(float3{1, 0, -right});
        const float3 frustum_top_normal = normalize(float3{0, 1, -top});
        const float3 frustum_left_normal = normalize(float3{-1, 0, left});
        const float3 frustum_bottom_normal = normalize(float3{0, -1, bottom});
        float f_dist = 0.0f;
        const float r = dot(p, frustum_right_normal), t = dot(p, frustum_top_normal);
        const float l = dot(p, frustum_left_normal), b = dot(p, frustum_bottom_normal);
        if (r <= 0.0f && l <= 0.0f && t <= 0.0f && b <= 0.0f) {
            f_dist = 0.0f;
        } else if (r > 0.0f && l > 0.0f && t > 0.0f && b > 0.0f) {
            f_dist = len(p);
        } else {
            const float3 along[4] = {float3{-frustum_right_normal.z, 0, frustum_right_normal.x},
                                     float3{frustum_left_normal.z, 0, -frustum_left_normal.x},
                                     float3{0, -frustum_top_normal.z, frustum_top_normal.y},
                                     float3{0, frustum_bottom_normal.z, -frustum_bottom_normal.y}};
            const float dists[4] = {r, l, t, b};
            bool test_o = false;
            for (int i = 0; i < 4; i++)
                if (dists[i] > 0.0f) {
                    if (dot(p, along[i]) >= 0.0f)
                        f_dist = std::max(f_dist, dists[i]);
                    else
                        test_o = true;
                }
            if (test_o)
                f_dist = f_dist > 0.0f ? std::min(f_dist, len(p)) : len(p);
        }
        if (f_dist > 0.0f)
            res += len(dDdx - dot(dDdx, D) * D) * f_dist * (offscreen_scale - 1.0f);
    }
    return res;
}

// ---- Mesh::tessellate (scene/mesh_subdivision.cpp) --------------------------

static void build_linear_patches(const ControlMesh& mesh, const std::vector<float3>& verts,
                                 std::vector<LinearQuadPatch>& patches);

bool tessellate(const Input& in, const DicingCamera* camera, Output& out, std::string* error)
{
    ControlMesh mesh(in);
    if (mesh.num_faces() == 0)
        return true;
    size_t corners = 0;
    for (int n : in.face_sizes) {
        if (n < 3) {
            if (error)
                *error = "a face with fewer than 3 corners";
            return false;
        }
        corners += size_t(n);
    }
    if (corners != in.corner_verts.size()) {
        if (error)
            *error = "face sizes do not add up to the corner count";
        return false;
    }
    for (int v : in.corner_verts)
        if (v < 0 || size_t(v) >= in.verts.size()) {
            if (error)
                *error = "corner vertex out of range";
            return false;
        }
    for (const auto& mv : in.motion_verts)
        if (mv.size() != in.verts.size()) {
            if (error)
                *error = "a motion step's vertex count differs";
            return false;
        }
    const size_t steps = in.motion_verts.size();

    SubdParams params;
    params.mesh = &mesh;
    params.dicing_rate = std::max(in.dicing_rate, 1e-6f);
    params.max_level = std::clamp(in.max_level, 0, 30);
    if (in.use_camera && camera) {
        params.camera = camera;
        params.objecttoworld = in.objecttoworld;
    }

    Scheme scheme = in.scheme;
#ifdef PARHELION_OPENSUBDIV
    OsdMesh osd_mesh(mesh);
    OsdData osd_data;
    if (scheme == Scheme::catmull_clark) {
        osd_data.build(osd_mesh);
        if (!osd_data.refiner || !osd_data.patch_table || !osd_data.patch_map) {
            if (error)
                *error = "OpenSubdiv rejected the mesh's topology";
            return false;
        }
    }
#else
    scheme = Scheme::linear; // as Cycles without OpenSubdiv
    (void)scheme;
#endif

    const int num_patches = mesh.num_ptex;
#ifdef PARHELION_OPENSUBDIV
    if (scheme == Scheme::catmull_clark) {
        std::vector<OsdPatch> patches(static_cast<size_t>(num_patches), OsdPatch(osd_data));
        OsdPatch* patch = patches.data();
        for (int f = 0; f < mesh.num_faces(); f++) {
            const SubdFace& face = mesh.faces[size_t(f)];
            const int n = face.is_quad() ? 1 : face.num_corners;
            for (int c = 0; c < n; c++, patch++) {
                patch->patch_index = face.ptex_offset + c;
                patch->from_ngon = !face.is_quad();
                patch->shader = face.shader;
                patch->smooth = face.smooth;
            }
        }
        DiagSplit split(params);
        split.split_patches(patches.data(), sizeof(OsdPatch));
        SubdAttributeInterpolation interpolation(mesh, out, &osd_mesh, &osd_data);
        const OsdData* od = &osd_data;
        EdgeDice dice(params, split.get_num_verts(), split.get_num_triangles(), interpolation, out, steps,
                      [od](const Patch* p, size_t s, float2 uv, float3* P, float3* N) {
                          osd_eval(*od, od->motion_refined[s], p->patch_index, uv.x, uv.y, P, nullptr, nullptr, N);
                      });
        dice.dice(split);
        return true;
    }
#endif
    std::vector<LinearQuadPatch> patches(static_cast<size_t>(num_patches));
    std::vector<std::vector<LinearQuadPatch>> motion_patches(steps, patches);
    build_linear_patches(mesh, in.verts, patches);
    for (size_t s = 0; s < steps; s++)
        build_linear_patches(mesh, in.motion_verts[s], motion_patches[s]);
    DiagSplit split(params);
    split.split_patches(patches.data(), sizeof(LinearQuadPatch));
#ifdef PARHELION_OPENSUBDIV
    SubdAttributeInterpolation interpolation(mesh, out, nullptr, nullptr);
#else
    SubdAttributeInterpolation interpolation(mesh, out);
#endif
    const LinearQuadPatch* base = patches.data();
    const auto* mp = &motion_patches;
    EdgeDice dice(params, split.get_num_verts(), split.get_num_triangles(), interpolation, out, steps,
                  [base, mp](const Patch* p, size_t s, float2 uv, float3* P, float3* N) {
                      const size_t i = size_t(static_cast<const LinearQuadPatch*>(p) - base);
                      (*mp)[s][i].eval(P, nullptr, nullptr, N, uv.x, uv.y);
                  });
    dice.dice(split);
    return true;
}

// The linear patches of the cage with vertices `verts` (one per quad, one
// per n-gon corner), as Cycles' Mesh::tessellate without OpenSubdiv.
static void build_linear_patches(const ControlMesh& mesh, const std::vector<float3>& verts,
                                 std::vector<LinearQuadPatch>& patches)
{
    LinearQuadPatch* patch = patches.data();
    const int* fc = mesh.face_corners();
    for (int f = 0; f < mesh.num_faces(); f++) {
        const SubdFace& face = mesh.faces[size_t(f)];
        if (face.is_quad()) {
            float3* hull = patch->hull;
            patch->patch_index = face.ptex_offset;
            patch->from_ngon = false;
            hull[0] = verts[size_t(fc[face.start_corner + 0])];
            hull[1] = verts[size_t(fc[face.start_corner + 1])];
            hull[2] = verts[size_t(fc[face.start_corner + 3])];
            hull[3] = verts[size_t(fc[face.start_corner + 2])];
            patch->shader = face.shader;
            patch->smooth = face.smooth;
            patch++;
        } else {
            float3 center{0, 0, 0};
            const float inv = 1.0f / float(face.num_corners);
            for (int c = 0; c < face.num_corners; c++)
                center += verts[size_t(fc[face.start_corner + c])] * inv;
            for (int c = 0; c < face.num_corners; c++) {
                float3* hull = patch->hull;
                patch->patch_index = face.ptex_offset + c;
                patch->from_ngon = true;
                patch->shader = face.shader;
                patch->smooth = face.smooth;
                const int v0 = fc[face.start_corner + mod(c + 0, face.num_corners)];
                const int v1 = fc[face.start_corner + mod(c + 1, face.num_corners)];
                const int v3 = fc[face.start_corner + mod(c + face.num_corners - 1, face.num_corners)];
                hull[0] = verts[size_t(v0)];
                hull[1] = 0.5f * (verts[size_t(v0)] + verts[size_t(v1)]);
                hull[2] = 0.5f * (verts[size_t(v3)] + verts[size_t(v0)]);
                hull[3] = center;
                patch++;
            }
        }
    }
}

} // namespace parhelion::subd
