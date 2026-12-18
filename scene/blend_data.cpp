#include "scene/blend_data.h"

#include "kernel/svm/types.h"
#include "scene/svm_compiler.h"
#include "subd/subd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace parhelion {

namespace fs = std::filesystem;
using json::Value;

namespace {

// Blender axes to PARHELION (glTF) axes: (x, y, z) -> (x, z, -y).
inline float3 to_gl(const float* v) { return float3{v[0], v[2], -v[1]}; }

simd_float4x4 axes_matrix()
{
    return simd_matrix(simd_make_float4(1, 0, 0, 0), simd_make_float4(0, 0, -1, 0), simd_make_float4(0, 1, 0, 0),
                       simd_make_float4(0, 0, 0, 1));
}

// A Blender matrix, row-major as Python reads it.
simd_float4x4 blender_matrix(const float* m)
{
    simd_float4x4 r;
    for (int row = 0; row < 4; row++)
        for (int c = 0; c < 4; c++)
            r.columns[c][row] = m[row * 4 + c];
    return r;
}

class Reader {
public:
    Reader(const fs::path& path) : path_(path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open " + path.string());
        f.seekg(0, std::ios::end);
        data_.resize(size_t(f.tellg()));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(data_.data()), std::streamsize(data_.size())))
            throw std::runtime_error("cannot read " + path.string());
    }

    // `count` elements of T at the byte offset `off` (a JSON number).
    template <typename T>
    std::vector<T> get(const Value& off, size_t count, const char* what) const
    {
        if (off.type() != Value::Type::Number)
            throw std::runtime_error(std::string("missing array ") + what);
        double o = off.num();
        size_t bytes = count * sizeof(T);
        if (o < 0 || o != std::floor(o) || size_t(o) > data_.size() || bytes > data_.size() - size_t(o))
            throw std::runtime_error(std::string("array ") + what + " lies outside " + path_.filename().string());
        std::vector<T> v(count);
        if (bytes)
            std::memcpy(v.data(), data_.data() + size_t(o), bytes);
        return v;
    }

private:
    fs::path path_;
    std::vector<uint8_t> data_;
};

size_t count_of(const Value& rec, const char* key)
{
    double n = rec[key].num(-1);
    if (n < 0 || n != std::floor(n) || n > 4e9)
        throw std::runtime_error(std::string("bad count ") + key);
    return size_t(n);
}

struct Attr {
    std::string name;
    uint32_t type;
    int comps;
    int domain; // 0 point, 1 corner, 2 face
    std::vector<float> data;
};

// Per-vertex tangents from UV gradients (Lengyel), for meshes whose UV map
// had no MikkTSpace tangents (n-gons); as the glTF loader makes them.
void generate_tangents(Mesh& m)
{
    std::vector<float3> t(m.positions.size(), float3{0, 0, 0}), b(m.positions.size(), float3{0, 0, 0});
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        uint32_t a = m.indices[i], c1 = m.indices[i + 1], c2 = m.indices[i + 2];
        float3 e1 = m.positions[c1] - m.positions[a], e2 = m.positions[c2] - m.positions[a];
        float2 d1 = m.uvs[c1] - m.uvs[a], d2 = m.uvs[c2] - m.uvs[a];
        float det = d1.x * d2.y - d2.x * d1.y;
        if (std::fabs(det) < 1e-20f)
            continue;
        float r = 1.0f / det;
        float3 tt = (e1 * d2.y - e2 * d1.y) * r;
        float3 bb = (e2 * d1.x - e1 * d2.x) * r * -1.0f; // v points down: +bitangent follows +v up
        for (uint32_t k : {a, c1, c2}) {
            t[k] += tt;
            b[k] += bb;
        }
    }
    m.tangents.assign(m.positions.size(), float4{0, 0, 0, 1});
    for (size_t i = 0; i < m.positions.size(); i++) {
        float3 n = m.normals.empty() ? float3{0, 0, 1} : m.normals[i];
        float3 tt = t[i] - n * simd::dot(n, t[i]);
        float len = simd::length(tt);
        tt = len > 0.0f ? tt / len : float3{0, 0, 0};
        float sign = simd::dot(simd::cross(n, tt), b[i]) < 0.0f ? -1.0f : 1.0f;
        m.tangents[i] = float4{tt.x, tt.y, tt.z, sign};
    }
}

// A manifest attribute's type (export.py _ATTRIBUTE_TYPES): FLOAT4 holds quaternions (w, x, y,
// z, as Cycles stores them) and tangents (kSvmTangentPrefix).
uint32_t attribute_type(const std::string& type)
{
    return type == "FLOAT2"         ? K_ATTR_FLOAT2
           : type == "FLOAT_VECTOR" ? K_ATTR_FLOAT3
           : type == "FLOAT4"       ? K_ATTR_FLOAT4
           : type == "FLOAT_COLOR"  ? K_ATTR_RGBA
                                    : K_ATTR_FLOAT;
}

// A Curves object (M6 step 5; blender/parhelion/export.py write_curves):
// keys (positions, radius), each curve's first key and material slot, and
// Curves Info Random per curve.
Mesh load_curves(const Value& rec, const Reader& rd, const std::vector<uint32_t>& slots, uint32_t default_material,
                 const Reader* motion_rd = nullptr)
{
    Mesh m;
    m.name = rec["name"].str();
    const size_t K = count_of(rec, "keys"), N = count_of(rec, "curves");
    std::vector<float> pos = rd.get<float>(rec["positions"], K * 3, "positions");
    std::vector<float> rad = rd.get<float>(rec["radius"], K, "radius");
    m.curve_first = rd.get<uint32_t>(rec["curve_first"], N, "curve_first");
    std::vector<uint32_t> cmat = rd.get<uint32_t>(rec["curve_materials"], N, "curve_materials");
    if (!rec["random"].is_null())
        m.curve_random = rd.get<float>(rec["random"], N, "random");
    m.curve_keys.resize(K);
    for (size_t k = 0; k < K; k++) {
        float3 p = to_gl(&pos[k * 3]);
        m.curve_keys[k] = float4{p.x, p.y, p.z, rad[k]};
    }
    m.curve_material.resize(N);
    for (size_t c = 0; c < N; c++)
        m.curve_material[c] = cmat[c] < slots.size() ? slots[cmat[c]] : (slots.empty() ? default_material : slots.back());
    if (N > 0 && std::find(m.curve_material.begin(), m.curve_material.end(), UINT32_MAX) != m.curve_material.end())
        throw std::runtime_error("curves '" + m.name + "' have no material");
    if (!rec["normals"].is_null()) {
        std::vector<float> nrm = rd.get<float>(rec["normals"], K * 3, "normals");
        m.curve_normals.resize(K);
        for (size_t k = 0; k < K; k++)
            m.curve_normals[k] = to_gl(&nrm[k * 3]);
    }
    // Attributes (export.py write_curves, write_particle_hair): POINT per key, CURVE per
    // curve (repeated on its keys: Cycles' ATTR_ELEMENT_CURVE reads the same at every key).
    // render_uv: the UV map Cycles makes ATTR_STD_UV.
    for (const Value& a : rec["attributes"].arr()) {
        const std::string& domain = a["domain"].str();
        const bool per_curve = domain == "CURVE";
        const int comps = int(a["comps"].num());
        if ((!per_curve && domain != "POINT") || comps < 1 || comps > 4)
            throw std::runtime_error("curves '" + m.name + "': attribute " + a["name"].str() + " has a bad layout");
        const size_t n = per_curve ? N : K;
        std::vector<float> d = rd.get<float>(a["data"], n * size_t(comps), "attribute");
        const std::string& type = a["type"].str();
        MeshAttribute ma;
        ma.name = a["name"].str();
        ma.type = attribute_type(type);
        ma.data.resize(K);
        for (size_t c = 0; c < N; c++) {
            const size_t e = c + 1 < N ? m.curve_first[c + 1] : K;
            for (size_t k = m.curve_first[c]; k < e && k < K; k++) {
                const size_t i = per_curve ? c : k;
                float4 v{0, 0, 0, comps == 4 ? 0.0f : 1.0f}; // as load_mesh stores them
                for (int j = 0; j < comps; j++)
                    v[j] = d[i * size_t(comps) + size_t(j)];
                ma.data[k] = v;
            }
        }
        m.attributes.push_back(std::move(ma));
    }
    m.render_uv = rec["uv_render"].str();
    m.render_color = rec["color_render"].str();
    // Particle hair: the emitter mesh's texture space, for Generated (its .parhelion_orco
    // attribute: each strand's first key, Cycles' sync_particle_hair).
    const Value& tl = rec["texspace_location"];
    const Value& ts = rec["texspace_size"];
    if (tl.is_array() && tl.size() == 3 && ts.is_array() && ts.size() == 3) {
        m.has_texspace = true;
        m.texspace_location = float3{float(tl[0].num()), float(tl[1].num()), float(tl[2].num())};
        m.texspace_size = float3{float(ts[0].num()), float(ts[1].num()), float(ts[2].num())};
    }
    m.curve_ribbon = rec["shape"].str() == "RIBBONS";
    m.curve_linear = rec["linear"].type() == Value::Type::Bool && rec["linear"].boolean();
    // Deformation motion blur (export.py _deform_motion): keys and radii at
    // each motion step, as Cycles' motion curve keys.
    const Value& mo = rec["motion"];
    if (mo.is_object()) {
        const Reader& mrd = motion_rd ? *motion_rd : rd;
        const size_t S = count_of(mo, "steps");
        const Value& mp = mo["positions"];
        const Value& mr = mo["radius"];
        if (S < 2 || !mp.is_array() || mp.size() != S || !mr.is_array() || mr.size() != S)
            throw std::runtime_error("curves '" + m.name + "': bad motion steps");
        m.motion_steps = uint32_t(S);
        m.motion_curve_keys.resize(S * K);
        for (size_t st = 0; st < S; st++) {
            std::vector<float> sp = mrd.get<float>(mp[st], K * 3, "motion positions");
            std::vector<float> sr = mrd.get<float>(mr[st], K, "motion radius");
            for (size_t k = 0; k < K; k++) {
                float3 p = to_gl(&sp[k * 3]);
                m.motion_curve_keys[st * K + k] = float4{p.x, p.y, p.z, sr[k]};
            }
        }
    }
    return m;
}

// A point cloud (blender/parhelion/export.py write_points): positions and
// radii, Blender's point attributes. Every point takes the first material
// slot, as Cycles' sync (blender/pointcloud.cpp: shader 0).
Mesh load_points(const Value& rec, const Reader& rd, const std::vector<uint32_t>& slots, uint32_t default_material,
                 const Reader* motion_rd = nullptr)
{
    Mesh m;
    m.name = rec["name"].str();
    const size_t N = count_of(rec, "points");
    std::vector<float> pos = rd.get<float>(rec["positions"], N * 3, "positions");
    m.point_radius = rd.get<float>(rec["radius"], N, "radius");
    const uint32_t mat = slots.empty() ? default_material : slots[0];
    if (mat == UINT32_MAX)
        throw std::runtime_error("points '" + m.name + "' have no material");
    m.positions.resize(N);
    m.indices.resize(N * 3);
    m.tri_material.assign(N, mat);
    for (size_t i = 0; i < N; i++) {
        m.positions[i] = to_gl(&pos[i * 3]);
        m.indices[i * 3] = m.indices[i * 3 + 1] = m.indices[i * 3 + 2] = uint32_t(i);
    }
    const Value& tl = rec["texspace_location"];
    const Value& ts = rec["texspace_size"];
    if (tl.is_array() && tl.size() == 3 && ts.is_array() && ts.size() == 3) {
        m.has_texspace = true;
        m.texspace_location = float3{float(tl[0].num()), float(tl[1].num()), float(tl[2].num())};
        m.texspace_size = float3{float(ts[0].num()), float(ts[1].num()), float(ts[2].num())};
    }
    for (const Value& a : rec["attributes"].arr()) {
        if (a["domain"].str() != "POINT")
            continue;
        const std::string& type = a["type"].str();
        const int comps = int(a["comps"].num());
        if (comps < 1 || comps > 4)
            throw std::runtime_error("points '" + m.name + "': attribute " + a["name"].str() + " has a bad layout");
        std::vector<float> d = rd.get<float>(a["data"], N * size_t(comps), "attribute");
        MeshAttribute ma;
        ma.name = a["name"].str();
        ma.type = attribute_type(type);
        ma.data.resize(N);
        for (size_t i = 0; i < N; i++) {
            float4 v{0, 0, 0, comps == 4 ? 0.0f : 1.0f}; // as load_mesh stores them
            for (int k = 0; k < comps; k++)
                v[k] = d[i * size_t(comps) + size_t(k)];
            ma.data[i] = v;
        }
        m.attributes.push_back(std::move(ma));
    }
    m.render_color = rec["color_render"].str();
    // Gaussian splats (export.py write_points; Cycles' export_pointcloud_gsplat_attributes).
    const Value& gs = rec["gsplat"];
    if (gs.is_object()) {
        m.gsplat = true;
        std::vector<float> rb = rd.get<float>(gs["radiance_base"], N * 4, "splat radiance");
        std::vector<float> sc = rd.get<float>(gs["scale"], N * 3, "splat scale");
        std::vector<float> rq = rd.get<float>(gs["rotation"], N * 4, "splat rotation");
        const size_t nsh = gs["sh"].arr().size();
        if (nsh > 15)
            throw std::runtime_error("points '" + m.name + "': more than 15 spherical-harmonics coefficients");
        m.gsplat_so.resize(N);
        m.gsplat_rot.resize(N);
        m.gsplat_rad.resize(N);
        for (size_t i = 0; i < N; i++) {
            m.gsplat_so[i] = float4{sc[i * 3], sc[i * 3 + 1], sc[i * 3 + 2], rb[i * 4 + 3]};
            m.gsplat_rot[i] = float4{rq[i * 4], rq[i * 4 + 1], rq[i * 4 + 2], rq[i * 4 + 3]};
            m.gsplat_rad[i] = float4{rb[i * 4], rb[i * 4 + 1], rb[i * 4 + 2], nsh ? 15.0f : 0.0f};
            // Cycles' update_gsplat_radii ([3dgrt2024] Eq. 7): the sphere holding every
            // response above 0.01, none below that opacity.
            const float opacity = rb[i * 4 + 3];
            const float f = opacity < 0.01f ? 0.0f : std::sqrt(2.0f * std::log(opacity / 0.01f));
            m.point_radius[i] = std::max({std::fabs(f * sc[i * 3]), std::fabs(f * sc[i * 3 + 1]),
                                          std::fabs(f * sc[i * 3 + 2])});
        }
        // Spherical harmonics as Cycles stores them (PackedSphericalHarmonicsRest): all 15
        // coefficients once any is given, each a byte over [-1, 1]; absent ones a byte's zero.
        if (nsh) {
            auto quantise = [](float v) {
                const float r = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f);
                const int b = r <= 0.0f ? 0 : r > 1.0f - 0.5f / 255.0f ? 255 : int(255.0f * r + 0.5f);
                return float(b) * (1.0f / 255.0f) * 2.0f - 1.0f;
            };
            m.gsplat_sh.assign(15, std::vector<float4>(N, float4{quantise(0.0f), quantise(0.0f), quantise(0.0f), 0.0f}));
            for (size_t k = 0; k < nsh; k++) {
                std::vector<float> c = rd.get<float>(gs["sh"][k], N * 3, "splat spherical harmonics");
                for (size_t i = 0; i < N; i++)
                    m.gsplat_sh[k][i] = float4{quantise(c[i * 3]), quantise(c[i * 3 + 1]), quantise(c[i * 3 + 2]), 0.0f};
            }
        }
    }
    // Deformation motion blur (export.py _point_motion_steps): centres and
    // radii at each motion step, as Cycles' motion position and radius.
    const Value& mo = rec["motion"];
    if (mo.is_object()) {
        const Reader& mrd = motion_rd ? *motion_rd : rd;
        const size_t S = count_of(mo, "steps");
        const Value& mp = mo["positions"];
        const Value& mr = mo["radius"];
        if (S < 2 || !mp.is_array() || mp.size() != S || !mr.is_array() || mr.size() != S)
            throw std::runtime_error("points '" + m.name + "': bad motion steps");
        m.motion_steps = uint32_t(S);
        m.motion_points.resize(S * N);
        for (size_t st = 0; st < S; st++) {
            std::vector<float> sp = mrd.get<float>(mp[st], N * 3, "motion positions");
            std::vector<float> sr = mrd.get<float>(mr[st], N, "motion radius");
            for (size_t i = 0; i < N; i++) {
                float3 p = to_gl(&sp[i * 3]);
                // Splats keep their centre step's bound (their scale and opacity do not move).
                m.motion_points[st * N + i] = float4{p.x, p.y, p.z, m.gsplat ? m.point_radius[i] : sr[i]};
            }
        }
    }
    return m;
}

// motion_rd: where the record's deformation motion steps are (the main
// file; a mesh in a file of its own has its motion there), else rd.
// Cycles' adaptive subdivision (subd/subd.h): the control cage in `rec`
// diced into triangles, replacing the arrays load_mesh read. Positions,
// normals and UVs stay in Blender's axes, as the record's.
struct RawMesh {
    size_t V, C, T, F;
    std::vector<float>& pos;
    std::vector<uint32_t>& cv;
    int& ndom;
    std::vector<float>& nrm;
    std::vector<uint32_t>& tri;
    std::vector<uint32_t>& tri_face;
    std::vector<float>& uv;
    std::vector<float>& tan;
    std::vector<float>& sign;
    std::vector<Attr>& attrs;
    std::vector<uint8_t>& tri_smooth; // out: per diced triangle
    // out: deformation motion steps of the diced mesh (Blender space),
    // positions per vertex and normals per corner
    std::vector<std::vector<float>>& motion_pos;
    std::vector<std::vector<float>>& motion_nrm;
};

float row_major(const Value& v, int k) { return float(v[size_t(k)].num()); }

simd_float4x4 matrix_from_record(const Value& v)
{
    if (!v.is_array() || v.size() != 16)
        throw std::runtime_error("bad matrix");
    float m[16];
    for (int k = 0; k < 16; k++)
        m[k] = row_major(v, k);
    return blender_matrix(m);
}

void tessellate_mesh(const std::string& name, const Value& sd, const Reader& rd, RawMesh& raw,
                     const subd::DicingCamera* camera, std::vector<std::string>& notes, const Value& mo,
                     const Reader& mrd)
{
    subd::Input in;
    in.name = name;
    in.verts.resize(raw.V);
    for (size_t i = 0; i < raw.V; i++)
        in.verts[i] = subd::float3{raw.pos[i * 3], raw.pos[i * 3 + 1], raw.pos[i * 3 + 2]};
    std::vector<uint32_t> sizes = rd.get<uint32_t>(sd["face_sizes"], raw.F, "subdivision face sizes");
    in.face_sizes.assign(sizes.begin(), sizes.end());
    in.corner_verts.assign(raw.cv.begin(), raw.cv.end());
    std::vector<uint32_t> smooth = rd.get<uint32_t>(sd["face_smooth"], raw.F, "subdivision face smooth");
    in.face_smooth.assign(smooth.begin(), smooth.end());
    const std::string& scheme = sd["type"].str();
    in.scheme = scheme == "LINEAR" ? subd::Scheme::linear : subd::Scheme::catmull_clark;
    const std::string& bd = sd["boundary"].str();
    in.boundary = bd == "EDGE_ONLY" ? subd::Boundary::edge_only : subd::Boundary::edge_and_corner;
    static const std::map<std::string, subd::FVar> fvars = {
        {"LINEAR_NONE", subd::FVar::linear_none},       {"LINEAR_CORNERS_ONLY", subd::FVar::corners_only},
        {"LINEAR_CORNERS_PLUS1", subd::FVar::corners_plus1}, {"LINEAR_CORNERS_PLUS2", subd::FVar::corners_plus2},
        {"LINEAR_BOUNDARIES", subd::FVar::boundaries},  {"LINEAR_ALL", subd::FVar::linear_all}};
    auto fv = fvars.find(sd["fvar"].str());
    in.fvar = fv != fvars.end() ? fv->second : subd::FVar::corners_only;
    if (const Value& ce = sd["edge_creases"]; ce.is_object()) {
        const size_t n = count_of(ce, "count");
        std::vector<uint32_t> ev = rd.get<uint32_t>(ce["verts"], n * 2, "edge creases");
        std::vector<float> ew = rd.get<float>(ce["weights"], n, "edge crease weights");
        for (size_t i = 0; i < n; i++)
            in.edge_creases.push_back({int(ev[i * 2]), int(ev[i * 2 + 1]), ew[i]});
    }
    if (const Value& vc = sd["vert_creases"]; vc.is_object()) {
        const size_t n = count_of(vc, "count");
        std::vector<uint32_t> vi = rd.get<uint32_t>(vc["verts"], n, "vertex creases");
        std::vector<float> vw = rd.get<float>(vc["weights"], n, "vertex crease weights");
        for (size_t i = 0; i < n; i++)
            in.vert_creases.push_back({int(vi[i]), vw[i]});
    }
    in.dicing_rate = float(sd["dicing_rate"].num(1.0));
    in.max_level = int(sd["max_level"].num(12.0));
    in.use_camera = sd["space"].str() != "OBJECT";
    in.objecttoworld = matrix_from_record(sd["objecttoworld"]);
    if (in.use_camera && !camera) {
        notes.push_back("mesh '" + name + "': adaptive subdivision without a dicing camera; diced in object space");
        in.use_camera = false;
    }
    // Attributes: the render UV map first (a UV map: smooth face-varying),
    // then the record's.
    std::set<std::string> uv_maps;
    for (const Value& u : sd["uv_maps"].arr())
        uv_maps.insert(u.str());
    const bool has_uv = !raw.uv.empty();
    if (has_uv) {
        subd::Attribute a;
        a.domain = subd::Attribute::corner;
        a.comps = 2;
        a.smooth_fvar = true;
        a.data = raw.uv;
        in.attributes.push_back(std::move(a));
    }
    for (const Attr& at : raw.attrs) {
        subd::Attribute a;
        a.domain = at.domain == 0 ? subd::Attribute::point
                   : at.domain == 1 ? subd::Attribute::corner
                                    : subd::Attribute::face;
        a.comps = at.comps;
        a.smooth_fvar = at.domain == 1 && at.comps == 2 && uv_maps.count(at.name);
        a.smooth_vertex = at.domain == 0 && at.name == kOrcoAttribute; // Cycles' ATTR_STD_GENERATED
        a.data = at.data;
        in.attributes.push_back(std::move(a));
    }
    // Deformation motion blur (export.py _deform_motion: the cage at each
    // step), diced as the centre (Cycles' subd motion position attribute).
    if (mo.is_object()) {
        const size_t S = count_of(mo, "steps");
        const Value& mp = mo["positions"];
        if (S < 2 || !mp.is_array() || mp.size() != S)
            throw std::runtime_error("mesh '" + name + "': bad motion steps");
        in.motion_verts.resize(S);
        for (size_t st = 0; st < S; st++) {
            std::vector<float> sp = mrd.get<float>(mp[st], raw.V * 3, "motion positions");
            in.motion_verts[st].resize(raw.V);
            for (size_t i = 0; i < raw.V; i++)
                in.motion_verts[st][i] = subd::float3{sp[i * 3], sp[i * 3 + 1], sp[i * 3 + 2]};
        }
    }

    subd::Output out;
    std::string err;
    if (!subd::tessellate(in, camera, out, &err))
        throw std::runtime_error("mesh '" + name + "': adaptive subdivision failed: " + err);

    const size_t V = out.P.size(), T = out.tri_face.size(), C = T * 3;
    raw.V = V;
    raw.C = C;
    raw.T = T;
    raw.pos.resize(V * 3);
    for (size_t i = 0; i < V; i++) {
        raw.pos[i * 3] = out.P[i].x;
        raw.pos[i * 3 + 1] = out.P[i].y;
        raw.pos[i * 3 + 2] = out.P[i].z;
    }
    raw.cv.resize(C);
    raw.tri.resize(C);
    raw.tri_face.resize(T);
    raw.nrm.resize(C * 3);
    raw.ndom = 1; // per corner: smooth from the limit surface, flat from the triangle
    raw.tri_smooth.resize(T);
    for (size_t t = 0; t < T; t++) {
        raw.tri_face[t] = uint32_t(out.tri_face[t]);
        raw.tri_smooth[t] = out.tri_smooth[t] ? 1 : 0;
        const int* v = &out.triangles[t * 3];
        subd::float3 g = simd::cross(out.P[size_t(v[1])] - out.P[size_t(v[0])], out.P[size_t(v[2])] - out.P[size_t(v[0])]);
        float gl = simd::length(g);
        g = gl > 0.0f ? g / gl : subd::float3{0, 0, 1};
        for (int k = 0; k < 3; k++) {
            const size_t c = t * 3 + size_t(k);
            raw.cv[c] = uint32_t(v[k]);
            raw.tri[c] = uint32_t(c);
            const subd::float3 n = out.tri_smooth[t] ? out.N[size_t(v[k])] : g;
            raw.nrm[c * 3] = n.x;
            raw.nrm[c * 3 + 1] = n.y;
            raw.nrm[c * 3 + 2] = n.z;
        }
    }
    // Motion steps: as the centre, flat triangles from the step's own triangle.
    raw.motion_pos.assign(out.motion_P.size(), {});
    raw.motion_nrm.assign(out.motion_P.size(), {});
    for (size_t st = 0; st < out.motion_P.size(); st++) {
        const auto& P = out.motion_P[st];
        const auto& Nv = out.motion_N[st];
        std::vector<float>& mp = raw.motion_pos[st];
        std::vector<float>& mn = raw.motion_nrm[st];
        mp.resize(V * 3);
        for (size_t i = 0; i < V; i++) {
            mp[i * 3] = P[i].x;
            mp[i * 3 + 1] = P[i].y;
            mp[i * 3 + 2] = P[i].z;
        }
        mn.resize(C * 3);
        for (size_t t = 0; t < T; t++) {
            const int* v = &out.triangles[t * 3];
            subd::float3 g = simd::cross(P[size_t(v[1])] - P[size_t(v[0])], P[size_t(v[2])] - P[size_t(v[0])]);
            const float gl = simd::length(g);
            g = gl > 0.0f ? g / gl : subd::float3{0, 0, 1};
            for (int k = 0; k < 3; k++) {
                const size_t c = t * 3 + size_t(k);
                const subd::float3 n = out.tri_smooth[t] ? Nv[size_t(v[k])] : g;
                mn[c * 3] = n.x;
                mn[c * 3 + 1] = n.y;
                mn[c * 3 + 2] = n.z;
            }
        }
    }
    size_t ai = 0;
    if (has_uv)
        raw.uv = std::move(out.attributes[ai++]);
    raw.tan.clear(); // tangents follow the diced mesh (generate_tangents)
    raw.sign.clear();
    for (Attr& at : raw.attrs)
        at.data = std::move(out.attributes[ai++]);
}

Mesh load_mesh(const Value& rec, const Reader& rd, const std::vector<uint32_t>& slots, uint32_t default_material,
               std::vector<std::string>& notes, const Reader* motion_rd = nullptr,
               const subd::DicingCamera* dicing = nullptr)
{
    if (rec["kind"].str() == "curves")
        return load_curves(rec, rd, slots, default_material, motion_rd);
    if (rec["kind"].str() == "points")
        return load_points(rec, rd, slots, default_material, motion_rd);
    Mesh m;
    m.name = rec["name"].str();
    size_t V = count_of(rec, "vertices"), C = count_of(rec, "corners"), T = count_of(rec, "triangles");
    const size_t F = count_of(rec, "faces");
    std::vector<float> pos = rd.get<float>(rec["positions"], V * 3, "positions");
    std::vector<uint32_t> cv = rd.get<uint32_t>(rec["corner_verts"], C, "corner_verts");
    const std::string& nd = rec["normals_domain"].str();
    int ndom = nd == "POINT" ? 0 : nd == "FACE" ? 2 : 1; // as Attr::domain
    std::vector<float> nrm = rd.get<float>(rec["normals"], (ndom == 0 ? V : ndom == 2 ? F : C) * 3, "normals");
    std::vector<uint32_t> tri = rd.get<uint32_t>(rec["tri_corners"], T * 3, "tri_corners");
    std::vector<uint32_t> tri_face = rd.get<uint32_t>(rec["tri_faces"], T, "tri_faces");
    std::vector<uint32_t> face_mat = rd.get<uint32_t>(rec["face_materials"], F, "face_materials");
    std::vector<float> uv, tan, sign;
    const Value& uvr = rec["uv"];
    if (uvr.is_object()) {
        uv = rd.get<float>(uvr["data"], C * 2, "uv");
        if (!rec["tangents"].is_null()) {
            tan = rd.get<float>(rec["tangents"], C * 3, "tangents");
            sign = rd.get<float>(rec["tangent_signs"], C, "tangent_signs");
        }
        m.render_uv = uvr["name"].str();
    }
    m.render_color = rec["color_render"].str();
    const Value& tl = rec["texspace_location"];
    const Value& ts = rec["texspace_size"];
    if (ts.is_array() && ts.size() == 3 && tl.is_array() && tl.size() == 3) {
        m.has_texspace = true;
        m.texspace_location = float3{float(tl[0].num()), float(tl[1].num()), float(tl[2].num())};
        m.texspace_size = float3{float(ts[0].num()), float(ts[1].num()), float(ts[2].num())};
    }
    for (uint32_t v : cv)
        if (v >= V)
            throw std::runtime_error("mesh '" + m.name + "': corner vertex out of range");
    for (size_t i = 0; i < T; i++) {
        if (tri_face[i] >= F || tri[i * 3] >= C || tri[i * 3 + 1] >= C || tri[i * 3 + 2] >= C)
            throw std::runtime_error("mesh '" + m.name + "': triangle index out of range");
    }

    std::vector<Attr> attrs;
    for (const Value& a : rec["attributes"].arr()) {
        Attr at;
        at.name = a["name"].str();
        const std::string& type = a["type"].str();
        const std::string& domain = a["domain"].str();
        at.comps = int(a["comps"].num());
        at.type = attribute_type(type);
        at.domain = domain == "POINT" ? 0 : domain == "CORNER" ? 1 : domain == "FACE" ? 2 : -1;
        if (at.domain < 0 || at.comps < 1 || at.comps > 4)
            throw std::runtime_error("mesh '" + m.name + "': attribute " + at.name + " has a bad layout");
        size_t n = at.domain == 0 ? V : at.domain == 1 ? C : F;
        at.data = rd.get<float>(a["data"], n * size_t(at.comps), "attribute");
        // A UV map's MikkTSpace tangents (export.py: Blender's calc_tangents): object space in
        // glTF axes, as add_svm_tangents makes them.
        if (at.name.rfind(kSvmTangentPrefix, 0) == 0 && at.comps == 4)
            for (size_t i = 0; i < n; i++) {
                float3 t = to_gl(&at.data[i * 4]);
                at.data[i * 4] = t.x;
                at.data[i * 4 + 1] = t.y;
                at.data[i * 4 + 2] = t.z;
            }
        attrs.push_back(std::move(at));
    }

    // Cycles' normals and smooth flags (blender/mesh.cpp), for true
    // displacement (scene/displace.h): corner normals for the Corner
    // domain, else vertex normals; smooth faces from sharp_face
    // (export.py face_smooth), else all smooth unless the domain is Face.
    std::vector<uint8_t> tri_smooth;
    std::vector<std::vector<float>> diced_motion_pos, diced_motion_nrm; // tessellate_mesh's motion steps
    const bool diced = rec["subd"].is_object();
    m.corner_normals = ndom == 1 && !diced;
    if (const Value& sd = rec["subd"]; sd.is_object()) {
        RawMesh raw{V, C, T, F, pos, cv, ndom, nrm, tri, tri_face, uv, tan, sign, attrs, tri_smooth,
                    diced_motion_pos, diced_motion_nrm};
        tessellate_mesh(m.name, sd, rd, raw, dicing, notes, rec["motion"], motion_rd ? *motion_rd : rd);
        V = raw.V;
        C = raw.C;
        T = raw.T;
    } else {
        std::vector<uint32_t> fs;
        if (!rec["face_smooth"].is_null())
            fs = rd.get<uint32_t>(rec["face_smooth"], F, "face smooth flags");
        tri_smooth.resize(T);
        for (size_t t = 0; t < T; t++)
            tri_smooth[t] = fs.empty() ? (ndom == 2 ? 0 : 1) : (fs[tri_face[t]] ? 1 : 0);
    }
    m.tri_smooth = std::move(tri_smooth);

    // Weld corners: one vertex per Blender vertex and distinct set of corner
    // values (normal, UV, tangent, corner and face attributes).
    auto same = [&](uint32_t c, uint32_t f, uint32_t r, uint32_t fr) {
        if (ndom != 0 && std::memcmp(&nrm[(ndom == 1 ? c : f) * 3], &nrm[(ndom == 1 ? r : fr) * 3], 12) != 0)
            return false;
        if (!uv.empty() && std::memcmp(&uv[c * 2], &uv[r * 2], 8) != 0)
            return false;
        if (!tan.empty() && (std::memcmp(&tan[c * 3], &tan[r * 3], 12) != 0 || sign[c] != sign[r]))
            return false;
        for (const Attr& a : attrs) {
            if (a.domain == 0)
                continue;
            size_t i = a.domain == 1 ? c : f, j = a.domain == 1 ? r : fr;
            if (std::memcmp(&a.data[i * a.comps], &a.data[j * a.comps], size_t(a.comps) * 4) != 0)
                return false;
        }
        return true;
    };
    std::vector<uint32_t> first(V, UINT32_MAX), next, rep_corner, rep_face;
    std::vector<uint32_t> corner_out(C, UINT32_MAX);
    m.indices.reserve(T * 3);
    m.tri_material.reserve(T);
    for (size_t t = 0; t < T; t++) {
        uint32_t f = tri_face[t];
        for (int k = 0; k < 3; k++) {
            uint32_t c = tri[t * 3 + k];
            uint32_t out = corner_out[c];
            if (out == UINT32_MAX) {
                uint32_t v = cv[c];
                for (uint32_t o = first[v]; o != UINT32_MAX; o = next[o])
                    if (same(c, f, rep_corner[o], rep_face[o])) {
                        out = o;
                        break;
                    }
                if (out == UINT32_MAX) {
                    out = uint32_t(rep_corner.size());
                    rep_corner.push_back(c);
                    rep_face.push_back(f);
                    next.push_back(first[v]);
                    first[v] = out;
                }
                corner_out[c] = out;
            }
            m.indices.push_back(out);
        }
        uint32_t mat = default_material;
        if (!slots.empty())
            mat = slots[std::min<size_t>(face_mat[f], slots.size() - 1)];
        m.tri_material.push_back(mat);
    }

    const size_t N = rep_corner.size();
    m.source_vertex.resize(N);
    for (size_t o = 0; o < N; o++)
        m.source_vertex[o] = cv[rep_corner[o]];
    m.positions.resize(N);
    m.normals.resize(N);
    if (!uv.empty())
        m.uvs.resize(N);
    if (!tan.empty())
        m.tangents.resize(N);
    for (size_t o = 0; o < N; o++) {
        uint32_t c = rep_corner[o];
        m.positions[o] = to_gl(&pos[size_t(cv[c]) * 3]);
        float3 n = to_gl(&nrm[size_t(ndom == 0 ? cv[c] : ndom == 1 ? c : rep_face[o]) * 3]);
        float len = simd::length(n);
        m.normals[o] = len > 0.0f ? n / len : n; // zero: the kernel takes the face normal
        if (!uv.empty())
            m.uvs[o] = float2{uv[c * 2], 1.0f - uv[c * 2 + 1]};
        if (!tan.empty()) {
            float3 tt = to_gl(&tan[size_t(c) * 3]);
            m.tangents[o] = float4{tt.x, tt.y, tt.z, sign[c]};
        }
    }
    // Deformation motion blur (blender/parhelion/export.py _object_motion):
    // positions and normals at each motion step, welded as the centre's.
    // A diced mesh: its steps from tessellate_mesh (normals per corner).
    const Value& mo = rec["motion"];
    if (mo.is_object()) {
        const Reader& mrd = motion_rd ? *motion_rd : rd;
        const size_t S = count_of(mo, "steps");
        const Value& mp = mo["positions"];
        const Value& mn = mo["normals"];
        if (S < 2 || !mp.is_array() || mp.size() != S || (diced && diced_motion_pos.size() != S))
            throw std::runtime_error("mesh '" + m.name + "': bad motion steps");
        const bool has_n = diced || (mn.is_array() && mn.size() == S);
        const size_t nn = ndom == 0 ? V : ndom == 2 ? F : C;
        m.motion_steps = uint32_t(S);
        m.motion_positions.resize(S * N);
        if (has_n)
            m.motion_normals.resize(S * N);
        for (size_t st = 0; st < S; st++) {
            std::vector<float> sp = diced ? std::move(diced_motion_pos[st]) : mrd.get<float>(mp[st], V * 3, "motion positions");
            std::vector<float> sn;
            if (diced)
                sn = std::move(diced_motion_nrm[st]);
            else if (has_n)
                sn = mrd.get<float>(mn[st], nn * 3, "motion normals");
            for (size_t o = 0; o < N; o++) {
                uint32_t c = rep_corner[o];
                m.motion_positions[st * N + o] = to_gl(&sp[size_t(cv[c]) * 3]);
                if (has_n) {
                    float3 n = to_gl(&sn[size_t(ndom == 0 ? cv[c] : ndom == 1 ? c : rep_face[o]) * 3]);
                    float len = simd::length(n);
                    m.motion_normals[st * N + o] = len > 0.0f ? n / len : n;
                }
            }
        }
    }
    for (const Attr& a : attrs) {
        MeshAttribute ma;
        ma.name = a.name;
        ma.type = a.type;
        ma.data.resize(N);
        for (size_t o = 0; o < N; o++) {
            uint32_t c = rep_corner[o];
            size_t i = a.domain == 0 ? cv[c] : a.domain == 1 ? c : rep_face[o];
            float4 v{0, 0, 0, a.comps == 4 ? 0.0f : 1.0f}; // as the glTF loader stores them
            for (int k = 0; k < a.comps; k++)
                v[k] = a.data[i * size_t(a.comps) + size_t(k)];
            ma.data[o] = v;
        }
        m.attributes.push_back(std::move(ma));
    }
    if (!uv.empty() && tan.empty()) {
        generate_tangents(m);
        notes.push_back("mesh '" + m.name + "': no MikkTSpace tangents; generated per-vertex tangents");
    }
    return m;
}

} // namespace

void generate_mesh_tangents(Mesh& m) { generate_tangents(m); }

namespace {

float4 record_float4(const Value& v, float4 fallback)
{
    if (!v.is_array() || v.size() != 4)
        return fallback;
    return float4{float(v[0].num()), float(v[1].num()), float(v[2].num()), float(v[3].num())};
}

} // namespace

SceneCamera parse_camera_record(const Value& record, const std::string& view)
{
    // A stereo or multi-view eye: its own full record.
    const Value& cam = !view.empty() && record["views"].is_object() && record["views"][view].is_object()
                           ? record["views"][view]
                           : record;
    if (!view.empty() && &cam == &record && record["views"].is_object())
        throw std::runtime_error("the camera has no view \"" + view + "\"");
    const Value& mv = cam["matrix"];
    if (!mv.is_array() || mv.size() != 16)
        throw std::runtime_error("camera has no matrix");
    float mb[16];
    for (int k = 0; k < 16; k++)
        mb[k] = float(mv[size_t(k)].num());
    // The camera's own axes are Blender's (looks down -Z, +Y up), as
    // the glTF exporter writes cameras.
    SceneCamera sc;
    sc.xform = simd_mul(axes_matrix(), blender_matrix(mb));
    sc.yfov = float(cam["yfov"].num(0.7));
    Projection& p = sc.pano;
    if (const Value& pv = cam["panorama"]; pv.is_object()) {
        // Already in the kernel's terms (export.py camera_record).
        p.type = uint32_t(pv["type"].num(0.0));
        p.fov = float(pv["fov"].num(0.0));
        p.lens = float(pv["lens"].num(0.0));
        p.k0 = float(pv["k0"].num(0.0));
        p.range = record_float4(pv["range"], p.range);
        p.sensor_w = float(pv["sensor_w"].num(36.0));
        p.sensor_h = float(pv["sensor_h"].num(24.0));
    } else if (const Value& oh = cam["ortho_height"]; oh.type() == Value::Type::Number) {
        p.type = K_CAM_ORTHO;
        p.ortho_height = float(oh.num());
    }
    // Cycles' clipping (kernel/camera.h camera_clip_tmax), viewplane (lens
    // shift, pixel aspect) and spherical stereo.
    p.clip_start = float(cam["clip_start"].num(0.0));
    p.clip_end = float(cam["clip_end"].num(0.0));
    p.pixel_aspect = float(cam["pixel_aspect"].num(1.0));
    p.window = record_float4(cam["window"], p.window);
    p.stereo = record_float4(cam["stereo"], p.stereo);
    if (const Value& mo = cam["motion"]; mo.is_object()) {
        CameraMotion& m = p.motion;
        m.on = true;
        m.q_pre = record_float4(mo["q_pre"], m.q_pre);
        m.q_post = record_float4(mo["q_post"], m.q_post);
        m.t_pre = record_float4(mo["t_pre"], m.t_pre);
        m.t_post = record_float4(mo["t_post"], m.t_post);
        m.rolling = mo["rolling"].boolean(false);
        m.rolling_duration = float(mo["rolling_duration"].num(0.0));
        if (const Value& c = mo["shutter_curve"]; c.is_array())
            for (const Value& x : c.arr())
                m.shutter_curve.push_back(float(x.num()));
        // export.py camera_motion: q and t per step, open to close (only past three steps).
        if (const Value& st = mo["steps"]; st.is_array() && st.size() > 3) {
            for (const Value& s : st.arr()) {
                m.steps.push_back(record_float4(s["q"], float4{0, 0, 0, 1}));
                m.steps.push_back(record_float4(s["t"], float4{0, 0, 0, 1}));
            }
        }
    }
    return sc;
}

bool load_blend_data(const Value& index, const std::string& dir, Scene& scene, std::string* error,
                     std::vector<std::string>* warnings, BlendMeshCache* cache, const std::string& view,
                     uint32_t render_width, uint32_t render_height)
{
    try {
        if (index["format"].num() != 1)
            throw std::runtime_error("unknown blend data format " + std::to_string(index["format"].num()));
        Reader rd(fs::path(dir) / index["file"].str());
        Scene s;
        s.working_space = scene.working_space; // set by the caller, from the scene's settings

        for (const Value& mr : index["materials"].arr()) {
            Material m;
            m.name = mr["name"].str();
            const Value& c = mr["color"];
            if (c.is_array() && c.size() >= 3)
                m.base_color = float3{float(c[0].num()), float(c[1].num()), float(c[2].num())};
            m.metallic = float(mr["metallic"].num(m.metallic));
            m.roughness = float(mr["roughness"].num(m.roughness));
            m.pass_index = float(mr["pass_index"].num(0.0));
            m.crypto_id = float(mr["crypto"].num(0.0));
            s.materials.push_back(std::move(m));
        }
        uint32_t default_material = UINT32_MAX;
        auto get_default = [&] {
            if (default_material == UINT32_MAX) {
                Material m;
                m.name = "(no material)";
                s.materials.push_back(m);
                default_material = uint32_t(s.materials.size() - 1);
            }
            return default_material;
        };
        const size_t named = s.materials.size();

        std::vector<std::string> notes;
        std::map<std::string, Mesh> used;
        // Cycles' dicing camera for adaptive subdivision (export.py dicing_record).
        std::optional<subd::DicingCamera> dicing;
        if (const Value& dr = index["dicing"]; dr.is_object()) {
            subd::DicingCamera dc;
            const std::string& t = dr["type"].str();
            dc.type = t == "ORTHO"  ? subd::DicingCamera::orthographic
                      : t == "PANO" ? subd::DicingCamera::panorama
                                    : subd::DicingCamera::perspective;
            dc.camera_to_world = matrix_from_record(dr["matrix"]);
            const Value& fr = dr["frame"];
            if (fr.is_array() && fr.size() == 4) {
                dc.left = float(fr[0].num());
                dc.right = float(fr[1].num());
                dc.bottom = float(fr[2].num());
                dc.top = float(fr[3].num());
            }
            // The size rendered, unless the record is the viewport's own view (export.py
            // view_dicing_record: Cycles dices for the 3D view's region, not the render size).
            const bool view = dr["view"].boolean(false);
            dc.width = render_width && !view ? float(render_width) : float(std::max(1.0, dr["width"].num(1.0)));
            dc.height = render_height && !view ? float(render_height) : float(std::max(1.0, dr["height"].num(1.0)));
            dc.offscreen_scale = float(dr["offscreen_scale"].num(1.0));
            dc.pano_fov = float(dr["pano_fov"].num(0.0));
            dicing = dc;
        }
        const subd::DicingCamera* dicing_p = dicing ? &*dicing : nullptr;
        if (cache)
            cache->hits = cache->misses = 0;
        for (const Value& rec : index["meshes"].arr()) {
            std::vector<uint32_t> slots;
            bool any_empty = rec["materials"].size() == 0;
            for (const Value& v : rec["materials"].arr()) {
                double i = v.num(-1);
                if (i >= double(named))
                    throw std::runtime_error("mesh '" + rec["name"].str() + "' refers to a missing material");
                any_empty |= i < 0;
                slots.push_back(i < 0 ? UINT32_MAX : uint32_t(i));
            }
            uint32_t dm = any_empty ? get_default() : UINT32_MAX;
            for (uint32_t& sl : slots)
                if (sl == UINT32_MAX)
                    sl = dm;
            if (rec["file"].type() != Value::Type::String) {
                s.meshes.push_back(load_mesh(rec, rd, slots, dm, notes, nullptr, dicing_p));
                continue;
            }
            // A file of its own: cached by file and materials.
            fs::path f = fs::path(dir) / rec["file"].str();
            std::error_code ec;
            auto size = fs::file_size(f, ec);
            auto mtime = fs::last_write_time(f, ec).time_since_epoch().count();
            std::string key = f.string() + "|" + std::to_string(uint64_t(size)) + "|" + std::to_string(int64_t(mtime));
            for (uint32_t sl : slots)
                key += "|" + std::to_string(sl);
            key += "|" + std::to_string(dm);
            if (rec["motion"].is_object()) { // motion steps change with every export: not cached
                Reader mr(f);
                s.meshes.push_back(load_mesh(rec, mr, slots, dm, notes, &rd));
                continue;
            }
            if (cache) {
                auto it = cache->meshes.find(key);
                if (it != cache->meshes.end()) {
                    s.meshes.push_back(it->second);
                    used[key] = it->second;
                    cache->hits++;
                    continue;
                }
                cache->misses++;
            }
            Reader mr(f);
            s.meshes.push_back(load_mesh(rec, mr, slots, dm, notes));
            if (cache)
                used[key] = s.meshes.back();
        }
        if (cache)
            cache->meshes = std::move(used);

        const Value& ir = index["instances"];
        const size_t N = count_of(ir, "count");
        std::vector<uint32_t> mesh = rd.get<uint32_t>(ir["mesh"], N, "instance meshes");
        std::vector<float> mat = rd.get<float>(ir["matrices"], N * 16, "instance matrices");
        std::vector<float> col = rd.get<float>(ir["colors"], N * 4, "instance colours");
        std::vector<float> pass = rd.get<float>(ir["pass_index"], N, "instance pass indices");
        std::vector<float> rnd = rd.get<float>(ir["random"], N, "instance random values");
        // Passes (export.py): Cryptomatte object and asset ids (2N), light group indices into
        // "lightgroups" (N, -1 none).
        std::vector<float> crypto;
        if (!ir["crypto"].is_null())
            crypto = rd.get<float>(ir["crypto"], N * 2, "instance cryptomatte ids");
        std::vector<int32_t> lgroup;
        if (!ir["lightgroup"].is_null())
            lgroup = rd.get<int32_t>(ir["lightgroup"], N, "instance light groups");
        const Value& lgnames = ir["lightgroups"];
        std::vector<uint32_t> vis;
        if (!ir["visibility"].is_null())
            vis = rd.get<uint32_t>(ir["visibility"], N, "instance visibility");
        const Value& names = ir["names"];
        const Value& instancers = ir["instancer"]; // export.py: absent without instances
        // Object and Instancer attribute values (export.py instance_attribute_values):
        // K float4s per instance.
        std::vector<float> iattr;
        size_t K = 0;
        if (const Value& ia = ir["attributes"]; ia.is_object()) {
            for (size_t k = 0; k < ia["names"].size(); k++)
                s.instance_attribute_names.push_back(ia["names"][k].str());
            K = s.instance_attribute_names.size();
            if (K)
                iattr = rd.get<float>(ia["data"], N * K * 4, "instance attributes");
        }
        const simd_float4x4 C = axes_matrix(), Ci = simd_transpose(C);
        // Object motion blur (export.py _object_motion): keys per instance.
        std::vector<uint32_t> msteps;
        std::vector<float> mkeys;
        if (!ir["motion_steps"].is_null()) {
            msteps = rd.get<uint32_t>(ir["motion_steps"], N, "instance motion steps");
            size_t total = 0;
            for (uint32_t k : msteps)
                total += k;
            mkeys = rd.get<float>(ir["motion"], total * 16, "instance motion");
        }
        size_t mkey = 0;
        s.instances.reserve(N);
        for (size_t i = 0; i < N; i++) {
            if (mesh[i] >= s.meshes.size())
                throw std::runtime_error("instance refers to a missing mesh");
            Instance in{simd_mul(simd_mul(C, blender_matrix(&mat[i * 16])), Ci), mesh[i], names[i].str()};
            if (instancers.is_array() && i < instancers.size())
                in.instancer = instancers[i].str();
            in.color = float4{col[i * 4], col[i * 4 + 1], col[i * 4 + 2], col[i * 4 + 3]};
            if (!vis.empty())
                in.visibility = vis[i] & (K_VIS_ALL | K_EXCL_ALL | K_VIS_CATCHER | K_VIS_CAUSTIC_CASTER | K_VIS_CAUSTIC_RECEIVER); // camera, shadow, the ray types off
            in.pass_index = pass[i];
            in.random = rnd[i];
            if (!crypto.empty()) {
                in.crypto_object = crypto[i * 2];
                in.crypto_asset = crypto[i * 2 + 1];
            }
            if (!lgroup.empty() && lgroup[i] >= 0 && size_t(lgroup[i]) < lgnames.size())
                in.lightgroup = lgnames[size_t(lgroup[i])].str();
            for (size_t k = 0; k < K; k++) {
                const float* v = &iattr[(i * K + k) * 4];
                in.attributes.push_back(float4{v[0], v[1], v[2], v[3]});
            }
            for (uint32_t k = 0; !msteps.empty() && k < msteps[i]; k++, mkey++)
                in.motion.push_back(simd_mul(simd_mul(C, blender_matrix(&mkeys[mkey * 16])), Ci));
            s.instances.push_back(std::move(in));
        }

        if (const Value& cam = index["camera"]; cam.is_object())
            s.camera = parse_camera_record(cam, view);
        // Vector pass (export.py, Cycles' MOTION_PASS): the motion is the pass's, not a blur.
        if (index["motion_pass"].boolean(false)) {
            s.motion_pass = true;
            if (s.camera) {
                CameraMotion& m = s.camera->pano.motion;
                m.on = false;
                m.rolling = false;
                m.steps.clear();
                m.shutter_curve.clear();
            }
        }
        scene = std::move(s);
        if (warnings)
            warnings->insert(warnings->end(), notes.begin(), notes.end());
        return true;
    } catch (const std::exception& e) {
        if (error)
            *error = std::string("blend data: ") + e.what();
        return false;
    }
}

} // namespace parhelion
