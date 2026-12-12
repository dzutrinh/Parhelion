#include "scene/blend_data.h"

#include "kernel/svm/types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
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

// A Curves object (M6 step 5; blender/parhelion/export.py write_curves):
// keys (positions, radius), each curve's first key and material slot, and
// Curves Info Random per curve.
Mesh load_curves(const Value& rec, const Reader& rd, const std::vector<uint32_t>& slots, uint32_t default_material)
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
    m.curve_ribbon = rec["shape"].str() == "RIBBONS";
    m.curve_linear = rec["linear"].type() == Value::Type::Bool && rec["linear"].boolean();
    return m;
}

Mesh load_mesh(const Value& rec, const Reader& rd, const std::vector<uint32_t>& slots, uint32_t default_material,
               std::vector<std::string>& notes)
{
    if (rec["kind"].str() == "curves")
        return load_curves(rec, rd, slots, default_material);
    Mesh m;
    m.name = rec["name"].str();
    const size_t V = count_of(rec, "vertices"), C = count_of(rec, "corners"), T = count_of(rec, "triangles"),
                 F = count_of(rec, "faces");
    std::vector<float> pos = rd.get<float>(rec["positions"], V * 3, "positions");
    std::vector<uint32_t> cv = rd.get<uint32_t>(rec["corner_verts"], C, "corner_verts");
    const std::string& nd = rec["normals_domain"].str();
    const int ndom = nd == "POINT" ? 0 : nd == "FACE" ? 2 : 1; // as Attr::domain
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
        at.type = type == "FLOAT2"         ? K_ATTR_FLOAT2
                  : type == "FLOAT_VECTOR" ? K_ATTR_FLOAT3
                  : type == "FLOAT_COLOR"  ? K_ATTR_RGBA
                                           : K_ATTR_FLOAT;
        at.domain = domain == "POINT" ? 0 : domain == "CORNER" ? 1 : domain == "FACE" ? 2 : -1;
        if (at.domain < 0 || at.comps < 1 || at.comps > 4)
            throw std::runtime_error("mesh '" + m.name + "': attribute " + at.name + " has a bad layout");
        size_t n = at.domain == 0 ? V : at.domain == 1 ? C : F;
        at.data = rd.get<float>(a["data"], n * size_t(at.comps), "attribute");
        attrs.push_back(std::move(at));
    }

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

bool load_blend_data(const Value& index, const std::string& dir, Scene& scene, std::string* error,
                     std::vector<std::string>* warnings, BlendMeshCache* cache)
{
    try {
        if (index["format"].num() != 1)
            throw std::runtime_error("unknown blend data format " + std::to_string(index["format"].num()));
        Reader rd(fs::path(dir) / index["file"].str());
        Scene s;

        for (const Value& mr : index["materials"].arr()) {
            Material m;
            m.name = mr["name"].str();
            const Value& c = mr["color"];
            if (c.is_array() && c.size() >= 3)
                m.base_color = float3{float(c[0].num()), float(c[1].num()), float(c[2].num())};
            m.metallic = float(mr["metallic"].num(m.metallic));
            m.roughness = float(mr["roughness"].num(m.roughness));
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
                s.meshes.push_back(load_mesh(rec, rd, slots, dm, notes));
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
        const Value& names = ir["names"];
        const simd_float4x4 C = axes_matrix(), Ci = simd_transpose(C);
        s.instances.reserve(N);
        for (size_t i = 0; i < N; i++) {
            if (mesh[i] >= s.meshes.size())
                throw std::runtime_error("instance refers to a missing mesh");
            Instance in{simd_mul(simd_mul(C, blender_matrix(&mat[i * 16])), Ci), mesh[i], names[i].str()};
            in.color = float4{col[i * 4], col[i * 4 + 1], col[i * 4 + 2], col[i * 4 + 3]};
            in.pass_index = pass[i];
            in.random = rnd[i];
            s.instances.push_back(std::move(in));
        }

        if (const Value& cam = index["camera"]; cam.is_object()) {
            const Value& mv = cam["matrix"];
            if (!mv.is_array() || mv.size() != 16)
                throw std::runtime_error("camera has no matrix");
            float mb[16];
            for (int k = 0; k < 16; k++)
                mb[k] = float(mv[size_t(k)].num());
            // The camera's own axes are Blender's (looks down -Z, +Y up), as
            // the glTF exporter writes cameras.
            SceneCamera sc;
            sc.xform = simd_mul(C, blender_matrix(mb));
            sc.yfov = float(cam["yfov"].num(0.7));
            s.camera = sc;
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
