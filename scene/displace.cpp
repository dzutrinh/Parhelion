// True displacement: a port of Cycles' GeometryManager::displace
// (scene/mesh_displace.cpp) and kernel_displace_evaluate
// (kernel/bake/bake.h, shader_setup_from_displace), Blender Foundation,
// Apache-2.0 (D17). Cycles runs the displacement shaders on its device;
// here the kernel's own interpreter runs them on the host before upload, as
// scene/world_bake.cpp does for the world's importance map.

#include "scene/displace.h"

#include "device/cpu/cpu_intersect.h"
#include "kernel/shading.h"
#include "scene/pack.h"
#include "scene/svm_compiler.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace parhelion {

void generate_mesh_tangents(Mesh& m); // scene/blend_data.cpp

namespace {

template <typename T>
const T* data_or_null(const std::vector<T>& v)
{
    return v.empty() ? nullptr : v.data();
}

kernel::KernelScene host_scene(const PackedScene& ps)
{
    kernel::KernelScene ks{};
#define K_POINT_AT(T, name) ks.name = data_or_null(ps.name);
    K_SCENE_ARRAYS(K_POINT_AT)
#undef K_POINT_AT
    ks.bvh = nullptr; // displacement programs trace no rays (Compiler::compile_displacement)
    return ks;
}

// Cycles' Mesh::Triangle::compute_normal.
float3 face_normal(const std::vector<float3>& P, const uint32_t* t)
{
    float3 n = simd::cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]);
    float l = simd::length(n);
    return l > 0.0f ? n / l : float3{1.0f, 0.0f, 0.0f};
}

float3 safe_normalize(float3 v)
{
    float l = simd::length(v);
    return l > 0.0f ? v / l : float3{0.0f, 0.0f, 0.0f};
}

float3 from_blender(float3 b) { return float3{b.x, b.z, -b.y}; }

float ensure_finite(float x) { return std::isfinite(x) ? x : 0.0f; }

// One displacement evaluation: a Cycles vertex at a corner of a triangle,
// with the normal it is shaded with there (object space).
struct Job {
    uint32_t src, tri, corner;
    float3 n;
};

class Displacer {
public:
    Displacer(Scene& scene, std::vector<std::string>* notes) : scene_(scene), notes_(notes) {}

    void run()
    {
        std::vector<uint32_t> todo;
        for (size_t mi = 0; mi < scene_.meshes.size(); mi++) {
            const Mesh& m = scene_.meshes[mi];
            if (m.is_curves() || m.is_points())
                continue;
            for (uint32_t mat : m.tri_material)
                if (mat < scene_.materials.size() && scene_.materials[mat].has_true_displacement()) {
                    todo.push_back(uint32_t(mi));
                    break;
                }
        }
        if (todo.empty())
            return;
        // The scene as the kernel sees it, up to the instances, with each
        // displacement program appended (never uploaded).
        ps_ = pack_scene(scene_, false, false, true);
        offsets_.assign(scene_.materials.size(), K_NO_SVM);
        for (size_t i = 0; i < scene_.materials.size(); i++) {
            const Material& mt = scene_.materials[i];
            if (mt.displacement == Material::Displacement::bump || mt.svm_disp.empty())
                continue;
            offsets_[i] = uint32_t(ps_.svm.size());
            ps_.svm.insert(ps_.svm.end(), mt.svm_disp.begin(), mt.svm_disp.end());
        }
        ks_ = host_scene(ps_);
        cam_ = OrbitCamera::for_scene(scene_).to_kernel(1, 1);
        bool retangent = false;
        for (uint32_t mi : todo)
            retangent = displace(mi) || retangent;
        if (retangent)
            add_svm_tangents(scene_); // the tangents of other UV maps, on the displaced meshes
    }

private:
    bool displace(uint32_t mi);
    float3 evaluate(const Mesh& m, uint32_t inst, const Job& job) const;

    Scene& scene_;
    std::vector<std::string>* notes_;
    PackedScene ps_;
    kernel::KernelScene ks_{};
    kernel::Camera cam_{};
    std::vector<uint32_t> offsets_; // per material: its displacement program in ps_.svm, or K_NO_SVM
};

// Cycles' kernel_displace_evaluate: the shader at the vertex, with smooth
// shading forced and the incoming direction along the normal; the offset
// it adds to P, brought to object space.
float3 Displacer::evaluate(const Mesh& m, uint32_t inst, const Job& job) const
{
    const uint32_t mat = m.tri_material[job.tri];
    const Material& mt = scene_.materials[mat];
    kernel::KInstance in = kernel::instance_at(ks_, inst, 0.5f);
    float3 D = mt.disp_value;
    if (offsets_[mat] != K_NO_SVM) {
        kernel::Hit h{};
        h.instance = inst;
        h.prim = job.tri;
        h.u = job.corner == 1 ? 1.0f : 0.0f; // Cycles' u, v of the corner (fill_shader_input)
        h.v = job.corner == 2 ? 1.0f : 0.0f;
        h.time = 0.5f;
        const kernel::float3 zero{0.0f, 0.0f, 0.0f};
        kernel::Surface s = kernel::surface_from_hit(ks_, h, zero, zero);
        if (simd::length_squared(job.n) > 0.0f) {
            s.n_obj = job.n;
            s.ns = simd::normalize(kernel::xform_normal(in, job.n));
            if (simd::dot(s.ng, s.ns) < 0.0f)
                s.ng = -s.ng;
        }
        kernel::SvmResult r;
        r.m = ps_.materials[mat];
        r.m.svm_offset = offsets_[mat];
        r.n = kernel::svm_normals_none();
        r.c = kernel::svm_closure_out_none();
        r.v = kernel::vol_closure_none();
        kernel::ClosureList L;
        L.n = 0u;
        float stack[K_SVM_STACK_SIZE] = {};
        kernel::svm_run(ks_, cam_, s, s.ns, kernel::svm_path_none(), stack, r, L, false, 0u);
        const uint32_t k = mt.svm_disp_slot;
        D = float3{stack[k], stack[k + 1], stack[k + 2]};
    }
    // Blender world to glTF world, then object space (object_inverse_dir_transform).
    D = from_blender(D);
    simd_float3x3 M = simd_matrix(simd_make_float3(in.xform[0].x, in.xform[1].x, in.xform[2].x),
                                  simd_make_float3(in.xform[0].y, in.xform[1].y, in.xform[2].y),
                                  simd_make_float3(in.xform[0].z, in.xform[1].z, in.xform[2].z));
    D = simd_mul(simd_inverse(M), D);
    return float3{ensure_finite(D.x), ensure_finite(D.y), ensure_finite(D.z)};
}

// Returns whether tangents of other UV maps must be made again.
bool Displacer::displace(uint32_t mi)
{
    Mesh& m = scene_.meshes[mi];
    uint32_t inst = UINT32_MAX; // Cycles: the first object with the mesh ("is arbitrary")
    for (uint32_t k = 0; k < ps_.num_geometry_instances && k < ps_.instances.size(); k++)
        if (ps_.instances[k].mesh == mi) {
            inst = k;
            break;
        }
    if (inst == UINT32_MAX)
        return false;

    const size_t V = m.positions.size(), T = m.tri_material.size();
    auto src = [&](uint32_t v) { return m.source_vertex.empty() ? v : m.source_vertex[v]; };
    size_t S = 0;
    for (uint32_t v = 0; v < V; v++)
        S = std::max<size_t>(S, size_t(src(v)) + 1);
    auto smooth = [&](size_t t) { return m.tri_smooth.empty() || m.tri_smooth[t] != 0; };
    auto method = [&](size_t t) { return scene_.materials[m.tri_material[t]].displacement; };
    auto displaced = [&](size_t t) { return scene_.materials[m.tri_material[t]].has_true_displacement(); };
    const std::vector<float3> Pu = m.positions;
    const bool has_normals = m.normals.size() == V;

    // Cycles' vertex normals, for flat triangles of a mesh without corner
    // normals: Blender's (angle-weighted), which a smooth corner of the
    // vertex already carries.
    std::vector<float3> vnormal(S, float3{0, 0, 0});
    std::vector<uint8_t> vnormal_set(S, 0);
    if (!m.corner_normals) {
        for (size_t t = 0; t < T; t++)
            for (int j = 0; j < 3 && has_normals && smooth(t); j++) {
                uint32_t v = m.indices[t * 3 + j], o = src(v);
                if (!vnormal_set[o]) {
                    vnormal[o] = m.normals[v];
                    vnormal_set[o] = 1;
                }
            }
        std::vector<float3> acc(S, float3{0, 0, 0});
        for (size_t t = 0; t < T; t++) {
            const uint32_t* tri = &m.indices[t * 3];
            float3 n = face_normal(Pu, tri);
            for (int j = 0; j < 3; j++) {
                float3 a = Pu[tri[(j + 1) % 3]] - Pu[tri[j]], b = Pu[tri[(j + 2) % 3]] - Pu[tri[j]];
                float la = simd::length(a), lb = simd::length(b);
                float angle = la > 0.0f && lb > 0.0f ? std::acos(std::clamp(simd::dot(a, b) / (la * lb), -1.0f, 1.0f)) : 0.0f;
                acc[src(tri[j])] += n * angle;
            }
        }
        for (size_t o = 0; o < S; o++)
            if (!vnormal_set[o])
                vnormal[o] = safe_normalize(acc[o]);
    }

    // fill_shader_input: each Cycles vertex once, at its first corner in a
    // displaced triangle.
    std::vector<Job> jobs;
    std::vector<uint8_t> done(S, 0);
    for (size_t t = 0; t < T; t++) {
        if (!displaced(t))
            continue;
        for (uint32_t j = 0; j < 3; j++) {
            uint32_t v = m.indices[t * 3 + j], o = src(v);
            if (done[o])
                continue;
            done[o] = 1;
            float3 n = m.corner_normals || smooth(t) ? (has_normals ? m.normals[v] : vnormal[o]) : vnormal[o];
            jobs.push_back(Job{o, uint32_t(t), j, n});
        }
    }
    std::vector<float3> offset(S, float3{0, 0, 0});
    {
        std::atomic<size_t> next{0};
        auto worker = [&] {
            for (size_t i; (i = next.fetch_add(64)) < jobs.size();)
                for (size_t k = i; k < std::min(jobs.size(), i + 64); k++)
                    offset[jobs[k].src] = evaluate(m, inst, jobs[k]);
        };
        unsigned n = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < n && jobs.size() > 256; i++)
            pool.emplace_back(worker);
        worker();
        for (auto& th : pool)
            th.join();
    }
    // read_shader_output: every position of a Cycles vertex moves alike,
    // at every motion step too.
    for (uint32_t v = 0; v < V; v++)
        if (done[src(v)])
            m.positions[v] += offset[src(v)];
    if (m.motion_steps > 1 && m.motion_positions.size() == V * m.motion_steps)
        for (size_t st = 0; st < m.motion_steps; st++)
            for (uint32_t v = 0; v < V; v++)
                if (done[src(v)])
                    m.motion_positions[st * V + v] += offset[src(v)];

    // Normals, per corner (Cycles' recompute_displaced_corner_normals and
    // recompute_displaced_vertex_normals; flat triangles take the face
    // normal, Cycles' Ng).
    std::vector<float3> cN(T * 3);
    std::vector<float3> post(S, float3{0, 0, 0});
    std::vector<uint8_t> touched(S, 0);
    if (m.corner_normals) {
        std::vector<float3> pre(S, float3{0, 0, 0});
        for (size_t t = 0; t < T; t++) {
            const uint32_t* tri = &m.indices[t * 3];
            float3 a = face_normal(Pu, tri), b = face_normal(m.positions, tri);
            for (int j = 0; j < 3; j++) {
                pre[src(tri[j])] += a;
                post[src(tri[j])] += b;
            }
        }
        for (size_t t = 0; t < T; t++) {
            const uint32_t* tri = &m.indices[t * 3];
            float3 fN = face_normal(m.positions, tri);
            for (int j = 0; j < 3; j++) {
                uint32_t o = src(tri[j]);
                cN[t * 3 + j] = smooth(t) && has_normals
                                    ? safe_normalize(m.normals[tri[j]] + safe_normalize(post[o]) - safe_normalize(pre[o]))
                                    : fN;
            }
        }
    } else {
        // Displacement and Bump keeps the vertex normals (the bump starts
        // from them); Displacement Only averages its triangles' normals.
        for (size_t t = 0; t < T; t++) {
            if (method(t) != Material::Displacement::displace || !displaced(t))
                continue;
            const uint32_t* tri = &m.indices[t * 3];
            float3 fN = face_normal(m.positions, tri);
            for (int j = 0; j < 3; j++) {
                post[src(tri[j])] += fN;
                touched[src(tri[j])] = 1;
            }
        }
        for (size_t t = 0; t < T; t++) {
            const uint32_t* tri = &m.indices[t * 3];
            float3 fN = face_normal(m.positions, tri);
            for (int j = 0; j < 3; j++) {
                uint32_t v = tri[j], o = src(v);
                cN[t * 3 + j] = !smooth(t)   ? fN
                                : touched[o] ? safe_normalize(post[o])
                                : has_normals ? m.normals[v]
                                              : vnormal[o];
            }
        }
    }

    // Split vertices whose corners now have different normals.
    std::vector<uint32_t> head(V, UINT32_MAX), next, from;
    std::vector<float3> newN;
    std::vector<uint32_t> idx(T * 3);
    for (size_t c = 0; c < T * 3; c++) {
        uint32_t v = m.indices[c], out = UINT32_MAX;
        for (uint32_t o = head[v]; o != UINT32_MAX; o = next[o])
            if (std::memcmp(&newN[o], &cN[c], sizeof(float) * 3) == 0) {
                out = o;
                break;
            }
        if (out == UINT32_MAX) {
            out = uint32_t(from.size());
            from.push_back(v);
            newN.push_back(cN[c]);
            next.push_back(head[v]);
            head[v] = out;
        }
        idx[c] = out;
    }
    const size_t N = from.size();
    auto remap = [&](auto& vec) {
        using E = typename std::decay_t<decltype(vec)>::value_type;
        if (vec.size() != V)
            return;
        std::vector<E> out(N);
        for (size_t i = 0; i < N; i++)
            out[i] = vec[from[i]];
        vec = std::move(out);
    };
    std::vector<float3> oldN = m.normals;
    remap(m.positions);
    remap(m.uvs);
    std::vector<uint32_t> sv(N);
    for (size_t i = 0; i < N; i++)
        sv[i] = src(from[i]);
    m.source_vertex = std::move(sv);
    for (MeshAttribute& a : m.attributes)
        remap(a.data);
    if (m.motion_steps > 1) {
        auto remap_steps = [&](std::vector<float3>& vec, bool normals) {
            if (vec.size() != V * m.motion_steps)
                return;
            std::vector<float3> out(N * m.motion_steps);
            for (size_t st = 0; st < m.motion_steps; st++)
                for (size_t i = 0; i < N; i++) {
                    float3 x = vec[st * V + from[i]];
                    // Normals: the centre's change carried to every step.
                    if (normals && has_normals)
                        x = safe_normalize(x + newN[i] - oldN[from[i]]);
                    out[st * N + i] = x;
                }
            vec = std::move(out);
        };
        remap_steps(m.motion_positions, false);
        remap_steps(m.motion_normals, true);
    }
    m.normals = newN;
    m.indices = std::move(idx);

    // Undisplaced data: Generated coordinates and the automatic texture
    // space (Cycles makes both before displacing), and for Displacement and
    // Bump the position and normal the bump starts from (add_undisplaced).
    auto has_attr = [&](const char* name) {
        return std::any_of(m.attributes.begin(), m.attributes.end(),
                           [&](const MeshAttribute& a) { return a.name == name; });
    };
    if (!m.has_texspace) {
        float3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        for (float3 p : Pu) {
            float3 b{p.x, -p.z, p.y};
            lo = simd::min(lo, b);
            hi = simd::max(hi, b);
        }
        if (!Pu.empty()) {
            m.has_texspace = true;
            m.texspace_location = (lo + hi) * 0.5f;
            m.texspace_size = (hi - lo) * 0.5f;
        }
    }
    if (!has_attr(kOrcoAttribute)) {
        MeshAttribute a;
        a.name = kOrcoAttribute;
        a.type = K_ATTR_FLOAT3;
        a.data.resize(N);
        for (size_t i = 0; i < N; i++) {
            float3 p = Pu[from[i]];
            a.data[i] = float4{p.x, -p.z, p.y, 1.0f}; // Blender axes
        }
        m.attributes.push_back(std::move(a));
    }
    bool both = false;
    for (size_t t = 0; t < T; t++)
        both = both || method(t) == Material::Displacement::both;
    if (both) {
        MeshAttribute p, n;
        p.name = kUndisplacedPosition;
        n.name = kUndisplacedNormal;
        p.type = n.type = K_ATTR_FLOAT3;
        p.data.resize(N);
        n.data.resize(N);
        for (size_t i = 0; i < N; i++) {
            float3 a = Pu[from[i]], b = has_normals ? oldN[from[i]] : float3{0, 0, 0};
            p.data[i] = float4{a.x, a.y, a.z, 1.0f};
            n.data[i] = float4{b.x, b.y, b.z, 1.0f};
        }
        m.attributes.push_back(std::move(p));
        m.attributes.push_back(std::move(n));
    }

    // Tangents follow the displaced surface (Cycles' update_tangents).
    bool retangent = false;
    const std::string prefix = kSvmTangentPrefix;
    std::erase_if(m.attributes, [&](const MeshAttribute& a) {
        bool t = a.name.rfind(prefix, 0) == 0;
        retangent = retangent || t;
        return t;
    });
    if (!m.tangents.empty()) {
        m.tangents.clear();
        generate_mesh_tangents(m);
        if (notes_)
            notes_->push_back("mesh '" + m.name +
                              "': displaced; its tangents are made per vertex again, not with MikkTSpace as Cycles");
    }
    return retangent;
}

} // namespace

void displace_meshes(Scene& scene, std::vector<std::string>* notes)
{
    Displacer(scene, notes).run();
}

} // namespace parhelion
