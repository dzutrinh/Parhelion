// Host-side evaluation of node graphs before upload (M5 step 7,
// scene/pack.h), with the kernel's own interpreter: the importance map of a
// world graph, and majorants of media with graphs.

#include "device/cpu/cpu_intersect.h"
#include "kernel/env.h"
#include "kernel/shading.h"
#include "kernel/volume.h"
#include "scene/pack.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <thread>

namespace parhelion {

template <typename T>
static const T* data_or_null(const std::vector<T>& v)
{
    return v.empty() ? nullptr : v.data();
}

static kernel::KernelScene host_scene(const PackedScene& ps)
{
    kernel::KernelScene ks{};
#define K_POINT_AT(T, name) ks.name = data_or_null(ps.name);
    K_SCENE_ARRAYS(K_POINT_AT)
#undef K_POINT_AT
    ks.bvh = nullptr; // world and volume graphs trace no rays (scene/svm_compiler.cpp)
    return ks;
}

// World bounds of the instances' meshes; false if they have no triangles.
static bool instance_bounds(const PackedScene& ps, const std::vector<uint32_t>& instances, float3& lo, float3& hi)
{
    lo = float3{1e30f, 1e30f, 1e30f};
    hi = float3{-1e30f, -1e30f, -1e30f};
    for (uint32_t ii : instances) {
        const kernel::KInstance& in = ps.instances[ii];
        const kernel::KMesh& me = ps.meshes[in.mesh];
        if (me.flags & (K_MESH_CURVES | K_MESH_POINTS))
            continue;
        for (uint32_t k = 0; k < me.num_triangles * 3; k++) {
            kernel::float4 p = ps.positions[me.first_vertex + ps.indices[me.first_triangle * 3 + k]];
            float3 w;
            for (int r = 0; r < 3; r++)
                w[r] = in.xform[r].x * p.x + in.xform[r].y * p.y + in.xform[r].z * p.z + in.xform[r].w;
            lo = simd::min(lo, w);
            hi = simd::max(hi, w);
        }
    }
    return lo.x <= hi.x;
}

// Cells per axis: kMaxCells along the longest side of the box, the others
// in proportion (at least one).
static simd::uint3 majorant_res(float3 lo, float3 hi, uint32_t max_cells)
{
    float3 e = simd::max(hi - lo, float3{1e-6f, 1e-6f, 1e-6f});
    float cell = std::max({e.x, e.y, e.z}) / float(max_cells);
    simd::uint3 r;
    for (int k = 0; k < 3; k++)
        r[k] = std::clamp(uint32_t(std::ceil(e[k] / cell - 1e-3f)), 1u, max_cells);
    return r;
}

static void set_grid(kernel::KVolMajorant& vm, float3 lo, float3 hi, simd::uint3 res, uint32_t first, float outside_max)
{
    float3 e = simd::max(hi - lo, float3{1e-6f, 1e-6f, 1e-6f});
    vm.lo = kernel::float4{lo.x, lo.y, lo.z, outside_max};
    vm.scale = kernel::float4{float(res.x) / e.x, float(res.y) / e.y, float(res.z) / e.z, 0.0f};
    vm.res = kernel::uint4{res.x, res.y, res.z, first};
}

// Cells of [lo, hi] (res per axis) that meet the box [a, b]; false if none.
static bool cell_range(float3 lo, float3 hi, simd::uint3 res, float3 a, float3 b, simd::uint3& c0, simd::uint3& c1)
{
    for (int k = 0; k < 3; k++) {
        float e = std::max(hi[k] - lo[k], 1e-6f);
        float fa = (a[k] - lo[k]) / e * float(res[k]), fb = (b[k] - lo[k]) / e * float(res[k]);
        if (fb < 0.0f || fa >= float(res[k]))
            return false;
        c0[k] = uint32_t(std::clamp(int(std::floor(fa)), 0, int(res[k]) - 1));
        c1[k] = uint32_t(std::clamp(int(std::floor(fb)), 0, int(res[k]) - 1));
    }
    return true;
}

float world_volume_majorant(PackedScene& ps, uint32_t mat)
{
    kernel::KMaterial m = ps.materials[mat];
    kernel::KernelScene ks = host_scene(ps);
    kernel::VolClosure c = kernel::svm_eval_volume(ks, m, mat, kernel::float3{0.0f, 0.0f, 0.0f},
                                                   kernel::float3{0.0f, 0.0f, -1.0f}, kernel::Camera{},
                                                   kernel::svm_path_none());
    auto finite_max = [](kernel::float3 v) {
        float x = std::max({v.x, v.y, v.z, 0.0f});
        return std::isfinite(x) ? x : 0.0f;
    };
    float st = finite_max(c.st), se = finite_max(c.se);
    kernel::KVolMajorant& vm = ps.vol_majorants[mat];
    vm.lo = kernel::float4{0.0f, 0.0f, 0.0f, std::max(st, se)};
    vm.scale = kernel::float4{0.0f, 0.0f, 0.0f, st};
    return std::max(st, se);
}

float volume_majorant_grid(PackedScene& ps, uint32_t mat, const std::vector<uint32_t>& instances,
                           const std::vector<int32_t>& graph_grids)
{
    kernel::KMaterial m = ps.materials[mat];
    kernel::KVolMajorant& vm = ps.vol_majorants[mat];
    const float se_max = std::max({m.vol_emission.x, m.vol_emission.y, m.vol_emission.z, 0.0f});
    const bool graph = m.vol_svm != K_NO_SVM;
    float3 lo, hi;
    const bool bounded = !instances.empty() && instance_bounds(ps, instances, lo, hi);

    if (!graph && m.vol_grid < 0) { // homogeneous: one value, no range
        float st = m.vol_scatter.w * std::max({m.vol_extinction.x, m.vol_extinction.y, m.vol_extinction.z});
        vm.lo = kernel::float4{0.0f, 0.0f, 0.0f, std::max(st, se_max)};
        vm.scale = kernel::float4{0.0f, 0.0f, 0.0f, st};
        return m.vol_emission.w;
    }

    if (!graph) {
        // Density grid: a cell's bound is the largest voxel whose trilinear
        // support meets it (values at integer index coordinates; outside
        // the grid the value is 0), so it holds exactly. Cubic
        // (K_MATF_VOL_CUBIC): the B-spline reaches one voxel further each
        // way, and its weights are positive, so the same holds there.
        const kernel::KGrid& g = ps.grids[uint32_t(m.vol_grid)];
        const float k = m.vol_scatter.w * std::max({m.vol_extinction.x, m.vol_extinction.y, m.vol_extinction.z});
        if (!bounded) { // no objects: the global bound everywhere
            vm.lo.w = std::max(m.vol_emission.w, se_max);
            return m.vol_emission.w;
        }
        // At most one cell per two voxels along the longest axis: a
        // trilinear support spans two voxels per axis, so finer cells hold
        // no tighter bound and only lengthen the walk.
        uint32_t vmax = std::max({g.dims.x, g.dims.y, g.dims.z});
        simd::uint3 res = majorant_res(lo, hi, std::clamp(vmax / 2u, 1u, 32u));
        uint32_t first = uint32_t(ps.vol_cells.size());
        const int reach = (m.flags & K_MATF_VOL_CUBIC) != 0u ? 1 : 0;
        float3 cell = (hi - lo) / float3{float(res.x), float(res.y), float(res.z)};
        auto to_index = [&](float3 p) {
            float3 q;
            for (int r = 0; r < 3; r++)
                q[r] = g.to_index[r].x * p.x + g.to_index[r].y * p.y + g.to_index[r].z * p.z + g.to_index[r].w;
            return q;
        };
        for (uint32_t z = 0; z < res.z; z++)
            for (uint32_t y = 0; y < res.y; y++)
                for (uint32_t x = 0; x < res.x; x++) {
                    float3 c0 = lo + cell * float3{float(x), float(y), float(z)};
                    float3 qlo{1e30f, 1e30f, 1e30f}, qhi{-1e30f, -1e30f, -1e30f};
                    for (int c = 0; c < 8; c++) {
                        float3 q = to_index(c0 + cell * float3{float(c & 1), float((c >> 1) & 1), float((c >> 2) & 1)});
                        qlo = simd::min(qlo, q);
                        qhi = simd::max(qhi, q);
                    }
                    int a[3], b[3];
                    bool outside = false;
                    for (int r = 0; r < 3; r++) {
                        a[r] = int(std::floor(qlo[r])) - reach;
                        b[r] = int(std::floor(qhi[r])) + 1 + reach;
                        int d = int(g.dims[r]);
                        outside = outside || a[r] < 0 || b[r] >= d;
                        a[r] = std::max(a[r], 0);
                        b[r] = std::min(b[r], d - 1);
                    }
                    float vmax = 0.0f, vmin = outside ? 0.0f : 1e30f;
                    for (int iz = a[2]; iz <= b[2]; iz++)
                        for (int iy = a[1]; iy <= b[1]; iy++)
                            for (int ix = a[0]; ix <= b[0]; ix++) {
                                float v = std::max(ps.grid_data[g.dims.w + (uint32_t(iz) * g.dims.y + uint32_t(iy)) *
                                                                              g.dims.x + uint32_t(ix)], 0.0f);
                                vmax = std::max(vmax, v);
                                vmin = std::min(vmin, v);
                            }
                    if (vmin > vmax)
                        vmin = 0.0f;
                    ps.vol_cells.push_back(kernel::float2{std::max(vmax * k, se_max), vmin * k});
                }
        set_grid(vm, lo, hi, res, first, std::max(m.vol_emission.w, se_max));
        return m.vol_emission.w;
    }

    // Node graph: max-channel sigma_t and emission on a 49^3 lattice over
    // the bounds (the graph has no analytic bound). Global majorant: 1.5
    // times the largest sigma_t (a texture peak between lattice points
    // above that would bias delta tracking). Cells: 16 per axis, three
    // lattice steps each; a cell's bound is 1.5 times the largest value on
    // its lattice points and their neighbours, at least 2% of the global
    // bound; its minorant the smallest there.
    if (!bounded)
        return 0.0f;
    kernel::KernelScene ks = host_scene(ps);
    m.vol_instance = instances[0];
    const uint32_t n = 48, cells = 16, step = n / cells;
    std::vector<float> st_lat(size_t(n + 1) * (n + 1) * (n + 1)), all_lat(st_lat.size());
    std::atomic<uint32_t> next{0};
    auto worker = [&] {
        for (uint32_t z; (z = next.fetch_add(1)) <= n;)
            for (uint32_t y = 0; y <= n; y++)
                for (uint32_t x = 0; x <= n; x++) {
                    float3 f{float(x) / n, float(y) / n, float(z) / n};
                    float3 p = lo + (hi - lo) * f;
                    kernel::VolClosure c = kernel::svm_eval_volume(ks, m, mat, kernel::float3{p.x, p.y, p.z},
                                                                   kernel::float3{0.0f, 0.0f, -1.0f}, kernel::Camera{},
                                                   kernel::svm_path_none());
                    float st = std::max({c.st.x, c.st.y, c.st.z});
                    float se = std::max({c.se.x, c.se.y, c.se.z});
                    st = std::isfinite(st) ? std::max(st, 0.0f) : 0.0f;
                    se = std::isfinite(se) ? std::max(se, 0.0f) : 0.0f;
                    size_t i = (size_t(z) * (n + 1) + y) * (n + 1) + x;
                    st_lat[i] = st;
                    all_lat[i] = std::max(st, se);
                }
    };
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < nt; i++)
        pool.emplace_back(worker);
    worker();
    for (auto& t : pool)
        t.join();
    float global = 1.5f * *std::max_element(st_lat.begin(), st_lat.end());
    float global_all = 1.5f * *std::max_element(all_lat.begin(), all_lat.end());
    uint32_t first = uint32_t(ps.vol_cells.size());
    if (!graph_grids.empty()) {
        // The graph reads grids, whose detail the lattice can miss (a thin
        // sheet of smoke between lattice points): the graph is also
        // evaluated at every voxel of those grids, and a voxel bounds the
        // cells its trilinear support (one voxel each way) meets. For a
        // graph that grows with its grid values (density x a constant, the
        // usual case) that bound is exact, as a trilinear value never
        // exceeds its voxels. Cells as for a density grid: at most one per
        // two voxels along the longest axis, at most 32; the lattice still
        // bounds what the grids do not reach (textures), as above.
        uint32_t vmax = 1;
        for (int32_t gi : graph_grids)
            vmax = std::max({vmax, ps.grids[uint32_t(gi)].dims.x, ps.grids[uint32_t(gi)].dims.y,
                             ps.grids[uint32_t(gi)].dims.z});
        const simd::uint3 res = majorant_res(lo, hi, std::clamp(vmax / 2u, 1u, 32u));
        const size_t ncell = size_t(res.x) * res.y * res.z;
        std::vector<float> cmax(ncell, 0.0f), cmin(ncell, 1e30f);
        auto splat = [&](std::vector<float>& mx, std::vector<float>& mn, float3 a, float3 b, float vmx, float vmn) {
            simd::uint3 c0, c1;
            if (!cell_range(lo, hi, res, a, b, c0, c1))
                return;
            for (uint32_t z = c0.z; z <= c1.z; z++)
                for (uint32_t y = c0.y; y <= c1.y; y++)
                    for (uint32_t x = c0.x; x <= c1.x; x++) {
                        size_t i = (size_t(z) * res.y + y) * res.x + x;
                        mx[i] = std::max(mx[i], vmx);
                        mn[i] = std::min(mn[i], vmn);
                    }
        };
        const float3 dl = (hi - lo) / float(n);
        for (uint32_t z = 0; z <= n; z++)
            for (uint32_t y = 0; y <= n; y++)
                for (uint32_t x = 0; x <= n; x++) {
                    size_t i = (size_t(z) * (n + 1) + y) * (n + 1) + x;
                    float3 p = lo + (hi - lo) * float3{float(x) / n, float(y) / n, float(z) / n};
                    splat(cmax, cmin, p - dl, p + dl, 1.5f * all_lat[i], st_lat[i]);
                }
        // Voxel pass: threads over (grid, z slice), each with its own cells.
        struct Slice {
            uint32_t grid, z;
        };
        std::vector<Slice> slices;
        for (int32_t gi : graph_grids)
            for (uint32_t z = 0; z < ps.grids[uint32_t(gi)].dims.z; z++)
                slices.push_back({uint32_t(gi), z});
        std::atomic<size_t> next_slice{0};
        std::mutex merge;
        // At a voxel, trilinear reads give the voxel's own value; the
        // cubic B-spline would blur it, so voxels are read linearly.
        const bool cubic = (m.flags & K_MATF_VOL_CUBIC) != 0u;
        kernel::KMaterial m_voxel = m;
        m_voxel.flags &= ~K_MATF_VOL_CUBIC;
        float vox_st = 0.0f, vox_all = 0.0f;
        auto voxels = [&] {
            std::vector<float> mx(ncell, 0.0f), mn(ncell, 1e30f);
            float t_st = 0.0f, t_all = 0.0f;
            for (size_t si; (si = next_slice.fetch_add(1)) < slices.size();) {
                const kernel::KGrid& g = ps.grids[slices[si].grid];
                // index -> world: the inverse of the grid's affine world -> index.
                simd::float3x3 A{simd::float3{g.to_index[0].x, g.to_index[1].x, g.to_index[2].x},
                                 simd::float3{g.to_index[0].y, g.to_index[1].y, g.to_index[2].y},
                                 simd::float3{g.to_index[0].z, g.to_index[1].z, g.to_index[2].z}};
                simd::float3x3 Ai = simd::inverse(A);
                float3 t{g.to_index[0].w, g.to_index[1].w, g.to_index[2].w};
                // World half-extent of a voxel's trilinear support (one index unit each way;
                // cubic: two).
                float3 ext = (simd::abs(Ai.columns[0]) + simd::abs(Ai.columns[1]) + simd::abs(Ai.columns[2])) *
                             (cubic ? 2.0f : 1.0f);
                const uint32_t z = slices[si].z;
                for (uint32_t y = 0; y < g.dims.y; y++)
                    for (uint32_t x = 0; x < g.dims.x; x++) {
                        float3 p = Ai * (float3{float(x), float(y), float(z)} - t);
                        if (simd::any(p + ext < lo) || simd::any(p - ext > hi))
                            continue;
                        kernel::VolClosure c = kernel::svm_eval_volume(ks, m_voxel, mat, kernel::float3{p.x, p.y, p.z},
                                                                       kernel::float3{0.0f, 0.0f, -1.0f}, kernel::Camera{},
                                                   kernel::svm_path_none());
                        float st = std::max({c.st.x, c.st.y, c.st.z});
                        float se = std::max({c.se.x, c.se.y, c.se.z});
                        st = std::isfinite(st) ? std::max(st, 0.0f) : 0.0f;
                        se = std::isfinite(se) ? std::max(se, 0.0f) : 0.0f;
                        t_st = std::max(t_st, st);
                        t_all = std::max({t_all, st, se});
                        splat(mx, mn, p - ext, p + ext, std::max(st, se), st);
                    }
            }
            std::lock_guard<std::mutex> lock(merge);
            for (size_t i = 0; i < ncell; i++) {
                cmax[i] = std::max(cmax[i], mx[i]);
                cmin[i] = std::min(cmin[i], mn[i]);
            }
            vox_st = std::max(vox_st, t_st);
            vox_all = std::max(vox_all, t_all);
        };
        std::vector<std::thread> vpool;
        for (unsigned i = 1; i < nt; i++)
            vpool.emplace_back(voxels);
        voxels();
        for (auto& t : vpool)
            t.join();
        global = std::max(global, vox_st);
        global_all = std::max(global_all, vox_all);
        for (size_t i = 0; i < ncell; i++)
            ps.vol_cells.push_back(kernel::float2{std::max(cmax[i], 0.02f * global_all),
                                                  cmin[i] > cmax[i] ? 0.0f : cmin[i]});
        set_grid(vm, lo, hi, res, first, global_all);
        return global;
    }
    for (uint32_t z = 0; z < cells; z++)
        for (uint32_t y = 0; y < cells; y++)
            for (uint32_t x = 0; x < cells; x++) {
                float vmax = 0.0f, vmin = 1e30f;
                auto lim = [&](uint32_t c, int e) { return uint32_t(std::clamp(int(c * step) + e, 0, int(n))); };
                for (uint32_t iz = lim(z, -1); iz <= lim(z, int(step) + 1); iz++)
                    for (uint32_t iy = lim(y, -1); iy <= lim(y, int(step) + 1); iy++)
                        for (uint32_t ix = lim(x, -1); ix <= lim(x, int(step) + 1); ix++) {
                            size_t i = (size_t(iz) * (n + 1) + iy) * (n + 1) + ix;
                            vmax = std::max(vmax, all_lat[i]);
                            vmin = std::min(vmin, st_lat[i]);
                        }
                ps.vol_cells.push_back(kernel::float2{std::max(1.5f * vmax, 0.02f * global_all), vmin});
            }
    set_grid(vm, lo, hi, simd::uint3{cells, cells, cells}, first, global_all);
    return global;
}

std::vector<float3> bake_world(const PackedScene& ps, uint32_t world, const kernel::Camera& cam, uint32_t w,
                               uint32_t h)
{
    kernel::KernelScene ks = host_scene(ps);
    std::vector<float3> out(size_t(w) * h, float3{0, 0, 0});
    std::atomic<uint32_t> next{0};
    auto worker = [&] {
        for (uint32_t y; (y = next.fetch_add(1)) < h;) {
            for (uint32_t x = 0; x < w; x++) {
                float u = (float(x) + 0.5f) / float(w);
                float v = 1.0f - (float(y) + 0.5f) / float(h);
                kernel::float3 d = kernel::env_uv_to_direction(u, v);
                kernel::SvmPath sp = kernel::svm_path_none();
                sp.vis = K_LP_EMISSION; // Cycles: shader_eval_background, PATH_RAY_EMISSION
                kernel::float3 c = kernel::world_eval(ks, cam, d, sp, world, kernel::float3{0, 0, 0}, false);
                for (int k = 0; k < 3; k++)
                    if (!std::isfinite(c[k]) || c[k] < 0.0f)
                        c[k] = 0.0f;
                out[size_t(y) * w + x] = float3{c.x, c.y, c.z};
            }
        }
    };
    unsigned n = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < n; i++)
        pool.emplace_back(worker);
    worker();
    for (auto& t : pool)
        t.join();
    return out;
}

} // namespace parhelion
