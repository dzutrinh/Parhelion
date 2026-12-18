#include "device/cpu/bvh.h"

#include "device/cpu/curve_intersect.h"
#ifdef PARHELION_EMBREE
#include "device/cpu/embree_bvh.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace parhelion {

using kernel::float3;

namespace {

constexpr int kBins = 16;
constexpr uint32_t kLeafSize = 4;
constexpr int kMaxDepth = 64;

float3 xform_point(const kernel::KInstance& in, float3 p)
{
    return float3{simd::dot(in.xform[0].xyz, p) + in.xform[0].w,
                  simd::dot(in.xform[1].xyz, p) + in.xform[1].w,
                  simd::dot(in.xform[2].xyz, p) + in.xform[2].w};
}

float3 xform_normal(const kernel::KInstance& in, float3 n)
{
    return float3{simd::dot(in.nxform[0].xyz, n), simd::dot(in.nxform[1].xyz, n), simd::dot(in.nxform[2].xyz, n)};
}

float area(float3 lo, float3 hi)
{
    float3 d = simd::max(hi - lo, float3{0, 0, 0});
    return d.x * d.y + d.y * d.z + d.z * d.x;
}

} // namespace

#ifdef PARHELION_EMBREE
CpuBvh::CpuBvh() = default;
CpuBvh::~CpuBvh() = default;
#else
class EmbreeBvh {};
CpuBvh::CpuBvh() = default;
CpuBvh::~CpuBvh() = default;
#endif

std::string CpuBvh::backend()
{
#ifdef PARHELION_EMBREE
    const char* pick = std::getenv("PARHELION_CPU_BVH");
    if (!(pick && std::strcmp(pick, "builtin") == 0))
        return "Embree " + EmbreeBvh::version();
#endif
    return "built-in BVH";
}

void CpuBvh::build(const PackedScene& ps)
{
    tris_.clear();
    segs_.clear();
    nodes_.clear();
    embree_.reset();
#ifdef PARHELION_EMBREE
    const char* pick = std::getenv("PARHELION_CPU_BVH");
    bool use_embree = !(pick && std::strcmp(pick, "builtin") == 0);
#else
    constexpr bool use_embree = false;
#endif
    ribbon_steps_ = int(std::max(ps.curve_subdivisions, 1u));
    for (uint32_t i = 0; i < ps.num_geometry_instances; i++) { // light frames follow (not geometry)
        const kernel::KInstance& in = ps.instances[i];
        const kernel::KMesh& m = ps.meshes[in.mesh];
        uint32_t mask = kernel::instance_mask(m.flags, in.pad2);
        if (m.flags & K_MESH_CURVES) {
            // World space; the radius scales by the cube root of the
            // transform's determinant (Cycles' Hair::apply_transform).
            float3 c0{in.xform[0].x, in.xform[1].x, in.xform[2].x}, c1{in.xform[0].y, in.xform[1].y, in.xform[2].y},
                c2{in.xform[0].z, in.xform[1].z, in.xform[2].z};
            float scale = std::cbrt(std::fabs(simd::dot(simd::cross(c0, c1), c2)));
            for (uint32_t t = 0; t < m.num_triangles; t++) {
                uint32_t k0 = ps.indices[(m.first_triangle + t) * 3]; // absolute first key
                Seg sg;
                for (int k = 0; k < 4; k++) {
                    kernel::float4 p = ps.positions[k0 - 1 + uint32_t(k)];
                    float3 w = xform_point(in, p.xyz);
                    sg.c[k] = kernel::float4{w.x, w.y, w.z, p.w * scale};
                }
                sg.flags = m.flags & (K_MESH_CURVE_RIBBON | K_MESH_CURVE_LINEAR);
                sg.curve = ps.indices[(m.first_triangle + t) * 3 + 1];
                // Bounds: Catmull-Rom stays in the hull of its four points
                // only loosely, so the hull is padded by a third of its size.
                float3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
                float r = 0.0f;
                for (int k = (sg.flags & K_MESH_CURVE_LINEAR) ? 1 : 0; k < ((sg.flags & K_MESH_CURVE_LINEAR) ? 3 : 4); k++) {
                    lo = simd::min(lo, sg.c[k].xyz);
                    hi = simd::max(hi, sg.c[k].xyz);
                    r = std::max(r, sg.c[k].w);
                }
                float3 pad = (sg.flags & K_MESH_CURVE_LINEAR) ? float3{0, 0, 0} : (hi - lo) * (1.0f / 3.0f);
                lo -= pad + r;
                hi += pad + r;
                tris_.push_back(Tri{lo, hi - lo, float3{0, 0, 0}, i, t, mask, uint32_t(segs_.size())});
                segs_.push_back(sg);
            }
            continue;
        }
        if (m.flags & K_MESH_POINTS) {
            // World-space spheres, the radius scaled as the curves' above
            // (Cycles' PointCloud::apply_transform); the self "curve" is the
            // point (kernel/geometry.h ray_self_curve).
            float3 c0{in.xform[0].x, in.xform[1].x, in.xform[2].x}, c1{in.xform[0].y, in.xform[1].y, in.xform[2].y},
                c2{in.xform[0].z, in.xform[1].z, in.xform[2].z};
            float scale = std::cbrt(std::fabs(simd::dot(simd::cross(c0, c1), c2)));
            // Splats are not transformed in Cycles: their bound scales by the transform's
            // largest stretch, its largest singular value: the square root of M^T M's largest
            // eigenvalue (closed form for symmetric 3x3), padded by 1e-4 against rounding.
            const bool gsplat = (m.flags & K_MESH_GSPLAT) != 0u;
            if (gsplat) {
                const double a = simd::dot(c0, c0), b = simd::dot(c1, c1), c = simd::dot(c2, c2);
                const double d = simd::dot(c0, c1), e = simd::dot(c1, c2), f = simd::dot(c0, c2);
                const double q = (a + b + c) / 3.0;
                const double p1 = d * d + e * e + f * f;
                const double p2 = (a - q) * (a - q) + (b - q) * (b - q) + (c - q) * (c - q) + 2.0 * p1;
                double lmax = q;
                if (p2 > 0.0) {
                    const double pp = std::sqrt(p2 / 6.0);
                    const double ba = (a - q) / pp, bb = (b - q) / pp, bc = (c - q) / pp, bd = d / pp,
                                 be = e / pp, bf = f / pp;
                    const double det = ba * (bb * bc - be * be) - bd * (bd * bc - be * bf) + bf * (bd * be - bb * bf);
                    const double phi = std::acos(std::clamp(det / 2.0, -1.0, 1.0)) / 3.0;
                    lmax = q + 2.0 * pp * std::cos(phi);
                }
                scale = float(std::sqrt(std::max(lmax, 0.0)) * 1.0001);
            }
            const kernel::KMeshAttr* gma = gsplat ? &ps.mesh_attrs.at(in.mesh) : nullptr;
            for (uint32_t t = 0; t < m.num_triangles; t++) {
                uint32_t pi = ps.indices[(m.first_triangle + t) * 3];
                kernel::float4 p = ps.positions[m.first_vertex + pi];
                float3 w = xform_point(in, p.xyz);
                Seg sg;
                sg.c[0] = sg.c[1] = sg.c[2] = sg.c[3] = kernel::float4{w.x, w.y, w.z, p.w * scale};
                sg.flags = K_MESH_POINTS;
                if (gsplat) {
                    // The rows of S^-1 R^T B M^-1: world vectors into the splat's unit space
                    // (B: glTF to Blender axes; (B M^-1)^T r = M^-T B^T r).
                    auto attr = [&](uint32_t slot) {
                        return ps.attr_data[ps.attr_descs[gma->attr_first + slot].offset + pi];
                    };
                    kernel::float4 so = attr(K_GSPLAT_SO);
                    float3 r[3];
                    kernel::gsplat_unit_rows(so, attr(K_GSPLAT_ROT), r[0], r[1], r[2]);
                    for (int k = 0; k < 3; k++) {
                        float3 a = xform_normal(in, kernel::gs_from_blender(r[k]));
                        sg.c[k + 1] = kernel::float4{a.x, a.y, a.z, k == 0 ? so.w : 0.0f};
                    }
                    sg.flags |= K_MESH_GSPLAT;
                }
                sg.curve = pi;
                float r = p.w * scale;
                tris_.push_back(Tri{w - r, float3{2 * r, 2 * r, 2 * r}, float3{0, 0, 0}, i, t, mask, uint32_t(segs_.size())});
                segs_.push_back(sg);
            }
            continue;
        }
        if (use_embree)
            continue; // Embree instances the mesh instead
        for (uint32_t t = 0; t < m.num_triangles; t++) {
            uint32_t tri = m.first_triangle + t;
            float3 p[3];
            for (int k = 0; k < 3; k++)
                p[k] = xform_point(in, ps.positions[ps.indices[tri * 3 + k] + m.first_vertex].xyz);
            tris_.push_back(Tri{p[0], p[1] - p[0], p[2] - p[0], i, t, mask, UINT32_MAX});
        }
    }
#ifdef PARHELION_EMBREE
    if (use_embree) {
        // tris_ holds only the curve segments' boxes here.
        std::vector<EmbreeCurveSeg> curves;
        curves.reserve(tris_.size());
        for (const Tri& t : tris_) {
            const Seg& sg = segs_[t.curve];
            curves.push_back(EmbreeCurveSeg{{sg.c[0], sg.c[1], sg.c[2], sg.c[3]}, t.p0, t.p0 + t.e1, sg.flags,
                                            t.instance, t.prim, t.mask, sg.curve});
        }
        tris_.clear();
        segs_.clear();
        embree_ = std::make_unique<EmbreeBvh>();
        embree_->build(ps, std::move(curves), ribbon_steps_);
        return;
    }
#endif
    if (tris_.empty())
        return;

    std::vector<float3> centroids(tris_.size());
    for (size_t i = 0; i < tris_.size(); i++) {
        const Tri& t = tris_[i];
        centroids[i] = t.p0 + (t.e1 + t.e2) * (1.0f / 3.0f);
    }
    nodes_.reserve(tris_.size() * 2);
    nodes_.push_back(Node{{}, {}, 0, uint32_t(tris_.size())});
    subdivide(0, centroids, 0);
}

void CpuBvh::subdivide(uint32_t ni, std::vector<float3>& centroids, int depth)
{
    Node& n = nodes_[ni];
    float3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    float3 clo = lo, chi = hi;
    for (uint32_t i = n.first; i < n.first + n.count; i++) {
        const Tri& t = tris_[i];
        float3 p1 = t.p0 + t.e1, p2 = t.p0 + t.e2;
        lo = simd::min(lo, simd::min(t.p0, simd::min(p1, p2)));
        hi = simd::max(hi, simd::max(t.p0, simd::max(p1, p2)));
        clo = simd::min(clo, centroids[i]);
        chi = simd::max(chi, centroids[i]);
    }
    n.lo = lo;
    n.hi = hi;
    if (n.count <= kLeafSize || depth >= kMaxDepth)
        return;

    // Binned SAH over the widest centroid axis.
    float3 ext = chi - clo;
    int axis = ext.x > ext.y ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
    if (!(ext[axis] > 0.0f))
        return;

    struct Bin {
        float3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        uint32_t count = 0;
    } bins[kBins];
    float scale = float(kBins) / ext[axis];
    auto bin_of = [&](uint32_t i) {
        return std::min(int((centroids[i][axis] - clo[axis]) * scale), kBins - 1);
    };
    for (uint32_t i = n.first; i < n.first + n.count; i++) {
        Bin& b = bins[bin_of(i)];
        const Tri& t = tris_[i];
        float3 p1 = t.p0 + t.e1, p2 = t.p0 + t.e2;
        b.lo = simd::min(b.lo, simd::min(t.p0, simd::min(p1, p2)));
        b.hi = simd::max(b.hi, simd::max(t.p0, simd::max(p1, p2)));
        b.count++;
    }
    float left_area[kBins - 1], right_area[kBins - 1];
    uint32_t left_count[kBins - 1], right_count[kBins - 1];
    {
        float3 l = bins[0].lo, h = bins[0].hi;
        uint32_t c = 0;
        for (int i = 0; i < kBins - 1; i++) {
            l = simd::min(l, bins[i].lo);
            h = simd::max(h, bins[i].hi);
            c += bins[i].count;
            left_area[i] = c ? area(l, h) : 0.0f;
            left_count[i] = c;
        }
        l = bins[kBins - 1].lo;
        h = bins[kBins - 1].hi;
        c = 0;
        for (int i = kBins - 1; i > 0; i--) {
            l = simd::min(l, bins[i].lo);
            h = simd::max(h, bins[i].hi);
            c += bins[i].count;
            right_area[i - 1] = c ? area(l, h) : 0.0f;
            right_count[i - 1] = c;
        }
    }
    int best = -1;
    float best_cost = float(n.count) * area(lo, hi); // cost of leaving it a leaf
    for (int i = 0; i < kBins - 1; i++) {
        if (left_count[i] == 0 || right_count[i] == 0)
            continue;
        float cost = 0.125f * area(lo, hi) + left_count[i] * left_area[i] + right_count[i] * right_area[i];
        if (cost < best_cost) {
            best_cost = cost;
            best = i;
        }
    }
    if (best < 0)
        return;

    uint32_t mid = n.first;
    for (uint32_t i = n.first; i < n.first + n.count; i++) {
        if (bin_of(i) <= best) {
            std::swap(tris_[i], tris_[mid]);
            std::swap(centroids[i], centroids[mid]);
            mid++;
        }
    }
    uint32_t first = n.first, count = n.count;
    uint32_t left = uint32_t(nodes_.size());
    nodes_.push_back(Node{{}, {}, first, mid - first});
    nodes_.push_back(Node{{}, {}, mid, first + count - mid});
    nodes_[ni].first = left; // `n` may dangle after push_back
    nodes_[ni].count = 0;
    subdivide(left, centroids, depth + 1);
    subdivide(left + 1, centroids, depth + 1);
}

template <bool AnyHit>
bool CpuBvh::traverse(float3 ro, float3 rd, float tmax, uint32_t mask, kernel::Hit* hit, uint32_t instance,
                      uint32_t self_inst, uint32_t self_curve) const
{
    if (nodes_.empty())
        return false;
    float3 inv{1.0f / rd.x, 1.0f / rd.y, 1.0f / rd.z};
    bool found = false;

    auto box = [&](const Node& n, float t_far) {
        float3 t0 = (n.lo - ro) * inv, t1 = (n.hi - ro) * inv;
        float3 tn = simd::min(t0, t1), tf = simd::max(t0, t1);
        float a = std::max(std::max(tn.x, tn.y), std::max(tn.z, 0.0f));
        float b = std::min(std::min(tf.x, tf.y), std::min(tf.z, t_far));
        return a <= b ? a : 1e30f;
    };

    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node& n = nodes_[stack[--sp]];
        if (box(n, tmax) >= 1e30f)
            continue;
        if (n.count > 0) {
            for (uint32_t i = n.first; i < n.first + n.count; i++) {
                const Tri& t = tris_[i];
                if ((t.mask & mask) == 0u || (instance != UINT32_MAX && t.instance != instance))
                    continue;
                if (t.curve != UINT32_MAX) {
                    if (instance != UINT32_MAX)
                        continue; // local queries (subsurface) see triangles only
                    const Seg& sg = segs_[t.curve];
                    if (sg.curve == self_curve && t.instance == self_inst)
                        continue; // the curve the ray leaves (Cycles' self primitive)
                    kernel::float4 c[4] = {sg.c[0], sg.c[1], sg.c[2], sg.c[3]};
                    curve::CurveHit ch;
                    bool ok = curve::segment_intersect(sg.flags, ro, rd, 0.0f, tmax, ribbon_steps_, c, &ch);
                    if (!ok || !(ch.t > 0.0f && ch.t < tmax))
                        continue;
                    if constexpr (AnyHit)
                        return true;
                    tmax = ch.t;
                    hit->t = ch.t;
                    hit->instance = t.instance;
                    hit->prim = t.prim;
                    hit->u = ch.u;
                    hit->v = ch.v;
                    found = true;
                    continue;
                }
                float3 pv = simd::cross(rd, t.e2);
                float det = simd::dot(t.e1, pv);
                if (std::fabs(det) < 1e-20f)
                    continue;
                float id = 1.0f / det;
                float3 tv = ro - t.p0;
                float u = simd::dot(tv, pv) * id;
                if (u < 0.0f || u > 1.0f)
                    continue;
                float3 qv = simd::cross(tv, t.e1);
                float v = simd::dot(rd, qv) * id;
                if (v < 0.0f || u + v > 1.0f)
                    continue;
                float d = simd::dot(t.e2, qv) * id;
                if (d <= 0.0f || d >= tmax)
                    continue;
                if constexpr (AnyHit)
                    return true;
                tmax = d;
                hit->t = d;
                hit->instance = t.instance;
                hit->prim = t.prim;
                hit->u = u;
                hit->v = v;
                found = true;
            }
            continue;
        }
        // Push the far child first so the near one is visited first.
        float da = box(nodes_[n.first], tmax), db = box(nodes_[n.first + 1], tmax);
        uint32_t a = n.first, b = n.first + 1;
        if (da > db) {
            std::swap(a, b);
            std::swap(da, db);
        }
        if (db < 1e30f)
            stack[sp++] = b;
        if (da < 1e30f)
            stack[sp++] = a;
    }
    return found;
}

bool CpuBvh::intersect(float3 ro, float3 rd, float tmax, uint32_t mask, kernel::Hit& hit, uint32_t self_inst,
                       uint32_t self_curve) const
{
#ifdef PARHELION_EMBREE
    if (embree_)
        return embree_->intersect(ro, rd, tmax, mask, hit, self_inst, self_curve);
#endif
    return traverse<false>(ro, rd, tmax, mask, &hit, UINT32_MAX, self_inst, self_curve);
}

bool CpuBvh::intersect_instance(float3 ro, float3 rd, float tmax, uint32_t instance, kernel::Hit& hit) const
{
#ifdef PARHELION_EMBREE
    if (embree_)
        return embree_->intersect_instance(ro, rd, tmax, instance, hit);
#endif
    return traverse<false>(ro, rd, tmax, K_MASK_ALL, &hit, instance);
}

bool CpuBvh::occluded(float3 ro, float3 rd, float tmax, uint32_t mask, uint32_t self_inst, uint32_t self_curve) const
{
#ifdef PARHELION_EMBREE
    if (embree_)
        return embree_->occluded(ro, rd, tmax, mask, self_inst, self_curve);
#endif
    return traverse<true>(ro, rd, tmax, mask, nullptr, UINT32_MAX, self_inst, self_curve);
}

} // namespace parhelion
