#include "scene/light_tree.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>

namespace parhelion {

using kernel::float3;
using kernel::float4;

namespace {

constexpr float kPi = float(M_PI);
constexpr uint32_t kMaxLeaf = 8;     // emitters per leaf, unless the depth limit forces more
constexpr uint32_t kMaxDepth = 31;   // bit trails are 32-bit
constexpr int kBuckets = 12;

struct Cone {
    float3 axis{0.0f, 0.0f, 1.0f};
    float theta_o = 0.0f;
    float theta_e = 0.0f;
    bool empty = true;
};

// Smallest cone containing both (the paper's Algorithm 1).
Cone cone_union(Cone a, Cone b)
{
    if (a.empty)
        return b;
    if (b.empty)
        return a;
    if (b.theta_o > a.theta_o)
        std::swap(a, b);
    float theta_e = std::max(a.theta_e, b.theta_e);
    float theta_d = std::acos(std::clamp(simd::dot(a.axis, b.axis), -1.0f, 1.0f));
    if (std::min(theta_d + b.theta_o, kPi) <= a.theta_o)
        return Cone{a.axis, a.theta_o, theta_e, false};
    float theta_o = 0.5f * (a.theta_o + theta_d + b.theta_o);
    if (theta_o >= kPi)
        return Cone{a.axis, kPi, theta_e, false};
    // Rotate a's axis towards b's by theta_o - a.theta_o.
    float theta_r = theta_o - a.theta_o;
    float3 perp = b.axis - a.axis * simd::dot(a.axis, b.axis);
    float len = simd::length(perp);
    if (!(len > 1e-7f)) {
        // Opposite axes: any perpendicular.
        float3 t = std::fabs(a.axis.x) < 0.9f ? float3{1, 0, 0} : float3{0, 1, 0};
        perp = simd::normalize(simd::cross(a.axis, t));
    } else {
        perp /= len;
    }
    float3 axis = simd::normalize(a.axis * std::cos(theta_r) + perp * std::sin(theta_r));
    return Cone{axis, theta_o, theta_e, false};
}

// Orientation measure M_Omega of a cone (the paper's eq. 1).
float cone_measure(const Cone& c)
{
    float theta_w = std::min(c.theta_o + c.theta_e, kPi);
    float so = std::sin(c.theta_o), co = std::cos(c.theta_o);
    return 2.0f * kPi * (1.0f - co) +
           0.5f * kPi * (2.0f * theta_w * so - std::cos(c.theta_o - 2.0f * theta_w) - 2.0f * c.theta_o * so + co);
}

struct Box {
    float3 lo{INFINITY, INFINITY, INFINITY};
    float3 hi{-INFINITY, -INFINITY, -INFINITY};
    void grow(float3 p)
    {
        lo = simd::min(lo, p);
        hi = simd::max(hi, p);
    }
    void grow(const Box& b)
    {
        lo = simd::min(lo, b.lo);
        hi = simd::max(hi, b.hi);
    }
    bool valid() const { return lo.x <= hi.x; }
    float area() const
    {
        if (!valid())
            return 0.0f;
        float3 d = hi - lo;
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    }
};

struct Emitter {
    uint32_t light; // index into the input lights
    Box box;        // local lights only
    float3 centroid;
    Cone cone;
    float energy;
    bool point = false;
    int type = 0;
    float radius = 0.0f, spot_cos = 0.0f, spot_smooth = 0.0f;
};

struct Bound {
    Box box;
    Cone cone;
    float energy = 0.0f;
    void add(const Emitter& e)
    {
        box.grow(e.box);
        cone = cone_union(cone, e.cone);
        energy += e.energy;
    }
    void add(const Bound& b)
    {
        box.grow(b.box);
        cone = cone_union(cone, b.cone);
        energy += b.energy;
    }
    // SAOH cost; degenerate boxes (points) count as area 1 so they still
    // compare by energy and orientation.
    float cost() const
    {
        float a = box.area();
        return energy * cone_measure(cone) * (a > 0.0f ? a : 1.0f);
    }
};

// Precomputed cosines of a cone (KLightTreeNode::trig) and its flags.
float4 cone_trig(float theta_o, float theta_e, uint32_t& flags)
{
    flags = (theta_o + theta_e > kPi ? K_LTREE_WIDE : 0u) | (theta_e < theta_o ? K_LTREE_E_BELOW_O : 0u);
    return float4{std::cos(theta_o), std::sin(theta_o), std::cos(theta_o + theta_e), std::cos(theta_e - theta_o)};
}

uint32_t ceil_log2(uint32_t n)
{
    return n <= 1 ? 0u : 32u - uint32_t(std::countl_zero(n - 1));
}

class Builder {
public:
    std::vector<Emitter> em;
    std::vector<kernel::KLightTreeNode> nodes;
    std::vector<kernel::KLightTreeEmitter> out_emitters;
    std::vector<uint32_t> order; // output emitter -> input light

    // Builds the subtree over em[begin, end) and returns its node index.
    uint32_t build(uint32_t begin, uint32_t end, uint32_t depth, uint32_t trail, bool distant)
    {
        uint32_t index = uint32_t(nodes.size());
        nodes.push_back({});
        Bound b;
        for (uint32_t i = begin; i < end; i++)
            b.add(em[i]);
        uint32_t n = end - begin;
        kernel::KLightTreeNode node{};
        float3 lo = b.box.valid() ? b.box.lo : float3{0, 0, 0};
        float3 hi = b.box.valid() ? b.box.hi : float3{0, 0, 0};
        node.bbox_min = float4{lo.x, lo.y, lo.z, b.energy};
        node.bbox_max = float4{hi.x, hi.y, hi.z, b.cone.theta_o};
        node.axis = float4{b.cone.axis.x, b.cone.axis.y, b.cone.axis.z, b.cone.theta_e};
        node.num_emitters = n;
        uint32_t cone_flags;
        node.trig = cone_trig(b.cone.theta_o, b.cone.theta_e, cone_flags);
        node.type = (distant ? K_LTREE_DISTANT : 0u) | cone_flags;

        // Leaves hold at most K_LTREE_MAX_LEAF; past the depth budget for
        // the remaining emitters, split at the median.
        uint32_t needed = ceil_log2((n + kMaxLeaf - 1) / kMaxLeaf);
        bool forced_median = depth + needed + 1 >= kMaxDepth;
        if (n <= kMaxLeaf || (forced_median && n <= K_LTREE_MAX_LEAF && depth + 1 >= kMaxDepth)) {
            node.type |= K_LTREE_LEAF;
            node.first = uint32_t(out_emitters.size());
            for (uint32_t i = begin; i < end; i++) {
                const Emitter& e = em[i];
                kernel::KLightTreeEmitter k{};
                k.centroid = float4{e.centroid.x, e.centroid.y, e.centroid.z, e.radius};
                k.axis = float4{e.cone.axis.x, e.cone.axis.y, e.cone.axis.z, e.cone.theta_o};
                k.energy = e.energy;
                k.spot_cos = e.spot_cos;
                k.spot_smooth = e.spot_smooth;
                // Point lights are evaluated as a disk facing the shading point.
                k.trig = cone_trig(e.point ? 0.0f : e.cone.theta_o, e.cone.theta_e, k.flags);
                k.flags |= uint32_t(e.type) << 8;
                k.bit_trail = trail;
                out_emitters.push_back(k);
                order.push_back(e.light);
            }
            nodes[index] = node;
            return index;
        }

        uint32_t mid = forced_median ? median_split(begin, end) : saoh_split(begin, end, b);
        uint32_t left = build(begin, mid, depth + 1, trail, distant);
        uint32_t right = build(mid, end, depth + 1, trail | (1u << depth), distant);
        node.first = left;
        node.right = right;
        nodes[index] = node;
        return index;
    }

private:
    uint32_t median_split(uint32_t begin, uint32_t end)
    {
        Box cb;
        for (uint32_t i = begin; i < end; i++)
            cb.grow(em[i].centroid);
        float3 ext = cb.hi - cb.lo;
        int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
        uint32_t mid = begin + (end - begin) / 2;
        std::nth_element(em.begin() + begin, em.begin() + mid, em.begin() + end,
                         [axis](const Emitter& a, const Emitter& b) { return a.centroid[axis] < b.centroid[axis]; });
        return mid;
    }

    // Binned SAOH over the three centroid axes (with the paper's
    // regularisation towards splitting the longest axis).
    uint32_t saoh_split(uint32_t begin, uint32_t end, const Bound& parent)
    {
        Box cb;
        for (uint32_t i = begin; i < end; i++)
            cb.grow(em[i].centroid);
        float3 ext = cb.hi - cb.lo;
        float max_ext = std::max(ext.x, std::max(ext.y, ext.z));
        float best = INFINITY;
        int best_axis = -1, best_bucket = 0;
        for (int axis = 0; axis < 3; axis++) {
            if (!(ext[axis] > 0.0f))
                continue;
            Bound bucket[kBuckets];
            uint32_t count[kBuckets] = {};
            for (uint32_t i = begin; i < end; i++) {
                int k = std::min(kBuckets - 1, int(kBuckets * (em[i].centroid[axis] - cb.lo[axis]) / ext[axis]));
                bucket[k].add(em[i]);
                count[k]++;
            }
            Bound right_acc[kBuckets];
            Bound acc;
            for (int k = kBuckets - 1; k > 0; k--) {
                acc.add(bucket[k]);
                right_acc[k] = acc;
            }
            Bound left;
            uint32_t left_n = 0;
            float kr = max_ext / ext[axis];
            for (int k = 1; k < kBuckets; k++) {
                left.add(bucket[k - 1]);
                left_n += count[k - 1];
                if (left_n == 0 || left_n == end - begin)
                    continue;
                float c = kr * (left.cost() + right_acc[k].cost());
                if (c < best) {
                    best = c;
                    best_axis = axis;
                    best_bucket = k;
                }
            }
        }
        (void)parent;
        if (best_axis < 0)
            return median_split(begin, end);
        int axis = best_axis;
        auto it = std::partition(em.begin() + begin, em.begin() + end, [&](const Emitter& e) {
            int k = std::min(kBuckets - 1, int(kBuckets * (e.centroid[axis] - cb.lo[axis]) / ext[axis]));
            return k < best_bucket;
        });
        return uint32_t(it - em.begin());
    }
};

} // namespace

LightTree build_light_tree(std::vector<kernel::KLight>& lights)
{
    LightTree tree;
    if (lights.empty())
        return tree;

    // Emitter bounds. Energy is the irradiance the emitter gives at unit
    // distance, facing it: radiance x area for triangles, intensity for
    // point and spot lights, irradiance for suns.
    std::vector<Emitter> local, distant;
    for (uint32_t i = 0; i < lights.size(); i++) {
        const kernel::KLight& l = lights[i];
        int type = std::bit_cast<int>(l.p0.w);
        Emitter e;
        e.light = i;
        e.type = type;
        e.cone.empty = false;
        float3 p0{l.p0.x, l.p0.y, l.p0.z};
        float3 emission{l.emission.x, l.emission.y, l.emission.z};
        if (type == K_LIGHT_TRIANGLE) {
            float3 e1{l.e1.x, l.e1.y, l.e1.z}, e2{l.e2.x, l.e2.y, l.e2.z};
            float3 p1 = p0 + e1, p2 = p0 + e2;
            e.box.grow(p0);
            e.box.grow(p1);
            e.box.grow(p2);
            e.centroid = (p0 + p1 + p2) / 3.0f;
            e.radius = std::sqrt(std::max({simd::length_squared(p0 - e.centroid), simd::length_squared(p1 - e.centroid),
                                           simd::length_squared(p2 - e.centroid)}));
            uint32_t bits = std::bit_cast<uint32_t>(l.e2.w);
            if ((bits & K_TRI_LIGHT_ONE_SIDED) != 0u) {
                // One-sided (Cycles' emission_sampling FRONT or BACK): the emitting normal.
                e.cone.axis = simd::normalize(simd::cross(e1, e2)) * ((bits & K_TRI_LIGHT_FLIP) != 0u ? -1.0f : 1.0f);
                e.cone.theta_o = 0.0f;
            } else {
                // Two-sided: an axis in the plane covers both normals at 90 degrees.
                e.cone.axis = simd::normalize(p0 - p1);
                e.cone.theta_o = 0.5f * kPi;
            }
            e.cone.theta_e = 0.5f * kPi;
            e.energy = kernel::luminance(emission) * l.emission.w;
            local.push_back(e);
        } else if (type == K_LIGHT_SUN) {
            float3 to_sun{l.e1.x, l.e1.y, l.e1.z};
            e.cone.axis = -to_sun; // direction the light travels
            e.cone.theta_o = 0.0f;
            e.cone.theta_e = l.e1.w; // half the sun's angular diameter (0: glTF and point-like suns)
            e.centroid = e.cone.axis; // split distant lights by direction
            e.energy = kernel::luminance(emission);
            distant.push_back(e);
        } else {
            e.box.grow(p0);
            e.centroid = p0;
            e.energy = kernel::luminance(emission);
            if (type == K_LIGHT_AREA) // radiance times area: the intensity along the normal
                e.energy *= simd::length(float3{l.e1.x, l.e1.y, l.e1.z}) * simd::length(float3{l.e2.x, l.e2.y, l.e2.z});
            if (type == K_LIGHT_SPOT) {
                e.cone.axis = float3{l.e1.x, l.e1.y, l.e1.z};
                e.cone.theta_o = 0.0f;
                e.cone.theta_e = std::acos(std::clamp(l.e1.w, -1.0f, 1.0f));
                e.spot_cos = l.e1.w;
                e.spot_smooth = l.e2.x;
            } else {
                e.cone.axis = float3{0.0f, 0.0f, 1.0f};
                e.cone.theta_o = kPi;
                e.cone.theta_e = 0.5f * kPi;
                e.point = true;
            }
            local.push_back(e);
        }
    }

    Builder b;
    b.em = local;
    b.em.insert(b.em.end(), distant.begin(), distant.end());
    uint32_t nl = uint32_t(local.size()), n = uint32_t(b.em.size());
    if (nl > 0 && nl < n) {
        // Root: local lights left, distant lights right.
        b.nodes.push_back({});
        kernel::KLightTreeNode root{};
        root.num_emitters = n;
        root.first = b.build(0, nl, 1, 0u, false);
        root.right = b.build(nl, n, 1, 1u, true);
        b.nodes[0] = root;
    } else {
        b.build(0, n, 0, 0u, nl == 0);
    }

    std::vector<kernel::KLight> reordered(lights.size());
    for (size_t i = 0; i < b.order.size(); i++)
        reordered[i] = lights[b.order[i]];
    lights = std::move(reordered);
    tree.nodes = std::move(b.nodes);
    tree.emitters = std::move(b.out_emitters);
    return tree;
}

} // namespace parhelion
