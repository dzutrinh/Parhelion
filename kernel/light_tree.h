// Light selection with the light tree (built by scene/light_tree.cpp),
// ported from Cycles 5.2 (light/tree.h; surfaces only). Conty Estevez and
// Kulla's importance with Cycles' changes: no splitting, and each step
// averages the probabilities from an upper and a lower bound of the
// importance. Sun lights sit in a distant subtree.
//
// ltree_sample picks a light for a shading point (P, N); ltree_pdf gives
// the probability it would have picked a given one (for MIS on emission
// hits). The environment is chosen before the tree, with
// KernelParams::env_select_prob.

#ifndef HELIOS_KERNEL_LIGHT_TREE_H
#define HELIOS_KERNEL_LIGHT_TREE_H

#include "bsdf.h"
#include "scene_data.h"

K_NAMESPACE_BEGIN

K_INLINE float ltree_sin_from_cos(float c) { return sqrt(max(1.0f - c * c, 0.0f)); }

K_INLINE uint ltree_popcount(uint v)
{
#ifdef K_MSL
    return popcount(v);
#else
    return uint(__builtin_popcount(v));
#endif
}

// Unit vector towards v and its length (zero vector if v is zero).
K_INLINE float3 ltree_normalize_len(float3 v, K_OUT(float) len)
{
    len = length(v);
    return len > 0.0f ? v * (1.0f / len) : zero3();
}

// Cycles' light_tree_importance (surface version). The cone's angles come
// as precomputed cosines (`trig`, `flags`: KLightTreeNode).
K_INLINE void ltree_importance(float3 N, bool has_transmission, float3 ptc, float cos_theta_u, float3 axis,
                               float4 trig, uint flags, float max_distance, float min_distance, float energy,
                               K_OUT(float) max_importance, K_OUT(float) min_importance)
{
    max_importance = 0.0f;
    min_importance = 0.0f;
    float sin_theta_u = ltree_sin_from_cos(cos_theta_u);

    float cos_theta_i = has_transmission ? fabs(dot(ptc, N)) : dot(ptc, N);
    float sin_theta_i = ltree_sin_from_cos(cos_theta_i);
    float cos_min_incidence = cos_theta_i >= cos_theta_u ? 1.0f : cos_theta_i * cos_theta_u + sin_theta_i * sin_theta_u;
    if (!has_transmission && cos_min_incidence < 0.0f)
        return;
    float cos_max_incidence = max(cos_theta_i * cos_theta_u - sin_theta_i * sin_theta_u, 0.0f);

    float cos_theta, sin_theta;
    if (equal3(axis, -ptc)) {
        cos_theta = 1.0f;
        sin_theta = 0.0f;
    } else {
        cos_theta = dot(axis, -ptc);
        sin_theta = ltree_sin_from_cos(cos_theta);
    }
    float cos_theta_minus_theta_u = cos_theta * cos_theta_u + sin_theta * sin_theta_u;
    float cos_theta_o = trig.x, sin_theta_o = trig.y;

    float cos_min_outgoing;
    if (cos_theta >= cos_theta_u || cos_theta_minus_theta_u >= cos_theta_o) {
        cos_min_outgoing = 1.0f;
    } else if ((flags & K_LTREE_WIDE) != 0u || cos_theta_minus_theta_u > trig.z) {
        float s = ltree_sin_from_cos(cos_theta_minus_theta_u);
        cos_min_outgoing = cos_theta_minus_theta_u * cos_theta_o + s * sin_theta_o;
    } else {
        return; // invisible
    }
    max_importance = fabs(cos_min_incidence * energy * cos_min_outgoing / sqr(min_distance));

    float cos_theta_plus_theta_u = cos_theta * cos_theta_u - sin_theta * sin_theta_u;
    if ((flags & K_LTREE_E_BELOW_O) != 0u || cos_theta < 0.0f || cos_theta_u < 0.0f ||
        cos_theta_plus_theta_u < trig.w) {
        min_importance = 0.0f;
    } else {
        float s = ltree_sin_from_cos(cos_theta_plus_theta_u);
        float cos_max_outgoing = cos_theta_plus_theta_u * cos_theta_o - s * sin_theta_o;
        min_importance = fabs(cos_max_incidence * energy * cos_max_outgoing / sqr(max_distance));
    }
}

K_INLINE float ltree_smoothstep01(float x)
{
    if (x <= 0.0f)
        return 0.0f;
    if (x >= 1.0f)
        return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

// Importance bounds of emitter `idx` (is_emitter) or tree node `idx` (a
// node with one emitter is evaluated as that emitter).
K_INLINE void ltree_importance_at(KernelScene sc, bool is_emitter, uint idx, float3 P, float3 N,
                                  bool has_transmission, K_OUT(float) max_importance, K_OUT(float) min_importance)
{
    max_importance = 0.0f;
    min_importance = 0.0f;
    if (!is_emitter) {
        uint ne = sc.light_nodes[idx].num_emitters;
        if (ne == 0u)
            return;
        if (ne == 1u) {
            is_emitter = true;
            idx = sc.light_nodes[idx].first;
        }
    }
    float3 ptc, axis;
    float cos_theta_u, dmax, dmin, energy;
    float4 trig;
    uint flags;
    bool visible = true;
    if (!is_emitter) {
        KLightTreeNode n = sc.light_nodes[idx];
        axis = n.axis.xyz;
        trig = n.trig;
        flags = n.type;
        energy = n.bbox_min.w;
        if ((n.type & K_LTREE_DISTANT) != 0u) {
            ptc = -axis;
            cos_theta_u = n.trig.z; // cos(theta_o + theta_e)
            dmin = 1.0f;
        } else {
            float3 bmin = n.bbox_min.xyz, bmax = n.bbox_max.xyz;
            float3 centroid = (bmin + bmax) * 0.5f;
            float3 extent = bmax - centroid;
            visible = dot(N, centroid - P) + dot(abs3(N), abs3(extent)) > 0.0f;
            ptc = ltree_normalize_len(centroid - P, dmin);
            // Cosine of the angle the bounding sphere of the box subtends.
            float d2 = dmin * dmin, r2 = dot(extent, extent);
            cos_theta_u = d2 <= r2 ? -1.0f : sqrt(max(1.0f - r2 / d2, 0.0f));
            dmin = max(0.5f * sqrt(r2), dmin);
        }
        dmax = dmin;
    } else {
        KLightTreeEmitter e = sc.light_emitters[idx];
        int type = int(e.flags >> 8u);
        axis = e.axis.xyz;
        trig = e.trig;
        flags = e.flags;
        energy = e.energy;
        if (type == K_LIGHT_TRIANGLE) {
            // Bounding sphere (centroid, radius).
            float3 to_c = e.centroid.xyz - P;
            float r = e.centroid.w;
            ptc = ltree_normalize_len(to_c, dmin);
            float d2 = dmin * dmin, r2 = r * r;
            cos_theta_u = d2 <= r2 ? -1.0f : sqrt(max(1.0f - r2 / d2, 0.0f));
            dmax = dmin + r;
            // Two-sided, so only the side of the shading point matters.
            visible = dot(N, to_c) + r > 0.0f;
        } else if (type == K_LIGHT_SUN) {
            cos_theta_u = e.trig.z; // cos(theta_e); theta_o = 0
            dmax = 1.0f / cos_theta_u;
            dmin = 1.0f;
            ptc = -axis;
        } else {
            // Point and spot lights have no radius: cos_theta_u = 1.
            ptc = ltree_normalize_len(e.centroid.xyz - P, dmin);
            dmax = dmin;
            cos_theta_u = 1.0f;
            if (type == K_LIGHT_POINT) {
                axis = -ptc; // a disk facing P (trig is for theta_o = 0)
            } else {
                // Spot blend, as in the light's attenuation (integrator.h).
                float c = dot(axis, -ptc) - e.spot_cos;
                energy *= e.spot_smooth > 0.0f ? ltree_smoothstep01(c / e.spot_smooth) : (c > 0.0f ? 1.0f : 0.0f);
            }
        }
    }
    if (!(visible || has_transmission))
        return;
    ltree_importance(N, has_transmission, ptc, cos_theta_u, axis, trig, flags, dmax, dmin, energy,
                     max_importance, min_importance);
}

// What the traversal keeps of a node between items (the rest is reloaded
// by ltree_importance_at; keeping whole nodes live costs registers).
struct LtreeRef {
    bool leaf;
    uint first, right, count; // count: emitters of a leaf, 2 for an inner node
};

K_INLINE LtreeRef ltree_ref(KernelScene sc, uint node)
{
    LtreeRef r;
    uint type = sc.light_nodes[node].type;
    r.leaf = (type & K_LTREE_LEAF) != 0u;
    r.first = sc.light_nodes[node].first;
    r.right = sc.light_nodes[node].right;
    r.count = r.leaf ? sc.light_nodes[node].num_emitters : 2u;
    return r;
}

// Item k of a node: emitter first + k of a leaf, or child k (0 left,
// 1 right) of an inner node.
K_INLINE void ltree_item_importance(KernelScene sc, LtreeRef n, uint k, float3 P, float3 N, bool has_transmission,
                                    K_OUT(float) max_importance, K_OUT(float) min_importance)
{
    uint idx = n.leaf ? n.first + k : (k == 0u ? n.first : n.right);
    ltree_importance_at(sc, n.leaf, idx, P, N, has_transmission, max_importance, min_importance);
}

// Weighted reservoir step (Cycles' sample_reservoir). `selected` starts at
// -1; u is rescaled for reuse.
K_INLINE void ltree_reservoir(int current, float weight, K_OUT(int) selected, K_OUT(float) selected_weight,
                              K_OUT(float) total_weight, K_OUT(float) u)
{
    if (!(weight > 0.0f))
        return;
    total_weight += weight;
    if (selected == -1) {
        selected = current;
        selected_weight = weight;
        return;
    }
    float thresh = weight / total_weight;
    if (u <= thresh) {
        selected = current;
        selected_weight = weight;
        u = u / thresh;
    } else {
        u = (u - thresh) / (1.0f - thresh);
    }
    u = saturatef(u);
}

// Picks an item of node n with probability
//   0.5 * (max_k / sum max + min_k / sum min),
// where min falls back to uniform over the items with max > 0 if all are
// zero (Cycles' choice at both inner nodes and leaves). u > 0.5 picks by the
// upper bounds, else by the lower bounds, each with a weighted reservoir in
// one pass; the fallback needs a second. Returns -1 if no item matters;
// multiplies pdf by the choice's probability.
K_INLINE int ltree_choose(KernelScene sc, LtreeRef n, float3 P, float3 N, bool has_transmission, K_OUT(float) u,
                          K_OUT(float) pdf)
{
    uint count = n.count;
    bool sample_max = u > 0.5f;
    if (count > 1u)
        u = u * 2.0f - (sample_max ? 1.0f : 0.0f);
    int selected = -1;
    float sel_res = 0.0f, tot_res = 0.0f, sel_oth = 0.0f, tot_oth = 0.0f;
    uint has_importance = 0u;
    bool uniform = false;
    for (uint s = 0u; s < 2u * count; s++) {
        if (s == count) {
            if (has_importance == 0u)
                return -1;
            if (sample_max || tot_res > 0.0f)
                break;
            // All lower bounds are zero: pick uniformly among the items
            // with a positive upper bound instead.
            uniform = true;
            selected = -1;
            sel_res = tot_res = sel_oth = tot_oth = 0.0f;
        }
        uint k = s < count ? s : s - count;
        float imp_max, imp_min;
        ltree_item_importance(sc, n, k, P, N, has_transmission, imp_max, imp_min);
        if (s < count)
            has_importance |= (imp_max > 0.0f ? 1u : 0u) << k;
        float w_res = uniform ? (imp_max > 0.0f ? 1.0f : 0.0f) : (sample_max ? imp_max : imp_min);
        float w_oth = sample_max ? imp_min : imp_max;
        ltree_reservoir(int(k), w_res, selected, sel_res, tot_res, u);
        if (selected == int(k))
            sel_oth = w_oth;
        tot_oth += w_oth;
    }
    if (selected < 0)
        return -1;
    float sel_max = sample_max ? sel_res : sel_oth, tot_max = sample_max ? tot_res : tot_oth;
    float sel_min = sample_max ? sel_oth : sel_res, tot_min = sample_max ? tot_oth : tot_res;
    if (tot_min == 0.0f) {
        sel_min = 1.0f;
        tot_min = float(ltree_popcount(has_importance));
    }
    pdf *= 0.5f * (sel_max / tot_max + sel_min / tot_min);
    return selected;
}

// Probability that ltree_choose picks item `target` of node n.
K_INLINE float ltree_item_probability(KernelScene sc, LtreeRef n, uint target, float3 P, float3 N,
                                      bool has_transmission)
{
    uint count = n.count;
    float t_max = 0.0f, t_min = 0.0f, total_max = 0.0f, total_min = 0.0f;
    uint num_has = 0u;
    for (uint k = 0u; k < count; k++) {
        float mx, mn;
        ltree_item_importance(sc, n, k, P, N, has_transmission, mx, mn);
        num_has += mx > 0.0f ? 1u : 0u;
        if (k == target) {
            t_max = mx;
            t_min = mn;
        }
        total_max += mx;
        total_min += mn;
    }
    if (!(t_max > 0.0f))
        return 0.0f;
    return 0.5f * (t_max / total_max + (total_min > 0.0f ? t_min / total_min : 1.0f / float(num_has)));
}

// Picks a light for shading point P with normal N (facing the incoming
// ray); `has_transmission`: the BSDF also transmits. Returns false if no
// light can contribute.
K_INLINE bool ltree_sample(KernelScene sc, float u, float3 P, float3 N, bool has_transmission, K_OUT(uint) light,
                           K_OUT(float) pdf)
{
    pdf = 1.0f;
    uint node = 0u;
    for (uint depth = 0u; depth < 64u; depth++) {
        LtreeRef n = ltree_ref(sc, node);
        int k = ltree_choose(sc, n, P, N, has_transmission, u, pdf);
        if (k < 0)
            return false;
        if (n.leaf) {
            light = n.first + uint(k);
            return true;
        }
        node = k == 0 ? n.first : n.right;
    }
    return false;
}

// Probability that ltree_sample(P, N, has_transmission) picks light `target`.
K_INLINE float ltree_pdf(KernelScene sc, float3 P, float3 N, bool has_transmission, uint target)
{
    uint trail = sc.light_emitters[target].bit_trail;
    float pdf = 1.0f;
    uint node = 0u;
    for (uint depth = 0u; depth < 64u; depth++) {
        LtreeRef n = ltree_ref(sc, node);
        bool leaf = n.leaf;
        uint k = leaf ? target - n.first : (trail & 1u);
        trail >>= 1u;
        pdf *= ltree_item_probability(sc, n, k, P, N, has_transmission);
        if (leaf || pdf == 0.0f)
            return pdf;
        node = k == 0u ? n.first : n.right;
    }
    return 0.0f;
}

K_NAMESPACE_END

#endif
