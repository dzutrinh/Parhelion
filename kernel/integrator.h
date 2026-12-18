// Unidirectional path tracer with the Principled BSDF (kernel/shading.h).
//
// - Next-event estimation at every vertex with a non-delta lobe: one light
//   chosen from the environment (env_select_prob) or, through the light tree
//   (kernel/light_tree.h), from emissive triangles, point, spot and sun
//   lights. Area and environment samples are combined with BSDF
//   sampling by multiple importance sampling (power heuristic); point, spot
//   and sun lights are delta lights, reached by NEE only.
// - Alpha (glTF BLEND / MASK): a path passes straight through with
//   probability 1 - alpha. Pass-throughs do not count as bounces; more than
//   max_transparent_bounces of them end the path. Shadow rays are attenuated
//   by 1 - alpha of every transparent surface they cross; glass is opaque to
//   shadow rays, as in Cycles.
// - Bounce counting follows Cycles: vertex b adds emission, stops if
//   b > max_bounces, otherwise samples lights and scatters. So max_bounces = 0
//   is direct lighting only.
// - Subsurface (kernel/subsurface.h): when the Principled subsurface lobe is
//   picked, the path walks through the object and the vertex where it leaves
//   is shaded next, as a white Lambert surface, without tracing a ray to it
//   (K_PATH_SSS_EXIT; the walk's exit hit is handed back in `hit`). Entry
//   and exit together count as one bounce. path_shade only starts the walk
//   (K_PATH_SSS_WALK); path_subsurface walks it, in one call or, in the
//   wavefront integrator, a few bounces per call.
//
// Requires KG_PARAMS (naming the scene `sc`), KG_ARGS, intersect_closest and
// intersect_any (see scene_data.h).

#ifndef PARHELION_KERNEL_INTEGRATOR_H
#define PARHELION_KERNEL_INTEGRATOR_H

#include "env.h"
#include "camera.h"
#include "light_tree.h"
#include "volume.h"
#include "lights.h"
#include "rng.h"
#include "sample_pattern.h"
#include "passes.h"
#include "shading.h"
#include "subsurface.h"

K_NAMESPACE_BEGIN

// Power heuristic a^2 / (a^2 + b^2), written as a ratio so a pdf that
// overflowed to infinity at a grazing angle gives 0 or 1, not inf / inf.
K_INLINE float mis_power(float a, float b)
{
    if (!(a > 0.0f))
        return 0.0f;
    float r = b / a;
    return 1.0f / (1.0f + r * r);
}

// Solid-angle pdf of NEE choosing a point on an emissive triangle of area
// `area` with selection probability p_select, at distance^2 `dist2` and
// cosine `cos_l`.
K_INLINE float light_pdf(float p_select, float area, float dist2, float cos_l)
{
    if (!(p_select > 0.0f) || !(area > 0.0f) || cos_l <= 0.0f)
        return 0.0f;
    return p_select * dist2 / (cos_l * area);
}

// Cycles' triangle_light_sample / triangle_light_pdf choice: the triangle is sampled by solid
// angle (Arvo's spherical triangles) when its longest edge squared exceeds Cycles' "distance to
// plane" (the distance over |N|, as Cycles computes it) squared, else uniformly by area.
K_INLINE bool tri_solid_angle_sampled(float3 P, float3 v0, float3 e1, float3 e2)
{
    const float3 e3 = e2 - e1;
    const float l2 = max(max(dot(e1, e1), dot(e2, e2)), dot(e3, e3));
    const float3 N = cross(e1, e2);
    const float nn = dot(N, N);
    if (!(nn > 0.0f))
        return false;
    const float dp = dot(N, v0 - P) / nn;
    return l2 > dp * dp;
}

K_INLINE float3 tri_safe_normalize(float3 v)
{
    const float l = length(v);
    return l > 0.0f ? v / l : v;
}

// The solid angle the triangle subtends at P (Van Oosterom and Strackee, as Cycles).
K_INLINE float tri_solid_angle(float3 P, float3 v0, float3 e1, float3 e2)
{
    const float3 A = tri_safe_normalize(v0 - P), B = tri_safe_normalize(v0 + e1 - P), C = tri_safe_normalize(v0 + e2 - P);
    return 2.0f * atan2(fabs(dot(A, cross(B, C))), 1.0f + dot(B, C) + dot(A, C) + dot(A, B));
}

// The pdf of an emissive triangle light seen from P along a ray of length^2 dist2 meeting it at
// cos_l (p_select: its selection probability).
K_INLINE float tri_light_pdf(float p_select, float3 P, float3 v0, float3 e1, float3 e2, float area, float dist2,
                             float cos_l)
{
    if (!(p_select > 0.0f))
        return 0.0f;
    if (tri_solid_angle_sampled(P, v0, e1, e2)) {
        const float sa = tri_solid_angle(P, v0, e1, e2);
        return sa > 0.0f ? p_select / sa : 0.0f;
    }
    return light_pdf(p_select, area, dist2, cos_l);
}

// An emissive triangle light at shutter time `time`: its corner p0, edges
// and area. A moving instance's triangle is placed at that time (Cycles'
// triangle_world_space_vertices); the light tree and the power CDF keep the
// shutter centre's, as Cycles' do.
K_INLINE float tri_light_at(KernelScene sc, KLight l, float time, K_OUT(float3) p0, K_OUT(float3) e1, K_OUT(float3) e2)
{
    p0 = l.p0.xyz;
    e1 = l.e1.xyz;
    e2 = l.e2.xyz;
    if (!K_HAS2(K_FEAT2_MOTION))
        return l.emission.w;
    uint inst = uint(K_FLOAT_AS_INT(l.e1.w));
    KInstance in = instance_at(sc, inst, time);
    KMesh mesh = sc.meshes[in.mesh];
    if ((sc.instances[inst].pad2 & K_VIS_MOTION) == 0u && (mesh.flags & K_MESH_MOTION) == 0u)
        return l.emission.w;
    const MeshTime mt = mesh_time(sc, mesh, in.mesh, time);
    uint tri = mesh.first_triangle + (uint(K_FLOAT_AS_INT(l.e2.w)) & K_TRI_LIGHT_PRIM);
    float3 v0 = xform_point(in, vertex_at(sc, mt, sc.indices[tri * 3u] + mesh.first_vertex));
    float3 v1 = xform_point(in, vertex_at(sc, mt, sc.indices[tri * 3u + 1u] + mesh.first_vertex));
    float3 v2 = xform_point(in, vertex_at(sc, mt, sc.indices[tri * 3u + 2u] + mesh.first_vertex));
    p0 = v0;
    e1 = v1 - v0;
    e2 = v2 - v0;
    return 0.5f * length(cross(e1, e2));
}

// Whether an emissive triangle emits in direction dir (from the light): always for a two-sided
// one; a one-sided one (Cycles' emission_sampling FRONT or BACK) only to its emitting side
// (triangle_light_sample's distance_to_plane test).
K_INLINE bool tri_light_emits(KLight l, float3 e1, float3 e2, float3 dir)
{
    uint bits = uint(K_FLOAT_AS_INT(l.e2.w));
    if ((bits & K_TRI_LIGHT_ONE_SIDED) == 0u)
        return true;
    float c = dot(cross(e1, e2), dir);
    return (bits & K_TRI_LIGHT_FLIP) != 0u ? c < 0.0f : c > 0.0f;
}

// Unit vector <-> 2 x 16-bit octahedral encoding (PathState::mis_n; the
// wavefront state has one spare 32-bit slot for it).
K_INLINE float oct_sign(float v) { return v >= 0.0f ? 1.0f : -1.0f; }

K_INLINE uint oct_pack(float3 n)
{
    float l1 = fabs(n.x) + fabs(n.y) + fabs(n.z);
    float x = n.x / l1, y = n.y / l1;
    if (n.z < 0.0f) {
        float ox = (1.0f - fabs(y)) * oct_sign(x);
        float oy = (1.0f - fabs(x)) * oct_sign(y);
        x = ox;
        y = oy;
    }
    uint qx = uint(int(rint(kclamp(x, -1.0f, 1.0f) * 32767.0f)) & 0xFFFF);
    uint qy = uint(int(rint(kclamp(y, -1.0f, 1.0f) * 32767.0f)) & 0xFFFF);
    return qx | (qy << 16u);
}

K_INLINE float3 oct_unpack(uint v)
{
    int ix = int(v & 0xFFFFu), iy = int(v >> 16u);
    ix = ix >= 32768 ? ix - 65536 : ix;
    iy = iy >= 32768 ? iy - 65536 : iy;
    float x = float(ix) * (1.0f / 32767.0f), y = float(iy) * (1.0f / 32767.0f);
    float z = 1.0f - fabs(x) - fabs(y);
    if (z < 0.0f) {
        float ox = (1.0f - fabs(y)) * oct_sign(x);
        float oy = (1.0f - fabs(x)) * oct_sign(y);
        x = ox;
        y = oy;
    }
    return normalize(make_float3(x, y, z));
}

#define K_LS_NONE 0u
#define K_LS_ENV 1u   // direction, shadow ray to infinity
#define K_LS_AREA 2u  // point on an emitting triangle
#define K_LS_POINT 3u // delta light at a position
#define K_LS_SUN 4u   // delta light at infinity
#define K_LS_LAMP 5u    // point on a light with a size (kernel/lights.h): solid-angle pdf, exact target
#define K_LS_DISTANT 6u // direction within a sun's disk: solid-angle pdf

struct LightSample {
    float3 wi;  // from the shading point towards the light
    float3 le;  // radiance (ENV, AREA) or irradiance at the point (POINT, SUN)
    float pdf;  // ENV, AREA: solid angle, incl. selection. POINT, SUN: selection
    uint kind;  // K_LS_*
    float3 q;   // AREA, POINT: light position
    float3 nq;  // AREA: unit normal
    bool no_shadow; // the lamp's Cast Shadow is off (K_LF_NO_SHADOW)
    // The lamp's Multiple Importance is off (K_LF_NO_MIS): other rays never
    // hit it, so the light sample takes the whole weight (Cycles sets the
    // BSDF pdf to 0 for it, surface_shader_bsdf_eval).
    bool no_mis;
    uint excl; // K_EXCL_*: the light's ray visibility off (Cycles' ls->shader SHADER_EXCLUDE_*)
    // For MNEE (kernel/mnee.h): le = emission * eval_fac (lamps: Cycles' eval_fac, a zero
    // radius point's attenuation / dist^2; others 1), and the selection pdf in pdf.
    float eval_fac;
    float p_select;
};

K_INLINE float smoothstep01(float x)
{
    if (x <= 0.0f)
        return 0.0f;
    if (x >= 1.0f)
        return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

// Whether NEE uses the light tree (else light_cdf, by power).
// The tree for surface NEE and emission-hit MIS (--light-tree), and for
// media segments (built whenever the scene has media).
K_INLINE bool use_light_tree(KernelParams kp)
{
    return K_HAS(K_FEAT_LIGHT_TREE) && kp.num_light_nodes > 0u && kp.light_tree_nee != 0u;
}
K_INLINE bool use_light_tree_segment(KernelParams kp) { return K_HAS(K_FEAT_LIGHT_TREE) && kp.num_light_nodes > 0u; }

// Chooses the light for NEE at shading point p with normal n (facing the
// incoming ray; `transmits`: the BSDF may transmit): the environment if
// u0 < env_select_prob (returns K_NO_LIGHT), else one by the light tree or
// by power, or K_NO_LIGHT if none can contribute. p_select includes
// 1 - env_select_prob.
// With `seg_t` > 0, p and n are the start and unit direction of a ray
// segment of that length in a medium, and the light tree picks for the
// whole segment (Cycles' light_sample_from_volume_segment).
K_INLINE uint select_light(KernelScene sc, KernelParams kp, float3 p, float3 n, bool transmits, float u0,
                           K_OUT(float) p_select, uint set, float seg_t = 0.0f)
{
    p_select = 0.0f;
    if (kp.num_lights == 0u || (K_HAS(K_FEAT_ENV) && u0 < kp.env_select_prob))
        return K_NO_LIGHT;
    float us = min((u0 - kp.env_select_prob) / (1.0f - kp.env_select_prob), 0.99999994f);
    uint li;
    float p_light;
    if (seg_t > 0.0f ? use_light_tree_segment(kp) : use_light_tree(kp)) {
        if (!ltree_sample(sc, us, p, n, seg_t, seg_t > 0.0f, transmits, set, li, p_light))
            return K_NO_LIGHT;
    } else {
        li = cdf_search(sc.light_cdf, kp.num_lights, us);
        p_light = sc.light_cdf[li + 1u] - sc.light_cdf[li];
    }
    p_select = (1.0f - kp.env_select_prob) * p_light;
    return li;
}

// Radiance arriving from the environment along d: the world's node graph
// (K_FEAT2_WORLD; sp: the path, for Light Path) or the environment map.
// ro, camera_ray: the ray's origin, if it is a camera ray (world_eval).
K_INLINE float3 env_radiance(KG_PARAMS, KernelParams kp, float3 d, SvmPath sp, float3 ro, bool camera_ray)
{
    if (K_HAS2(K_FEAT2_WORLD) && kp.world_material != K_NO_WORLD)
        return world_eval(KG_ARGS, kp.cam, d, sp, kp.world_material, ro, camera_ray);
    return env_lookup(sc, kp, d);
}

// Samples the light chosen by select_light (li, p_select), or the
// environment if u0 < env_select_prob. sp: the path at p, for a light's
// node graph (Light Path sees an emission evaluation).
// A light from the manifest (K_FEAT2_LIGHTS): sized lights sampled by
// kernel/lights.h, punctual ones as before. q, ng, t: the point for the
// light's node graph (sample_light evaluates it).
// ------------------------------------------------------------ the world as a light
//
// Cycles' background_light_sample / background_light_pdf (kernel/light/background.h): portals,
// the Sun of a Sky Texture and the importance map, mixed by their weights with MIS among them.

// Whether point P is on the side portal i faces (Cycles' background_portal_data_fetch_and_check_side).
K_INLINE bool portal_faces(KernelScene sc, uint i, float3 P)
{
    return dot(sc.portals[4u * i + 3u].xyz, P - sc.portals[4u * i].xyz) > 1e-4f;
}

K_INLINE uint portals_possible(KernelScene sc, KernelParams kp, float3 P)
{
    uint n = 0u;
    for (uint i = 0u; i < kp.num_portals; i++)
        n += portal_faces(sc, i, P) ? 1u : 0u;
    return n;
}

// Solid-angle pdf of sampling direction D from P through portal i (0: D misses it).
K_INLINE float portal_pdf_one(KernelScene sc, uint i, float3 P, float3 D)
{
    const float4 c = sc.portals[4u * i];
    const float3 u = sc.portals[4u * i + 1u].xyz, v = sc.portals[4u * i + 2u].xyz, dir = sc.portals[4u * i + 3u].xyz;
    const float dn = dot(D, dir);
    if (dn == 0.0f)
        return 0.0f;
    const float t = dot(c.xyz - P, dir) / dn;
    if (!(t > 1e-4f))
        return 0.0f;
    const float3 q = P + D * t - c.xyz;
    const float lu = dot(q, u) / dot(u, u), lv = dot(q, v) / dot(v, v);
    const bool round = c.w != 0.0f;
    if (round ? lu * lu + lv * lv > 0.25f : (abs(lu) > 0.5f || abs(lv) > 0.5f))
        return 0.0f;
    if (round) {
        const float area = 0.25f * K_PI * length(u) * length(v);
        return area > 0.0f ? lamp_area_to_solid_angle(dir, -D, t) / area : 0.0f;
    }
    float3 lp = c.xyz;
    return lamp_rect_sample(P, lp, normalize(u), length(u), normalize(v), length(v), make_float2(0.0f, 0.0f), false);
}

// Cycles' background_portal_pdf: the mean over the portals facing P (`skip`: one left out of
// the sum but counted, the sampled one).
K_INLINE float portal_pdf(KernelScene sc, KernelParams kp, float3 P, float3 D, uint skip, K_OUT(bool) possible)
{
    float pdf = 0.0f;
    uint n = 0u;
    possible = false;
    for (uint i = 0u; i < kp.num_portals; i++) {
        if (i == skip || !portal_faces(sc, i, P))
            continue;
        possible = true;
        n++;
        pdf += portal_pdf_one(sc, i, P, D);
    }
    if (skip != K_NO_LIGHT)
        n++;
    return n > 0u ? pdf / float(n) : 0.0f;
}

// Cycles' background_portal_sample: a direction through one of the `possible` portals facing P.
K_INLINE float3 portal_sample(KernelScene sc, KernelParams kp, float3 P, float2 u, uint possible, K_OUT(uint) picked,
                              K_OUT(float) pdf)
{
    u.y *= float(possible);
    uint k = min(uint(u.y), possible - 1u);
    u.y -= float(k);
    pdf = 0.0f;
    picked = K_NO_LIGHT;
    for (uint i = 0u; i < kp.num_portals; i++) {
        if (!portal_faces(sc, i, P))
            continue;
        if (k-- != 0u)
            continue;
        const float4 c = sc.portals[4u * i];
        const float3 eu = sc.portals[4u * i + 1u].xyz, ev = sc.portals[4u * i + 2u].xyz;
        const float3 dir = sc.portals[4u * i + 3u].xyz;
        float3 lp = c.xyz, D;
        if (c.w != 0.0f) {
            const float2 xy = sample_disk(u.x, u.y);
            lp += eu * (0.5f * xy.x) + ev * (0.5f * xy.y);
            const float3 to = lp - P;
            const float t = length(to);
            D = to / t;
            const float area = 0.25f * K_PI * length(eu) * length(ev);
            pdf = area > 0.0f ? lamp_area_to_solid_angle(dir, -D, t) / area : 0.0f;
        } else {
            pdf = lamp_rect_sample(P, lp, normalize(eu), length(eu), normalize(ev), length(ev), u, true);
            D = normalize(lp - P);
        }
        pdf /= float(possible);
        picked = i;
        return D;
    }
    return make_float3(0.0f, 0.0f, 1.0f);
}

K_INLINE float world_sun_pdf(KernelParams kp, float3 D)
{
    const float omc = one_minus_cos(kp.world_sun.w);
    return omc > 0.0f && dot(kp.world_sun.xyz, D) >= 1.0f - omc ? 1.0f / (2.0f * K_PI * omc) : 0.0f;
}

K_INLINE float world_map_pdf(KernelScene sc, KernelParams kp, float3 D)
{
    return kp.env_width > 0u ? env_pdf(sc, kp, D) : 0.0f;
}

K_INLINE float3 world_light_sample(KernelScene sc, KernelParams kp, float3 P, float2 u, K_OUT(float) pdf)
{
    float w_portal = kp.num_portals > 0u ? 1.0f : 0.0f, w_sun = kp.world_sun_weight, w_map = kp.world_map_weight;
    uint possible = 0u;
    if (w_portal > 0.0f) {
        possible = portals_possible(sc, kp, P);
        if (possible == 0u)
            w_portal = 0.0f;
    }
    float sum = w_portal + w_sun + w_map;
    if (sum == 0.0f) {
        pdf = 1.0f / (4.0f * K_PI);
        return lamp_sample_sphere_dir(u);
    }
    w_portal /= sum;
    w_sun /= sum;
    w_map /= sum;
    const float sun_cdf = w_portal + w_sun;
    uint method;
    float3 D;
    if (u.x < w_portal) {
        method = 0u;
        if (w_portal != 1.0f)
            u.x /= w_portal;
        uint picked;
        D = portal_sample(sc, kp, P, u, possible, picked, pdf);
        if (possible > 1u) {
            bool any;
            pdf += portal_pdf(sc, kp, P, D, picked, any); // the others' share
        }
        if (w_portal == 1.0f)
            return D;
        pdf *= w_portal;
    } else if (u.x < sun_cdf) {
        method = 1u;
        if (w_sun != 1.0f)
            u.x = (u.x - w_portal) / w_sun;
        float cos_t;
        D = lamp_sample_cone(kp.world_sun.xyz, one_minus_cos(kp.world_sun.w), u, cos_t, pdf);
        if (w_sun == 1.0f)
            return D;
        pdf *= w_sun;
    } else {
        method = 2u;
        if (w_map != 1.0f)
            u.x = min((u.x - sun_cdf) / w_map, 0.99999994f);
        D = env_sample(sc, kp, u.x, u.y, pdf);
        if (w_map == 1.0f)
            return D;
        pdf *= w_map;
    }
    if (method != 0u && w_portal != 0.0f) {
        bool any;
        pdf += w_portal * portal_pdf(sc, kp, P, D, K_NO_LIGHT, any);
    }
    if (method != 1u && w_sun != 0.0f)
        pdf += w_sun * world_sun_pdf(kp, D);
    if (method != 2u && w_map != 0.0f)
        pdf += w_map * world_map_pdf(sc, kp, D);
    return D;
}

K_INLINE float world_light_pdf(KernelScene sc, KernelParams kp, float3 P, float3 D)
{
    float w_portal = kp.num_portals > 0u ? 1.0f : 0.0f, w_sun = kp.world_sun_weight, w_map = kp.world_map_weight;
    float p_portal = 0.0f;
    if (w_portal > 0.0f) {
        bool possible;
        p_portal = portal_pdf(sc, kp, P, D, K_NO_LIGHT, possible);
        if (!possible)
            w_portal = 0.0f;
    }
    float sum = w_portal + w_sun + w_map;
    if (sum == 0.0f)
        return 1.0f / (4.0f * K_PI);
    float pdf = p_portal * w_portal / sum;
    if (w_sun != 0.0f)
        pdf += world_sun_pdf(kp, D) * w_sun / sum;
    if (w_map != 0.0f)
        pdf += world_map_pdf(sc, kp, D) * w_map / sum;
    return pdf;
}

K_INLINE LightSample sample_lamp(KLight l, uint lflags, float3 p, float3 n, bool transmits,
                                 float p_select, float u1, float u2, K_OUT(float3) q, K_OUT(float3) ng, K_OUT(float) t)
{
    LightSample ls;
    ls.wi = make_float3(0.0f, 0.0f, 1.0f);
    ls.le = zero3();
    ls.pdf = 0.0f;
    ls.kind = K_LS_NONE;
    ls.no_shadow = false;
    ls.no_mis = false;
    ls.excl = 0u;
    ls.q = zero3();
    ls.nq = make_float3(0.0f, 0.0f, 1.0f);
    ls.eval_fac = 1.0f;
    ls.p_select = p_select;
    q = zero3();
    ng = ls.nq;
    t = 0.0f;
    int type = K_FLOAT_AS_INT(l.p0.w);
    bool sized = type == K_LIGHT_AREA || (type == K_LIGHT_SUN ? l.e1.w > 0.0f : l.e2.y > 0.0f);
    if (sized) {
        LampSample lm;
        if (!lamp_sample(l, lflags, p, n, transmits, make_float2(u1, u2), lm))
            return ls;
        ls.wi = lm.wi;
        ls.pdf = p_select * lm.pdf;
        ls.le = l.emission.xyz * lm.eval_fac;
        ls.eval_fac = lm.eval_fac;
        ls.kind = type == K_LIGHT_SUN ? K_LS_DISTANT : K_LS_LAMP;
        ls.q = lm.q;
        ls.nq = lm.ng;
        q = type == K_LIGHT_SUN ? -lm.wi : lm.q;
        ng = lm.ng;
        t = lm.t;
    } else if (type == K_LIGHT_SUN) {
        ls.wi = l.e1.xyz;
        ls.le = l.emission.xyz;
        ls.pdf = p_select;
        ls.kind = K_LS_SUN;
        q = -ls.wi;
        ng = -ls.wi;
        t = K_RAY_INF;
    } else {
        float3 d = l.p0.xyz - p;
        float dist2 = dot(d, d);
        if (!(dist2 > 0.0f))
            return ls;
        t = sqrt(dist2);
        ls.wi = d / t;
        float atten = type == K_LIGHT_SPOT ? lamp_spot_atten(l, -ls.wi) : 1.0f;
        ls.le = l.emission.xyz * (atten / dist2);
        ls.eval_fac = atten / dist2;
        ls.pdf = p_select;
        ls.q = l.p0.xyz;
        ls.kind = K_LS_POINT;
        q = l.p0.xyz;
        ng = -ls.wi;
    }
    return ls;
}

K_INLINE LightSample sample_light(KG_PARAMS, KernelParams kp, float3 p, float3 n, bool transmits, uint li,
                                  float p_select, float u0, float u1, float u2, SvmPath sp, float time)
{
    LightSample ls;
    ls.wi = make_float3(0.0f, 0.0f, 1.0f);
    ls.le = zero3();
    ls.pdf = 0.0f;
    ls.kind = K_LS_NONE;
    ls.no_shadow = false;
    ls.no_mis = false;
    ls.excl = 0u;
    ls.q = zero3();
    ls.nq = make_float3(0.0f, 0.0f, 1.0f);
    ls.eval_fac = 1.0f;
    ls.p_select = p_select;

    if (K_HAS(K_FEAT_ENV) && u0 < kp.env_select_prob) {
        if (K_HAS2(K_FEAT2_LIGHT_OPTS)) {
            if (sp.bounce > (kp.world_lamp >> K_LF_MAX_BOUNCES_SHIFT)) // Cycles' light_select_reached_max_bounces
                return ls;
            ls.no_shadow = (kp.world_lamp & K_LF_NO_SHADOW) != 0u;
            ls.excl = kp.world_lamp & K_EXCL_ALL;
        }
        float pdf = 0.0f;
        ls.wi = world_light_sample(sc, kp, p, make_float2(u1, u2), pdf);
        ls.pdf = pdf * kp.env_select_prob;
        ls.p_select = kp.env_select_prob;
        if (K_HAS2(K_FEAT2_WORLD)) {
            // Cycles evaluates the background for a light sample with
            // visibility NONE (PATH_RAY_EMISSION).
            sp.vis = K_LP_EMISSION;
            sp.ray_length = 3.4e38f;
            sp.dP = 0.0f;
        }
        ls.le = env_radiance(KG_ARGS, kp, ls.wi, sp, p, false);
        ls.kind = K_LS_ENV;
        return ls;
    }
    if (li == K_NO_LIGHT)
        return ls;
    KLight l = sc.lights[li];
    int type = K_FLOAT_AS_INT(l.p0.w);

    // Lights from the manifest, and emissive triangles with a graph or
    // texture, end at one shared graph evaluation below.
    Surface sq;
    KMaterial m;
    bool graph, lamp = false;
    float ray_length;
    if (K_HAS2(K_FEAT2_LIGHTS) && type != K_LIGHT_TRIANGLE && lamp_frame(l) != 0u) {
        uint fi = lamp_frame(l) - 1u;
        KInstance fr = sc.instances[fi];
        if (K_HAS2(K_FEAT2_LIGHT_OPTS) && sp.bounce > (fr.pad2 >> K_LF_MAX_BOUNCES_SHIFT)) // Cycles' light_select_reached_max_bounces
            return ls;
        float3 q, ng;
        ls = sample_lamp(l, fr.pad2, p, n, transmits, p_select, u1, u2, q, ng, ray_length);
        if (K_HAS2(K_FEAT2_LIGHT_OPTS)) {
            ls.no_shadow = (fr.pad2 & K_LF_NO_SHADOW) != 0u;
            ls.no_mis = (fr.pad2 & K_LF_NO_MIS) != 0u;
            ls.excl = fr.pad2 & K_EXCL_ALL;
        }
        if (fr.pad1 == K_NO_SVM || !(max3(ls.le) > 0.0f))
            return ls;
        sq = lamp_surface(fr.pad1, fi, q, ng);
        m = sc.materials[fr.pad1];
        graph = true;
        lamp = true;
    } else {
    if (K_HAS(K_FEAT_PUNCTUAL) && type == K_LIGHT_SUN) {
        ls.wi = l.e1.xyz;
        ls.le = l.emission.xyz;
        ls.pdf = p_select;
        ls.kind = K_LS_SUN;
        return ls;
    }
    if (K_HAS(K_FEAT_PUNCTUAL) && (type == K_LIGHT_POINT || type == K_LIGHT_SPOT)) {
        float3 d = l.p0.xyz - p;
        float dist2 = dot(d, d);
        if (!(dist2 > 0.0f))
            return ls;
        ls.wi = d / sqrt(dist2);
        float atten = 1.0f;
        if (type == K_LIGHT_SPOT) {
            float c = dot(-ls.wi, l.e1.xyz) - l.e1.w;
            atten = l.e2.x > 0.0f ? smoothstep01(c / l.e2.x) : (c > 0.0f ? 1.0f : 0.0f);
        }
        ls.le = l.emission.xyz * (atten / dist2);
        ls.pdf = p_select;
        ls.q = l.p0.xyz;
        ls.kind = K_LS_POINT;
        return ls;
    }

    // Emissive triangle, sampled uniformly by area.
    float3 tp0, te1, te2;
    float tarea = tri_light_at(sc, l, time, tp0, te1, te2);
    float b1, b2;
    float3 q;
    const bool by_angle = tri_solid_angle_sampled(p, tp0, te1, te2);
    float sa = 0.0f;
    if (by_angle) {
        // Cycles' triangle_light_sample: Arvo's "Stratified Sampling of Spherical Triangles".
        const float3 A = tri_safe_normalize(tp0 - p), B = tri_safe_normalize(tp0 + te1 - p),
                     C = tri_safe_normalize(tp0 + te2 - p);
        const float cos_a = dot(B, C), cos_b = dot(A, C), cos_c = dot(A, B);
        sa = 2.0f * atan2(fabs(dot(A, cross(B, C))), 1.0f + cos_a + cos_b + cos_c);
        if (!(sa > 0.0f))
            return ls;
        const float cos_alpha = kclamp(dot(tri_safe_normalize(cross(A, B)), tri_safe_normalize(cross(A, C))), -1.0f, 1.0f);
        const float sin_alpha = sqrt(max(1.0f - cos_alpha * cos_alpha, 0.0f));
        const float alpha = acos(cos_alpha);
        const float phi = u1 * sa - alpha;
        const float sin_phi = sin(phi), cos_phi = cos(phi);
        const float uu = cos_phi - cos_alpha;
        const float vv = sin_phi + sin_alpha * cos_c;
        const float num = (vv * cos_phi - uu * sin_phi) * cos_alpha - vv;
        const float den = (vv * sin_phi + uu * cos_phi) * sin_alpha;
        const float qq = den == 0.0f ? 1.0f : kclamp(num / den, -1.0f, 1.0f);
        const float3 U = tri_safe_normalize(C - cos_b * A);
        const float3 C_ = tri_safe_normalize(qq * A + sqrt(max(1.0f - qq * qq, 0.0f)) * U);
        const float z = kclamp(1.0f - u2 * (1.0f - dot(C_, B)), -1.0f, 1.0f);
        const float3 D = z * B + sqrt(max(1.0f - z * z, 0.0f)) * tri_safe_normalize(C_ - dot(C_, B) * B);
        // Where D meets the triangle (Moller-Trumbore): the point and its barycentrics.
        const float3 pv = cross(D, te2);
        const float det = dot(te1, pv);
        if (det == 0.0f)
            return ls;
        const float inv = 1.0f / det;
        const float3 tv = p - tp0;
        b1 = dot(tv, pv) * inv;
        const float3 qv = cross(tv, te1);
        b2 = dot(D, qv) * inv;
        const float t = dot(te2, qv) * inv;
        if (!(t > 0.0f) || b1 < -1e-4f || b2 < -1e-4f || b1 + b2 > 1.0f + 1e-4f)
            return ls;
        b1 = kclamp(b1, 0.0f, 1.0f);
        b2 = kclamp(b2, 0.0f, 1.0f - b1);
        q = p + D * t;
    } else {
        float s = sqrt(u1);
        b1 = s * (1.0f - u2);
        b2 = s * u2;
        q = tp0 + te1 * b1 + te2 * b2;
    }
    float3 d = q - p;
    float dist2 = dot(d, d);
    if (!(dist2 > 0.0f) || !tri_light_emits(l, te1, te2, -d))
        return ls;
    ls.wi = d / sqrt(dist2);
    ls.nq = normalize(cross(te1, te2));
    ls.q = q;
    ls.kind = K_LS_AREA;
    ls.pdf = by_angle ? p_select / sa : light_pdf(p_select, tarea, dist2, fabs(dot(ls.nq, ls.wi)));
    ls.le = l.emission.xyz;
    uint inst = uint(K_FLOAT_AS_INT(l.e1.w));
    uint prim = uint(K_FLOAT_AS_INT(l.e2.w)) & K_TRI_LIGHT_PRIM;
    KInstance in = sc.instances[inst];
    ls.excl = K_HAS2(K_FEAT2_LIGHT_OPTS) ? in.pad2 & K_EXCL_ALL : 0u; // Cycles: the emitter's visibility_flag from its object
    KMesh mesh = sc.meshes[in.mesh];
    m = sc.materials[sc.tri_material[mesh.first_triangle + prim]];
    bool textured = (K_HAS(K_FEAT_TEX_EMISSION) && m.tex_emission != K_NO_TEXTURE) ||
                    (K_HAS(K_FEAT_ALPHA) && (m.flags & (K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) != 0u);
    graph = K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM_LIGHT) != 0u;
    if (!graph && !(textured && (mesh.flags & K_MESH_HAS_UVS) != 0u))
        return ls;
    Hit h;
    h.t = 0.0f;
    h.instance = inst;
    h.prim = prim;
    h.u = b1;
    h.v = b2;
    h.time = time;
    sq = surface_from_hit(sc, h, p, ls.wi);
    ray_length = sqrt(dist2);
    }
    SvmNormals svn;
    SvmClosureOut co = svm_closure_out_none();
    if (graph) {
        ClosureList L;
        L.n = 0u;
        sp.vis = K_LP_EMISSION; // Cycles: visibility NONE, so every "Is X" output is 0
        sp.ray_length = ray_length;
        sp.dP = 0.0f;
        // Inlined: emissive graphs are sampled at every vertex (as a call,
        // nodes_context and nodes_textures ran 8% slower).
        m = material_eval(KG_ARGS, kp.cam, sq, -ls.wi, sp, svn, co, L, false, 0u);
    }
    if (lamp) {
        ls.le *= material_is_closure_tree(m) ? material_emission(sc, m, sq.uv) * co.pw + co.emission
                                             : material_emission(sc, m, sq.uv);
        return ls;
    }
    float a = material_alpha(sc, m, sq.uv);
    if (material_is_closure_tree(m))
        ls.le = material_emission(sc, m, sq.uv) * (a * co.pw) + co.emission;
    else
        ls.le = material_emission(sc, m, sq.uv) * a;
    return ls;
}

// Fraction of light that reaches `o + dir * tmax` from `o`: 0 if opaque
// geometry is in the way, otherwise the product of 1 - alpha over the
// transparent surfaces crossed (at most `budget` of them). Without alpha
// geometry in the scene this is one any-hit query.
K_INLINE float3 shadow_transmittance(KG_PARAMS, Camera cam, float3 o, float3 dir, float tmax, uint budget, bool has_alpha,
                                     RaySelf self)
{
    if (intersect_any(KG_ARGS, o, dir, tmax, has_alpha ? K_MASK_SHADOW_OPAQUE : K_MASK_SHADOW_ALL, self))
        return zero3();
    if (!has_alpha)
        return one3();
    float3 T = one3();
    for (uint i = 0u;; i++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, dir, tmax, K_MASK_SHADOW_ALPHA, h, self))
            return T;
        if (i >= budget)
            return zero3();
        Surface s = surface_from_hit(sc, h, o, dir);
        T *= material_transmittance_at(KG_ARGS, cam, s, -dir, svm_path_shadow(h.t));
        if (!(max3(T) > 0.0f))
            return zero3();
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            return T;
    }
}

// Shadow ray for a light sample from surface point s. The origin is offset
// to the side of the surface the light is on. For triangle lights the
// sample point is offset too and the ray aims between the two offset points
// (Pharr et al., PBRT 4 ch. 6.8.6): aiming along wi from an offset origin
// instead makes grazing rays strike the emitter's own plane short of the
// sample. Returns false if there is no ray to trace.
//
// Cycles' shadow_ray_smooth_surface_offset (kernel/light/sample.h): the lift
// of a smooth-shaded triangle's curved surface (its vertex normals) over its
// flat one at the hit, in world space, for the shadow terminator offset.
K_INLINE float3 smooth_surface_offset(KernelScene sc, Surface s, float3 Ng)
{
    KInstance inst = instance_at(sc, s.instance, s.time);
    KMesh mesh = sc.meshes[inst.mesh];
    uint t = mesh.first_triangle + s.prim;
    uint i0 = mesh.first_vertex + sc.indices[t * 3u + 0u];
    uint i1 = mesh.first_vertex + sc.indices[t * 3u + 1u];
    uint i2 = mesh.first_vertex + sc.indices[t * 3u + 2u];
    const MeshTime mt = mesh_time(sc, mesh, inst.mesh, s.time);
    float3 V0 = vertex_at(sc, mt, i0), V1 = vertex_at(sc, mt, i1), V2 = vertex_at(sc, mt, i2);
    float3 N0 = normal_at(sc, mt, i0), N1 = normal_at(sc, mt, i1), N2 = normal_at(sc, mt, i2);
    // Cycles' u, v, w: the weights of vertices 0, 1, 2.
    float u = 1.0f - s.bu - s.bv, v = s.bu, w = s.bv;
    float3 P = V0 * u + V1 * v + V2 * w;
    float3 n = xform_vector(inst, N0 * u + N1 * v + N2 * w); // object_dir_transform
    float a = dot(N2 - N0, V0 - V2);
    float b = dot(N2 - N1, V1 - V2);
    float c = dot(N1 - N0, V1 - V0);
    float h = a * u * (u - 1.0f) + (a + b + c) * u * v + b * v * (v - 1.0f);
    if (dot(n, Ng) > 0.0f) {
        float h0 = max(max(dot(V1 - V0, N0), dot(V2 - V0, N0)), 0.0f);
        float h1 = max(max(dot(V0 - V1, N1), dot(V2 - V1, N1)), 0.0f);
        float h2 = max(max(dot(V0 - V2, N2), dot(V1 - V2, N2)), 0.0f);
        h0 = max(dot(V0 - P, N0) + h0, 0.0f);
        h1 = max(dot(V1 - P, N1) + h1, 0.0f);
        h2 = max(dot(V2 - P, N2) + h2, 0.0f);
        h = max(min(min(h0, h1), h2), h * 0.5f);
    } else {
        float h0 = max(max(dot(V0 - V1, N0), dot(V0 - V2, N0)), 0.0f);
        float h1 = max(max(dot(V1 - V0, N1), dot(V1 - V2, N1)), 0.0f);
        float h2 = max(max(dot(V2 - V0, N2), dot(V2 - V1, N2)), 0.0f);
        h0 = max(dot(P - V0, N0) + h0, 0.0f);
        h1 = max(dot(P - V1, N1) + h1, 0.0f);
        h2 = max(dot(P - V2, N2) + h2, 0.0f);
        h = min(-min(min(h0, h1), h2), h * 0.5f);
    }
    return n * h;
}

// skip_self: the ray ignores the surface's own triangle (Cycles' shadow_ray_offset
// clears it when the light is below the triangle's plane: the ray is meant to hit it).
K_INLINE bool light_shadow_ray(KernelScene sc, Surface s, LightSample ls, K_OUT(float3) o, K_OUT(float3) dir,
                               K_OUT(float) tmax, K_OUT(bool) skip_self)
{
    o = offset_surface(s, dot(ls.wi, s.ng) >= 0.0f ? s.ng : -s.ng);
    skip_self = true;
    // Cycles' shadow_ray_offset: shadow terminator geometry offset, for
    // smooth-shaded triangles near the terminator (flat ones lift by 0).
    if (K_HAS2(K_FEAT2_TERMINATOR) && !s.curve) {
        KInstance inst = instance_at(sc, s.instance, s.time);
        const float cutoff = K_INT_AS_FLOAT(int(inst.pad1));
        if (cutoff > 0.0f && (sc.meshes[inst.mesh].flags & K_MESH_HAS_NORMALS) != 0u) {
            float NL = dot(s.ns, ls.wi);
            const bool transmit = NL < 0.0f;
            NL = fabs(NL);
            // Cycles' sd->Ng and sd->N face the incoming ray, as Surface's ng and ns.
            const float3 Ng = transmit ? -s.ng : s.ng;
            const float NgL = dot(Ng, ls.wi);
            const float amount = NL < cutoff ? kclamp(2.0f - (NgL + NL) / cutoff, 0.0f, 1.0f)
                                             : kclamp(1.0f - NgL / cutoff, 0.0f, 1.0f);
            if (amount > 0.0f) {
                o = o + smooth_surface_offset(sc, s, Ng) * amount;
                skip_self = NgL > 0.0f;
            }
        }
    }
    if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN || ls.kind == K_LS_DISTANT) {
        dir = ls.wi;
        tmax = K_RAY_INF;
        return true;
    }
    float3 target = ls.q;
    if (ls.kind == K_LS_AREA) {
        float3 side = dot(ls.nq, s.p - ls.q) > 0.0f ? ls.nq : -ls.nq;
        target = offset_ray(ls.q, side);
    }
    float3 d = target - o;
    float len = length(d);
    if (!(len > 0.0f))
        return false;
    dir = d / len;
    tmax = len;
    return true;
}

// ---------------------------------------------------------------- path stages
//
// One path is advanced in stages so that the single-kernel integrator
// (render_sample) and the wavefront integrator (kernel/wavefront.h) run
// the same code: path_init, then per vertex: trace the ray, path_shade,
// trace the shadow ray it asks for, path_add_shadow. The random number
// stream does not depend on how the stages are scheduled.

#define K_PATH_PREV_DELTA 1u // camera ray or singular lobe: no MIS on emission
#define K_PATH_FEATURES 2u   // still writing denoising features (kernel/passes.h)
#define K_PATH_DATA_DONE 4u  // data passes written for this path
#define K_PATH_SSS_EXIT 8u   // the next vertex is a subsurface exit, already found
#define K_PATH_MIS_TRANSMITS 16u // the BSDF at mis_origin has a transmission lobe (light tree pdf)
#define K_PATH_SSS_WALK 32u  // in a subsurface walk: ro/rd/throughput are the walk's (SssWalk)
#define K_PATH_DIFFUSE_RAY 64u // the ray left its last vertex by a diffuse lobe (caustics toggles)
#define K_PATH_DIFFUSE_ANCESTOR 128u // a diffuse bounce happened earlier (Christensen-Burley falls back to diffuse)
#define K_PATH_SOBOL_FIRST 512u // sample 0 under Blue-Noise First: its own sequence (path_sobol_seed); the
                                 // wavefront keeps 8 flag bits and sets this again on reload
#define K_PATH_VOL_DONE 256u // the media up to the next hit are done (a homogeneous segment's direct light went out
                             // as this vertex's shadow ray); the wavefront keeps it in vol.w
#define K_PATH_TRANSPARENT_BG 1024u // Cycles' PATH_RAY_TRANSPARENT_BACKGROUND: only transparency (and
                                    // Transparent Glass) crossed since the camera: the film's alpha
#define K_PATH_CATCHER_HIT 2048u  // Cycles' PATH_RAY_SHADOW_CATCHER_HIT: the path split at a shadow catcher
#define K_PATH_CATCHER_PASS 4096u // Cycles' PATH_RAY_SHADOW_CATCHER_PASS: the split copy, which sees only catchers
#define K_PATH_SPECTRAL 8192u     // Cycles' PATH_RAY_SPECTRAL: a dispersive glass made the path one wavelength
#define K_PATH_SCATTERED 16384u // K_FEAT2_LINKING: path_shade just scattered (render_sample's shadow-linking pass)
#define K_PATH_CATCHER_STOP 32768u // a shadow catcher ahead: path_shade stops after the media up to it
#define K_PATH_LAMP_SHIFT 16u // bits 16-31: 1 + the light (K_FEAT2_LIGHTS) the ray just went through

struct PathState {
    float3 ro;
    float3 rd;
    float3 throughput;
    float3 radiance;
    float3 mis_origin; // last scattering vertex (pass-throughs keep it)
    uint mis_n;        // its normal (oct_pack), for the light tree's pdf
    float prev_pdf;    // solid-angle pdf of the BSDF sample that made rd
    float3 feat_tp;    // denoising feature throughput (passes only)
    float feat_d;      // Denoising Depth: distance from mis_origin to the last pass-through surface
    Rng rng;
    uint sobol; // Sobol sequence index (kernel/sample_pattern.h); the wavefront recomputes it
    uint bounce;
    uint transparent;
    uint flags; // K_PATH_*
    // Volumes (kernel/volume.h): the media the ray is in, volume scatter
    // events and volume-only boundaries crossed.
    uint vs0;
    uint vs1;
    uint vs2;
    uint vbounce;
    uint vbounds;
    float min_ray_pdf; // smallest BSDF or phase pdf so far (Filter Glossy, Bevel); K_FLT_BIG at first
    // Node inputs (M5 step 6; kept by the wavefront only with K_FEAT2_CTX):
    uint depths; // K_FEAT2_LIGHT_PATH: diffuse | glossy << 8 | transmission << 16 | portal << 24 bounces
    uint lp;     // K_FEAT2_LIGHT_PATH: K_LP_* type of the current ray
    float dP;    // K_FEAT2_DIFF: compact ray differentials (Cycles' ray.dP, ray.dD)
    float dD;
    float tofs;  // K_FEAT2_LIGHT_PATH: distance from Cycles' ray origin to ro. Cycles goes on through
                 // transparent and volume-only surfaces by raising tmin, so Ray Length counts from
                 // the last real bounce
    RaySelf self; // the surface rd leaves (curves: the curve it ignores)
    uint link;    // K_FEAT2_LINKING: the receiver light set of the last scattering vertex (Cycles'
                  // mis_ray_object); 0 for camera rays, as the world's
    // Extended passes (K_FEAT2_PASSES; Cycles' path pass state): the film pixel, the pass the
    // first bounce sent the path to (K_PP_SURFACE or K_PP_VOLUME, PATH_RAY_*_PASS) and its
    // diffuse and glossy shares (pass_diffuse_weight, pass_glossy_weight; transmission the rest).
    uint pixel;
    uint pflags;
    float3 pdw;
    float3 pgw;
};

#define K_PP_SURFACE 1u // Cycles' PATH_RAY_SURFACE_PASS
#define K_PP_VOLUME 2u  // PATH_RAY_VOLUME_PASS
#define K_PP_DIRECT 4u  // ShadowRay: from the first scattering vertex (Direct passes)
#define K_PP_AO 8u      // ShadowRay: the AO pass's ray (PATH_RAY_SHADOW_FOR_AO); pdw: the pass value
#define K_PP_NONE 16u   // ShadowRay: no light passes (a path split at a shadow catcher)
#define K_PP_SAMPLE0 32u      // PathState: the pixel's sample 0 (Cycles overwrites some data passes then)
#define K_PP_SINGLE_DONE 64u  // PathState: Cycles' PATH_RAY_SINGLE_PASS_DONE
#define K_PP_LG_SHIFT 8u      // ShadowRay::pkind: 1 + its light's light group from here (0: none)
// PathState::pflags, never in ShadowRay::pkind: Cycles' path mnee flags (K_FEAT2_MNEE).
#define K_PP_MNEE_VALID (1u << 29u)  // PATH_MNEE_VALID: a manifold walk ran, Filter Glossy is off
#define K_PP_MNEE_RECV (1u << 30u)   // PATH_MNEE_RECEIVER_ANCESTOR
#define K_PP_MNEE_CULL (1u << 31u)   // PATH_MNEE_CULL_LIGHT_CONNECTION: no caustic lights on this ray
#define K_PP_KIND_MASK 0xFFu

#include "mnee.h"
#define K_NO_LGROUP 0xFFFFFFFFu

// A next-event shadow ray and what it adds to the path if unblocked.
struct ShadowRay {
    float3 o;
    float3 dir;
    float tmax;
    float3 contrib; // zero: no shadow ray
    uint budget;    // transparent surfaces it may cross
    uint vs0;       // volume stack at the origin
    uint vs1;
    uint vs2;
    uint seed;      // ratio tracking's random numbers
    uint indirect;  // 1: from a vertex after the first (Clamp Indirect applies)
    RaySelf self;   // the surface it leaves
    uint catcher;   // from a shadow catcher's split copy: only catchers block it (K_FEAT2_CATCHER)
    uint link;      // 1 + the instance of a shadow-linked emitter: only its blockers block it (K_FEAT2_LINKING)
    uint pkind;     // K_FEAT2_PASSES: K_PP_* of what it adds; pdw, pgw as PathState's
    float3 pdw;
    float3 pgw;
};

#define K_FLT_BIG 3.4e38f

// Extended passes (kernel/passes.h; Cycles' kernel/film/write.h): the thread that renders a
// pixel owns its film slots in the single render kernel, so these add without atomics.
// Cycles' intersect_closest MNEE path culling, for a ray leaving instance inst (K_NO_LIGHT:
// none, a volume scatter): it culls caustic lights when it leaves a caster after the path met
// a receiver.
K_INLINE void mnee_ray_flags(KernelScene sc, KernelParams kp, K_OUT(PathState) ps, uint inst)
{
    if (!K_HAS2(K_FEAT2_MNEE) || kp.use_caustics == 0u)
        return;
    uint vis = inst == K_NO_LIGHT ? 0u : sc.instances[inst].pad2;
    bool anc = (ps.pflags & K_PP_MNEE_RECV) != 0u;
    ps.pflags &= ~K_PP_MNEE_CULL;
    if ((vis & K_VIS_CAUSTIC_CASTER) != 0u && anc)
        ps.pflags |= K_PP_MNEE_CULL;
    if ((vis & K_VIS_CAUSTIC_RECEIVER) != 0u)
        ps.pflags |= K_PP_MNEE_RECV;
}

// The light of a light sample is a caustic light (Light / World > Shadow Caustics).
K_INLINE bool mnee_caustic_light(KernelScene sc, KernelParams kp, LightSample ls, uint light)
{
    if (ls.kind == K_LS_ENV)
        return (kp.world_lamp & K_LF_CAUSTICS) != 0u;
    if (ls.kind == K_LS_AREA || light == K_NO_LIGHT) // emissive triangles: never (Cycles)
        return false;
    uint fr = lamp_frame(sc.lights[light]);
    return fr != 0u && (sc.instances[fr - 1u].pad2 & K_LF_CAUSTICS) != 0u;
}

K_INLINE bool film_on(KernelParams kp, KG_PARAMS)
{
    return K_HAS2(K_FEAT2_PASSES) && sc.film != nullptr && kp.pass_stride > K_PASS_SLOTS;
}

K_INLINE void film_add_slot(KernelParams kp, KG_PARAMS, uint pixel, uint slot, float4 v)
{
    if (slot == K_FP_UNUSED)
        return;
    K_GLOBAL float4* p = sc.film + size_t(pixel) * kp.pass_stride + slot;
    *p = *p + v;
}

K_INLINE void film_add(KernelParams kp, KG_PARAMS, uint pixel, uint pass, float3 v)
{
    film_add_slot(kp, KG_ARGS, pixel, kp.fpass[pass], make_float4(v.x, v.y, v.z, 0.0f));
}

// The light group of an emitter instance (KernelScene::inst_pass), K_NO_LGROUP for none.
K_INLINE uint film_inst_lgroup(KG_PARAMS, uint inst)
{
    return inst == K_NO_LIGHT ? K_NO_LGROUP : uint(K_FLOAT_AS_INT(sc.inst_pass[inst].w));
}

// Cycles' light group pass (Combined_<name>).
K_INLINE void film_lgroup(KernelParams kp, KG_PARAMS, uint pixel, uint lg, float3 c)
{
    if (lg < kp.lgroup_count)
        film_add_slot(kp, KG_ARGS, pixel, kp.lgroup_first + lg, make_float4(c.x, c.y, c.z, 0.0f));
}

// Cycles' film_write_emission_or_background_pass: light the path met (surface or volume
// emission, a light, the background). Directly visible: `seen` (Emission or Environment);
// after the first bounce, its pass by the first bounce's kind, Direct when this is the
// second vertex. A shadow catcher's split copy writes nothing here (its Shadow Catcher pass
// is the fixed slots'), the path split at one no light passes.
K_INLINE void film_light(KernelParams kp, KG_PARAMS, PathState ps, float3 c, uint seen, uint lg)
{
    if (!film_on(kp, KG_ARGS) || (ps.flags & K_PATH_CATCHER_PASS) != 0u)
        return;
    if ((ps.flags & K_PATH_CATCHER_HIT) == 0u)
        film_lgroup(kp, KG_ARGS, ps.pixel, lg, c);
    if ((ps.pflags & (K_PP_SURFACE | K_PP_VOLUME)) == 0u) {
        film_add(kp, KG_ARGS, ps.pixel, seen, c);
        return;
    }
    if ((ps.flags & K_PATH_CATCHER_HIT) != 0u)
        return;
    const bool direct = ps.bounce == 1u;
    if ((ps.pflags & K_PP_SURFACE) != 0u) {
        film_add(kp, KG_ARGS, ps.pixel, direct ? K_FP_GLOSS_DIR : K_FP_GLOSS_IND, ps.pgw * c);
        film_add(kp, KG_ARGS, ps.pixel, direct ? K_FP_TRANS_DIR : K_FP_TRANS_IND, (one3() - ps.pdw - ps.pgw) * c);
        film_add(kp, KG_ARGS, ps.pixel, direct ? K_FP_DIFF_DIR : K_FP_DIFF_IND, ps.pdw * c);
    } else {
        film_add(kp, KG_ARGS, ps.pixel, direct ? K_FP_VOL_DIR : K_FP_VOL_IND, c);
    }
}

// Cycles' film_write_direct_light, for a shadow ray's contribution c (and the AO pass).
K_INLINE void film_shadow(KernelParams kp, KG_PARAMS, uint pixel, ShadowRay r, float3 T, float3 c)
{
    if (!film_on(kp, KG_ARGS) || (r.pkind & K_PP_NONE) != 0u)
        return;
    if ((r.pkind & K_PP_AO) != 0u) {
        film_add(kp, KG_ARGS, pixel, K_FP_AO, r.pdw * T);
        return;
    }
    film_lgroup(kp, KG_ARGS, pixel, (r.pkind >> K_PP_LG_SHIFT) - 1u, c);
    const bool direct = (r.pkind & K_PP_DIRECT) != 0u;
    if ((r.pkind & K_PP_SURFACE) != 0u) {
        film_add(kp, KG_ARGS, pixel, direct ? K_FP_GLOSS_DIR : K_FP_GLOSS_IND, r.pgw * c);
        film_add(kp, KG_ARGS, pixel, direct ? K_FP_TRANS_DIR : K_FP_TRANS_IND, (one3() - r.pdw - r.pgw) * c);
        film_add(kp, KG_ARGS, pixel, direct ? K_FP_DIFF_DIR : K_FP_DIFF_IND, r.pdw * c);
    } else if ((r.pkind & K_PP_VOLUME) != 0u) {
        film_add(kp, KG_ARGS, pixel, direct ? K_FP_VOL_DIR : K_FP_VOL_IND, c);
    }
}

// The pass state of a shadow ray from a vertex of path ps (Cycles' shade_surface /
// shade_volume shadow_flag): the path's first-bounce kind once it has one, else this
// vertex's own (`kind`, with the light sample's diffuse and glossy shares).
K_INLINE void film_shadow_kind(PathState ps, K_OUT(ShadowRay) sh, uint kind, float3 dw, float3 gw, bool direct,
                               uint lg)
{
    if (!K_HAS2(K_FEAT2_PASSES))
        return;
    if ((ps.pflags & (K_PP_SURFACE | K_PP_VOLUME)) != 0u) {
        sh.pkind = ps.pflags & K_PP_KIND_MASK;
        sh.pdw = ps.pdw;
        sh.pgw = ps.pgw;
    } else {
        sh.pkind = kind;
        sh.pdw = dw;
        sh.pgw = gw;
    }
    if (direct)
        sh.pkind |= K_PP_DIRECT;
    sh.pkind |= (lg + 1u) << K_PP_LG_SHIFT; // K_NO_LGROUP: 0
    if ((ps.flags & (K_PATH_CATCHER_HIT | K_PATH_CATCHER_PASS)) != 0u)
        sh.pkind |= K_PP_NONE;
}

K_INLINE void film_set(KernelParams kp, KG_PARAMS, uint pixel, uint pass, float4 v)
{
    uint slot = kp.fpass[pass];
    if (slot != K_FP_UNUSED)
        sc.film[size_t(pixel) * kp.pass_stride + slot] = v;
}

// Whether the data passes are written at this vertex (Cycles' film_write_data_passes): paths
// that crossed only transparency, not a shadow catcher's split copy.
K_INLINE bool film_data_on(KernelParams kp, KG_PARAMS, PathState ps)
{
    return film_on(kp, KG_ARGS) && (ps.flags & (K_PATH_TRANSPARENT_BG | K_PATH_CATCHER_PASS)) == K_PATH_TRANSPARENT_BG;
}

// Where the shader's AOV Output nodes write (SvmPath::aov): Cycles' svm_node_aov_check, the
// camera path until a surface is opaque enough for the data passes.
K_INLINE uint film_aov(KernelParams kp, KG_PARAMS, PathState ps)
{
    if (!K_HAS2(K_FEAT2_PASSES) || kp.aov_count == 0u || (ps.flags & K_PATH_TRANSPARENT_BG) == 0u ||
        (ps.pflags & K_PP_SINGLE_DONE) != 0u || !film_on(kp, KG_ARGS))
        return K_SVM_NO_AOV;
    return ps.pixel * kp.pass_stride + kp.aov_first;
}

// Cycles' film_write_data_passes_background: the sample-0 passes cleared.
K_INLINE void film_data_background(KernelParams kp, KG_PARAMS, PathState ps)
{
    if (!film_data_on(kp, KG_ARGS, ps) || (ps.pflags & (K_PP_SAMPLE0 | K_PP_SINGLE_DONE)) != K_PP_SAMPLE0)
        return;
    film_set(kp, KG_ARGS, ps.pixel, K_FP_OBJECT_ID, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    film_set(kp, KG_ARGS, ps.pixel, K_FP_MATERIAL_ID, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
}

// Cycles' camera_z_depth: camera-space z, the distance for a panorama.
K_INLINE float camera_z_depth(Camera cam, float3 p)
{
    return camera_pano_type(cam) != K_PANO_NONE ? length(p - cam.origin.xyz) : dot(p - cam.origin.xyz, normalize(cam.forward.xyz));
}

// Denoising Depth (Cycles' denoising_depth_compute and film_write_denoising_features_background),
// written once per line of the path rather than per surface: `t` is the distance along the
// line from mis_origin (the camera's near-clip point at bounce 0) to where the features stop;
// `miss`: the ray left the scene. With Follow Reflections the depth is the ray length (from the
// camera, near clip included, at bounce 0), else the camera z-depth of the first line only.
K_INLINE void film_denoise_depth(KernelParams kp, KG_PARAMS, PathState ps, float t, bool miss)
{
    const uint slot = kp.fpass[K_FP_DN_RD];
    if (slot == K_FP_UNUSED || (ps.flags & (K_PATH_FEATURES | K_PATH_CATCHER_PASS)) != K_PATH_FEATURES)
        return;
    const bool follow = (kp.passes & K_PASS_DN_NO_FOLLOW) == 0u;
    if (ps.bounce > 0u && !follow)
        return;
    const Camera cam = kp.cam;
    const bool persp = camera_pano_type(cam) == K_PANO_NONE && !camera_is_ortho(cam);
    const float cosv = dot(ps.rd, normalize(cam.forward.xyz));
    const float zn = cam.pano_sensor.z, zf = cam.pano_sensor.w;
    float d = 0.0f;
    if (ps.bounce > 0u) {
        d = t; // a miss after a bounce adds only the pass-throughs before it, as Cycles
    } else if (miss) {
        if (!(zf > 0.0f))
            return;
        d = follow && persp && cosv > 0.0f ? zf / cosv : zf;
    } else if (t > 0.0f) {
        if (follow)
            d = t + (zn > 0.0f ? (persp && cosv > 0.0f ? zn / cosv : zn) : 0.0f);
        else
            d = camera_z_depth(cam, ps.mis_origin + ps.rd * t);
    }
    if (!(d > 0.0f))
        return;
    film_add_slot(kp, KG_ARGS, ps.pixel, slot, make_float4(0.0f, d * avg3(ps.feat_tp), 0.0f, 0.0f));
}

// Cycles' primitive_uv: the render UV map, z 1; 0 without one.
K_INLINE float3 film_uv(KernelScene sc, Surface s)
{
    uint d = svm_find_attr(sc, s, K_ATTR_UV);
    if (d != K_ATTR_NONE) {
        float4 a = svm_attr_value(sc, s, d);
        return make_float3(a.x, a.y, 1.0f);
    }
    if ((sc.meshes[sc.instances[s.instance].mesh].flags & K_MESH_HAS_UVS) != 0u)
        return make_float3(s.uv.x, 1.0f - s.uv.y, 1.0f);
    return zero3();
}

// A world position in raster pixels of camera c as Cycles' camera_motion_vector (y up, the
// frame's full size): perspective and orthographic through the view plane, panoramas through
// their mapping.
K_INLINE float2 film_raster(KernelParams kp, Camera c, float3 P)
{
    const float W = float(kp.full_width != 0u ? kp.full_width : kp.width);
    const float H = float(kp.full_height != 0u ? kp.full_height : kp.height);
    const float3 d = P - c.origin.xyz;
    if (camera_pano_type(c) == K_PANO_NONE) {
        const float3 R = c.right.xyz, U = c.up.xyz;
        float a = dot(d, R) / dot(R, R), b = dot(d, U) / dot(U, U);
        if (!camera_is_ortho(c)) {
            const float z = dot(d, c.forward.xyz);
            a /= z;
            b /= z;
        }
        return make_float2((a - c.window.x) / (c.window.y - c.window.x) * W,
                           (b - c.window.z) / (c.window.w - c.window.z) * H);
    }
    const float2 uv = direction_to_panorama(c, camera_world_to_pano(c, normalize(d)));
    return make_float2(uv.x * W, uv.y * H);
}

// Cycles' primitive_motion_vector: the shading point at the frame before and after (its
// mesh's positions then, else the point itself, through the instance's object_motion_pass) in
// the camera then, as raster offsets (pre - centre, centre - post).
K_INLINE float4 film_motion_vector(KernelParams kp, KernelScene sc, Surface s)
{
    const uint mi = sc.instances[s.instance].mesh;
    const KMesh m = sc.meshes[mi];
    float3 pre = s.p, post = s.p;
    if ((m.flags & K_MESH_MOTION_PASS) != 0u && (m.flags & (K_MESH_CURVES | K_MESH_POINTS)) == 0u) {
        const uint first = sc.mesh_motion[mi * 4u], nv = sc.mesh_motion[mi * 4u + 2u];
        const uint tri = m.first_triangle + s.prim;
        const float w = 1.0f - s.bu - s.bv;
        const uint i0 = sc.indices[tri * 3u], i1 = sc.indices[tri * 3u + 1u], i2 = sc.indices[tri * 3u + 2u];
        pre = sc.motion_verts[first + i0].xyz * w + sc.motion_verts[first + i1].xyz * s.bu +
              sc.motion_verts[first + i2].xyz * s.bv;
        const uint last = first + 2u * nv;
        post = sc.motion_verts[last + i0].xyz * w + sc.motion_verts[last + i1].xyz * s.bu +
               sc.motion_verts[last + i2].xyz * s.bv;
    }
    const K_GLOBAL float4* t = sc.motion_pass + size_t(s.instance) * 6u;
    pre = make_float3(dot(t[0].xyz, pre) + t[0].w, dot(t[1].xyz, pre) + t[1].w, dot(t[2].xyz, pre) + t[2].w);
    post = make_float3(dot(t[3].xyz, post) + t[3].w, dot(t[4].xyz, post) + t[4].w, dot(t[5].xyz, post) + t[5].w);
    const float2 rc = film_raster(kp, kp.cam, s.p);
    const float2 r0 = film_raster(kp, camera_at_time(kp.cam, 0.0f, sc.cam_motion), pre);
    const float2 r1 = film_raster(kp, camera_at_time(kp.cam, 1.0f, sc.cam_motion), post);
    return make_float4(r0.x - rc.x, r0.y - rc.y, rc.x - r1.x, rc.y - r1.y);
}

// The first part of Cycles' film_write_data_passes, at every surface the path meets while it
// crossed only transparency: Object and Material Index overwritten at sample 0, then UV (the
// first surface at least pass_alpha_threshold opaque; alpha: Cycles' average surface alpha).
K_INLINE void film_data_single(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, Surface s, float alpha)
{
    if (!film_data_on(kp, KG_ARGS, ps) || (ps.pflags & K_PP_SINGLE_DONE) != 0u)
        return;
    if ((ps.pflags & K_PP_SAMPLE0) != 0u) {
        float4 ip = sc.inst_pass[s.instance];
        film_set(kp, KG_ARGS, ps.pixel, K_FP_OBJECT_ID, make_float4(ip.x, 0.0f, 0.0f, 0.0f));
        film_set(kp, KG_ARGS, ps.pixel, K_FP_MATERIAL_ID, make_float4(sc.mat_pass[s.material].x, 0.0f, 0.0f, 0.0f));
    }
    if (alpha >= 1.0f || kp.pass_alpha_threshold == 0.0f || alpha >= kp.pass_alpha_threshold) {
        if (kp.fpass[K_FP_UV] != K_FP_UNUSED)
            film_add(kp, KG_ARGS, ps.pixel, K_FP_UV, film_uv(sc, s));
        // Vector (Cycles' PASS_MOTION; the host sets it only with the motion pass data).
        if (kp.fpass[K_FP_MOTION] != K_FP_UNUSED) {
            film_add_slot(kp, KG_ARGS, ps.pixel, kp.fpass[K_FP_MOTION], film_motion_vector(kp, sc, s));
            film_add(kp, KG_ARGS, ps.pixel, K_FP_MOTION_WEIGHT, make_float3(1.0f, 0.0f, 0.0f));
        }
        ps.pflags |= K_PP_SINGLE_DONE;
    }
}

// Cycles' film_write_cryptomatte_slots: `depth` (id, weight) pairs, two per float4 slot. An
// id not yet in a slot takes the first empty one, or adds to the last.
K_INLINE void film_crypto(KernelParams kp, KG_PARAMS, uint pixel, uint first, float id, float w)
{
    if (id == 0.0f) // Cycles' ID_NONE (its hashes never give it)
        return;
    K_GLOBAL float* p = (K_GLOBAL float*)(sc.film + size_t(pixel) * kp.pass_stride + first);
    const uint n = kp.crypto_depth * 2u;
    for (uint k = 0u; k < n; k++) {
        if (p[k * 2u] == 0.0f) {
            p[k * 2u] = id;
            p[k * 2u + 1u] = w;
            return;
        }
        if (p[k * 2u] == id || k == n - 1u) {
            p[k * 2u + 1u] += w;
            return;
        }
    }
}

// The rest of Cycles' film_write_data_passes, where the path does not pass through (its
// alpha's pass-through probability makes these Cycles' values in expectation): Cryptomatte,
// the colour passes and Mist. `alpha`: what of the surface's alpha the throughput lacks (closure
// trees' 1 - transparency; Principled alpha is in the pass-through probability).
K_INLINE void film_data_scatter(KernelParams kp, KG_PARAMS, PathState ps, Surface s, Bsdf b,
                                K_THREAD_REF(ClosureList) L, float3 wi, float alpha)
{
    if (!film_data_on(kp, KG_ARGS, ps))
        return;
    if (kp.crypto_types != 0u) {
        float w = avg3(ps.throughput) * alpha;
        if (w > 0.0f) {
            float4 ip = sc.inst_pass[s.instance];
            uint first = kp.crypto_first;
            if ((kp.crypto_types & K_CRYPTO_OBJECT) != 0u) {
                film_crypto(kp, KG_ARGS, ps.pixel, first, ip.y, w);
                first += kp.crypto_depth;
            }
            if ((kp.crypto_types & K_CRYPTO_MATERIAL) != 0u) {
                film_crypto(kp, KG_ARGS, ps.pixel, first, sc.mat_pass[s.material].y, w);
                first += kp.crypto_depth;
            }
            if ((kp.crypto_types & K_CRYPTO_ASSET) != 0u)
                film_crypto(kp, KG_ARGS, ps.pixel, first, ip.z, w);
        }
    }
    if (kp.fpass[K_FP_DIFF_COL] != K_FP_UNUSED || kp.fpass[K_FP_GLOSS_COL] != K_FP_UNUSED ||
        kp.fpass[K_FP_TRANS_COL] != K_FP_UNUSED) {
        float3 d, g, t;
        bsdf_pass_colors(b, L, wi, d, g, t);
        film_add(kp, KG_ARGS, ps.pixel, K_FP_DIFF_COL, d * ps.throughput);
        film_add(kp, KG_ARGS, ps.pixel, K_FP_GLOSS_COL, g * ps.throughput);
        film_add(kp, KG_ARGS, ps.pixel, K_FP_TRANS_COL, t * ps.throughput);
    }
    if (kp.fpass[K_FP_MIST] != K_FP_UNUSED) {
        float3 c = kp.cam.origin.xyz;
        float depth = camera_is_ortho(kp.cam) ? fabs(dot(s.p - c, normalize(kp.cam.forward.xyz))) : length(s.p - c);
        float mist = saturatef((depth - kp.mist_start) * kp.mist_inv_depth);
        if (kp.mist_falloff == 2.0f)
            mist = mist * mist;
        else if (kp.mist_falloff == 0.5f)
            mist = sqrt(mist);
        else if (kp.mist_falloff != 1.0f)
            mist = pow(mist, kp.mist_falloff);
        float v = (1.0f - mist) * avg3(ps.throughput) * alpha; // the readout takes 1 - the mean
        film_add(kp, KG_ARGS, ps.pixel, K_FP_MIST, make_float3(v, 0.0f, 0.0f));
    }
}

// Cycles' ensure_finite: non-finite components become 0.
K_INLINE float3 ensure_finite3(float3 c)
{
    return make_float3(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f, isfinite(c.z) ? c.z : 0.0f);
}

// Cycles' film_clamp_light: non-finite components become 0 (so one bad sample never
// reaches the film), then contribution c is scaled so the sum of its channels'
// magnitudes is at most the direct or indirect limit (0 = none).
K_INLINE float3 clamp_light(KernelParams kp, float3 c, bool indirect)
{
    c = ensure_finite3(c);
    if (!K_HAS(K_FEAT_CAUSTICS))
        return c;
    float limit = indirect ? kp.clamp_indirect : kp.clamp_direct;
    float sum = fabs(c.x) + fabs(c.y) + fabs(c.z);
    return limit > 0.0f && sum > limit ? c * (limit / sum) : c;
}

// Whether the scene has volumes (and this kernel their code).
K_INLINE bool has_volumes(KernelParams kp) { return K_HAS(K_FEAT_VOLUME) && kp.has_volumes != 0u; }

// Light and shadow linking (Cycles' light_link_object_match and its BVH shadow linking test;
// KernelScene::inst_link). Emitters are instances: a lamp's frame, a mesh's instance.
K_INLINE bool link_mask_has(uint lo, uint hi, uint set) { return (((set < 32u ? lo : hi) >> (set & 31u)) & 1u) != 0u; }
K_INLINE uint link_receiver(KernelScene sc, KernelParams kp, uint inst)
{
    return K_HAS2(K_FEAT2_LINKING) && (kp.linking & K_LINK_LIGHT) != 0u ? sc.inst_link[inst].sets & 0xFFu : 0u;
}
// Media receive as the object of the stack's bottom entry (Cycles' shade_volume reads
// volume_stack[0].object; the world's medium is the default set).
K_INLINE uint volume_link_receiver(KernelScene sc, KernelParams kp, uint s0)
{
    uint id = s0 & 0xFFFFu;
    if (!K_HAS2(K_FEAT2_LINKING) || (kp.linking & K_LINK_LIGHT) == 0u || id == K_VOL_EMPTY || id == kp.world_volume)
        return 0u;
    return link_receiver(sc, kp, sc.materials[id].vol_instance);
}
// The light tree to sample for receiver light set `receiver` (ltree_root):
// that set's own with light linking (Cycles' specialized light trees).
K_INLINE uint ltree_set(KernelParams kp, uint receiver)
{
    return K_HAS2(K_FEAT2_LINKING) && (kp.linking & K_LINK_LIGHT) != 0u ? receiver : K_LTREE_ALL;
}
K_INLINE bool light_link_match(KernelScene sc, KernelParams kp, uint receiver_set, uint emitter)
{
    if (!K_HAS2(K_FEAT2_LINKING) || (kp.linking & K_LINK_LIGHT) == 0u || emitter == K_NO_LIGHT)
        return true;
    KLink e = sc.inst_link[emitter];
    return link_mask_has(e.light_lo, e.light_hi, receiver_set);
}
K_INLINE bool shadow_linked(KernelScene sc, KernelParams kp, uint emitter)
{
    if (!K_HAS2(K_FEAT2_LINKING) || (kp.linking & K_LINK_SHADOW) == 0u || emitter == K_NO_LIGHT)
        return false;
    KLink e = sc.inst_link[emitter];
    return (e.shadow_lo & e.shadow_hi) != 0xFFFFFFFFu;
}
// Whether instance `blocker` blocks the light of emitter `emitter` (shadow_linked).
K_INLINE bool shadow_link_blocks(KernelScene sc, uint emitter, uint blocker)
{
    KLink e = sc.inst_link[emitter];
    return link_mask_has(e.shadow_lo, e.shadow_hi, (sc.inst_link[blocker].sets >> 8u) & 0xFFu);
}
// The instance light li belongs to (K_NO_LIGHT: glTF lights, which have none).
K_INLINE uint light_emitter(KernelScene sc, uint li)
{
    if (li == K_NO_LIGHT)
        return K_NO_LIGHT;
    KLight l = sc.lights[li];
    if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_TRIANGLE)
        return uint(K_FLOAT_AS_INT(l.e1.w));
    uint f = lamp_frame(l);
    return f != 0u ? f - 1u : K_NO_LIGHT;
}
// The light the path may not meet (Cycles' light linking and shadow linking on rays other
// than the camera's): its emitter does not light the last vertex, or ignores some blockers
// (render_sample's shadow-linking pass adds its light instead).
K_INLINE bool link_hides_emitter(KernelScene sc, KernelParams kp, PathState ps, uint emitter)
{
    return K_HAS2(K_FEAT2_LINKING) && kp.linking != 0u && ps.bounce > 0u &&
           (!light_link_match(sc, kp, ps.link, emitter) || shadow_linked(sc, kp, emitter));
}

// Fast GI (Cycles' path_state_ao_bounce): past ao_bounces (glossy and transmission bounces
// count less) the path ends at its next surface, its rays are AO Distance long, and the world
// they reach is scaled by the AO Factor.
K_INLINE bool fast_gi_ao_bounce(KernelParams kp, PathState ps)
{
    if (!K_HAS2(K_FEAT2_FAST_GI) || kp.ao_bounces == 0u)
        return false;
    int b = int(ps.bounce) - int((ps.depths >> 16u) & 0xFFu) - (((ps.depths >> 8u) & 0xFFu) > 0u ? 1 : 0) + 1;
    return b > int(kp.ao_bounces);
}

// A seed for a shadow ray's own random numbers, from the path's stream.
K_INLINE uint shadow_seed(K_OUT(Rng) rng)
{
    uint h = uint(rng_next(rng) * 4294967040.0f) ^ 0x9E3779B9u;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    return h;
}

// Sampler dimensions (Cycles' PRNG_* layout): set 0 is the pixel filter, 1
// the lens; then 16 sets per path vertex (bounce + transparent + volume
// boundaries, which grows by one each vertex), of which the upper 8 serve a
// subsurface exit, which shares its entry's count. Sets used only with the
// Sobol sampler; the PCG sampler draws the same numbers in sequence.
#define K_DIM_FILTER 0u
#define K_DIM_LENS 1u
#define K_DIM_LIGHT 0u     // 3D: light pick and position
#define K_DIM_BSDF 1u      // 3D: lobe pick and direction
#define K_DIM_TERMINATE 2u // 1D: Russian roulette

// Cycles' Russian roulette (path_state_continuation_probability): after
// Min Light Bounces (kp.min_bounce = it + 1, counted as Cycles' bounce at the
// next hit), a path goes on with probability min(sqrt(max |throughput|), 1).
// Transparent steps: after Min Transparent Bounces, the same (transparent_rr).
K_INLINE float rr_continuation(float3 tp)
{
    return min(sqrt(max(max(fabs(tp.x), fabs(tp.y)), fabs(tp.z))), 1.0f);
}
#define K_DIM_ALPHA 3u     // 1D: alpha and transparency
#define K_DIM_PHASE 4u     // 2D: phase function direction
// 5, 6: Ambient Occlusion and Bevel nodes (kernel/svm).
#define K_DIM_LIGHT_TERMINATE 7u // 1D: Light Threshold (light_terminate)
// A homogeneous volume segment's dimensions (path_vol_dim): the sampler only
// hashes a dimension, so these sit apart from the vertex's (and leave the
// sequences of scenes without media as they were).
#define K_DIM_VOL_LIGHT 0u    // 3D: light for the segment's direct light
#define K_DIM_VOL_DIRECT 1u   // 3D: its scatter point (method and channel, distance, medium)
#define K_DIM_VOL_INDIRECT 2u // 3D: scatter or transmit (channel, decision and distance, medium)

K_INLINE uint path_dim_base(PathState ps)
{
    return 2u + (ps.bounce + ps.transparent + ps.vbounds) * 16u + ((ps.flags & K_PATH_SSS_EXIT) != 0u ? 8u : 0u);
}

K_INLINE uint path_vol_dim(PathState ps, uint k) { return 0x80000000u + path_dim_base(ps) * 4u + k; }

// The path at a vertex, for node graphs (kernel/svm/svm.h). dP: the
// shading point's differential; t: the ray length.
K_INLINE SvmPath path_svm_path(KernelParams kp, PathState ps, uint dim, float t, float dP)
{
    SvmPath sp;
    sp.sobol = ps.sobol;
    sp.sobol_len = kp.sobol_length;
    sp.sobol_first = kp.sobol_pixel_seed != 0u ? 3u
                     : kp.sobol_first != 0u ? 1u + ((ps.flags & K_PATH_SOBOL_FIRST) != 0u ? 1u : 0u)
                                            : 0u;
    sp.scrambling_distance = kp.scrambling_distance;
    sp.seed = kp.seed;
    sp.rng = ps.rng.state;
    sp.dim = dim;
    sp.bounce = ps.bounce;
    sp.transparent = ps.transparent + ps.vbounds;
    sp.depths = ps.depths;
    sp.vis = ps.lp | K_LP_TRACE;
    sp.ray_length = t + ps.tofs;
    sp.dP = dP;
    sp.min_ray_pdf = ps.min_ray_pdf;
    sp.aov = K_SVM_NO_AOV;
    return sp;
}

// Cycles' blue_noise_indexing: the sequence seed (index.y), 0x0cd0519f for
// sample 0 under Blue-Noise First, else 0.
K_INLINE uint path_sobol_seed(PathState ps) { return (ps.flags & K_PATH_SOBOL_FIRST) != 0u ? 0x0cd0519fu : 0u; }

// Tabulated Sobol (kp.sobol_pixel_seed; Cycles' tabulated_sobol_sample_*): the pixel's own
// scrambled Sobol sequence. ps.sobol holds the sample in its low bits (below sobol_length) and the
// pixel's hash above. With a Scrambling Distance below 1 every pixel shares the seed and is
// offset by a jitter of that size (a limited Cranley-Patterson rotation).
K_INLINE uint tab_sobol_sample(uint sobol, uint len) { return sobol & (len - 1u); }
K_INLINE uint tab_sobol_hash(uint sobol, uint len) { return sobol & ~(len - 1u); }
K_INLINE uint tab_sobol_seed(KernelParams kp, uint h) { return kp.scrambling_distance < 1.0f ? kp.seed : h; }
K_INLINE float tab_sobol_jitter(KernelParams kp, uint dim, uint h, uint salt)
{
    uint i = ((dim ^ 61u) ^ (h ^ salt)); // Cycles' hash_wang_seeded_uint
    i += i << 3u;
    i ^= i >> 4u;
    i *= 0x27d4eb2du;
    return sp_uint_to_float_excl(i) * kp.scrambling_distance;
}
K_INLINE float tab_sobol_wrap(float x) { return x - floor(x); }

K_INLINE float tab_sobol_1d(KernelParams kp, uint sobol, uint dim)
{
    const uint s = tab_sobol_sample(sobol, kp.sobol_length), h = tab_sobol_hash(sobol, kp.sobol_length);
    float x = sobol_burley_1d(s, dim, tab_sobol_seed(kp, h));
    if (kp.scrambling_distance < 1.0f)
        x = tab_sobol_wrap(x + tab_sobol_jitter(kp, dim, h, 0u));
    return x;
}

K_INLINE float2 tab_sobol_2d_at(KernelParams kp, uint s, uint h, uint dim)
{
    float2 v = sobol_burley_2d(s, dim, tab_sobol_seed(kp, h));
    if (kp.scrambling_distance < 1.0f)
        v = make_float2(tab_sobol_wrap(v.x + tab_sobol_jitter(kp, dim, h, 0u)),
                        tab_sobol_wrap(v.y + tab_sobol_jitter(kp, dim, h, 0xca0e1151u)));
    return v;
}

K_INLINE float3 tab_sobol_3d(KernelParams kp, uint sobol, uint dim)
{
    const uint s = tab_sobol_sample(sobol, kp.sobol_length), h = tab_sobol_hash(sobol, kp.sobol_length);
    float3 v = sobol_burley_3d(s, dim, tab_sobol_seed(kp, h));
    if (kp.scrambling_distance < 1.0f)
        v = make_float3(tab_sobol_wrap(v.x + tab_sobol_jitter(kp, dim, h, 0u)),
                        tab_sobol_wrap(v.y + tab_sobol_jitter(kp, dim, h, 0xca0e1151u)),
                        tab_sobol_wrap(v.z + tab_sobol_jitter(kp, dim, h, 0xbf604c5au)));
    return v;
}

// Cycles' rand_wavelength: one number per path, whatever the bounce (PRNG_WAVELENGTH).
K_INLINE float path_wavelength_u(KernelParams kp, PathState ps)
{
    if (kp.sobol_pixel_seed != 0u)
        return tab_sobol_1d(kp, ps.sobol, 0x40000000u);
    return sobol_burley_1d(ps.sobol, 0x40000000u, path_sobol_seed(ps));
}

K_INLINE float path_rng_1d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_pixel_seed != 0u)
        return tab_sobol_1d(kp, ps.sobol, dim);
    if (kp.sobol_length != 0u)
        return sobol_burley_1d(ps.sobol, dim, path_sobol_seed(ps));
    return rng_next(ps.rng);
}

K_INLINE float2 path_rng_2d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_pixel_seed != 0u)
        return tab_sobol_2d_at(kp, tab_sobol_sample(ps.sobol, kp.sobol_length),
                               tab_sobol_hash(ps.sobol, kp.sobol_length), dim);
    if (kp.sobol_length != 0u)
        return sobol_burley_2d(ps.sobol, dim, path_sobol_seed(ps));
    float a = rng_next(ps.rng);
    float b = rng_next(ps.rng);
    return make_float2(a, b);
}

K_INLINE float3 path_rng_3d(KernelParams kp, K_OUT(PathState) ps, uint dim)
{
    if (kp.sobol_pixel_seed != 0u)
        return tab_sobol_3d(kp, ps.sobol, dim);
    if (kp.sobol_length != 0u)
        return sobol_burley_3d(ps.sobol, dim, path_sobol_seed(ps));
    float a = rng_next(ps.rng);
    float b = rng_next(ps.rng);
    float c = rng_next(ps.rng);
    return make_float3(a, b, c);
}

// Cycles' blue_noise_indexing. Blue-Noise Pure: sample + rng_pixel * length
// of one shared sequence. Blue-Noise First (kp.sobol_first, the viewport):
// sample 0 is a 1-sample blue-noise sequence of its own (index rng_pixel,
// path_sobol_seed), the rest (sample - 1) + rng_pixel * length, so the
// first sample alone is blue noise while navigating.
K_INLINE uint frame_width(KernelParams kp) { return kp.full_width != 0u ? kp.full_width : kp.width; }
K_INLINE uint frame_height(KernelParams kp) { return kp.full_height != 0u ? kp.full_height : kp.height; }

// px, py: the image's pixel (the render region's, when there is one).
K_INLINE uint path_sobol_index(KernelParams kp, uint px, uint py, uint sample)
{
    px += kp.full_x;
    py += kp.full_y;
    if (kp.sobol_length == 0u) // PCG: a hash of the path, only for path_wavelength_u
        return (px * 0x8DA6B343u) ^ (py * 0xD8163841u) ^ (sample * 0xCB1AB31Fu) ^ kp.seed;
    if (kp.sobol_pixel_seed != 0u) { // Cycles' path_rng_pixel_init for the white-noise samplers
        const uint qx = 1103515245u * ((px >> 1u) ^ py), qy = 1103515245u * ((py >> 1u) ^ px);
        const uint h = (1103515245u * (qx ^ (qy >> 3u))) ^ kp.seed;
        return tab_sobol_hash(h, kp.sobol_length) | tab_sobol_sample(sample, kp.sobol_length);
    }
    if (kp.sobol_first == 0u)
        return sobol_pixel_index(px, py, sample, kp.seed, kp.sobol_length);
    uint rng_pixel = sobol_rng_pixel(px, py, kp.seed);
    return sample == 0u ? rng_pixel : (sample - 1u) + rng_pixel * kp.sobol_length;
}

K_INLINE uint path_sobol_flags(KernelParams kp, uint sample)
{
    return kp.sobol_length != 0u && kp.sobol_first != 0u && sample == 0u ? K_PATH_SOBOL_FIRST : 0u;
}

// A point on the unit aperture: disk, or a regular polygon with `blades`
// corners (Cycles' camera_sample_aperture and regular_polygon_sample).
K_INLINE float2 camera_sample_aperture(KernelParams kp, float2 r)
{
    float blades = kp.cam.right.w;
    float2 b;
    if (blades == 0.0f) {
        b = sample_disk(r.x, r.y);
    } else {
        float u = r.x, v = r.y;
        float corner = floor(u * blades);
        u = u * blades - corner;
        u = sqrt(u);
        v = v * u;
        u = 1.0f - u;
        float angle = K_PI / blades;
        float2 p = make_float2((u + v) * cos(angle), (u - v) * sin(angle));
        float rot = kp.cam.up.w + corner * 2.0f * angle;
        float cr = cos(rot), sr = sin(rot);
        b = make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
    }
    b.x *= kp.lens_inv_ratio;
    return b;
}

// lut: the scene's tables, for the pixel filter (Cycles' camera_sample:
// offsets from the importance table of its filter, per axis).
// How far the path's ray may go: the camera's far clip for a camera ray.
K_INLINE float path_tmax(KernelParams kp, PathState ps)
{
    return ps.bounce == 0u ? camera_clip_tmax(kp.cam, ps.ro, ps.rd) : K_RAY_INF;
}

// path_tmax, and under Fast GI the AO Distance: the object's the ray leaves if it has one.
K_INLINE float path_tmax_ao(KernelScene sc, KernelParams kp, PathState ps)
{
    if (!fast_gi_ao_bounce(kp, ps))
        return path_tmax(kp, ps);
    float d = kp.ao_distance;
    if ((kp.linking & K_LINK_AO_DISTANCE) != 0u && ps.self.prim != K_NO_SELF) {
        float od = K_INT_AS_FLOAT(int(sc.inst_link[ps.self.inst].pad0));
        if (od != 0.0f)
            d = od;
    }
    return d;
}

// cam_steps: the camera's motion steps past three (KernelScene::cam_motion; null on the wavefront,
// which does not run then).
// Cycles' light_sample_terminate (Light Threshold, only without the light tree): a light sample
// whose estimate `eval` (without the path's throughput) is below the threshold goes on with
// probability max |eval| / threshold, scaled up when it does. False: drop the sample.
K_INLINE bool light_terminate_keep(KernelParams kp, K_OUT(PathState) ps, uint dim, float3 eval, K_OUT(float3) contrib)
{
    if (kp.light_inv_rr_threshold <= 0.0f || use_light_tree(kp))
        return true;
    const float p = max3(make_float3(fabs(eval.x), fabs(eval.y), fabs(eval.z))) * kp.light_inv_rr_threshold;
    if (p >= 1.0f)
        return true;
    if (path_rng_1d(kp, ps, dim) >= p)
        return false;
    contrib = contrib / p;
    return true;
}

// Cycles' path_state_continuation_probability for a ray that passed through a surface
// (PATH_RAY_TRANSPARENT): Russian roulette once the transparent depth passes Min Transparent
// Bounces. Call after the step (ps.transparent counts it). False: the path ends.
K_INLINE bool transparent_rr(KernelParams kp, K_OUT(PathState) ps)
{
    if (ps.transparent <= kp.min_transparent_bounce)
        return true;
    const float q = rr_continuation(ps.throughput);
    if (q >= 1.0f)
        return true;
    if (path_rng_1d(kp, ps, path_dim_base(ps) + K_DIM_TERMINATE) >= q)
        return false;
    ps.throughput *= 1.0f / q;
    return true;
}

K_INLINE PathState path_init(KernelParams kp, const K_GLOBAL float* lut, uint px, uint py, uint sample,
                             const K_GLOBAL float4* cam_steps)
{
    PathState ps;
    ps.self = ray_self_none(0.5f); // Cycles' ray time without motion blur
    ps.rng = rng_init(px + kp.full_x, py + kp.full_y, sample, kp.seed);
    ps.sobol = path_sobol_index(kp, px, py, sample);
    // From here, the frame's pixel and size (the render region).
    px += kp.full_x;
    py += kp.full_y;
    const float fw = float(frame_width(kp)), fh = float(frame_height(kp));
    ps.flags = path_sobol_flags(kp, sample); // before the first number (the filter's)
    // Cycles' integrator_init_from_camera: sample 0 at the pixel's centre (the passes written from
    // sample 0 only, depth, position and the indices, see the centre).
    float2 jf = sample == 0u ? make_float2(0.5f, 0.5f) : path_rng_2d(kp, ps, K_DIM_FILTER);
    float jx = jf.x;
    float jy = jf.y;
    if (kp.filter != 0u) {
        jx = lut_read(lut, jf.x, K_LUT_FILTER, K_LUT_FILTER_SIZE);
        jy = lut_read(lut, jf.y, K_LUT_FILTER, K_LUT_FILTER_SIZE);
    }
    // Cycles' camera_sample: with motion blur the shutter time and the lens
    // point come from one 3D number (PRNG_LENS_TIME); the time from the
    // shutter curve's table, then the rolling shutter (rows from the top;
    // Cycles counts them from the bottom). The camera at that time.
    float2 lens_r = make_float2(0.0f, 0.0f);
    Camera cam = kp.cam;
    if (kp.cam.shutter.x != 0.0f) {
        float3 r = path_rng_3d(kp, ps, K_DIM_LENS);
        lens_r = make_float2(r.y, r.z);
        float time = lut_read(lut, r.x, K_LUT_SHUTTER, K_LUT_SHUTTER_SIZE);
        if (kp.cam.shutter.y != 0.0f) {
            float rt = float(py + 1u) / fh;
            float dur = kp.cam.shutter.z;
            time = dur != 0.0f ? (time - 0.5f) * dur + (rt - 0.5f) * (1.0f - dur) + 0.5f : rt;
        }
        cam = camera_at_time(kp.cam, time, cam_steps);
        ps.self.time = time; // Cycles' ray->time: the whole path is traced at it
    } else if (kp.cam.origin.w > 0.0f) {
        lens_r = path_rng_2d(kp, ps, K_DIM_LENS);
    }
    // The pixel's place in the image (Camera::window): in units of right and
    // up, or a panorama's u, v from the bottom left.
    float4 win = cam.window;
    float sx = win.x + (win.y - win.x) * ((float(px) + jx) / fw);
    float sy = win.z + (win.w - win.z) * (1.0f - (float(py) + jy) / fh);
    float3 d = cam.forward.xyz + cam.right.xyz * sx + cam.up.xyz * sy; // unit depth along forward
    ps.depths = 0u;
    ps.lp = K_LP_CAMERA;
    ps.dP = 0.0f;
    ps.dD = 0.0f;
    ps.tofs = 0.0f;
    if (K_HAS2(K_FEAT2_DIFF)) {
        // Cycles' camera_sample_perspective: the change in direction per
        // pixel, from the pinhole direction (also with depth of field).
        float3 dn = normalize(d);
        float3 ddx = cam.right.xyz * ((win.y - win.x) / fw);
        float3 ddy = cam.up.xyz * ((win.w - win.z) / fh);
        ps.dD = 0.5f * (length(normalize(d + ddx) - dn) + length(normalize(d - ddy) - dn));
    }
    ps.ro = cam.origin.xyz;
    ps.rd = normalize(d);
    ps.throughput = one3();
    if (camera_pano_type(cam) != K_PANO_NONE) {
        // Cycles' camera_sample_panorama.
        float u = sx, v = sy;
        float3 D = panorama_to_direction(cam, u, v);
        if (K_HAS2(K_FEAT2_DIFF)) {
            // From the pinhole directions here and one pixel over, as Cycles.
            float3 Dx = panorama_to_direction(cam, u + (win.y - win.x) / fw, v);
            float3 Dy = panorama_to_direction(cam, u, v + (win.w - win.z) / fh);
            float3 dn = D.x != 0.0f || D.y != 0.0f || D.z != 0.0f ? normalize(D) : D;
            float ex = Dx.x != 0.0f || Dx.y != 0.0f || Dx.z != 0.0f ? length(normalize(Dx) - dn) : 0.0f;
            float ey = Dy.x != 0.0f || Dy.y != 0.0f || Dy.z != 0.0f ? length(normalize(Dy) - dn) : 0.0f;
            ps.dD = 0.5f * (ex + ey);
        }
        float3 P = zero3();
        if (D.x == 0.0f && D.y == 0.0f && D.z == 0.0f) {
            // Outside the lens (a fisheye's circle): Cycles starts no path.
            D = make_float3(1.0f, 0.0f, 0.0f);
            ps.throughput = zero3();
        } else {
            if (cam.origin.w > 0.0f) {
                // From a point on the aperture, across the ray, to where the
                // pinhole ray meets the sphere of focus.
                float2 b = camera_sample_aperture(kp, lens_r) * cam.origin.w;
                float3 Df = normalize(D);
                float3 Pf = Df * cam.forward.w;
                float3 U = normalize(make_float3(1.0f, 0.0f, 0.0f) - Df * Df.x);
                float3 V = normalize(cross(Df, U));
                P = U * b.x + V * b.y;
                D = normalize(Pf - P);
            }
            if (cam.stereo.x != 0.0f)
                camera_spherical_stereo(cam, make_float3(0.0f, 0.0f, 1.0f), P, D); // in panorama space, z up
        }
        ps.ro = cam.origin.xyz + camera_pano_to_world(cam, P);
        ps.rd = normalize(camera_pano_to_world(cam, D));
        ps.ro += ps.rd * cam.pano_sensor.z; // Cycles' near clip
    } else if (camera_is_ortho(cam)) {
        // Cycles' camera_sample_orthographic: rays along forward from this
        // pixel's point on the near-clip plane. Depth of field: from a point
        // on the aperture around it, through the point on the plane of focus
        // in front of it, starting where that ray crosses the near plane.
        float3 F = cam.forward.xyz, P = cam.right.xyz * sx + cam.up.xyz * sy, D = F;
        float near = cam.pano_sensor.z;
        if (cam.origin.w > 0.0f) {
            float2 b = camera_sample_aperture(kp, lens_r) * cam.origin.w;
            float3 lens = normalize(cam.right.xyz) * b.x + normalize(cam.up.xyz) * b.y;
            D = normalize(F * cam.forward.w - lens);
            P += lens + D * (near / dot(D, F));
        } else {
            P += F * near;
        }
        ps.ro = cam.origin.xyz + P;
        ps.rd = D;
        // Cycles: dP the size of a pixel, dD zero.
        ps.dP = K_HAS2(K_FEAT2_DIFF) ? 0.5f * (length(cam.right.xyz) * ((win.y - win.x) / fw) +
                                               length(cam.up.xyz) * ((win.w - win.z) / fh))
                                     : 0.0f;
        ps.dD = 0.0f;
    } else {
        if (cam.origin.w > 0.0f) {
            // Thin lens (Cycles' camera_sample_perspective): from a point on the
            // aperture through this pixel's point on the plane of focus.
            float2 b = camera_sample_aperture(kp, lens_r) * cam.origin.w;
            float3 lens = normalize(cam.right.xyz) * b.x + normalize(cam.up.xyz) * b.y;
            ps.ro = cam.origin.xyz + lens;
            ps.rd = normalize(d * cam.forward.w - lens);
        }
        if (cam.stereo.x != 0.0f)
            camera_spherical_stereo(cam, make_float3(0.0f, 1.0f, 0.0f), ps.ro, ps.rd); // in the world, Blender's z up
        ps.ro += ps.rd * (cam.pano_sensor.z * length(d)); // Cycles' near clip: the plane, |d| = 1 / cos
    }
    ps.radiance = zero3();    ps.mis_origin = ps.ro;
    ps.mis_n = oct_pack(make_float3(0.0f, 0.0f, 1.0f));
    ps.prev_pdf = 0.0f;
    ps.bounce = 0u;
    ps.transparent = 0u;
    // The world's medium is the stack's first entry, never left (Cycles' path_state_init).
    ps.vs0 = K_HAS(K_FEAT_VOLUME) ? (K_VOL_STACK_EMPTY & ~0xFFFFu) | (kp.world_volume & 0xFFFFu) : K_VOL_STACK_EMPTY;
    ps.vs1 = K_VOL_STACK_EMPTY;
    ps.vs2 = K_VOL_STACK_EMPTY;
    ps.vbounce = 0u;
    ps.vbounds = 0u;
    ps.min_ray_pdf = K_FLT_BIG;
    ps.flags = (ps.flags & K_PATH_SOBOL_FIRST) | K_PATH_PREV_DELTA | (K_HAS2(K_FEAT2_HOLDOUT) ? K_PATH_TRANSPARENT_BG : 0u) |
               (K_HAS(K_FEAT_PASSES) && (kp.passes & K_PASS_DENOISE) != 0u ? K_PATH_FEATURES : 0u);
    ps.feat_tp = one3();
    ps.feat_d = 0.0f;
    ps.link = 0u;
    ps.pixel = (py - kp.full_y) * kp.width + (px - kp.full_x);
    ps.pflags = sample == 0u ? K_PP_SAMPLE0 : 0u;
    ps.pdw = one3();
    ps.pgw = zero3();
    return ps;
}

// Next-event estimation in media (VolNee): a light sample from point p with
// throughput tp, medium vm's phase function; light, p_select and ul come
// from the segment (vol_direct_setup).
struct VolNee {
    float3 p;
    float3 tp;
    float t; // distance from ps.ro
    uint vm;
    uint light;
    float p_select;
    float3 ul;
    uint ok;
};

// A real scattering event in a medium at ps.ro + ps.rd * t (kernel/volume.h),
// in medium `vm` (`scat`), and/or the next-event estimation `vn`: sets `sh`
// to vn's shadow ray, then for a scattering event samples the phase
// function. Beyond the bounce limits the path ends at a scattering event,
// which in expectation equals Cycles' absorption-only continuation. Without
// `scat` only `sh` is set (returns true).
K_INLINE bool volume_scatter(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float t, uint vm,
                             K_OUT(ShadowRay) sh, VolNee vn, bool scat)
{
    if (scat && (ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces || fast_gi_ao_bounce(kp, ps)))
        return false;
    float3 p = ps.ro + ps.rd * t;
    uint dim = path_dim_base(ps);
    LightSample ls;
    ls.pdf = 0.0f;
    ls.no_shadow = false;
    ls.no_mis = false;
    ls.excl = 0u;
    if (vn.ok != 0u && (kp.env_width > 0u || kp.num_lights > 0u))
        ls = sample_light(KG_ARGS, kp, vn.p, -ps.rd, true, vn.light, vn.p_select, vn.ul.x, vn.ul.y, vn.ul.z,
                          path_svm_path(kp, ps, dim, vn.t, 0.0f), ps.self.time);
    if ((ls.excl & K_EXCL_SCATTER) != 0u) // Cycles' SHADER_EXCLUDE_SCATTER: no light sample in media
        ls.pdf = 0.0f;
    // A medium with a node graph: its phase closures (Cycles picks one by
    // sample weight to sample, and light samples use the mixture), at the
    // light sample's point (pass 0) and the scattering point (pass 1),
    // which may differ (equiangular sampling) or be one (distance
    // sampling). One call site, so the graph is inlined once.
    bool graph_n = ls.pdf > 0.0f && vol_is_graph(sc.materials[vn.vm]);
    bool graph = scat && vol_is_graph(sc.materials[vm]);
    bool same = graph_n && graph && vn.vm == vm && vn.t == t;
    float f_n = 0.0f;
    VolClosure vc;
    for (uint k = 0u; k < 2u; k++) {
        if (!(k == 0u ? graph_n : graph && !same))
            continue;
        uint mid = k == 0u ? vn.vm : vm;
        vc = svm_eval_volume(KG_ARGS, sc.materials[mid], mid, k == 0u ? vn.p : p, ps.rd, kp.cam,
                             path_svm_path(kp, ps, dim, k == 0u ? vn.t : t, 0.0f));
        if (k == 0u)
            f_n = vol_phase_eval(vc, ps.rd, ls.wi);
    }

    if (ls.pdf > 0.0f) {
        {
            float f = graph_n ? f_n : hg_eval(hg_clamp(sc.materials[vn.vm].vol_extinction.w), ps.rd, ls.wi);
            bool delta = ls.kind == K_LS_POINT || ls.kind == K_LS_SUN || ls.no_mis;
            // The MIS weight takes the light-tree selection pdf at vn.p,
            // as an emission hit from a scattering point there does; the
            // estimate divides by the pdf the light was actually picked
            // with (from the segment). Weights that add up to one keep the
            // sum unbiased whatever picked the light.
            float p_mis = ls.pdf;
            if (vn.light != K_NO_LIGHT && vn.p_select > 0.0f) {
                float p_point = use_light_tree(kp) ? ltree_pdf(sc, vn.p, -ps.rd, 0.0f, false, true, ltree_set(kp, volume_link_receiver(sc, kp, ps.vs0)), vn.light)
                                                   : sc.light_cdf[vn.light + 1u] - sc.light_cdf[vn.light];
                p_mis *= (1.0f - kp.env_select_prob) * p_point / vn.p_select;
            }
            float w = delta ? 1.0f : mis_power(p_mis, f);
            float3 contrib = vn.tp * ls.le * (f * w / ls.pdf);
            if (max3(contrib) > 0.0f &&
                light_terminate_keep(kp, ps, path_vol_dim(ps, 3u), ls.le * (f * w / ls.pdf), contrib)) {
                sh.o = vn.p;
                sh.self = ray_self_none(ps.self.time);
                bool ok = true;
                if (ls.kind == K_LS_ENV || ls.kind == K_LS_SUN || ls.kind == K_LS_DISTANT) {
                    sh.dir = ls.wi;
                    sh.tmax = K_RAY_INF;
                } else {
                    float3 target = ls.q;
                    if (ls.kind == K_LS_AREA)
                        target = offset_ray(ls.q, dot(ls.nq, vn.p - ls.q) > 0.0f ? ls.nq : -ls.nq);
                    float3 d = target - vn.p;
                    float len = length(d);
                    ok = len > 0.0f;
                    sh.dir = ok ? d / len : ls.wi;
                    sh.tmax = len;
                }
                if (ls.no_shadow)
                    sh.tmax = 0.0f;
                if (ok) {
                    sh.contrib = contrib;
                    sh.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
                    sh.vs0 = ps.vs0;
                    sh.vs1 = ps.vs1;
                    sh.vs2 = ps.vs2;
                    sh.indirect = ps.bounce > 0u ? 1u : 0u;
                    uint em = ls.kind == K_LS_ENV ? K_NO_LIGHT : light_emitter(sc, vn.light);
                    sh.link = shadow_linked(sc, kp, em) ? em + 1u : 0u;
                    // Cycles' shade_volume: a volume pass, all diffuse.
                    if (K_HAS2(K_FEAT2_PASSES))
                        film_shadow_kind(ps, sh, K_PP_VOLUME, one3(), zero3(), ps.bounce == 0u,
                                         ls.kind == K_LS_ENV ? kp.world_lgroup : film_inst_lgroup(KG_ARGS, em));
                }
            }
        }
    }
    sh.seed = shadow_seed(ps.rng);
    if (!scat)
        return true;
    ps.flags &= ~K_PATH_FEATURES;

    float pdf;
    float2 uph = path_rng_2d(kp, ps, dim + K_DIM_PHASE);
    float g = hg_clamp(sc.materials[vm].vol_extinction.w);
    float3 wo = graph ? vol_phase_sample(vc, ps.rd, uph, pdf) : hg_sample(g, ps.rd, uph.x, uph.y, pdf);
    if (graph && !(pdf > 0.0f))
        return false;
    ps.prev_pdf = pdf;
    ps.flags = (ps.flags & ~(K_PATH_PREV_DELTA | K_PATH_DIFFUSE_RAY | K_PATH_TRANSPARENT_BG)) | K_PATH_MIS_TRANSMITS;
    if (K_HAS(K_FEAT_CAUSTICS) || K_HAS2(K_FEAT2_TRACE))
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
    if (K_HAS2(K_FEAT2_LIGHT_PATH)) {
        ps.lp = K_LP_VOLUME;
        ps.tofs = 0.0f;
    }
    if (K_HAS2(K_FEAT2_DIFF))
        ps.dP += t * ps.dD;
    ps.mis_origin = p;
    ps.feat_d = 0.0f;
    ps.mis_n = oct_pack(-ps.rd);
    if (K_HAS2(K_FEAT2_LINKING) && kp.linking != 0u) {
        ps.link = volume_link_receiver(sc, kp, ps.vs0); // the medium's receiver set
        ps.flags |= K_PATH_SCATTERED;
    }
    ps.ro = p;
    ps.self = ray_self_none(ps.self.time);
    mnee_ray_flags(sc, kp, ps, K_NO_LIGHT); // Cycles: no object behind the ray
    ps.rd = wo;
    if (ps.bounce + 1u > kp.min_bounce) {
        float q = rr_continuation(ps.throughput);
        if (q < 1.0f) {
            if (path_rng_1d(kp, ps, dim + K_DIM_TERMINATE) >= q)
                return false;
            ps.throughput *= 1.0f / q;
        }
    }
    if (K_HAS2(K_FEAT2_PASSES)) {
        // Cycles' volume_shader_sample bounce: the pass weights, then path_state_next's category.
        if (ps.bounce == 0u) {
            ps.pdw = one3();
            ps.pgw = zero3();
        }
        if ((ps.pflags & (K_PP_SURFACE | K_PP_VOLUME)) == 0u)
            ps.pflags |= K_PP_VOLUME;
    }
    ps.bounce++;
    ps.vbounce++;
    return true;
}

// ------------------------------------------------- homogeneous volume segment
// Cycles 5.2 (integrator/shade_volume.h: volume_integrate_homogeneous,
// volume_equiangular_sample, volume_direct_scatter_mis). A ray segment
// through media that are all homogeneous is integrated analytically, with
// two scatter points instead of delta tracking's one:
// - direct: a point for next-event estimation, always taken when there is
//   light to sample. Distance sampling or, for lights with a position,
//   equiangular sampling (Kulla and Fajardo 2012) around the sampled light
//   point, one picked with probability 1/2 and weighted by the power
//   heuristic (one-sample MIS). Its shadow ray is this vertex's; when the
//   path goes on to the surface, the surface is shaded in the next call
//   (K_PATH_VOL_DONE), as Cycles queues it after the volume;
// - indirect: scatter with probability 1 - T(segment) per channel (one
//   channel picked by throughput * (albedo * (1 - T) + T)) at a distance
//   from the exponential, else go on to the surface with weight T / P.
// Cycles also guides the scatter probability of camera rays (VSPG) from
// denoised passes; that changes the noise, not the expectation.

K_INLINE float3 vol_T(float3 st, float t)
{
    if (t >= K_RAY_INF)
        return make_float3(st.x > 0.0f ? 0.0f : 1.0f, st.y > 0.0f ? 0.0f : 1.0f, st.z > 0.0f ? 0.0f : 1.0f);
    return make_float3(exp(-st.x * t), exp(-st.y * t), exp(-st.z * t));
}

K_INLINE float vol_chan(float3 v, uint c) { return c == 0u ? v.x : (c == 1u ? v.y : v.z); }

// Picks a channel with probability proportional to w (uniform if w is 0);
// `u` is reused (rescaled). Returns the channel; pdf receives all three.
K_INLINE uint vol_pick_channel(float3 w, K_OUT(float) u, K_OUT(float3) pdf)
{
    float s = w.x + w.y + w.z;
    pdf = s > 0.0f ? w * (1.0f / s) : make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
    if (u < pdf.x) {
        u = u / pdf.x;
        return 0u;
    }
    if (u < pdf.x + pdf.y || pdf.z <= 0.0f) {
        u = saturatef((u - pdf.x) / max(pdf.y, 1e-30f));
        return 1u;
    }
    u = saturatef((u - pdf.x - pdf.y) / pdf.z);
    return 2u;
}

// Exponential distance in [a, b) with rate sigma, and its pdf per channel.
K_INLINE float vol_sample_exp(float u, float sigma, float a, float b)
{
    if (!(sigma > 0.0f))
        return b >= K_RAY_INF ? a : a + u * (b - a);
    float span = b >= K_RAY_INF ? 1.0f : 1.0f - exp(-sigma * (b - a));
    return a - log(max(1.0f - u * span, 1e-30f)) / sigma;
}

K_INLINE float vol_pdf_exp(float t, float sigma, float a, float b)
{
    if (!(sigma > 0.0f))
        return b >= K_RAY_INF ? 0.0f : 1.0f / (b - a);
    float span = b >= K_RAY_INF ? 1.0f : 1.0f - exp(-sigma * (b - a));
    return span > 0.0f ? sigma * exp(-sigma * (t - a)) / span : 0.0f;
}

K_INLINE float vol_pdf_exp3(float t, float3 st, float3 cpdf, float a, float b)
{
    return cpdf.x * vol_pdf_exp(t, st.x, a, b) + cpdf.y * vol_pdf_exp(t, st.y, a, b) +
           cpdf.z * vol_pdf_exp(t, st.z, a, b);
}

// Equiangular distance in [a, b] on ray o + d t around point c, and its pdf.
K_INLINE float vol_sample_equiangular(float3 o, float3 d, float3 c, float a, float b, float u, K_OUT(float) pdf)
{
    float delta = dot(c - o, d);
    float D = length(c - o - d * delta);
    pdf = 0.0f;
    if (!(D > 0.0f))
        return a;
    float th_a = atan2(a - delta, D);
    float th_b = b >= K_RAY_INF ? 0.5f * K_PI : atan2(b - delta, D);
    float th_d = th_b - th_a;
    if (th_d < 1e-6f) {
        if (b >= K_RAY_INF)
            return a;
        pdf = 1.0f / max(b - a, 1e-30f);
        return a + u * (b - a);
    }
    float x = D * tan(u * th_b + (1.0f - u) * th_a);
    pdf = D / (th_d * (D * D + x * x));
    return kclamp(delta + x, a, b);
}

K_INLINE float vol_pdf_equiangular(float3 o, float3 d, float3 c, float a, float b, float t)
{
    float delta = dot(c - o, d);
    float D = length(c - o - d * delta);
    if (!(D > 0.0f))
        return 0.0f;
    float th_a = atan2(a - delta, D);
    float th_b = b >= K_RAY_INF ? 0.5f * K_PI : atan2(b - delta, D);
    float th_d = th_b - th_a;
    if (th_d < 1e-6f)
        return b >= K_RAY_INF ? 0.0f : 1.0f / max(b - a, 1e-30f);
    float x = t - delta;
    return D / (th_d * (D * D + x * x));
}

// Part of ray o + d t (d unit) inside the cone {x: dot(x - apex, axis) >=
// cos_a |x - apex|} (Cycles' ray_cone_intersect): narrows [a, b]; false
// when the ray misses it.
K_INLINE bool vol_cone_range(float3 o, float3 d, float3 apex, float3 axis, float cos_a, K_OUT(float) a,
                             K_OUT(float) b)
{
    float3 P = o - apex;
    float c2 = cos_a * cos_a;
    float AD = dot(axis, d), AP = dot(axis, P);
    float qa = AD * AD - c2, qb = 2.0f * (AD * AP - c2 * dot(d, P)), qc = AP * AP - c2 * dot(P, P);
    float t0 = 0.0f, t1 = K_RAY_INF;
    bool valid;
    if (fabs(qa) < 1e-12f) {
        valid = qb != 0.0f;
        if (valid)
            t0 = t1 = -qc / qb;
    } else {
        float disc = qb * qb - 4.0f * qa * qc;
        valid = disc >= 0.0f;
        if (valid) {
            float s = sqrt(disc);
            float q = qb < 0.0f ? -0.5f * (qb - s) : -0.5f * (qb + s);
            t0 = q / qa;
            t1 = q != 0.0f ? qc / q : t0;
            if (t0 > t1) {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
        }
    }
    // Keep the nappe the cone opens into (Cycles' hemisphere test).
    bool v0 = AP + t0 * AD > 0.0f, v1 = AP + t1 * AD > 0.0f;
    valid = valid && (v0 || v1);
    if (!v1) {
        t1 = t0;
        t0 = 0.0f;
    } else if (!v0) {
        t0 = t1;
        t1 = K_RAY_INF;
    }
    a = max(a, t0);
    b = min(b, t1);
    return valid && a < b;
}

// The medium whose phase function serves a scattering event in a
// homogeneous segment, picked in proportion to avg(w * sigma_s,i) from the
// stack's media (ids, their sigma_s); ss_w receives its sigma_s divided by
// the pick probability (one medium: its sigma_s).
K_INLINE uint vol_pick_medium(K_THREAD const uint* ids, K_THREAD const float3* ss_m, float3 w, float u,
                              K_OUT(float3) ss_w)
{
    float tot = 0.0f;
    for (uint i = 0u; i < K_VOL_STACK; i++)
        if (ids[i] != K_VOL_EMPTY)
            tot += avg3(w * ss_m[i]);
    ss_w = zero3();
    if (!(tot > 0.0f))
        return K_VOL_EMPTY;
    u *= tot;
    uint pick = K_VOL_EMPTY;
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        if (ids[i] == K_VOL_EMPTY)
            continue;
        float a = avg3(w * ss_m[i]);
        if (!(a > 0.0f))
            continue;
        pick = ids[i];
        ss_w = ss_m[i] * (tot / a);
        if (u < a)
            break;
        u -= a;
    }
    return pick;
}

// Direct light for a medium segment (stages A and B): one light for the
// whole segment (vn.ul, vn.light, vn.p_select), a point to centre
// equiangular sampling on, and the part [ea, eb] of the ray it can light.
// have 0: no light to sample. distant: the light has no position.
struct VolDirect {
    float3 centre;
    float ea;
    float eb;
    uint have;
    uint distant;
    uint method; // 1 distance, 2 equiangular, 3 MIS (vstack_sample_method; distant lights: 1)
};

K_INLINE VolDirect vol_direct_setup(KernelParams kp, KG_PARAMS, PathState ps, float L, K_OUT(VolNee) vn)
{
    VolDirect vd;
    vd.centre = ps.ro;
    vd.ea = 0.0f;
    vd.eb = L;
    vd.have = 0u;
    vd.distant = 0u;
    vd.method = 1u;
    float3 o = ps.ro, d = ps.rd;
    // The light is picked for
    // the whole segment; equiangular sampling centres on a point of it (a
    // triangle: the point the light sample will take; other lights: their
    // position; any point keeps the estimate unbiased). No sample_light
    // here: its graph evaluation would be inlined once more.
    if (kp.env_width > 0u || kp.num_lights > 0u) {
        vn.ul = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_LIGHT));
        const uint vrecv = volume_link_receiver(sc, kp, ps.vs0);
        vn.light = select_light(sc, kp, o, d, true, vn.ul.x, vn.p_select, ltree_set(kp, vrecv), max(L, 1e-6f));
        // Light linking: media receive as their object (volume_link_receiver). A rejected light
        // is no sample, which keeps the estimate unbiased.
        if (K_HAS2(K_FEAT2_LINKING) && !light_link_match(sc, kp, vrecv, light_emitter(sc, vn.light)))
            vn.light = K_NO_LIGHT;
        bool env_pick = K_HAS(K_FEAT_ENV) && vn.ul.x < kp.env_select_prob;
        bool have = env_pick || vn.light != K_NO_LIGHT;
        bool distant = env_pick;
        float3 centre = o;
        if (!env_pick && vn.light != K_NO_LIGHT) {
            KLight lc = sc.lights[vn.light];
            int type = K_FLOAT_AS_INT(lc.p0.w);
            distant = type == K_LIGHT_SUN;
            if (type == K_LIGHT_TRIANGLE) {
                float s = sqrt(vn.ul.y);
                centre = lc.p0.xyz + lc.e1.xyz * (s * (1.0f - vn.ul.z)) + lc.e2.xyz * (s * vn.ul.z);
            } else {
                centre = lc.p0.xyz;
            }
        }
        // Equiangular sampling only where a spot light's cone meets the
        // ray (Cycles' volume_valid_direct_ray_segment); a ray that misses
        // it gets nothing from the light. Distance sampling still covers
        // [0, L], so the clip only moves samples.
        float ea = 0.0f, eb = L;
        bool lit = true;
        if (have && !env_pick && vn.light != K_NO_LIGHT) {
            KLight l = sc.lights[vn.light];
            if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_SPOT) {
                // A light with a size: the cone through its rim (apex
                // moved back by r / sin of the half angle).
                float r = K_HAS2(K_FEAT2_LIGHTS) && lamp_frame(l) != 0u ? l.e2.y : 0.0f;
                float sin_a = sqrt(max(1.0f - l.e1.w * l.e1.w, 0.0f));
                float3 apex = l.p0.xyz - l.e1.xyz * (r > 0.0f ? r / max(sin_a, 1e-4f) : 0.0f);
                lit = vol_cone_range(o, d, apex, l.e1.xyz, l.e1.w, ea, eb);
            }
        }
        vd.centre = centre;
        vd.ea = ea;
        vd.eb = eb;
        vd.have = have && lit ? 1u : 0u;
        vd.distant = distant ? 1u : 0u;
        vd.method = distant ? 1u : vstack_sample_method(sc, ps.vs0, ps.vs1, ps.vs2);
    }
    return vd;
}

// Integrates the homogeneous media along ps.ro + ps.rd t, t in [0, L):
// emission goes into ps.radiance, the direct light's scatter point into vn
// (vn.ok 0: none). Returns true when the path scatters (then t_scatter and
// scatter_mat are set and ps.throughput includes the weight), false when it
// goes on to L (throughput * T / P; zero if absorbed).
K_INLINE bool volume_homogeneous_segment(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float L, float vlimit,
                                         VolDirect vd, K_OUT(float) t_scatter, K_OUT(uint) scatter_mat,
                                         K_OUT(VolNee) vn)
{
    t_scatter = 0.0f;
    scatter_mat = K_VOL_EMPTY;
    vn.ok = 0u;
    float3 o = ps.ro, d = ps.rd, tp = ps.throughput;
    // The media's coefficients: constants, or a graph without spatial
    // variation (K_MATF_VOL_CONST) run once, at the segment's start.
    float3 ss = zero3(), st = zero3(), se = zero3();
    uint ids[K_VOL_STACK];
    float3 ss_m[K_VOL_STACK];
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(ps.vs0, ps.vs1, ps.vs2, i);
        ids[i] = id;
        ss_m[i] = zero3();
        if (id == K_VOL_EMPTY)
            continue;
        VolPoint v = vol_point(KG_ARGS, id, o, d, kp.cam, path_svm_path(kp, ps, path_dim_base(ps), L, 0.0f));
        ss_m[i] = v.ss;
        ss += v.ss;
        st += v.st;
        se += v.se;
    }
    float3 T = vol_T(st, L);

    // Emission: E (1 - T) / sigma_t per channel (E L where sigma_t is 0).
    if (max3(se) > 0.0f && L < K_RAY_INF) {
        float3 e = make_float3(st.x > 0.0f ? (1.0f - T.x) / st.x : L, st.y > 0.0f ? (1.0f - T.y) / st.y : L,
                               st.z > 0.0f ? (1.0f - T.z) / st.z : L);
        float3 em = tp * se * e;
        em = ensure_finite3(em); // Cycles' film_clamp_light
        float em_sum = fabs(em.x) + fabs(em.y) + fabs(em.z);
        if (vlimit > 0.0f && em_sum > vlimit)
            em = em * (vlimit / em_sum);
        ps.radiance += em;
        film_light(kp, KG_ARGS, ps, em, K_FP_EMISSION, K_NO_LGROUP);
    }

    bool beyond = ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces || fast_gi_ao_bounce(kp, ps);
    if (beyond || !(max3(ss) > 0.0f)) {
        ps.throughput = tp * T;
        return false;
    }
    float3 alb = make_float3(st.x > 0.0f ? ss.x / st.x : 0.0f, st.y > 0.0f ? ss.y / st.y : 0.0f,
                             st.z > 0.0f ? ss.z / st.z : 0.0f);

    // Direct light from a point on the segment (vol_direct_setup).
    {
        bool mis_on = vd.method == 3u;
        float3 centre = vd.centre;
        float ea = vd.ea, eb = vd.eb;
        if (vd.have != 0u) {
            float3 ud = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_DIRECT));
            bool equi = vd.method == 2u || (mis_on && ud.x >= 0.5f);
            float uc = !mis_on ? ud.x : (ud.x < 0.5f ? 2.0f * ud.x : 2.0f * ud.x - 1.0f);
            float3 cpdf;
            uint ch = vol_pick_channel(tp * alb * (one3() - T), uc, cpdf);
            float td, p_this, p_other = 0.0f;
            if (equi) {
                td = vol_sample_equiangular(o, d, centre, ea, eb, ud.y, p_this);
                if (mis_on)
                    p_other = vol_pdf_exp3(td, st, cpdf, 0.0f, L);
            } else {
                td = vol_sample_exp(ud.y, vol_chan(st, ch), 0.0f, L);
                p_this = vol_pdf_exp3(td, st, cpdf, 0.0f, L);
                if (mis_on)
                    p_other = td >= ea && td <= eb ? vol_pdf_equiangular(o, d, centre, ea, eb, td) : 0.0f;
            }
            if (p_this > 0.0f && td < L) {
                float mis = !mis_on ? 1.0f : 2.0f * mis_power(p_this, p_other);
                float3 ss_w;
                vn.vm = vol_pick_medium(ids, ss_m, tp, ud.z, ss_w);
                vn.tp = tp * ss_w * vol_T(st, td) * (mis / p_this);
                vn.p = o + d * td;
                vn.t = td;
                vn.ok = vn.vm != K_VOL_EMPTY && max3(vn.tp) > 0.0f ? 1u : 0u;
            }
        }
    }

    // Scatter or go on.
    float3 ui = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_INDIRECT));
    float uc = ui.x;
    float3 cpdf;
    float3 P = one3() - T;
    uint ch = vol_pick_channel(tp * (alb * P + T), uc, cpdf);
    float pc = vol_chan(P, ch);
    float sig = vol_chan(st, ch);
    if (ui.y < pc && sig > 0.0f) {
        // Exponential truncated to [0, L): P_c pdf_c(t) = sigma_c exp(-sigma_c t).
        float t = -log(max(1.0f - ui.y, 1e-30f)) / sig;
        float3 Tt = vol_T(st, t);
        float pdf = dot(cpdf, st * Tt);
        float3 ss_w;
        uint vm = vol_pick_medium(ids, ss_m, tp, ui.z, ss_w);
        if (!(t < L) || vm == K_VOL_EMPTY || !(pdf > 0.0f)) {
            ps.throughput = zero3();
            return false;
        }
        ps.throughput = tp * ss_w * Tt * (1.0f / pdf);
        t_scatter = t;
        scatter_mat = vm;
        return true;
    }
    float q = dot(cpdf, T);
    ps.throughput = q > 0.0f ? tp * T * (1.0f / q) : zero3();
    return false;
}

// ----------------------------------------------- heterogeneous volume segment
// Cycles 5.3 (integrator/shade_volume.h: volume_integrate_heterogeneous,
// volume_integrate_step_scattering, volume_equiangular_direct_scatter,
// volume_direct_scatter_mis, volume_russian_roulette_termination),
// without volume scattering probability guiding. Weighted delta tracking
// (Kutz et al. 2017) along the segment with one scalar majorant per
// majorant-grid segment (kernel/volume.h). At each tentative collision the
// emission is added, then a real (scatter) or null event is picked with
// the spectral-tracking probabilities; tracking goes on past the indirect
// scatter point while the direct light's equiangular point is still ahead.
// Direct light: as stage A, the light of vol_direct_setup with distance or
// equiangular sampling picked with probability 1/2 and the power
// heuristic; the pdfs are those of the null-scattering path integral
// (Miller et al. 2019): distance sampling's is the product of the null
// events' probabilities times the majorant and the scatter probability,
// equiangular sampling's its own pdf (the shared exponential terms cancel).

// Probability of a real scattering event at a tentative collision (Cycles
// volume_scatter_probability): sigma_s / (sigma_s + sigma_n) averaged over
// channels picked by throughput times albedo.
K_INLINE float vol_scatter_prob(float3 ss, float3 st, float3 sn, float3 tp)
{
    float3 alb = make_float3(st.x > 0.0f ? ss.x / st.x : 1.0f, st.y > 0.0f ? ss.y / st.y : 1.0f,
                             st.z > 0.0f ? ss.z / st.z : 1.0f);
    float3 w = abs3(tp * alb);
    float sw = w.x + w.y + w.z;
    float3 cpdf = (1.0f - sw) < 1.0f ? w * (1.0f / sw) : make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
    float3 sc_ = ss + sn;
    float3 r = make_float3(sc_.x > 0.0f ? ss.x / sc_.x : 0.0f, sc_.y > 0.0f ? ss.y / sc_.y : 0.0f,
                           sc_.z > 0.0f ? ss.z / sc_.z : 0.0f);
    return dot(r, cpdf);
}

// The stack's coefficients at p, and one medium picked in proportion to
// avg(|w| sigma_s,i) with u (one number, rescaled per medium); ss_w is its
// sigma_s divided by the pick probability.
K_INLINE void vol_coeffs_pick(KG_PARAMS, uint s0, uint s1, uint s2, float3 p, float3 d, float3 w, float u, K_OUT(float3) ss,
                              K_OUT(float3) st, K_OUT(float3) se, K_OUT(uint) pick, K_OUT(float3) ss_w, Camera vcam,
                              SvmPath vsp)
{
    ss = zero3();
    st = zero3();
    se = zero3();
    pick = K_VOL_EMPTY;
    float tot = 0.0f, a_pick = 0.0f;
    float3 s_pick = zero3();
    for (uint i = 0u; i < K_VOL_STACK; i++) {
        uint id = vstack_get(s0, s1, s2, i);
        if (id == K_VOL_EMPTY)
            continue;
        VolPoint v = vol_point(KG_ARGS, id, p, d, vcam, vsp);
        ss += v.ss;
        st += v.st;
        se += v.se;
        float a = avg3(abs3(w * v.ss));
        if (a > 0.0f) {
            tot += a;
            float pr = a / tot;
            if (u < pr) {
                pick = id;
                s_pick = v.ss;
                a_pick = a;
                u = u / pr;
            } else {
                u = (u - pr) / (1.0f - pr);
            }
            u = saturatef(u);
        }
    }
    ss_w = pick != K_VOL_EMPTY ? s_pick * (tot / a_pick) : zero3();
}

// Integrates the media along ps.ro + ps.rd t, t in [0, L), when not all are
// homogeneous; same contract as volume_homogeneous_segment.
K_INLINE bool volume_heterogeneous_segment(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, float L, float vlimit,
                                           VolDirect vd, K_OUT(float) t_scatter, K_OUT(uint) scatter_mat,
                                           K_OUT(VolNee) vn)
{
    t_scatter = 0.0f;
    scatter_mat = K_VOL_EMPTY;
    vn.ok = 0u;
    float3 o = ps.ro, d = ps.rd;
    // Beyond the bounce limits: absorption and emission only (null events).
    bool beyond = ps.bounce > kp.max_bounces || ps.vbounce > kp.max_volume_bounces || fast_gi_ao_bounce(kp, ps);
    float3 ud = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_DIRECT));
    float3 ui = path_rng_3d(kp, ps, path_vol_dim(ps, K_DIM_VOL_INDIRECT));

    // Direct light: 0 none, 1 distance sampling, 2 equiangular.
    uint method = 0u;
    bool mis = false;
    float direct_t = 0.0f, eq_pdf = 0.0f;
    if (!beyond && vd.have != 0u) {
        mis = vd.method == 3u;
        method = vd.method == 2u || (mis && ud.x >= 0.5f) ? 2u : 1u;
        if (method == 2u) {
            direct_t = vol_sample_equiangular(o, d, vd.centre, vd.ea, vd.eb, ud.y, eq_pdf);
            if (!(eq_pdf > 0.0f) || !(direct_t < L))
                method = 0u;
        }
    }

    float3 tp_ind = ps.throughput;                         // transmitted path
    float3 tp_dir = method != 0u ? tp_ind : zero3();       // direct light's point
    float3 thr = zero3();                                  // scattered path
    float3 E = zero3(), E_scatter = zero3();
    bool dir_found = method == 0u, ind_found = false, dir_eval = false, tracking = true;
    float t = 0.0f, dt = 0.0f, trans = 1.0f, rr_scale = 1.0f;
    float dist_pdf = 0.0f, sig_dir = 0.0f, sample_dt = K_RAY_INF, t_ind = 0.0f;
    uint vm_ind = K_VOL_EMPTY, vm_dir = K_VOL_EMPTY;
    float rscat = ui.x, rres = ui.y;
    float maj, mnr, seg_a = 0.0f;
    VolLook look = vol_look_none();
    float seg_b = vol_majorant_segment(sc, ps.vs0, ps.vs1, ps.vs2, o, d, 0.0f, L, maj, mnr, look);
    uint steps = 0u;
    for (;;) {
        float t_eval = 0.0f;
        float3 w = zero3();
        float u_pick = 0.0f;
        if (tracking) {
            // Next tentative collision: an exponential step at the
            // segment's majorant; past the segment, the random number is
            // rescaled by the residual optical depth and reused in the next
            // (Cycles volume_integrate_advance).
            bool end = false;
            for (;;) {
                float resid = (seg_b - t) * maj;
                if (maj > 0.0f) {
                    dt = -log(max(1.0f - rscat, 1e-30f)) / maj;
                    t += dt;
                    if (method == 2u && !dir_found && direct_t >= seg_a && direct_t <= seg_b && t > direct_t) {
                        // Stepped past the equiangular point: its throughput
                        // is the ratio-tracking transmittance to it.
                        dir_found = true;
                        tp_dir = tp_ind * (trans * rr_scale);
                        sample_dt = direct_t - t + dt;
                        dist_pdf = trans * maj;
                        sig_dir = maj;
                    }
                    if (t <= seg_b)
                        break;
                }
                if (seg_b >= L) {
                    end = true;
                    break;
                }
                t = seg_a = seg_b;
                seg_b = vol_majorant_segment(sc, ps.vs0, ps.vs1, ps.vs2, o, d, t, L, maj, mnr, look);
                rscat = saturatef(1.0f - (1.0f - rscat) * exp(resid));
            }
            if (end) {
                tracking = false;
            } else if (++steps > K_VOL_MAX_STEPS) {
                tracking = false;
                tp_ind = zero3();
                if (!dir_found)
                    tp_dir = zero3();
            } else {
                // Russian roulette on low throughput, only where the other
                // estimate does not depend on it (Cycles
                // volume_russian_roulette_termination).
                float thresh = max3(abs3(tp_ind));
                if (thresh <= 0.05f) {
                    bool equi_pending = method == 2u && !dir_found;
                    if (beyond || (ind_found && !equi_pending)) {
                        if (rres > thresh) {
                            tp_ind = zero3();
                            if (equi_pending || method == 1u)
                                tp_dir = zero3();
                            tracking = false;
                        } else {
                            rres = saturatef(rres / thresh);
                            tp_ind *= 1.0f / thresh;
                        }
                    }
                    if (tracking && equi_pending) {
                        if (rres > thresh) {
                            dir_found = true;
                            tp_dir = zero3();
                            rres = (rres - thresh) / (1.0f - thresh);
                        } else {
                            rres /= thresh;
                            rr_scale /= thresh;
                        }
                        rres = saturatef(rres);
                    }
                }
            }
            t_eval = t;
            w = tp_ind;
            u_pick = ui.z;
        }
        if (!tracking) {
            // Last: the equiangular point's coefficients, if it was reached.
            if (dir_eval || !(method == 2u && dir_found && max3(abs3(tp_dir)) > 0.0f))
                break;
            dir_eval = true;
            t_eval = direct_t;
            w = tp_dir;
            u_pick = ud.z;
        }

        float3 ss, st, se, ss_w;
        uint pick;
        vol_coeffs_pick(KG_ARGS, ps.vs0, ps.vs1, ps.vs2, o + d * t_eval, d, w, u_pick, ss, st, se, pick, ss_w, kp.cam,
                        path_svm_path(kp, ps, path_dim_base(ps), t_eval, 0.0f));

        if (dir_eval) {
            // Cycles volume_equiangular_direct_scatter.
            if (pick == K_VOL_EMPTY) {
                tp_dir = zero3();
                break;
            }
            float majd = max(max3(st), sig_dir);
            float3 sn = make_float3(majd, majd, majd) - st;
            if (sample_dt < K_RAY_INF && majd != sig_dir)
                tp_dir *= exp((sig_dir - majd) * sample_dt);
            dist_pdf *= vol_scatter_prob(ss, st, sn, tp_dir);
            tp_dir *= ss_w * (1.0f / eq_pdf);
            vm_dir = pick;
            break;
        }

        // Tentative collision (Cycles volume_integrate_step_scattering).
        // Where sigma_t exceeds the majorant, the weight is corrected as
        // Cycles does (not exactly unbiased; the cells' bounds keep it rare).
        float majp = max(max3(st), maj);
        float3 sn = make_float3(majp, majp, majp) - st;
        if (majp != maj)
            tp_ind *= exp((maj - majp) * dt) / maj;
        else
            tp_ind *= 1.0f / majp;
        E += tp_ind * se;
        if (beyond || !(ss.x + ss.y + ss.z > 0.0f)) {
            // Absorption only: a null event, deterministically.
            tp_ind *= sn;
            rscat = rng_next(ps.rng);
            continue;
        }
        float prob_s = vol_scatter_prob(ss, st, sn, tp_ind);
        if (!ind_found) {
            if (rres <= prob_s) {
                rres = saturatef(rres / prob_s);
                ind_found = true;
                t_ind = t;
                thr = tp_ind * ss_w * (1.0f / prob_s);
                vm_ind = pick;
                E_scatter = E;
                if (method == 1u) {
                    // Distance sampling: the direct light's point too.
                    dir_found = true;
                    direct_t = t;
                    tp_dir = thr;
                    dist_pdf = trans * prob_s * maj;
                    vm_dir = pick;
                }
            } else {
                rres = saturatef((rres - prob_s) / (1.0f - prob_s));
            }
        }
        float prob_n = 1.0f - prob_s;
        tp_ind = prob_n > 0.0f ? tp_ind * sn * (1.0f / prob_n) : zero3();
        trans *= prob_n;
        if (ind_found && dir_found)
            tracking = false;
        rscat = rng_next(ps.rng);
    }

    // Emission up to the scatter point (Cycles keeps the candidate's).
    float3 em = ensure_finite3(ind_found ? E_scatter : E); // Cycles' film_clamp_light
    float em_sum = fabs(em.x) + fabs(em.y) + fabs(em.z);
    if (vlimit > 0.0f && em_sum > vlimit)
        em = em * (vlimit / em_sum);
    ps.radiance += em;
    film_light(kp, KG_ARGS, ps, em, K_FP_EMISSION, K_NO_LGROUP);

    // Direct light's point, with the MIS weight.
    if (method != 0u && dir_found && vm_dir != K_VOL_EMPTY && max3(abs3(tp_dir)) > 0.0f) {
        float mw = 1.0f;
        if (mis) {
            if (method == 1u) {
                float pe = direct_t >= vd.ea && direct_t <= vd.eb
                               ? vol_pdf_equiangular(o, d, vd.centre, vd.ea, vd.eb, direct_t)
                               : 0.0f;
                mw = 2.0f * mis_power(dist_pdf, pe);
            } else {
                mw = 2.0f * mis_power(eq_pdf, dist_pdf);
            }
        }
        vn.tp = tp_dir * mw;
        vn.p = o + d * direct_t;
        vn.t = direct_t;
        vn.vm = vm_dir;
        vn.ok = max3(vn.tp) > 0.0f ? 1u : 0u;
    }

    if (ind_found) {
        ps.throughput = thr;
        t_scatter = t_ind;
        scatter_mat = vm_ind;
        return max3(abs3(thr)) > 0.0f;
    }
    ps.throughput = tp_ind;
    return false;
}

// Shades the vertex where ray (ps.ro, ps.rd) ended (`found`: at `hit`,
// otherwise in the environment). Adds emission, sets `sh` to the vertex's
// shadow ray (contrib zero if none) and ps.ro/rd to the next ray. Returns
// false when the path ends; `sh` is still valid then. `po` receives what
// this vertex adds to the render passes (all zero unless kp.passes).
// When the subsurface lobe is picked, ps.flags gets K_PATH_SSS_WALK and
// `walk` the walk's state: the caller runs path_subsurface next. After the
// walk ps.flags has K_PATH_SSS_EXIT and `hit` is the exit: the caller
// shades it next without tracing (found = true).
// ------------------------------------------------- lights hit by rays (K_FEAT2_LIGHTS)

// Cycles' light visibility: camera rays skip lights hidden from the camera,
// other rays skip lights without multiple importance sampling.
// Cycles' ray visibility of the ray in flight (path_state_ray_visibility:
// a transmitted ray is Transmission only, a singular reflection Glossy) as
// the K_EXCL_* bit that hides an object, light or the world from it. 0 for
// camera rays (K_VIS_CAMERA, K_LF_NO_CAMERA) and without K_FEAT2_LIGHT_PATH,
// which the host turns on when anything excludes a ray type.
K_INLINE uint ray_excl(PathState ps)
{
    if (!K_HAS2(K_FEAT2_LIGHT_PATH) || ps.bounce == 0u)
        return 0u;
    if ((ps.lp & K_LP_VOLUME) != 0u)
        return K_EXCL_SCATTER;
    if ((ps.lp & K_LP_TRANSMIT) != 0u)
        return K_EXCL_TRANSMIT;
    return (ps.lp & K_LP_DIFFUSE) != 0u ? K_EXCL_DIFFUSE : K_EXCL_GLOSSY;
}

K_INLINE bool lamp_visible(uint lflags, PathState ps)
{
    // MNEE (Cycles' PATH_MNEE_CULL_LIGHT_CONNECTION): a ray from a caustic caster after a
    // caustic receiver does not meet caustic lights; the walks resolved those paths.
    return ps.bounce == 0u ? (lflags & K_LF_NO_CAMERA) == 0u
                           : (lflags & K_LF_NO_MIS) == 0u && (lflags & ray_excl(ps)) == 0u &&
                                 !(K_HAS2(K_FEAT2_MNEE) && (ps.pflags & K_PP_MNEE_CULL) != 0u &&
                                   (lflags & K_LF_CAUSTICS) != 0u);
}

// The nearest point, spot or area light on the ray with 0 < t < tmax,
// other than light skip - 1 (the one the ray just went through).
K_INLINE bool lamp_next(KernelScene sc, KernelParams kp, PathState ps, uint skip, float tmax, K_OUT(uint) li,
                        K_OUT(float) t)
{
    bool any = false;
    float best = tmax;
    for (uint i = 0u; i < kp.num_lamps; i++) {
        uint id = sc.lamps[i];
        if (id + 1u == skip)
            continue;
        KLight l = sc.lights[id];
        if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_SUN)
            continue;
        uint fl = sc.instances[lamp_frame(l) - 1u].pad2;
        if (!lamp_visible(fl, ps) || link_hides_emitter(sc, kp, ps, lamp_frame(l) - 1u))
            continue;
        float tt;
        if (lamp_intersect(l, fl, ps.ro, ps.rd, 0.0f, best, tt)) {
            best = tt;
            li = id;
            any = true;
        }
    }
    t = best;
    return any;
}

// Probability that NEE from the path's last vertex picks light li.
K_INLINE float lamp_select_pdf(KernelScene sc, KernelParams kp, PathState ps, uint li)
{
    float p_light = use_light_tree(kp) ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n), 0.0f, false,
                                                   (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, ltree_set(kp, ps.link), li)
                                       : sc.light_cdf[li + 1u] - sc.light_cdf[li];
    return (1.0f - kp.env_select_prob) * p_light;
}

// Radiance the ray brings back from light li, which it meets at t (sun:
// t = K_RAY_INF), weighted against NEE (Cycles' integrate_light_forward
// and integrate_sun_lights).
K_INLINE float3 lamp_hit_radiance(KG_PARAMS, KernelParams kp, PathState ps, uint li, float t, uint dim, bool prev_delta)
{
    KLight l = sc.lights[li];
    uint fi = lamp_frame(l) - 1u;
    KInstance fr = sc.instances[fi];
    float ef = 0.0f, pdf = 0.0f;
    float3 ng, q;
    if (t >= K_RAY_INF) {
        if (!lamp_sun_hit(l, ps.rd, ef, pdf))
            return zero3();
        q = -ps.rd;
        ng = -ps.rd;
    } else {
        lamp_eval_hit(l, fr.pad2, ps.ro, ps.rd, t, oct_unpack(ps.mis_n), (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, ef,
                      pdf, ng);
        q = ps.ro + ps.rd * t;
    }
    if (!(ef > 0.0f))
        return zero3();
    float3 le = l.emission.xyz * ef;
    if (fr.pad1 != K_NO_SVM) {
        SvmPath sp = path_svm_path(kp, ps, dim, t, 0.0f);
        sp.vis = K_LP_EMISSION;
        sp.ray_length = t;
        sp.dP = 0.0f;
        Surface sq = lamp_surface(fr.pad1, fi, q, ng);
        SvmNormals sn;
        SvmClosureOut co = svm_closure_out_none();
        ClosureList L;
        L.n = 0u;
        KMaterial m = material_eval_call(KG_ARGS, kp.cam, sq, -ps.rd, sp, sn, co, L);
        le *= material_is_closure_tree(m) ? material_emission(sc, m, sq.uv) * co.pw + co.emission
                                          : material_emission(sc, m, sq.uv);
    }
    float w = prev_delta ? 1.0f : mis_power(ps.prev_pdf, lamp_select_pdf(sc, kp, ps, li) * pdf);
    return le * w;
}

// Transmittance of a shadow ray through media, volume-only boundaries
// (which update its stack) and alpha surfaces (at most sh.budget).
// A shadow catcher's split copy (sh.catcher; Cycles' intersect_shadow with
// SHADOW_CATCHER_PATH_VISIBILITY): only catchers block the ray or change its media.
K_INLINE float3 shadow_transmittance_volumes(KG_PARAMS, Camera cam, ShadowRay sh)
{
    const bool catcher = K_HAS2(K_FEAT2_CATCHER) && sh.catcher != 0u;
    // Shadow linking: objects outside the emitter's blocker sets are not there for it.
    const bool linked = K_HAS2(K_FEAT2_LINKING) && sh.link != 0u;
    const bool every = catcher || linked; // opaque surfaces come back from the closest-hit queries too
    if (!every && intersect_any(KG_ARGS, sh.o, sh.dir, sh.tmax, K_MASK_SHADOW_OPAQUE, sh.self))
        return zero3();
    RaySelf self = sh.self;
    Rng rng;
    rng.state = sh.seed;
    uint s0 = sh.vs0, s1 = sh.vs1, s2 = sh.vs2, alpha_crossed = 0u, skipped = 0u;
    float3 o = sh.o, T = one3();
    float tmax = sh.tmax;
    for (uint i = 0u; i <= K_VOL_MAX_BOUNDS + sh.budget; i++) {
        Hit h;
        bool hit = intersect_closest(KG_ARGS, o, sh.dir, tmax,
                                     every ? K_MASK_SHADOW_ALL : K_MASK_SHADOW_ALPHA | K_MASK_VOLUME, h, self);
        T *= volume_transmittance(KG_ARGS, s0, s1, s2, o, sh.dir, hit ? h.t : tmax, rng, cam);
        if (!hit || !(max3(abs3(T)) > 0.0f)) // the media's estimate may be negative
            return T;
        Surface s = surface_from_hit(sc, h, o, sh.dir);
        KMaterial m = sc.materials[s.material];
        KInstance ki = sc.instances[h.instance];
        // The emitter itself at the ray's end: arrived (Cycles skips the light's own primitive;
        // the target is only just short of it, which a restarted ray can overshoot).
        if (linked && h.instance == sh.link - 1u && h.t > tmax * 0.999f)
            return T;
        if ((catcher && (ki.pad2 & K_VIS_CATCHER) == 0u) || (linked && !shadow_link_blocks(sc, sh.link - 1u, h.instance))) {
            // another object: invisible to the copy, or not a blocker of this emitter (not
            // counted, up to 1024 of them)
            if (++skipped < 1024u)
                i--;
        } else if (every && (m.flags & K_MATF_NO_SURFACE) == 0u && (sc.meshes[ki.mesh].flags & K_MESH_HAS_ALPHA) == 0u) {
            return zero3(); // an opaque catcher or blocker
        } else if ((m.flags & K_MATF_NO_SURFACE) != 0u) {
            // Shadow visibility off: shadow rays pass the boundary without entering.
            if ((m.flags & K_MATF_VOLUME) != 0u && (sc.instances[h.instance].pad2 & K_VIS_SHADOW) != 0u)
                vstack_update(s0, s1, s2, s.material, !s.backfacing);
        } else {
            if (alpha_crossed >= sh.budget)
                return zero3();
            alpha_crossed++;
            T *= material_transmittance_at(KG_ARGS, cam, s, -sh.dir, svm_path_shadow(h.t));
            if (!(max3(abs3(T)) > 0.0f))
                return zero3();
        }
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            return T;
    }
    return zero3();
}

// The wavefront's transparent shadows (kernel/wavefront.h), split as Cycles'
// intersect_shadow and shade_shadow: k_wf_shadow_isect finds the next few
// transparent hits along the ray without shading them; k_wf_shadow_shade
// evaluates them in order (with the media between them) and sends the ray
// back if it goes on. The steps below are the bodies of shadow_transmittance
// and shadow_transmittance_volumes (no catcher or linking: the wavefront
// never has them), so both integrators give the same transmittance.
//
// Keeping the node interpreter out of the kernel that loops over ray
// queries is also what keeps Metal compiling it right: built for Amy's
// feature set, the single k_wf_shadow (traversal and interpreter inlined in
// one loop) tinted the shadows of alpha hair cards.
struct ShadowWalk {
    float3 o;     // where the next segment starts
    float tmax;   // what is left of the ray
    RaySelf self; // the surface o leaves
    float3 T;     // transmittance so far
    uint s0, s1, s2;  // volume stack (volumes)
    uint rng;     // ratio tracking's state (volumes)
    uint crossed; // alpha surfaces crossed (volumes)
    uint i;       // hits processed
};

#define K_SHW_CONTINUE 0u
#define K_SHW_DONE 1u // T is final

K_INLINE uint shadow_walk_mask(bool vols) { return vols ? K_MASK_SHADOW_ALPHA | K_MASK_VOLUME : K_MASK_SHADOW_ALPHA; }

K_INLINE ShadowWalk shadow_walk_begin(ShadowRay sh)
{
    ShadowWalk w;
    w.o = sh.o;
    w.tmax = sh.tmax;
    w.self = sh.self;
    w.T = one3();
    w.s0 = sh.vs0;
    w.s1 = sh.vs1;
    w.s2 = sh.vs2;
    w.rng = sh.seed;
    w.crossed = 0u;
    w.i = 0u;
    return w;
}

// Hit h, found from w.o along the ray (mask shadow_walk_mask): one turn of
// the loop in shadow_transmittance, or in shadow_transmittance_volumes.
template <uint NM = K_NODE_MASK_ALL>
K_INLINE uint shadow_walk_hit(KG_PARAMS, Camera cam, ShadowRay sh, bool vols, K_OUT(ShadowWalk) w, Hit h)
{
    if (!vols && w.i >= sh.budget) {
        w.T = zero3();
        return K_SHW_DONE;
    }
    Surface s = surface_from_hit(sc, h, w.o, sh.dir);
    if (vols) {
        Rng rng;
        rng.state = w.rng;
        w.T *= volume_transmittance(KG_ARGS, w.s0, w.s1, w.s2, w.o, sh.dir, h.t, rng, cam);
        w.rng = rng.state;
        if (!(max3(abs3(w.T)) > 0.0f)) // the media's estimate may be negative
            return K_SHW_DONE;
        KMaterial m = sc.materials[s.material];
        if ((m.flags & K_MATF_NO_SURFACE) != 0u) {
            // Shadow visibility off: shadow rays pass the boundary without entering.
            if ((m.flags & K_MATF_VOLUME) != 0u && (sc.instances[h.instance].pad2 & K_VIS_SHADOW) != 0u)
                vstack_update(w.s0, w.s1, w.s2, s.material, !s.backfacing);
        } else {
            if (w.crossed >= sh.budget) {
                w.T = zero3();
                return K_SHW_DONE;
            }
            w.crossed++;
            w.T *= material_transmittance_at<NM>(KG_ARGS, cam, s, -sh.dir, svm_path_shadow(h.t));
            if (!(max3(abs3(w.T)) > 0.0f)) {
                w.T = zero3();
                return K_SHW_DONE;
            }
        }
    } else {
        w.T *= material_transmittance_at<NM>(KG_ARGS, cam, s, -sh.dir, svm_path_shadow(h.t));
        if (!(max3(w.T) > 0.0f)) {
            w.T = zero3();
            return K_SHW_DONE;
        }
    }
    w.o = offset_surface(s, -s.ng);
    w.self = ray_self_of(s);
    w.tmax -= h.t;
    if (!(w.tmax > 0.0f))
        return K_SHW_DONE;
    if (vols && w.i >= K_VOL_MAX_BOUNDS + sh.budget) {
        w.T = zero3();
        return K_SHW_DONE;
    }
    w.i++;
    return K_SHW_CONTINUE;
}

// No hit left between w.o and the ray's end.
K_INLINE void shadow_walk_miss(KG_PARAMS, Camera cam, ShadowRay sh, bool vols, K_OUT(ShadowWalk) w)
{
    if (!vols)
        return;
    Rng rng;
    rng.state = w.rng;
    w.T *= volume_transmittance(KG_ARGS, w.s0, w.s1, w.s2, w.o, sh.dir, w.tmax, rng, cam);
    w.rng = rng.state;
}

// A shadow ray's transmittance.
K_INLINE float3 shadow_ray_T(KernelParams kp, KG_PARAMS, ShadowRay sh)
{
    if (has_volumes(kp) || (K_HAS2(K_FEAT2_CATCHER) && sh.catcher != 0u) || (K_HAS2(K_FEAT2_LINKING) && sh.link != 0u))
        return shadow_transmittance_volumes(KG_ARGS, kp.cam, sh);
    // Alpha materials, and thin walls (K_FEAT_CL_EXTRA; K_MATF_THIN_GLASS
    // meshes carry K_MESH_HAS_ALPHA too).
    return shadow_transmittance(KG_ARGS, kp.cam, sh.o, sh.dir, sh.tmax, sh.budget,
                                (K_HAS(K_FEAT_ALPHA) || K_HAS(K_FEAT_CL_EXTRA)) && kp.has_alpha != 0u, sh.self);
}

// What a shadow ray with transmittance T adds.
K_INLINE float3 shadow_ray_add(KernelParams kp, ShadowRay sh, float3 T)
{
    return max3(abs3(T)) > 0.0f ? clamp_light(kp, sh.contrib * T, sh.indirect != 0u) : zero3();
}

// Traces a shadow ray from path_shade and returns what it adds.
K_INLINE float3 shadow_ray_trace(KernelParams kp, KG_PARAMS, ShadowRay sh)
{
    return shadow_ray_add(kp, sh, shadow_ray_T(kp, KG_ARGS, sh));
}

// Cycles' surface_shader_ao: the diffuse closures' (CLOSURE_IS_BSDF_DIFFUSE, sheen included)
// total weight, and their normal averaged by weight (N: the shading normal if none).
K_INLINE float3 surface_ao_weight(Bsdf b, K_THREAD_REF(ClosureList) L, float3 ns, K_OUT(float3) N)
{
    float3 w = b.diffuse_weight;
    float3 n = b.N * fabs(avg3(b.diffuse_weight));
    if (K_HAS(K_FEAT_SHEEN)) {
        w += b.sheen.weight;
        n += b.N_sheen * fabs(avg3(b.sheen.weight));
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            uint t = L.cl[k].type;
            if (t == K_CL_LAMBERT || t == K_CL_TRANSLUCENT || t == K_CL_OREN_NAYAR || t == K_CL_ROUGH_TRANSLUCENT ||
                t == K_CL_DIFFUSE_TOON || t == K_CL_SHEEN) {
                w += L.cl[k].weight;
                n += L.cl[k].N * fabs(avg3(L.cl[k].weight));
            }
        }
    float l = length(n);
    N = l > 0.0f ? n / l : ns;
    return w;
}

// Cycles' integrate_surface_mnee past its tests: the manifold walk from receiver surface s
// towards caustic light sample ls (light: its index). mres: the walk's caustic, on success.
K_INLINE bool mnee_receiver_walk(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, Surface s, LightSample ls, uint light,
                                 uint dim, bool transmits, K_OUT(MneeResult) mres)
{
    KLight l;
    l.p0 = l.e1 = l.e2 = l.emission = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint lflags = 0u;
    MneeLight ml;
    ml.type = K_LIGHT_TRIANGLE;
    ml.sphere = false;
    if (ls.kind != K_LS_ENV) {
        l = sc.lights[light];
        lflags = sc.instances[lamp_frame(l) - 1u].pad2;
        ml.type = uint(K_FLOAT_AS_INT(l.p0.w));
        ml.sphere = (lflags & K_LF_SPHERE) != 0u && l.e2.y > 0.0f;
    }
    ml.fixed = ls.kind == K_LS_ENV || ls.kind == K_LS_SUN || ls.kind == K_LS_DISTANT ||
               (ml.type == K_LIGHT_AREA && l.e1.w == 0.0f);
    ml.q = ls.q;
    ml.ng = ls.nq;
    ml.d = ls.wi;
    bool distant = ml.fixed && ml.type != K_LIGHT_AREA;
    ml.L = distant ? ls.le : ls.le / ls.eval_fac;
    ml.p_select = ls.p_select;
    ml.pdf_fixed = ls.pdf;
    MneeReceiver rc;
    rc.p = s.p;
    rc.ng = s.ng;
    rc.o_up = offset_surface(s, s.ng);
    rc.o_dn = offset_surface(s, -s.ng);
    rc.time = s.time;
    rc.rand_wavelength = path_wavelength_u(kp, ps);
    rc.spectral = (ps.flags & K_PATH_SPECTRAL) != 0u;
    // Cycles samples the microfacet normals with the BSDF's numbers (PRNG_SURFACE_BSDF),
    // which the BSDF sample below draws again.
    Rng rng_saved = ps.rng;
    float3 uh = path_rng_3d(kp, ps, dim + K_DIM_BSDF);
    ps.rng = rng_saved;
    // The nodes see Cycles' walk state: no ray type, one diffuse bounce further.
    SvmPath msp = path_svm_path(kp, ps, dim, 0.0f, 0.0f);
    msp.vis = 0u;
    msp.depths = ps.depths + 1u;
    return mnee_sample(KG_ARGS, kp, rc, ml, l, lflags, make_float2(uh.x, uh.y), msp,
                       (ps.depths >> 16u) & 0xFFu, ps.depths & 0xFFu, ps.bounce, K_HAS2(K_FEAT2_BOUNCES),
                       transmits, ps.pflags, mres);
}

// A receiver's walk done ahead of shading (the wavefront's k_wf_mnee, Cycles'
// DEVICE_KERNEL_INTEGRATOR_INTERSECT_MNEE): `info` bits, and on success the result and the
// light sample shading reuses (Cycles' integrator_state_read_mnee).
#define K_MNEE_PRE_RAN 1u   // mnee_sample ran: K_PP_MNEE_VALID takes bit 1
#define K_MNEE_PRE_VALID 2u
#define K_MNEE_PRE_OK 4u    // the walk succeeded
#define K_MNEE_PRE_KIND_SHIFT 3u // ls.kind, 3 bits
#define K_MNEE_PRE_NO_SHADOW 64u
#define K_MNEE_PRE_EXCL_SHIFT 8u // ls.excl, 12 bits
struct MneePre {
    uint info;
    uint light;
    MneeResult res;
};
K_INLINE MneePre mnee_pre_none()
{
    MneePre m;
    m.info = 0u;
    m.light = K_NO_LIGHT;
    return m;
}

// Cycles' integrate_surface_mnee for the path's hit, ahead of shading: on a caustic
// receiver, the light sample path_shade draws (the same numbers; Cycles samples it before
// the shader too, so the light pick sees the unbumped normal and no closures) and, for a
// caustic light, the manifold walk. With the PCG sampler, numbers of its own: path_shade
// then reuses this light sample, as Cycles' shade_surface does.
K_INLINE MneePre mnee_precompute(KernelParams kp, KG_PARAMS, PathState ps, Hit hit)
{
    MneePre pre = mnee_pre_none();
    if (!K_HAS2(K_FEAT2_MNEE) || kp.use_caustics == 0u || (ps.flags & K_PATH_CATCHER_PASS) != 0u ||
        (kp.env_width == 0u && kp.num_lights == 0u) ||
        (sc.instances[hit.instance].pad2 & K_VIS_CAUSTIC_RECEIVER) == 0u)
        return pre;
    if (kp.sobol_length == 0u && kp.sobol_pixel_seed == 0u)
        ps.rng.state ^= 0x5bd1e995u;
    const uint dim = path_dim_base(ps);
    Surface s = surface_from_hit(sc, hit, ps.ro, ps.rd);
    if (K_HAS2(K_FEAT2_DISPERSION) && (s.mflags & K_MATF_DISPERSION) != 0u)
        s.rand_wavelength = path_wavelength_u(kp, ps);
    const KMaterial mat = sc.materials[s.material];
    const bool sss_exit = K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u;
    const bool transmits =
        !sss_exit && ((K_HAS(K_FEAT_GLASS) && saturatef(mat.transmission) > 1e-5f) || material_is_closure_tree(mat));
    const float3 ul = path_rng_3d(kp, ps, dim + K_DIM_LIGHT);
    float p_select = 0.0f;
    const uint light = select_light(sc, kp, s.p, s.ns, transmits, ul.x, p_select,
                                    ltree_set(kp, link_receiver(sc, kp, hit.instance)));
    LightSample ls = sample_light(KG_ARGS, kp, s.p, s.ns, transmits, light, p_select, ul.x, ul.y, ul.z,
                                  path_svm_path(kp, ps, dim, 0.0f, 0.0f), s.time);
    if (!(ls.pdf > 0.0f) || !mnee_caustic_light(sc, kp, ls, light) || dot(ls.wi, s.ns) < 0.0f ||
        !(ls.eval_fac > 0.0f) || !(ls.p_select > 0.0f))
        return pre;
    MneeResult mres;
    const bool ok = mnee_receiver_walk(kp, KG_ARGS, ps, s, ls, light, dim, transmits, mres);
    pre.info = K_MNEE_PRE_RAN | ((ps.pflags & K_PP_MNEE_VALID) != 0u ? K_MNEE_PRE_VALID : 0u);
    if (ok) {
        pre.info |= K_MNEE_PRE_OK | (min(ls.kind, 7u) << K_MNEE_PRE_KIND_SHIFT) |
                    (ls.no_shadow ? K_MNEE_PRE_NO_SHADOW : 0u) | ((ls.excl & 0xFFFu) << K_MNEE_PRE_EXCL_SHIFT);
        pre.light = light;
        pre.res = mres;
    }
    return pre;
}

// sh2: Fast GI Add's AO ray (render_sample traces it; the wavefront never runs Fast GI).
// kMneeInline false (the wavefront's k_wf_shade): shadow caustics come from `pre` (k_wf_mnee)
// instead of a walk here, which keeps the walk's code out of the shade kernel, as Cycles.
template <bool kMneeInline = true>
K_INLINE bool path_shade(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps, bool found, K_OUT(Hit) hit,
                         K_OUT(ShadowRay) sh, K_OUT(ShadowRay) sh2, K_OUT(PassSample) po, K_OUT(SssWalk) walk,
                         MneePre pre = mnee_pre_none())
{
    sh2.contrib = zero3();
    sh2.pkind = K_PP_NONE;
    pass_clear(po);
    bool passes = K_HAS(K_FEAT_PASSES) && kp.passes != 0u;
    sh.contrib = zero3();
    sh.pkind = K_PP_NONE;
    sh.o = zero3();
    sh.self = ray_self_none(ps.self.time);
    sh.dir = make_float3(0.0f, 0.0f, 1.0f);
    sh.tmax = 0.0f;
    sh.budget = 0u;
    sh.vs0 = K_VOL_STACK_EMPTY;
    sh.vs1 = K_VOL_STACK_EMPTY;
    sh.vs2 = K_VOL_STACK_EMPTY;
    sh.seed = 0u;
    sh.catcher = 0u;
    sh.link = 0u;
    sh.indirect = 0u;
    bool prev_delta = (ps.flags & K_PATH_PREV_DELTA) != 0u;
    uint dim = path_dim_base(ps);
    // Cycles counts light reaching the first hit (camera ray or its
    // vertex's scattered ray) as direct for clamping.
    bool clamp_indirect = ps.bounce > 1u;
    bool volumes = has_volumes(kp);
    bool in_medium = volumes && !vstack_empty(ps.vs0, ps.vs1, ps.vs2) && (ps.flags & K_PATH_SSS_EXIT) == 0u;
    float vlimit = K_HAS(K_FEAT_CAUSTICS) ? (clamp_indirect ? kp.clamp_indirect : kp.clamp_direct) : 0.0f;
    float t_surf = found ? hit.t : path_tmax_ao(sc, kp, ps);

    // A light with a size in front of the surface (K_FEAT2_LIGHTS): as in
    // Cycles (shade_light), the media are tracked up to it, its emission
    // is added, and the ray goes on past it as a transparent bounce (the
    // next call skips that light, which Cycles does by raising tmin).
    uint skip_lamp = ps.flags >> K_PATH_LAMP_SHIFT;
    ps.flags &= (1u << K_PATH_LAMP_SHIFT) - 1u;
    uint lamp_li = 0u;
    float t_seg = t_surf;
    // Baking without direct light (Cycles' integrator_intersect_skip_lights): the first bounce's
    // ray meets no lights and, missing, ends (the light samples it would balance were dropped).
    const bool bake_skip_lights = K_HAS2(K_FEAT2_BAKE) && (kp.bake_filter & K_BAKE_NO_DIRECT) != 0u && ps.bounce == 1u;
    bool lamp_hit = K_HAS2(K_FEAT2_LIGHTS) && kp.num_lamps > 0u && (ps.flags & K_PATH_SSS_EXIT) == 0u &&
                    !bake_skip_lights && lamp_next(sc, kp, ps, skip_lamp, t_surf, lamp_li, t_seg);

    // The media along the ray up to the hit (or that light): emission, and
    // maybe a scattering event before it.
    const bool catcher_stop = K_HAS2(K_FEAT2_CATCHER) && (ps.flags & K_PATH_CATCHER_STOP) != 0u;
    ps.flags &= ~K_PATH_CATCHER_STOP;
    if (in_medium) {
        float t = 0.0f;
        uint vm = K_VOL_EMPTY;
        VolNee vn;
        vn.ok = 0u;
        bool scat = false;
        if ((ps.flags & K_PATH_VOL_DONE) == 0u) {
            // The light for the segment's direct light, then the media:
            // analytic if all are homogeneous (stage A), else tracked.
            VolDirect vd = vol_direct_setup(kp, KG_ARGS, ps, t_seg, vn);
            if (vol_homogeneous(sc, ps.vs0, ps.vs1, ps.vs2))
                scat = volume_homogeneous_segment(kp, KG_ARGS, ps, t_seg, vlimit, vd, t, vm, vn);
            else
                scat = volume_heterogeneous_segment(kp, KG_ARGS, ps, t_seg, vlimit, vd, t, vm, vn);
        }
        ps.flags &= ~K_PATH_VOL_DONE;
        if (scat || vn.ok != 0u) {
            const bool feat = passes && (ps.flags & K_PATH_FEATURES) != 0u;
            const float3 feat_tp = ps.feat_tp;
            // Cycles writes no depth at a volume scatter: up to the last boundary crossed.
            if (K_HAS2(K_FEAT2_PASSES) && feat && scat)
                film_denoise_depth(kp, KG_ARGS, ps, ps.feat_d, false);
            bool alive = volume_scatter(kp, KG_ARGS, ps, t, vm, sh, vn, scat);
            if (scat) {
                // Cycles' film_write_denoising_features_volume: a scatter ends the features with
                // the medium's albedo and the view direction as the normal. The single-scattering
                // albedo of a constant medium (graph media: white).
                if (feat) {
                    const KMaterial vmat = sc.materials[vm];
                    const float3 ss = vmat.vol_scatter.xyz, st = vmat.vol_extinction.xyz;
                    const bool known = !vol_is_graph(vmat) && max3(st) > 0.0f;
                    const float3 alb = known ? make_float3(st.x > 0.0f ? ss.x / st.x : 1.0f, st.y > 0.0f ? ss.y / st.y : 1.0f,
                                                           st.z > 0.0f ? ss.z / st.z : 1.0f)
                                             : one3();
                    po.albedo += feat_tp * alb;
                    po.dnormal += make_float3(0.0f, 0.0f, -1.0f) * avg3(feat_tp);
                }
                return alive;
            }
        }
        if (!(max3(ps.throughput) > 0.0f))
            return false;
        // The segment's shadow ray is this call's: the hit is shaded in
        // the next call (the caller finds it again). So is a shadow catcher's.
        if (max3(sh.contrib) > 0.0f || catcher_stop) {
            ps.flags |= K_PATH_VOL_DONE | (skip_lamp << K_PATH_LAMP_SHIFT);
            return true;
        }
    }

    // Light met by the ray, or on a miss the suns with an angular diameter
    // (Cycles' integrate_sun_lights); one call site, so the light's graph
    // is inlined once.
    if (K_HAS2(K_FEAT2_BAKE) && bake_skip_lights && !found)
        return false;
    if (K_HAS2(K_FEAT2_LIGHTS) && (lamp_hit || !found)) {
        uint n = lamp_hit ? 1u : kp.num_lamps;
        for (uint i = 0u; i < n; i++) {
            uint id = lamp_li;
            float t = t_seg;
            if (!lamp_hit) {
                id = sc.lamps[i];
                t = K_RAY_INF;
                KLight l = sc.lights[id];
                if (K_FLOAT_AS_INT(l.p0.w) != K_LIGHT_SUN || !(l.e1.w > 0.0f) ||
                    !lamp_visible(sc.instances[lamp_frame(l) - 1u].pad2, ps) ||
                    link_hides_emitter(sc, kp, ps, lamp_frame(l) - 1u))
                    continue;
            }
            float3 c = clamp_light(kp, ps.throughput * lamp_hit_radiance(KG_ARGS, kp, ps, id, t, dim, prev_delta),
                                   clamp_indirect);
            ps.radiance += c;
            if (K_HAS2(K_FEAT2_PASSES))
                film_light(kp, KG_ARGS, ps, c, K_FP_EMISSION, film_inst_lgroup(KG_ARGS, light_emitter(sc, id)));
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }
        if (lamp_hit) {
            ps.transparent++;
            if (ps.transparent >= kp.max_transparent_bounces)
                return false;
            ps.ro = ps.ro + ps.rd * t_seg;
            if (K_HAS2(K_FEAT2_DIFF))
                ps.dP = ps.dP + t_seg * ps.dD;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                ps.tofs += t_seg;
            ps.flags |= (lamp_li + 1u) << K_PATH_LAMP_SHIFT;
            return true;
        }
    }

    if (!found) {
        if (K_HAS2(K_FEAT2_PASSES)) {
            film_data_background(kp, KG_ARGS, ps);
            if (passes)
                film_denoise_depth(kp, KG_ARGS, ps, ps.feat_d, true);
        }
        // Background seen from the camera: Cycles clears Depth/Position.
        if (passes && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u &&
            (kp.passes & (K_PASS_DEPTH | K_PASS_POSITION)) != 0u) {
            po.pos_depth = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            po.has_pos_depth = 1u;
        }
        // Ray visibility Camera off: camera rays (through transparent
        // surfaces too) see nothing (Cycles' SHADER_EXCLUDE_CAMERA).
        const bool hidden = K_HAS2(K_FEAT2_LIGHT_OPTS) &&
                            ((ps.bounce == 0u && (kp.world_lamp & K_LF_NO_CAMERA) != 0u) ||
                             (kp.world_lamp & ray_excl(ps)) != 0u); // the other ray types

        // Film > Transparent (Cycles' integrate_background): a path that
        // crossed only transparency adds its throughput to the
        // transparency and no background.
        const bool transparent_bg =
            K_HAS2(K_FEAT2_HOLDOUT) && kp.film_transparent != 0u && (ps.flags & K_PATH_TRANSPARENT_BG) != 0u;
        if (transparent_bg) {
            if (passes && (kp.passes & K_PASS_ALPHA) != 0u)
                po.transparent += avg3(ps.throughput);
            // Cycles still shades the world for its Environment pass (eval_background).
            if (!film_on(kp, KG_ARGS) || kp.fpass[K_FP_BACKGROUND] == K_FP_UNUSED)
                return false;
        }
        // MNEE (Cycles' shade_background): a ray culled from caustic lights skips a caustic
        // world that is a light.
        const bool mnee_cull = K_HAS2(K_FEAT2_MNEE) && (ps.pflags & K_PP_MNEE_CULL) != 0u &&
                               kp.env_select_prob > 0.0f && (kp.world_lamp & K_LF_CAUSTICS) != 0u;
        if (K_HAS(K_FEAT_ENV) && kp.env_width > 0u && !hidden && !mnee_cull) {
            // Cycles' background: ray length FLT_MAX, dP the ray's dD, and
            // the path's flags plus PATH_RAY_EMISSION (Ray Depth + 1).
            SvmPath bsp = path_svm_path(kp, ps, dim, 3.4e38f, K_HAS2(K_FEAT2_DIFF) ? ps.dD : 0.0f);
            bsp.vis |= K_LP_EMISSION;
            bsp.aov = film_aov(kp, KG_ARGS, ps);
            float3 le = env_radiance(KG_ARGS, kp, ps.rd, bsp, ps.ro, ps.bounce == 0u);
            if (fast_gi_ao_bounce(kp, ps)) // Cycles' shade_background: the world scaled by the AO Factor
                le *= kp.ao_factor;
            float w = 1.0f;
            if (!prev_delta && kp.env_select_prob > 0.0f)
                w = mis_power(ps.prev_pdf, kp.env_select_prob * world_light_pdf(sc, kp, ps.ro, ps.rd));
            float3 c = clamp_light(kp, ps.throughput * le * w, clamp_indirect);
            if (K_HAS2(K_FEAT2_PASSES))
                film_light(kp, KG_ARGS, ps, c, K_FP_BACKGROUND, kp.world_lgroup);
            if (transparent_bg)
                return false;
            ps.radiance += c;
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }
        return false;
    }

    Surface s = surface_from_hit(sc, hit, ps.ro, ps.rd);
    if (K_HAS2(K_FEAT2_DISPERSION) && (s.mflags & K_MATF_DISPERSION) != 0u)
        s.rand_wavelength = path_wavelength_u(kp, ps);
    KMaterial mat = sc.materials[s.material];
    float3 wi = -ps.rd;
    // Cycles' differential_transfer_compact: the hit's footprint.
    float s_dP = K_HAS2(K_FEAT2_DIFF) ? ps.dP + hit.t * ps.dD : 0.0f;

    // An object hidden from this ray type (its ray visibility): Cycles'
    // traversal never reports it, so the ray goes straight on, with no
    // bounce, transparency or medium change.
    // The shadow catcher's split copy sees only catchers (Cycles' SHADOW_CATCHER_PATH_VISIBILITY).
    if ((K_HAS2(K_FEAT2_LIGHT_PATH) && (ps.flags & K_PATH_SSS_EXIT) == 0u &&
         (sc.instances[hit.instance].pad2 & ray_excl(ps)) != 0u) ||
        (K_HAS2(K_FEAT2_CATCHER) && (ps.flags & K_PATH_CATCHER_PASS) != 0u &&
         (sc.instances[hit.instance].pad2 & K_VIS_CATCHER) == 0u)) {
        ps.ro = offset_surface(s, -s.ng);
        ps.self = ray_self_of(s);
        ps.dP = s_dP;
        ps.tofs += hit.t;
        return true;
    }
    SvmNormals svm_n = svm_normals_none();
    Bsdf bsdf;
    ClosureList closures;

    // Volume-only boundary: enter or leave its medium and go straight on.
    if (volumes && (mat.flags & K_MATF_NO_SURFACE) != 0u) {
        // A volume object hidden from the camera: camera rays (bounce 0, through
        // transparency too) pass its boundary without entering (Cycles' visibility test).
        bool seen = ps.bounce > 0u || (sc.instances[hit.instance].pad2 & K_VIS_CAMERA) != 0u;
        if ((mat.flags & K_MATF_VOLUME) != 0u && seen)
            vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);
        ps.vbounds++;
        if (ps.vbounds > K_VOL_MAX_BOUNDS)
            return false;
        if ((ps.flags & K_PATH_FEATURES) != 0u)
            ps.feat_d = length(s.p - ps.mis_origin); // Denoising Depth so far on this line
        ps.ro = offset_surface(s, -s.ng);
        ps.self = ray_self_of(s);
        ps.dP = s_dP;
        if (K_HAS2(K_FEAT2_LIGHT_PATH))
            ps.tofs += hit.t;
        return true;
    }
    // Fast GI past its bounces: emission and transparency only (Cycles' PATH_RAY_TERMINATE_AFTER_TRANSPARENT;
    // without either it ends the path in intersect_closest, which adds nothing more).
    bool beyond_limits = ps.bounce > kp.max_bounces || (volumes && ps.vbounce > kp.max_volume_bounces) ||
                         fast_gi_ao_bounce(kp, ps);
    // Cycles' per-type limits (path_state_next; its host adds 1 to each).
    if (K_HAS2(K_FEAT2_BOUNCES))
        beyond_limits = beyond_limits || (ps.depths & 0xFFu) > (kp.bounce_limits & 0x3FFu) ||
                        ((ps.depths >> 8u) & 0xFFu) > ((kp.bounce_limits >> 10u) & 0x3FFu) ||
                        ((ps.depths >> 16u) & 0xFFu) > ((kp.bounce_limits >> 20u) & 0x3FFu);
    uint caustics_off = K_HAS(K_FEAT_CAUSTICS) && (ps.flags & K_PATH_DIFFUSE_RAY) != 0u ? kp.caustics : 0u;
    closures.n = 0u;
    SvmClosureOut co = svm_closure_out_none();
    if (K_HAS(K_FEAT_SVM) && (mat.flags & K_MATF_SVM) != 0u) {
        SvmPath msp = path_svm_path(kp, ps, dim, hit.t, s_dP);
        msp.aov = film_aov(kp, KG_ARGS, ps);
        mat = material_eval(KG_ARGS, kp.cam, s, wi, msp, svm_n, co, closures, true, caustics_off);
    }
    bool cl_tree = material_is_closure_tree(mat);

    // Choose the NEE light before the BSDF is built: the tree traversal
    // then runs while little else is live (it costs registers in the whole
    // kernel otherwise). The numbers are drawn in the same order as before:
    // u_alpha, then u0..u2 only if the path scatters here.
    bool sss_exit = K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u;
    float a = 1.0f, u_alpha = 0.0f;
    // Closure trees: the Principled alpha a_p, and the transparent closures
    // (with Principled's 1 - alpha) picked with probability p_t against
    // the others' sample weights (Principled's estimated by its weight).
    float a_p = 1.0f, p_t = 0.0f;
    float3 T_cl = zero3();
    if (!sss_exit) {
        a = material_alpha(sc, mat, s.uv);
        if (cl_tree) {
            a_p = a;
            T_cl = co.transparent + co.portal + one3() * (co.pw * (1.0f - a_p));
            float t = max(avg3(T_cl), 0.0f);
            float sw = co.pw * a_p + avg3(co.sss_weight);
            for (uint k = 0u; k < closures.n; k++)
                sw += closures.cl[k].sample_weight;
            p_t = t > 0.0f ? t / (t + sw) : 0.0f;
            a = 1.0f - p_t;
        }
        u_alpha = path_rng_1d(kp, ps, dim + K_DIM_ALPHA);
    }
    const float a_emit = a; // emission's alpha factor (graphs without closure trees)
    // Baking (Cycles' FILTER_CLOSURE_TRANSPARENT): where the path starts its transparency is a
    // holdout, so nothing passes through and the texel's alpha is the surface's.
    const bool bake_hold = K_HAS2(K_FEAT2_BAKE) && kp.bake != 0u && ps.bounce == 0u && !sss_exit;
    // Holdout (Cycles' integrate_surface_holdout), on paths that crossed
    // only transparency: Holdout closures add their weight times the
    // throughput to the transparency, and end the path at weight 1. An
    // object holdout is all holdout but its transparency, through which
    // alone the path goes on.
    if (K_HAS2(K_FEAT2_HOLDOUT) && !sss_exit && (ps.flags & K_PATH_TRANSPARENT_BG) != 0u) {
        const bool obj_holdout = (sc.instances[hit.instance].pad2 & K_VIS_HOLDOUT) != 0u;
        float3 T = cl_tree ? T_cl : one3() * (1.0f - a);
        float3 hw = obj_holdout ? make_float3(saturatef(1.0f - T.x), saturatef(1.0f - T.y), saturatef(1.0f - T.z))
                                : co.holdout;
        if (K_HAS2(K_FEAT2_BAKE) && bake_hold && !obj_holdout)
            hw += cl_tree ? T_cl - co.portal : T; // a Ray Portal is no transparent closure

        if (max3(hw) > 0.0f || obj_holdout) {
            if (passes && (kp.passes & K_PASS_ALPHA) != 0u)
                po.transparent += avg3(hw * ps.throughput);
            if (obj_holdout) {
                if (!(max3(T) > 0.0f))
                    return false;
                ps.transparent++;
                if (ps.transparent > kp.max_transparent_bounces)
                    return false;
                ps.throughput *= T;
                if (!transparent_rr(kp, ps))
                    return false;
                if (volumes && (mat.flags & K_MATF_VOLUME) != 0u)
                    vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);
                ps.ro = offset_surface(s, -s.ng);
                ps.self = ray_self_of(s);
                if (ps.bounce > 0u)
                    mnee_ray_flags(sc, kp, ps, hit.instance);
                ps.dP = s_dP;
                if (K_HAS2(K_FEAT2_LIGHT_PATH))
                    ps.tofs += hit.t;
                return true;
            }
            if (hw.x >= 1.0f && hw.y >= 1.0f && hw.z >= 1.0f)
                return false;
        }
    }
    // A baked surface's alpha weights its closures instead (a graph's Principled alpha is in them).
    float bake_tp = 1.0f;
    if (K_HAS2(K_FEAT2_BAKE) && bake_hold) {
        bake_tp = cl_tree ? 1.0f : a;
        a = 1.0f;
        p_t = 0.0f;
    }
    bool scatters = sss_exit || (!(K_HAS(K_FEAT_ALPHA) && u_alpha >= a) && !beyond_limits);
    bool transmits = !sss_exit && ((K_HAS(K_FEAT_GLASS) && saturatef(mat.transmission) > 1e-5f) || cl_tree);
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, p_select = 0.0f;
    uint light = K_NO_LIGHT;
    if (scatters) {
        float3 ul = path_rng_3d(kp, ps, dim + K_DIM_LIGHT);
        u0 = ul.x;
        u1 = ul.y;
        u2 = ul.z;
        light = select_light(sc, kp, s.p, s.ns, transmits, u0, p_select,
                             ltree_set(kp, link_receiver(sc, kp, hit.instance)));
        // Baking without direct light (Cycles' FILTER_CLOSURE_DIRECT_LIGHT): none where it starts.
        if (K_HAS2(K_FEAT2_BAKE) && (kp.bake_filter & K_BAKE_NO_DIRECT) != 0u && ps.bounce == 0u)
            light = K_NO_LIGHT;
        // Light linking (Cycles' light_sample rejection; its trees per light set only make
        // fewer samples go to waste).
        if (K_HAS2(K_FEAT2_LINKING) &&
            !light_link_match(sc, kp, link_receiver(sc, kp, hit.instance), light_emitter(sc, light)))
            light = K_NO_LIGHT;
    }

    if (sss_exit) {
        // Subsurface exit: no emission, alpha or passes; the entry vertex
        // already passed the bounce limit.
        ps.flags &= ~K_PATH_SSS_EXIT;
        subsurface_exit_setup(sc, mat, s, wi, svm_n, bsdf, closures);
    } else {
        // Camera rays are those that only crossed transparency (Cycles'
        // PATH_RAY_VISIBILITY_CAMERA): bounce 0.
        float3 le = principled_setup(sc, mat, s, wi, svm_n, bsdf, closures, caustics_off, cl_tree ? co.pw * a_p : 1.0f,
                                     ps.bounce > 0u);
        // Cycles' update_path_throughput_for_dispersion: the path is one wavelength from here
        // on (its direct light too).
        if (K_HAS2(K_FEAT2_DISPERSION) && (bsdf.dispersion || co.dispersion) && (ps.flags & K_PATH_SPECTRAL) == 0u) {
            ps.throughput *= dispersion_throughput_weight(sc.lut, s.rand_wavelength);
            ps.flags |= K_PATH_SPECTRAL;
        }
        float ea = a_emit; // emission factor: alpha (closure trees: in le)
        if (cl_tree) {
            svm_subsurface_setup(co, bsdf, closures, co.pw > 0.0f);
            le += co.emission;
            ea = 1.0f;
        }
        // Baking (Cycles' surface_shader_prepare_closures): the bake's Contributions. Emission off
        // on every surface; diffuse, glossy and transmission closures dropped where it starts.
        if (K_HAS2(K_FEAT2_BAKE) && kp.bake_filter != 0u) {
            if ((kp.bake_filter & K_BAKE_NO_EMISSION) != 0u)
                le = zero3();
            if (ps.bounce == 0u)
                bsdf_bake_filter(bsdf, closures, kp.bake_filter & (K_EXCL_DIFFUSE | K_EXCL_GLOSSY | K_EXCL_TRANSMIT));
        }
        // Christensen-Burley after a diffuse bounce: diffuse instead, as
        // in Cycles (disk probes then mostly miss, and the look is lost).
        if (K_HAS(K_FEAT_BURLEY) && bsdf.sss_method == K_SSS_METHOD_BURLEY && bsdf.sss_sample_weight > 0.0f &&
            (ps.flags & K_PATH_DIFFUSE_ANCESTOR) != 0u) {
            bsdf_push(closures, svm_closure_lambert(bsdf.sss_weight, bsdf.Nv, K_CL_LAMBERT));
            bsdf.sss_weight = zero3();
            bsdf.sss_sample_weight = 0.0f;
        }

        // Emission (two-sided), attenuated by alpha; negative too, as Cycles adds any
        // non-zero emission closure.
        if (max3(abs3(le)) > 0.0f && ea > 0.0f && !link_hides_emitter(sc, kp, ps, hit.instance)) {
            float w = 1.0f;
            uint loff = sc.instances[hit.instance].light_offset;
            uint li = loff != K_NO_LIGHT ? sc.tri_lights[loff + hit.prim] : K_NO_LIGHT;
            if (!prev_delta && li != K_NO_LIGHT) {
                float3 tp0, te1, te2;
                float tarea = tri_light_at(sc, sc.lights[li], s.time, tp0, te1, te2);
                // A one-sided emitter seen from its other side is no light there: no MIS
                // (Cycles' light_sample_mis_weight_forward_surface, SD_MIS_FRONT/BACK).
                if (tri_light_emits(sc.lights[li], te1, te2, -ps.rd)) {
                    // As likely as NEE from the previous vertex would have chosen it.
                    float3 d = s.p - ps.mis_origin;
                    float p_light = use_light_tree(kp)
                                        ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n), 0.0f, false,
                                                    (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, ltree_set(kp, ps.link), li)
                                        : sc.light_cdf[li + 1u] - sc.light_cdf[li];
                    float p_select = (1.0f - kp.env_select_prob) * p_light;
                    w = mis_power(ps.prev_pdf, tri_light_pdf(p_select, ps.mis_origin, tp0, te1, te2, tarea, dot(d, d),
                                                             fabs(dot(s.ng, ps.rd))));
                }
            }
            float3 c = clamp_light(kp, ps.throughput * le * (ea * w), clamp_indirect);
            ps.radiance += c;
            if (K_HAS2(K_FEAT2_PASSES))
                film_light(kp, KG_ARGS, ps, c, K_FP_EMISSION, film_inst_lgroup(KG_ARGS, hit.instance));
            if (passes && (ps.flags & K_PATH_FEATURES) != 0u)
                po.albedo += ps.feat_tp * c;
        }

        if (K_HAS2(K_FEAT2_BAKE) && bake_tp != 1.0f)
            ps.throughput *= bake_tp;
        // Baking: Normal (with bump) and Roughness, as Cycles' film_write_data_passes.
        if (K_HAS2(K_FEAT2_BAKE) && kp.bake != 0u && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u) {
            const uint bt = kp.bake & K_BAKE_TYPE_MASK;
            if (bt == K_BAKE_NORMAL)
                film_add(kp, KG_ARGS, ps.pixel, K_FP_BAKE, pass_average_normal(bsdf, closures));
            else if (bt == K_BAKE_ROUGHNESS)
                film_add(kp, KG_ARGS, ps.pixel, K_FP_BAKE, make_float3(bsdf_average_roughness(bsdf, closures), 0.0f, 0.0f));
            ps.flags |= K_PATH_DATA_DONE;
        }
        // Data passes: surfaces seen from the camera, through alpha only.
        if (passes && ps.bounce == 0u && (ps.flags & K_PATH_DATA_DONE) == 0u) {
            if ((kp.passes & (K_PASS_DEPTH | K_PASS_POSITION)) != 0u) {
                // Cycles' camera_z_depth: the distance for a panorama.
                float z = camera_pano_type(kp.cam) != K_PANO_NONE ? length(s.p - kp.cam.origin.xyz)
                                                                  : dot(s.p - kp.cam.origin.xyz, normalize(kp.cam.forward.xyz));
                po.pos_depth = make_float4(s.p.x, s.p.y, s.p.z, z);
                po.has_pos_depth = 1u;
            }
            if (a >= K_PASS_ALPHA_THRESHOLD) {
                if ((kp.passes & K_PASS_NORMAL) != 0u)
                    po.normal = pass_average_normal(bsdf, closures);
                ps.flags |= K_PATH_DATA_DONE;
            }
        }
        if (K_HAS2(K_FEAT2_PASSES))
            film_data_single(kp, KG_ARGS, ps, s, cl_tree ? saturatef(1.0f - avg3(T_cl)) : a);

        // Pass straight through with probability 1 - alpha.
        if (K_HAS(K_FEAT_ALPHA) && u_alpha >= a) {
            ps.transparent++;
            if (ps.transparent > kp.max_transparent_bounces)
                return false;
            if (cl_tree) {
                // Transparent or Ray Portal, in proportion to their weights.
                float tt = avg3(T_cl), tp = max(avg3(co.portal), 0.0f);
                float q = tt > 0.0f ? min(tp / tt, 1.0f) : 0.0f;
                if ((u_alpha - a) < p_t * q) {
                    // Cycles' integrate_surface_ray_portal (no MIS after it).
                    if (K_HAS2(K_FEAT2_LIGHT_PATH) && (ps.depths >> 24u) < 0xFFu)
                        ps.depths += 1u << 24u;
                    ps.dP = s_dP;
                    ps.tofs = 0.0f;
                    ps.throughput *= co.portal * (1.0f / (p_t * q));
                    float3 d = co.portal_P - s.p;
                    ps.ro = dot(d, d) > 1e-9f ? co.portal_P
                                              : offset_surface(s, dot(co.portal_D, s.ng) >= 0.0f ? s.ng : -s.ng);
                    ps.self = dot(d, d) > 1e-9f ? ray_self_none(s.time) : ray_self_of(s);
                    ps.rd = co.portal_D;
                    ps.flags |= K_PATH_PREV_DELTA;
                    return true;
                }
                ps.throughput *= (T_cl - co.portal) * (1.0f / (p_t * (1.0f - q)));
            }
            if (!transparent_rr(kp, ps))
                return false;
            if ((ps.flags & K_PATH_FEATURES) != 0u)
                ps.feat_d = length(s.p - ps.mis_origin); // Denoising Depth so far on this line
            ps.ro = offset_surface(s, -s.ng);
            ps.self = ray_self_of(s);
            if (ps.bounce > 0u)
                mnee_ray_flags(sc, kp, ps, hit.instance);
            ps.dP = s_dP;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                ps.tofs += hit.t;
            return true;
        }
        if (cl_tree && p_t > 0.0f)
            ps.throughput *= 1.0f / (1.0f - p_t);
        if (K_HAS2(K_FEAT2_PASSES))
            film_data_scatter(kp, KG_ARGS, ps, s, bsdf, closures, wi, cl_tree ? saturatef(1.0f - avg3(T_cl)) : 1.0f);

        if (passes && (ps.flags & K_PATH_FEATURES) != 0u) {
            if (K_HAS2(K_FEAT2_PASSES))
                film_denoise_depth(kp, KG_ARGS, ps, length(s.p - ps.mis_origin), false);
            float4 sr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const bool first = ps.bounce == 0u;
            if (!pass_denoise_surface(kp.cam, kp.passes, first, a > 0.0f ? 1.0f / a : 1.0f, bsdf, closures, ps.feat_tp, po, sr))
                ps.flags &= ~K_PATH_FEATURES;
            if (K_HAS2(K_FEAT2_PASSES) && first) {
                film_add_slot(kp, KG_ARGS, ps.pixel, kp.fpass[K_FP_DN_SPEC], make_float4(sr.x, sr.y, sr.z, 0.0f));
                film_add_slot(kp, KG_ARGS, ps.pixel, kp.fpass[K_FP_DN_RD], make_float4(sr.w, 0.0f, 0.0f, 0.0f));
            }
        }

        if (beyond_limits) {
            // Past the bounce limit Cycles keeps only Transparent closures
            // (PATH_RAY_TERMINATE_AFTER_TRANSPARENT): the path goes on
            // through smooth thin walls, weighted by their transmittance.
            float3 T_pass = zero3();
            if (K_HAS(K_FEAT_CL_EXTRA))
                for (uint k = 0u; k < closures.n; k++)
                    if (closures.cl[k].type == K_CL_TRANSPARENT_PASS)
                        T_pass += closures.cl[k].weight;
            if (!(max3(T_pass) > 0.0f))
                return false;
            ps.transparent++;
            if (ps.transparent > kp.max_transparent_bounces)
                return false;
            ps.throughput *= T_pass;
            if (!transparent_rr(kp, ps))
                return false;
            if (volumes && (mat.flags & K_MATF_VOLUME) != 0u)
                vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);
            ps.ro = offset_surface(s, -s.ng);
            ps.self = ray_self_of(s);
            if (ps.bounce > 0u)
                mnee_ray_flags(sc, kp, ps, hit.instance);
            ps.dP = s_dP;
            if (K_HAS2(K_FEAT2_LIGHT_PATH))
                ps.tofs += hit.t;
            return true;
        }
    }

    // Next-event estimation (u0..u2 and the light were drawn above, always
    // three numbers so the sample stream does not depend on the lights).
    LightSample ls;
    ls.pdf = 0.0f;
    if (kp.env_width > 0u || kp.num_lights > 0u)
        ls = sample_light(KG_ARGS, kp, s.p, s.ns, transmits, light, p_select, u0, u1, u2,
                          path_svm_path(kp, ps, dim, 0.0f, 0.0f), s.time);

    // Shadow caustics (Cycles' integrate_surface_mnee, which runs before the closures are
    // prepared): on a caustic receiver, a caustic light's sample reaches it through the
    // casters on its line by a manifold walk (kernel/mnee.h), in place of the plain sample
    // when the walk succeeds. On a caster, a caustic light's sample through the surface is
    // left to the walks.
    bool mnee_ok = false, mnee_skip = false;
    MneeResult mres;
    if (!kMneeInline && K_HAS2(K_FEAT2_MNEE) && (pre.info & K_MNEE_PRE_RAN) != 0u) {
        ps.pflags = (ps.pflags & ~K_PP_MNEE_VALID) | ((pre.info & K_MNEE_PRE_VALID) != 0u ? K_PP_MNEE_VALID : 0u);
        if ((pre.info & K_MNEE_PRE_OK) != 0u && ls.pdf > 0.0f) {
            // Cycles' shade_surface with PATH_MNEE_SAMPLED: the walk's light sample.
            mnee_ok = true;
            mres = pre.res;
            light = pre.light;
            ls.kind = (pre.info >> K_MNEE_PRE_KIND_SHIFT) & 7u;
            ls.no_shadow = (pre.info & K_MNEE_PRE_NO_SHADOW) != 0u;
            ls.excl = (pre.info >> K_MNEE_PRE_EXCL_SHIFT) & 0xFFFu;
        }
    }
    if (K_HAS2(K_FEAT2_MNEE) && kp.use_caustics != 0u && ls.pdf > 0.0f && (ps.flags & K_PATH_CATCHER_PASS) == 0u &&
        mnee_caustic_light(sc, kp, ls, light)) {
        uint vis = sc.instances[hit.instance].pad2;
        bool towards = dot(ls.wi, s.ns) >= 0.0f;
        mnee_skip = !towards && (vis & K_VIS_CAUSTIC_CASTER) != 0u;
        if (towards && (vis & K_VIS_CAUSTIC_RECEIVER) != 0u && ls.eval_fac > 0.0f && ls.p_select > 0.0f) {
            if (kMneeInline)
                mnee_ok = mnee_receiver_walk(kp, KG_ARGS, ps, s, ls, light, dim, transmits, mres);
        }
    }

    // Filter Glossy (Cycles' surface_shader_prepare_closures): blur the
    // microfacet lobes of paths that are unlikely to have come this way,
    // unless a manifold walk ran on the path (Cycles' PATH_MNEE_VALID).
    if (K_HAS(K_FEAT_CAUSTICS) && kp.filter_glossy > 0.0f &&
        !(K_HAS2(K_FEAT2_MNEE) && (ps.pflags & K_PP_MNEE_VALID) != 0u)) {
        float blur_pdf = kp.filter_glossy * ps.min_ray_pdf;
        if (blur_pdf < 1.0f)
            bsdf_blur(bsdf, closures, sqrt(1.0f - blur_pdf) * 0.5f);
    }

    if (ls.pdf > 0.0f && !mnee_skip) {
        float bsdf_pdf = 0.0f;
        float3 nee_fd, nee_fg;
        float3 nee_dir = mnee_ok ? mres.wo : ls.wi;
        float3 f = bsdf_eval(bsdf, closures, wi, nee_dir, bsdf_pdf, nee_fd, nee_fg, ls.excl);
        float3 contrib;
        bool ok;
        if (mnee_ok) {
            // No MIS: Cycles' shade_surface with mnee_vertex_count > 0.
            contrib = ps.throughput * f * mres.throughput;
            ok = max3(contrib) > 0.0f;
            sh.o = mres.sh_o;
            sh.dir = mres.sh_dir;
            sh.tmax = mres.sh_tmax;
            sh.self = mres.sh_self;
        } else {
            bool delta = ls.kind == K_LS_POINT || ls.kind == K_LS_SUN || ls.no_mis;
            float w = delta ? 1.0f : mis_power(ls.pdf, bsdf_pdf);
            contrib = ps.throughput * f * ls.le * (w / ls.pdf);
            bool skip_self = true;
            ok = max3(contrib) > 0.0f &&
                 light_terminate_keep(kp, ps, path_dim_base(ps) + K_DIM_LIGHT_TERMINATE, f * ls.le * (w / ls.pdf), contrib) &&
                 light_shadow_ray(sc, s, ls, sh.o, sh.dir, sh.tmax, skip_self);
            if (ok)
                sh.self = skip_self ? ray_self_of(s) : ray_self_none(s.time);
        }
        if (ok) {
            if (ls.no_shadow)
                sh.tmax = 0.0f;
            sh.contrib = contrib;
            sh.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
            sh.vs0 = ps.vs0;
            sh.vs1 = ps.vs1;
            sh.vs2 = ps.vs2;
            sh.indirect = ps.bounce > 0u ? 1u : 0u;
            uint em = ls.kind == K_LS_ENV ? K_NO_LIGHT : light_emitter(sc, light);
            sh.link = shadow_linked(sc, kp, em) ? em + 1u : 0u;
            if (K_HAS2(K_FEAT2_PASSES))
                film_shadow_kind(ps, sh, K_PP_SURFACE, nee_fd, nee_fg, ps.bounce == 0u,
                                 ls.kind == K_LS_ENV ? kp.world_lgroup : film_inst_lgroup(KG_ARGS, em));
            // Towards the far side of a surface with a volume: its medium.
            if (volumes && (mat.flags & K_MATF_VOLUME) != 0u && dot(nee_dir, s.ng) < 0.0f)
                vstack_update(sh.vs0, sh.vs1, sh.vs2, s.material, !s.backfacing);
        }
    }
    if (volumes)
        sh.seed = shadow_seed(ps.rng);

    // BSDF sampling.
    float3 ub = path_rng_3d(kp, ps, dim + K_DIM_BSDF);
    float u3 = ub.x;
    float u4 = ub.y;
    float u5 = ub.z;

    // Fast GI method Add (Cycles' integrate_surface_ao, KERNEL_FEATURE_AO_ADDITIVE): a cosine
    // ray about the diffuse normal that nothing stops within the AO Distance adds the diffuse
    // closures' weight times the AO Factor; Cycles draws it from the BSDF's numbers too. Not
    // on a shadow catcher's split copy.
    // The AO pass (Cycles' KERNEL_FEATURE_AO_PASS) shares the ray: camera paths (bounce 0, through
    // transparency) add their throughput where it reaches the AO Distance.
    const bool ao_add = K_HAS2(K_FEAT2_FAST_GI) && kp.ao_additive != 0u;
    const bool ao_pass = film_on(kp, KG_ARGS) && kp.fpass[K_FP_AO] != K_FP_UNUSED && ps.bounce == 0u &&
                         (ps.flags & K_PATH_SSS_EXIT) == 0u;
    if ((ao_add || ao_pass) && (ps.flags & K_PATH_CATCHER_PASS) == 0u) {
        float3 ao_n;
        float3 ao_w = surface_ao_weight(bsdf, closures, s.ns, ao_n) * kp.ao_factor;
        if (!ao_add)
            ao_w = zero3();
        if (ao_pass || max3(abs3(ao_w)) > 0.0f) {
            float ao_pdf;
            ShadowRay ao = sh2;
            ao.dir = sample_cos_hemisphere(ao_n, u4, u5, ao_pdf);
            ao.o = offset_surface(s, dot(ao.dir, s.ng) >= 0.0f ? s.ng : -s.ng);
            ao.self = ray_self_of(s);
            ao.tmax = kp.ao_distance;
            ao.contrib = ps.throughput * ao_w;
            ao.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
            ao.vs0 = ps.vs0;
            ao.vs1 = ps.vs1;
            ao.vs2 = ps.vs2;
            ao.seed = shadow_seed(ps.rng);
            ao.indirect = ps.bounce > 0u ? 1u : 0u;
            ao.catcher = 0u;
            ao.link = 0u;
            ao.pkind = K_PP_AO;
            ao.pdw = ao_pass ? ps.throughput : zero3();
            sh2 = ao;
        }
    }

    // Subsurface: start the walk to the exit (path_subsurface), which the
    // next call shades. Only the pick probability enters the weight (the
    // lobe is not evaluated).
    if (K_HAS(K_FEAT_SSS) && bsdf_picks_subsurface(bsdf, closures, u3)) {
        float3 tp = ps.throughput * bsdf.sss_weight * (bsdf_sum_sample_weight(bsdf, closures) / bsdf.sss_sample_weight);
        if (K_HAS(K_FEAT_BURLEY) && bsdf.sss_method == K_SSS_METHOD_BURLEY) {
            // Christensen-Burley: a disk probe from the entry point.
            subsurface_disk_setup(s.p, s.ng, bsdf.sss_radius, hit.instance, s.backfacing, walk);
            ps.ro = s.p;
            ps.self = ray_self_of(s);
            ps.rd = -s.ng;
            ps.throughput = tp;
            ps.flags = (ps.flags | K_PATH_SSS_WALK) & ~K_PATH_TRANSPARENT_BG;
            if (K_HAS2(K_FEAT2_PASSES) && ps.bounce == 0u) { // Cycles' subsurface_bounce
                ps.pdw = one3();
                ps.pgw = zero3();
            }
            return true;
        }
        float3 wo;
        if (!subsurface_entry_bounce(bsdf, wi, u4, u5, wo) || dot(s.ng, wo) >= 0.0f)
            return false;
        if (!subsurface_walk_setup(bsdf, s.p, offset_surface(s, -s.ng), wo, hit.instance, ps.ro, ps.rd, tp, walk))
            return false;
        ps.throughput = tp;
        ps.flags = (ps.flags | K_PATH_SSS_WALK) & ~K_PATH_TRANSPARENT_BG;
        if (K_HAS2(K_FEAT2_PASSES) && ps.bounce == 0u) {
            ps.pdw = one3();
            ps.pgw = zero3();
        }
        return true;
    }

    float3 f, wo;
    float pdf;
    bool singular, diffuse, pass;
    uint label = 0u;
    float rough_sq = 1.0f;
    float3 smp_fd, smp_fg;
    if (!bsdf_sample(bsdf, closures, wi, u3, u4, u5, f, wo, pdf, singular, diffuse, pass, label, rough_sq, smp_fd,
                     smp_fg) ||
        !(pdf > 0.0f))
        return false;
    if (K_HAS(K_FEAT_CL_EXTRA) && pass) {
        // A Transparent closure (Cycles' LABEL_TRANSPARENT, path_state_next):
        // the ray goes on unchanged, as after alpha; no bounce, MIS state,
        // ray type or Russian roulette update.
        ps.transparent++;
        if (ps.transparent > kp.max_transparent_bounces)
            return false;
        ps.throughput *= f * (1.0f / pdf);
        if (!(max3(ps.throughput) > 0.0f) || !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
            return false;
        if (!transparent_rr(kp, ps))
            return false;
        if (volumes && (mat.flags & K_MATF_VOLUME) != 0u)
            vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);
        ps.ro = offset_surface(s, -s.ng);
        ps.self = ray_self_of(s);
        mnee_ray_flags(sc, kp, ps, hit.instance);
        ps.dP = s_dP;
        if (K_HAS2(K_FEAT2_LIGHT_PATH))
            ps.tofs += hit.t;
        return true;
    }
    if (K_HAS2(K_FEAT2_HOLDOUT) && (ps.flags & K_PATH_TRANSPARENT_BG) != 0u) {
        // Cycles' path_state_next: any scatter ends the transparent
        // background but a transmission through glass smooth enough for
        // Transparent Glass (bsdf_sample's LABEL_TRANSMIT_TRANSPARENT).
        bool reflect = label != 0u ? label == 1u : dot(wo, s.ng) >= 0.0f;
        if (reflect || diffuse || !(kp.transparent_roughness_sq >= 0.0f && rough_sq <= kp.transparent_roughness_sq))
            ps.flags &= ~K_PATH_TRANSPARENT_BG;
    }
    if (K_HAS2(K_FEAT2_PASSES)) {
        // Cycles' shade_surface (bounce 0's pass weights) and path_state_next (the category, once
        // the path left the transparent background).
        if (ps.bounce == 0u) {
            ps.pdw = smp_fd;
            ps.pgw = smp_fg;
        }
        if ((ps.pflags & (K_PP_SURFACE | K_PP_VOLUME)) == 0u && (ps.flags & K_PATH_TRANSPARENT_BG) == 0u)
            ps.pflags |= K_PP_SURFACE;
    }
    if (K_HAS(K_FEAT_CAUSTICS)) {
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
        ps.flags = (ps.flags & ~K_PATH_DIFFUSE_RAY) | (diffuse ? K_PATH_DIFFUSE_RAY : 0u);
    } else if (K_HAS2(K_FEAT2_TRACE))
        ps.min_ray_pdf = min(ps.min_ray_pdf, pdf);
    if (K_HAS2(K_FEAT2_LIGHT_PATH | K_FEAT2_BOUNCES)) {
        // Cycles' path_state_next: the per-type depth.
        bool reflect = label != 0u ? label == 1u : dot(wo, s.ng) >= 0.0f; // s.ng faces wi
        uint sh_d = reflect ? (diffuse ? 0u : 8u) : 16u;
        if (((ps.depths >> sh_d) & 0xFFu) < 0xFFu)
            ps.depths += 1u << sh_d;
    }
    if (K_HAS2(K_FEAT2_LIGHT_PATH)) {
        // ... and the new ray's type.
        bool reflect = label != 0u ? label == 1u : dot(wo, s.ng) >= 0.0f;
        ps.lp = (diffuse ? K_LP_DIFFUSE : K_LP_GLOSSY) | (reflect ? K_LP_REFLECT : K_LP_TRANSMIT) |
                (singular ? K_LP_SINGULAR : 0u);
        ps.tofs = 0.0f;
    }
    ps.dP = s_dP;
    if (K_HAS(K_FEAT_BURLEY) && diffuse)
        ps.flags |= K_PATH_DIFFUSE_ANCESTOR;
    ps.throughput *= f * (1.0f / pdf);
    if (!(max3(ps.throughput) > 0.0f) || !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
        return false;
    ps.prev_pdf = pdf;
    ps.flags = (ps.flags & ~K_PATH_PREV_DELTA) | (singular ? K_PATH_PREV_DELTA : 0u);
    ps.mis_origin = s.p;
    ps.feat_d = 0.0f;
    ps.mis_n = oct_pack(s.ns);
    ps.flags = (ps.flags & ~K_PATH_MIS_TRANSMITS) | (transmits ? K_PATH_MIS_TRANSMITS : 0u);
    ps.rd = wo;
    ps.ro = offset_surface(s, dot(wo, s.ng) >= 0.0f ? s.ng : -s.ng);
    ps.self = ray_self_of(s);
    mnee_ray_flags(sc, kp, ps, hit.instance);
    // Refraction into or out of a surface's own medium.
    if (volumes && (mat.flags & K_MATF_VOLUME) != 0u && dot(wo, s.ng) < 0.0f)
        vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);

    if (ps.bounce + 1u > kp.min_bounce) {
        float q = rr_continuation(ps.throughput);
        if (q < 1.0f) {
            if (path_rng_1d(kp, ps, dim + K_DIM_TERMINATE) >= q)
                return false;
            ps.throughput *= 1.0f / q;
        }
    }
    ps.bounce++;
    if (K_HAS2(K_FEAT2_LINKING) && kp.linking != 0u) {
        ps.link = link_receiver(sc, kp, hit.instance);
        ps.flags |= K_PATH_SCATTERED;
    }
    return true;
}

K_INLINE bool shadow_ray_valid(ShadowRay sh)
{
    return max3(sh.contrib) > 0.0f || (K_HAS2(K_FEAT2_PASSES) && (sh.pkind & K_PP_AO) != 0u && max3(sh.pdw) > 0.0f);
}

// Adds one path_shade call's pass values to a path's total. The last
// position/depth written wins (Cycles overwrites them per vertex).
K_INLINE void pass_accumulate(K_OUT(PassSample) total, PassSample v)
{
    total.albedo += v.albedo;
    total.transparent += v.transparent;
    total.dnormal += v.dnormal;
    total.normal += v.normal;
    if (v.has_pos_depth != 0u) {
        total.pos_depth = v.pos_depth;
        total.has_pos_depth = 1u;
    }
}

// Continues the subsurface walk path_shade started (K_PATH_SSS_WALK) for
// at most `budget` bounces. Returns false if the path ends. Otherwise
// either the walk goes on (K_PATH_SSS_WALK still set) or it reached the
// exit: K_PATH_SSS_EXIT is set, `hit` is the exit and ps.rd points at it.
// Cycles' integrator_volume_stack_update_for_subsurface: the media boundaries between a
// subsurface walk's entry and exit (other than the walked object's) enter or leave the stack.
K_INLINE void vstack_update_segment(KG_PARAMS, K_OUT(PathState) ps, float3 from, float3 to, uint self_inst)
{
    float3 d = to - from;
    float len = length(d);
    if (!(len > 0.0f))
        return;
    d = d / len;
    float3 o = from;
    RaySelf self = ray_self_none(ps.self.time);
    self.inst = self_inst;
    for (uint step = 0u; step < 2u * K_VOL_STACK + 8u && len > 0.0f; step++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, d, len, K_MASK_ALL, h, self))
            return;
        Surface s = surface_from_hit(sc, h, o, d);
        if (h.instance != self_inst && (sc.materials[s.material].flags & K_MATF_VOLUME) != 0u)
            vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, !s.backfacing);
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        len -= h.t;
    }
}

K_INLINE bool path_subsurface(KG_PARAMS, K_OUT(PathState) ps, K_OUT(SssWalk) walk, uint budget, K_OUT(Hit) hit)
{
    walk.time = ps.self.time; // one time per path
    uint r = K_HAS(K_FEAT_BURLEY) && walk.disk != 0u
                 ? subsurface_disk(KG_ARGS, ps.rng, walk, ps.ro, ps.rd, ps.throughput, hit)
                 : subsurface_walk_steps(KG_ARGS, ps.rng, walk, ps.ro, ps.rd, ps.throughput, budget, hit);
    if (r == K_SSS_RUNNING)
        return true;
    ps.flags &= ~K_PATH_SSS_WALK;
    if (r != K_SSS_EXIT || !(max3(ps.throughput) > 0.0f) ||
        !isfinite(ps.throughput.x + ps.throughput.y + ps.throughput.z))
        return false;
    if (K_HAS(K_FEAT_VOLUME))
        vstack_update_segment(KG_ARGS, ps, walk.P, surface_from_hit(sc, hit, ps.ro, ps.rd).p, walk.instance);
    // As if arriving from outside the exit point.
    ps.rd = -ps.rd;
    ps.flags |= K_PATH_SSS_EXIT;
    return true;
}

// Cycles' shadow linking pass (integrator/intersect_dedicated_light.h and
// shade_dedicated_light.h), after a scatter: rays other than the camera's do not meet an
// emitter that ignores some blockers (link_hides_emitter), as what they hit first may not
// block it. Instead one of those emitters along the new ray (reservoir sampling: weight = their
// number), which lights this vertex, is reached by a shadow ray that only its blockers stop,
// and weighted against NEE as a hit would be. The search ends at an opaque surface of the
// default blocker set, as Cycles'; suns count only if none was met.
K_INLINE ShadowRay shadow_link_pass(KG_PARAMS, KernelParams kp, PathState ps)
{
    ShadowRay sh;
    sh.contrib = zero3();
    sh.pkind = K_PP_NONE;
    float3 o = ps.ro;
    RaySelf self = ps.self;
    float tmax = path_tmax_ao(sc, kp, ps);
    float t_acc = 0.0f, t_block = tmax;
    uint num = 0u, pick_lamp = K_NO_LIGHT;
    Hit pick;
    pick.instance = K_NO_LIGHT;
    float pick_t = 0.0f;
    float3 pick_o = o;
    uint lcg = (ps.rng.state ^ 0x68bc21ebu) * 747796405u + 2891336453u;
    uint transparent = ps.transparent;
    for (uint i = 0u; i < 1024u; i++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, ps.rd, tmax - t_acc, K_MASK_ALL, h, self))
            break;
        float t = t_acc + h.t;
        Surface s = surface_from_hit(sc, h, o, ps.rd);
        KMaterial m = sc.materials[s.material];
        KInstance ki = sc.instances[h.instance];
        if (max3(abs3(m.emission.xyz)) > 0.0f && (m.flags & K_MATF_NO_SURFACE) == 0u &&
            shadow_linked(sc, kp, h.instance) && light_link_match(sc, kp, ps.link, h.instance)) {
            num++;
            lcg = lcg * 1664525u + 1013904223u;
            if (float(lcg >> 8u) * (1.0f / 16777216.0f) * float(num) < 1.0f) {
                pick = h;
                pick_t = t;
                pick_o = o;
                pick_lamp = K_NO_LIGHT;
            }
        }
        bool opaque = (m.flags & K_MATF_NO_SURFACE) == 0u && (sc.meshes[ki.mesh].flags & K_MESH_HAS_ALPHA) == 0u;
        if (opaque && ((sc.inst_link[h.instance].sets >> 8u) & 0xFFu) == 0u) {
            t_block = t;
            break;
        }
        if ((m.flags & K_MATF_NO_SURFACE) == 0u && ++transparent > kp.max_transparent_bounces) {
            t_block = t;
            break;
        }
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        t_acc = t;
    }
    if (K_HAS2(K_FEAT2_LIGHTS))
        for (uint i = 0u; i < kp.num_lamps; i++) {
            uint id = sc.lamps[i];
            KLight l = sc.lights[id];
            uint fi = lamp_frame(l) - 1u;
            uint fl = sc.instances[fi].pad2;
            if (!shadow_linked(sc, kp, fi) || !light_link_match(sc, kp, ps.link, fi) || !lamp_visible(fl, ps))
                continue;
            float tt;
            if (K_FLOAT_AS_INT(l.p0.w) == K_LIGHT_SUN) {
                float ef, pdf;
                if (t_block < tmax || !(l.e1.w > 0.0f) || !lamp_sun_hit(l, ps.rd, ef, pdf))
                    continue;
                tt = K_RAY_INF;
            } else if (!lamp_intersect(l, fl, ps.ro, ps.rd, 0.0f, t_block, tt)) {
                continue;
            }
            num++;
            lcg = lcg * 1664525u + 1013904223u;
            if (float(lcg >> 8u) * (1.0f / 16777216.0f) * float(num) < 1.0f) {
                pick_lamp = id;
                pick_t = tt;
            }
        }
    if (num == 0u)
        return sh;

    const bool prev_delta = (ps.flags & K_PATH_PREV_DELTA) != 0u;
    uint dim = path_dim_base(ps);
    float3 le;
    sh.o = ps.ro;
    sh.dir = ps.rd;
    sh.self = ps.self;
    if (pick_lamp != K_NO_LIGHT) {
        le = lamp_hit_radiance(KG_ARGS, kp, ps, pick_lamp, pick_t, dim, prev_delta);
        sh.tmax = pick_t;
        sh.link = lamp_frame(sc.lights[pick_lamp]);
    } else {
        // The mesh emitter's emission, weighted against NEE as path_shade's.
        Surface s = surface_from_hit(sc, pick, pick_o, ps.rd);
        KMaterial m = sc.materials[s.material];
        SvmNormals svn;
        SvmClosureOut co = svm_closure_out_none();
        if (K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM) != 0u) {
            ClosureList L;
            L.n = 0u;
            SvmPath sp = path_svm_path(kp, ps, dim, pick_t, 0.0f);
            sp.vis = K_LP_EMISSION;
            sp.ray_length = pick_t;
            sp.dP = 0.0f;
            m = material_eval_call(KG_ARGS, kp.cam, s, -ps.rd, sp, svn, co, L);
        }
        float a = material_alpha(sc, m, s.uv);
        le = material_is_closure_tree(m) ? material_emission(sc, m, s.uv) * (a * co.pw) + co.emission
                                         : material_emission(sc, m, s.uv) * a;
        uint loff = sc.instances[pick.instance].light_offset;
        uint li = loff != K_NO_LIGHT ? sc.tri_lights[loff + pick.prim] : K_NO_LIGHT;
        if (!prev_delta && li != K_NO_LIGHT) {
            float3 tp0, te1, te2;
            float tarea = tri_light_at(sc, sc.lights[li], s.time, tp0, te1, te2);
            if (tri_light_emits(sc.lights[li], te1, te2, -ps.rd)) {
                float3 d = s.p - ps.mis_origin;
                float p_light = use_light_tree(kp) ? ltree_pdf(sc, ps.mis_origin, oct_unpack(ps.mis_n), 0.0f, false,
                                                               (ps.flags & K_PATH_MIS_TRANSMITS) != 0u, ltree_set(kp, ps.link), li)
                                                   : sc.light_cdf[li + 1u] - sc.light_cdf[li];
                float p_select = (1.0f - kp.env_select_prob) * p_light;
                le *= mis_power(ps.prev_pdf, tri_light_pdf(p_select, ps.mis_origin, tp0, te1, te2, tarea, dot(d, d),
                                                           fabs(dot(s.ng, ps.rd))));
            }
        }
        // To just before the emitter (light_shadow_ray's area-light target).
        float3 target = offset_ray(s.p, s.ng);
        float3 d = target - ps.ro;
        float len = length(d);
        if (!(len > 0.0f))
            return sh;
        sh.dir = d / len;
        sh.tmax = len;
        sh.link = pick.instance + 1u;
    }
    sh.contrib = ps.throughput * le * float(num);
    sh.budget = kp.max_transparent_bounces - min(ps.transparent, kp.max_transparent_bounces);
    sh.vs0 = ps.vs0;
    sh.vs1 = ps.vs1;
    sh.vs2 = ps.vs2;
    sh.seed = lcg;
    sh.indirect = ps.bounce > 1u ? 1u : 0u; // what the ray meets is shaded at bounce ps.bounce
    sh.catcher = (ps.flags & K_PATH_CATCHER_PASS) != 0u ? 1u : 0u;
    // Cycles' shade_dedicated_light: the path's pass state (no category: no light passes).
    if (K_HAS2(K_FEAT2_PASSES))
        film_shadow_kind(ps, sh, 0u, ps.pdw, ps.pgw, ps.bounce == 1u,
                         film_inst_lgroup(KG_ARGS, pick_lamp != K_NO_LIGHT ? light_emitter(sc, pick_lamp) : pick.instance));
    return sh;
}

// Radiance for one sample of pixel (px, py). `sample` is the global sample
// index, so splitting the work across dispatches does not change the result.
// `passes` receives the sample's pass values.
// ---- Baking (Cycles' kernel/integrator/init_from_bake.h; K_FEAT2_BAKE, kp.bake)

// Cycles' bake_jitter_barycentric: the texel's barycentrics moved by the filter numbers across
// its footprint (d: du/dx, du/dy, dv/dx, dv/dy), retried with hashed numbers until the point is
// inside the triangle, else left at the texel's centre.
K_INLINE void bake_jitter(K_OUT(float) u, K_OUT(float) v, float2 r, float4 d)
{
    for (int i = 0; i < 10; i++) {
        float ju = u + (r.x - 0.5f) * d.x + (r.y - 0.5f) * d.y;
        float jv = v + (r.x - 0.5f) * d.z + (r.y - 0.5f) * d.w;
        if (ju > 0.0f && jv > 0.0f && ju + jv < 1.0f) {
            u = ju;
            v = jv;
            return;
        }
        r = hash_float2_to_float2(r);
    }
}

// Cycles' bake_offset_towards_center: a texel exactly at a vertex, moved toward the triangle's
// centre (Blender's barycentrics: P = u p0 + v p1 + (1 - u - v) p2).
K_INLINE float2 bake_offset_towards_center(float3 p0, float3 p1, float3 p2, float u, float v)
{
    const float position_offset = 1e-4f, uv_offset = 1e-5f;
    float3 P = p0 * u + p1 * v + p2 * (1.0f - u - v);
    float3 to_center = (p0 + p1 + p2) * (1.0f / 3.0f) - P;
    float3 aP = abs3(P);
    float3 oP = P + normalize(to_center) * min(length(to_center), max(max3(aP), 1.0f) * position_offset);
    float3 v1 = p1 - p0, v2 = p2 - p0, vP = oP - p0;
    float d11 = dot(v1, v1), d12 = dot(v1, v2), d22 = dot(v2, v2), dP1 = dot(vP, v1), dP2 = dot(vP, v2);
    float denom = d11 * d22 - d12 * d12;
    if (denom == 0.0f)
        return make_float2(0.0f, 0.0f);
    float ov = kclamp((d22 * dP1 - d12 * dP2) / denom, uv_offset, 1.0f - uv_offset);
    float ow = kclamp((d11 * dP2 - d12 * dP1) / denom, uv_offset, 1.0f - uv_offset);
    float ou = kclamp(1.0f - ov - ow, uv_offset, 1.0f - uv_offset);
    return make_float2(ou, ov);
}

#define K_BAKE_START_NONE 0u  // no texel here: the pixel is transparent
#define K_BAKE_START_HIT 1u   // the path goes on from `hit`
#define K_BAKE_START_MISS 2u  // the Environment bake: the world along ps.rd
#define K_BAKE_START_DONE 3u  // written already (Position, Normal without bump)

// Cycles' integrator_init_from_bake: the path of film pixel (px, py), fresh from path_init,
// starts on the bake target's triangle at the texel, jittered within it; a ray from one unit
// above along the normal (or toward the camera: View From Active Camera) meets it there.
K_INLINE uint bake_start(KernelParams kp, KG_PARAMS, uint px, uint py, uint sample, K_OUT(PathState) ps,
                         K_OUT(Hit) hit)
{
    const uint i = (py * kp.width + px) * 2u;
    const float4 a = sc.bake_px[i], dd = sc.bake_px[i + 1u];
    const int prim = K_FLOAT_AS_INT(a.z);
    if (prim < 0)
        return K_BAKE_START_NONE;
    const uint type = kp.bake & K_BAKE_TYPE_MASK;
    if ((kp.bake & K_BAKE_SEED) != 0u) {
        // Vertex colours: the texels are unrelated, so the numbers come from each one's seed
        // (Cycles' pass_bake_seed), not its place in the film.
        const uint h = hash_uint(K_FLOAT_AS_UINT(a.w));
        ps.rng = rng_init(h & 0xFFFFu, h >> 16u, sample, kp.seed);
        ps.sobol = path_sobol_index(kp, h & 0xFFFFu, h >> 16u, sample);
    }
    const float2 rf = sample == 0u ? make_float2(0.5f, 0.5f) : path_rng_2d(kp, ps, K_DIM_FILTER);
    float u = a.x, v = a.y;
    KInstance inst = instance_at(sc, kp.bake_instance, 0.5f);
    KMesh mesh = sc.meshes[inst.mesh];
    if ((u == 0.0f || u == 1.0f) && (v == 0.0f || v == 1.0f)) {
        const uint tri = mesh.first_triangle + uint(prim);
        const MeshTime mt = mesh_time(sc, mesh, inst.mesh, 0.5f);
        float2 o = bake_offset_towards_center(vertex_at(sc, mt, sc.indices[tri * 3u] + mesh.first_vertex),
                                              vertex_at(sc, mt, sc.indices[tri * 3u + 1u] + mesh.first_vertex),
                                              vertex_at(sc, mt, sc.indices[tri * 3u + 2u] + mesh.first_vertex), u, v);
        u = o.x;
        v = o.y;
    }
    bake_jitter(u, v, rf, dd);
    // Blender's barycentrics to the kernel's (Cycles' convention: P = (1 - u - v) p0 + u p1 + v p2).
    hit.t = 1.0f;
    hit.instance = kp.bake_instance;
    hit.prim = uint(prim);
    hit.u = v;
    hit.v = 1.0f - u - v;
    hit.time = 0.5f;
    ps.self = ray_self_none(0.5f);
    ps.throughput = one3();
    ps.dD = 0.0f;
    // The normals as the triangle has them (no ray yet to face).
    Surface s = surface_from_hit(sc, hit, zero3(), zero3());
    const float3 P = s.p, Ng = s.ng, N = s.ns;
    if (type == K_BAKE_ENVIRONMENT) {
        ps.ro = zero3();
        ps.rd = normalize(P);
        ps.dP = 0.0f;
        ps.mis_origin = ps.ro;
        return K_BAKE_START_MISS;
    }
    // Position and Normal (without bump): written here, as Cycles' fast paths do.
    if (type == K_BAKE_POSITION ||
        (type == K_BAKE_NORMAL && (sc.materials[s.material].flags & K_MATF_HAS_BUMP) == 0u)) {
        film_add(kp, KG_ARGS, ps.pixel, K_FP_BAKE, type == K_BAKE_POSITION ? P : N);
        return K_BAKE_START_DONE;
    }
    float3 D = N;
    if ((kp.bake & K_BAKE_USE_CAMERA) != 0u) {
        // Cycles' camera_direction_from_point, nudged to stay 0.2 above the normal, toward it on
        // the back side, and never behind the flat normal.
        D = camera_is_ortho(kp.cam) ? -normalize(kp.cam.forward.xyz) : normalize(kp.cam.origin.xyz - P);
        const float off = 0.2f;
        float DN = dot(D, N);
        if (DN <= off)
            D = normalize(D - N * (DN - off));
        if (DN <= 0.0f)
            D = normalize(D * (1.0f + DN) + N * (-DN));
        const float eps = 0.00001f;
        if (dot(D, Ng) <= eps)
            D = normalize(D - Ng * (dot(D, Ng) - eps));
    }
    ps.ro = P + D;
    ps.rd = -D;
    ps.mis_origin = ps.ro;
    // Cycles' differential_make_compact of the texel footprint: dP/du dudx + dP/dv dvdx, and dy.
    float du_dx = dd.z, du_dy = dd.w, dv_dx = -dd.x - dd.z, dv_dy = -dd.y - dd.w;
    const uint tri = mesh.first_triangle + uint(prim);
    const MeshTime mt = mesh_time(sc, mesh, inst.mesh, 0.5f);
    const float3 p0 = xform_point(inst, vertex_at(sc, mt, sc.indices[tri * 3u] + mesh.first_vertex));
    const float3 dPdu = xform_point(inst, vertex_at(sc, mt, sc.indices[tri * 3u + 1u] + mesh.first_vertex)) - p0;
    const float3 dPdv = xform_point(inst, vertex_at(sc, mt, sc.indices[tri * 3u + 2u] + mesh.first_vertex)) - p0;
    ps.dP = 0.5f * (length(dPdu * du_dx + dPdv * dv_dx) + length(dPdu * du_dy + dPdv * dv_dy));
    return K_BAKE_START_HIT;
}

// Cycles' integrator_volume_stack_init: when the host found the camera's view touching a volume
// object (K_VOL_CAMERA_INSIDE, as Cycles' Camera::device_update_volume), a ray from the path's
// origin along Blender's +Z (GL +Y; any direction works) lists the media the path starts in: a
// boundary left before the ray entered it encloses the camera.
K_INLINE void path_volume_stack_init(KernelParams kp, KG_PARAMS, K_OUT(PathState) ps)
{
    if (!K_HAS(K_FEAT_VOLUME) || (kp.has_volumes & K_VOL_CAMERA_INSIDE) == 0u || (K_HAS2(K_FEAT2_BAKE) && kp.bake != 0u))
        return;
    float3 o = ps.ro;
    const float3 dir = make_float3(0.0f, 1.0f, 0.0f);
    RaySelf self = ray_self_none(ps.self.time);
    uint enclosed[2u * K_VOL_STACK];
    uint num_enclosed = 0u, volume_hits = 0u;
    for (uint step = 0u; step < 64u && volume_hits < 4u * K_VOL_STACK; step++) {
        Hit h;
        if (!intersect_closest(KG_ARGS, o, dir, K_FLT_BIG, K_MASK_CAMERA, h, self))
            break;
        Surface s = surface_from_hit(sc, h, o, dir);
        if ((sc.materials[s.material].flags & K_MATF_VOLUME) != 0u &&
            (sc.instances[h.instance].pad2 & K_VIS_CAMERA) != 0u) {
            volume_hits++;
            if (s.backfacing) {
                bool add = true;
                for (uint i = 0u; i < num_enclosed; i++)
                    add = add && enclosed[i] != h.instance;
                if (add)
                    vstack_update(ps.vs0, ps.vs1, ps.vs2, s.material, true);
            } else if (num_enclosed < 2u * K_VOL_STACK) {
                enclosed[num_enclosed++] = h.instance;
            }
        }
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
    }
}

K_INLINE float3 render_sample(KernelParams kp, KG_PARAMS, uint px, uint py, uint sample, K_OUT(PassSample) passes)
{
    PathState ps = path_init(kp, sc.lut, px, py, sample, sc.cam_motion);
    pass_clear(passes);
    Hit hit;
    // Baking: the path starts on the bake target (its first "intersection" is bake_start's).
    uint bake_first = 0u;
    if (K_HAS2(K_FEAT2_BAKE) && kp.bake != 0u) {
        bake_first = bake_start(kp, KG_ARGS, px, py, sample, ps, hit);
        if (bake_first == K_BAKE_START_NONE) {
            passes.transparent = 1.0f; // Cycles' film_write_transparent for an empty texel
            return zero3();
        }
        if (bake_first == K_BAKE_START_DONE)
            return zero3();
    } else {
        path_volume_stack_init(kp, KG_ARGS, ps);
    }
    // Shadow catcher (Cycles' integrator_split_shadow_catcher): a camera path that crossed only
    // transparency splits at its first catcher. This path goes on as usual (Combined); before
    // the split it is the matte too. The copy (cps), traced after it, sees only catchers (the
    // Shadow Catcher pass); with an opaque film it first shades the background along the ray
    // (PATH_RAY_SHADOW_CATCHER_BACKGROUND). One path_shade call serves all of them: it is large.
    // phase: 0 the path, 1 the copy's background, 2 the copy.
    uint phase = 0u;
    bool split = false, resume = false;
    PathState cps;
    Hit chit;
    float3 combined = zero3();
    for (;;) {
        bool found;
        if (K_HAS2(K_FEAT2_CATCHER) && resume) {
            found = phase == 2u;
            hit = chit;
            resume = false;
        } else {
            if (K_HAS2(K_FEAT2_BAKE) && bake_first != 0u) {
                found = bake_first == K_BAKE_START_HIT;
                bake_first = 0u;
            } else
                found = (ps.flags & K_PATH_SSS_EXIT) != 0u ||
                        (kp.num_instances > 0u && intersect_closest(KG_ARGS, ps.ro, ps.rd, path_tmax_ao(sc, kp, ps),
                                                                    ps.bounce == 0u ? K_MASK_CAMERA : bounce_mask(ray_excl(ps)), hit,
                                                                    ps.self));
            // Cycles splits after the media up to the catcher (intersect_closest's after_volume):
            // a path in a medium first takes that segment (path_shade stops after it), and
            // splits on its next call unless it scattered there.
            if (K_HAS2(K_FEAT2_CATCHER) && phase == 0u && found && !split &&
                (ps.flags & (K_PATH_TRANSPARENT_BG | K_PATH_SSS_EXIT)) == K_PATH_TRANSPARENT_BG &&
                (sc.instances[hit.instance].pad2 & (K_VIS_CATCHER | K_VIS_HOLDOUT)) == K_VIS_CATCHER &&
                has_volumes(kp) && !vstack_empty(ps.vs0, ps.vs1, ps.vs2) && (ps.flags & K_PATH_VOL_DONE) == 0u) {
                ps.flags |= K_PATH_CATCHER_STOP;
            } else if (K_HAS2(K_FEAT2_CATCHER) && phase == 0u && found && !split &&
                (ps.flags & (K_PATH_TRANSPARENT_BG | K_PATH_SSS_EXIT)) == K_PATH_TRANSPARENT_BG &&
                (sc.instances[hit.instance].pad2 & (K_VIS_CATCHER | K_VIS_HOLDOUT)) == K_VIS_CATCHER) {
                split = true;
                passes.matte = make_float4(ps.radiance.x, ps.radiance.y, ps.radiance.z,
                                           passes.transparent + avg3(ps.throughput));
                passes.catcher.w = 1.0f;
                ps.flags |= K_PATH_CATCHER_HIT;
                cps = ps;
                cps.radiance = zero3();
                cps.flags = (cps.flags | K_PATH_CATCHER_PASS) & ~K_PATH_FEATURES;
                // Cycles re-inits the copy's media with catcher-only visibility and without the
                // world's (intersect_volume_stack.h): the copy sees no CG media.
                cps.vs0 = K_VOL_STACK_EMPTY;
                cps.vs1 = K_VOL_STACK_EMPTY;
                cps.vs2 = K_VOL_STACK_EMPTY;
                cps.flags &= ~K_PATH_VOL_DONE;
                chit = hit;
            }
        }
        ShadowRay sh, sh2;
        PassSample po;
        SssWalk walk;
        bool alive = path_shade(kp, KG_ARGS, ps, found, hit, sh, sh2, po, walk);
        if (K_HAS(K_FEAT_SSS) && alive && (ps.flags & K_PATH_SSS_WALK) != 0u)
            alive = path_subsurface(KG_ARGS, ps, walk, K_SSS_MAX_BOUNCES, hit);
        if (K_HAS(K_FEAT_PASSES) && kp.passes != 0u && phase == 0u)
            pass_accumulate(passes, po);
        sh.catcher = phase != 0u ? 1u : 0u;
        // Up to three shadow rays from one call site (each inlined copy of the tracer costs
        // Metal compile time): NEE's, Fast GI Add's AO ray, and the shadow-linking pass's.
        ShadowRay sh3;
        sh3.contrib = zero3();
        sh3.pkind = K_PP_NONE;
        if (K_HAS2(K_FEAT2_LINKING) && (ps.flags & K_PATH_SCATTERED) != 0u) {
            ps.flags &= ~K_PATH_SCATTERED;
            if (alive && (kp.linking & K_LINK_SHADOW) != 0u)
                sh3 = shadow_link_pass(KG_ARGS, kp, ps);
        }
        const uint n_sh = K_HAS2(K_FEAT2_FAST_GI) || K_HAS2(K_FEAT2_LINKING) || K_HAS2(K_FEAT2_PASSES) ? 3u : 1u;
        for (uint k = 0u; k < n_sh; k++) {
            ShadowRay r = k == 0u ? sh : (k == 1u ? sh2 : sh3);
            if (shadow_ray_valid(r)) {
                float3 T = shadow_ray_T(kp, KG_ARGS, r);
                float3 c = shadow_ray_add(kp, r, T);
                ps.radiance += c;
                if (K_HAS2(K_FEAT2_PASSES) && phase == 0u)
                    film_shadow(kp, KG_ARGS, ps.pixel, r, T, c);
            }
        }
        if (alive && phase != 1u)
            continue;
        if (!K_HAS2(K_FEAT2_CATCHER))
            break;
        if (phase == 0u) {
            combined = ps.radiance;
            if (!split) {
                passes.matte = make_float4(ps.radiance.x, ps.radiance.y, ps.radiance.z, passes.transparent);
                break;
            }
            phase = kp.film_transparent == 0u ? 1u : 2u;
        } else if (phase == 1u) {
            passes.background = ps.radiance;
            phase = 2u;
        } else {
            passes.catcher = make_float4(ps.radiance.x, ps.radiance.y, ps.radiance.z, 1.0f);
            break;
        }
        ps = cps;
        resume = true;
    }
    return K_HAS2(K_FEAT2_CATCHER) ? combined : ps.radiance;
}

K_NAMESPACE_END

#endif
