// Surface reconstruction at a hit, and ray-origin offsetting.

#ifndef PARHELION_KERNEL_GEOMETRY_H
#define PARHELION_KERNEL_GEOMETRY_H

#include "scene_data.h"

K_NAMESPACE_BEGIN

// Surface::p_err per unit of vertex coordinate: 32 float ulps (2^-18).
#define K_TRI_ERR_SCALE 3.814697265625e-6f

struct Surface {
    float3 p;  // world position
    float3 ng; // geometric normal, unit, facing the incoming ray
    float3 ns; // interpolated shading normal, unit, on the same side as ng
    // Object space, for tangent-space normal maps (Cycles works there):
    float3 n_obj;   // interpolated normal, normalised (flat: geometric), authored side
    float3 t_obj;   // interpolated tangent, not normalised; zero if none
    float t_sign;   // interpolated bitangent sign, not re-binarised
    uint instance;
    float2 uv;
    bool backfacing; // the ray hit the side opposite the authored normal
    uint material;
    uint prim;       // triangle within the mesh, and its barycentrics (p1, p2 weights)
    float bu, bv;
    // Extra ray-origin offset for the hit triangle's size: the hardware
    // intersector's rounding grows with the vertex coordinates, not with p,
    // so a point near the origin on a huge triangle (a 500 m ground plane)
    // needs more than offset_ray's precision-of-p offset, or rays leaving
    // it hit the triangle again (about 4% of a sky-lit floor went dark).
    float p_err;
};

K_INLINE float3 xform_point(KInstance in, float3 p)
{
    return make_float3(dot(in.xform[0].xyz, p) + in.xform[0].w,
                       dot(in.xform[1].xyz, p) + in.xform[1].w,
                       dot(in.xform[2].xyz, p) + in.xform[2].w);
}

K_INLINE float3 xform_vector(KInstance in, float3 v)
{
    return make_float3(dot(in.xform[0].xyz, v), dot(in.xform[1].xyz, v), dot(in.xform[2].xyz, v));
}

K_INLINE float3 xform_normal(KInstance in, float3 n)
{
    return make_float3(dot(in.nxform[0].xyz, n), dot(in.nxform[1].xyz, n), dot(in.nxform[2].xyz, n));
}

// Catmull-Rom curve evaluation (Cycles' geom/curve_intersect.h).
K_INLINE float4 catmull_rom_eval(float4 c0, float4 c1, float4 c2, float4 c3, float u)
{
    float t = u, s = 1.0f - u;
    float n0 = -t * s * s;
    float n1 = 2.0f + t * t * (3.0f * t - 5.0f);
    float n2 = 2.0f + s * s * (3.0f * s - 5.0f);
    float n3 = -s * t * t;
    return 0.5f * (c0 * n0 + c1 * n1 + c2 * n2 + c3 * n3);
}

K_INLINE float4 catmull_rom_derivative(float4 c0, float4 c1, float4 c2, float4 c3, float u)
{
    float t = u, s = 1.0f - u;
    float n0 = -s * s + 2.0f * s * t;
    float n1 = 2.0f * t * (3.0f * t - 5.0f) + 3.0f * t * t;
    float n2 = 2.0f * s * (3.0f * t + 2.0f) - 3.0f * s * s;
    float n3 = -2.0f * s * t + t * t;
    return 0.5f * (c0 * n0 + c1 * n1 + c2 * n2 + c3 * n3);
}

// Uniform scale of an instance for curve radii (Cycles' Hair::apply_transform).
K_INLINE float instance_scale(KInstance in)
{
    float3 c0 = make_float3(in.xform[0].x, in.xform[1].x, in.xform[2].x);
    float3 c1 = make_float3(in.xform[0].y, in.xform[1].y, in.xform[2].y);
    float3 c2 = make_float3(in.xform[0].z, in.xform[1].z, in.xform[2].z);
    return pow(fabs(dot(cross(c0, c1), c2)), 1.0f / 3.0f);
}

// A hit on a K_MESH_CURVES mesh (Cycles' curve_shader_setup, in world
// space). Surface::bu is the curve parameter u, bv the ribbon's v; dpdu
// (Surface::t_obj, world space) is the curve's derivative.
K_INLINE Surface surface_from_curve_hit(KernelScene sc, Hit h, float3 ro, float3 rd, KInstance inst, KMesh mesh)
{
    uint seg = mesh.first_triangle + h.prim;
    uint k0 = sc.indices[seg * 3u];
    float4 c0 = sc.positions[k0 - 1u], c1 = sc.positions[k0], c2 = sc.positions[k0 + 1u], c3 = sc.positions[k0 + 2u];
    bool linear = (mesh.flags & K_MESH_CURVE_LINEAR) != 0u;
    float4 P4 = linear ? c1 + (c2 - c1) * h.u : catmull_rom_eval(c0, c1, c2, c3, h.u);
    float4 dPdu4 = linear ? c2 - c1 : catmull_rom_derivative(c0, c1, c2, c3, h.u);
    float3 dPdu = xform_vector(inst, dPdu4.xyz);
    float r = P4.w * instance_scale(inst);
    Surface s;
    s.p = ro + rd * h.t;
    float3 wi = -rd;
    float3 N;
    if ((mesh.flags & K_MESH_CURVE_RIBBON) != 0u) {
        // Rounded normals across the ribbon, approximating a thick curve.
        float3 T = normalize(dPdu);
        float3 B = normalize(cross(T, -rd));
        float sine = h.v;
        float cosine = sqrt(max(1.0f - sine * sine, 0.0f));
        N = normalize(sine * B - cosine * normalize(cross(T, B)));
        s.ng = wi;
    } else {
        float3 P_inside = xform_point(inst, P4.xyz);
        float3 d = s.p - P_inside;
        N = dot(d, d) > 0.0f ? normalize(d) : wi;
        s.ng = N;
    }
    s.ns = N;
    s.n_obj = N;
    s.t_obj = dPdu;
    s.t_sign = 1.0f;
    s.instance = h.instance;
    s.uv = make_float2(0.0f, 0.0f);
    // Cycles' ribbons and thick curves both face the ray.
    s.backfacing = false;
    if (dot(s.ng, rd) > 0.0f)
        s.ng = -s.ng;
    if (dot(s.ns, s.ng) < 0.0f)
        s.ns = -s.ns;
    s.material = sc.tri_material[seg];
    s.prim = h.prim;
    s.bu = h.u;
    s.bv = h.v;
    // Rays leave a curve past its other side: Cycles skips the primitive
    // itself (and ribbon hits nearer than 2 r); here the origin moves a
    // diameter along the side's normal (geometry.h offset_surface).
    s.p_err = 2.0f * r;
    return s;
}

K_INLINE Surface surface_from_hit(KernelScene sc, Hit h, float3 ro, float3 rd)
{
    KInstance inst = sc.instances[h.instance];
    KMesh mesh = sc.meshes[inst.mesh];
    if (K_HAS2(K_FEAT2_HAIR) && (mesh.flags & K_MESH_CURVES) != 0u)
        return surface_from_curve_hit(sc, h, ro, rd, inst, mesh);
    uint tri = mesh.first_triangle + h.prim;
    uint i0 = sc.indices[tri * 3u + 0u] + mesh.first_vertex;
    uint i1 = sc.indices[tri * 3u + 1u] + mesh.first_vertex;
    uint i2 = sc.indices[tri * 3u + 2u] + mesh.first_vertex;
    float3 p0 = sc.positions[i0].xyz;
    float3 p1 = sc.positions[i1].xyz;
    float3 p2 = sc.positions[i2].xyz;
    float w = 1.0f - h.u - h.v;

    Surface s;
    s.p = xform_point(inst, p0 * w + p1 * h.u + p2 * h.v);
    {
        float3 a = abs3(xform_point(inst, p0)), b = abs3(xform_point(inst, p1)), c = abs3(xform_point(inst, p2));
        s.p_err = K_TRI_ERR_SCALE * max(max3(a), max(max3(b), max3(c)));
    }
    s.ng = normalize(xform_normal(inst, cross(p1 - p0, p2 - p0)));
    s.ns = s.ng;
    s.n_obj = normalize(cross(p1 - p0, p2 - p0));
    s.t_obj = make_float3(0.0f, 0.0f, 0.0f);
    s.t_sign = 1.0f;
    s.instance = h.instance;
    s.uv = make_float2(0.0f, 0.0f);
    if ((mesh.flags & K_MESH_HAS_UVS) != 0u)
        s.uv = sc.uvs[i0] * w + sc.uvs[i1] * h.u + sc.uvs[i2] * h.v;
    if ((mesh.flags & K_MESH_HAS_TANGENTS) != 0u) {
        float4 t = sc.tangents[i0] * w + sc.tangents[i1] * h.u + sc.tangents[i2] * h.v;
        s.t_obj = t.xyz;
        s.t_sign = t.w;
    }
    if ((mesh.flags & K_MESH_HAS_NORMALS) != 0u) {
        float3 n = sc.normals[i0].xyz * w + sc.normals[i1].xyz * h.u + sc.normals[i2].xyz * h.v;
        if (dot(n, n) > 0.0f) {
            s.n_obj = normalize(n);
            s.ns = normalize(xform_normal(inst, n));
            // Winding can disagree with the authored normals (mirrored
            // instances flip it); the authored normals decide the side.
            if (dot(s.ng, s.ns) < 0.0f)
                s.ng = -s.ng;
        }
    }
    s.backfacing = dot(s.ng, rd) > 0.0f;
    if (s.backfacing) {
        s.ng = -s.ng;
        s.ns = -s.ns;
    }
    s.material = sc.tri_material[tri];
    s.prim = h.prim;
    s.bu = h.u;
    s.bv = h.v;
    return s;
}

// Moves a ray origin off the surface along n, scaled to the floating-point
// precision of p (Wächter and Binder, Ray Tracing Gems, ch. 6). Rays then use
// a minimum distance of 0. Their 256 ulps cover a hit point computed as
// o + t d; ours comes from barycentrics (error in Surface::p_err), so 16
// ulps do. 256 ulps were about 0.1 mm at a few metres and stepped over thin
// glass walls (the contemporary-bathroom globes: 0.1 mm), turning two
// refractions into one and light behind them into direct light.
K_INLINE float offset_component(float p, float n)
{
    const float origin = 1.0f / 32.0f;
    const float float_scale = 1.0f / 1048576.0f;
    const float int_scale = 16.0f;
    if (fabs(p) < origin)
        return p + float_scale * n;
    int of = int(int_scale * n);
    return K_INT_AS_FLOAT(K_FLOAT_AS_INT(p) + (p < 0.0f ? -of : of));
}

K_INLINE float3 offset_ray(float3 p, float3 n)
{
    return make_float3(offset_component(p.x, n.x), offset_component(p.y, n.y),
                       offset_component(p.z, n.z));
}

// Ray origin leaving surface s on the side of n (unit): offset_ray plus the
// triangle-size term (Surface::p_err).
K_INLINE float3 offset_surface(Surface s, float3 n)
{
    return offset_ray(s.p + n * s.p_err, n);
}

K_NAMESPACE_END

#endif
