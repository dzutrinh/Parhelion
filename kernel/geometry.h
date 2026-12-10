// Surface reconstruction at a hit, and ray-origin offsetting.

#ifndef HELIOS_KERNEL_GEOMETRY_H
#define HELIOS_KERNEL_GEOMETRY_H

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

K_INLINE Surface surface_from_hit(KernelScene sc, Hit h, float3 rd)
{
    KInstance inst = sc.instances[h.instance];
    KMesh mesh = sc.meshes[inst.mesh];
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
// a minimum distance of 0.
K_INLINE float offset_component(float p, float n)
{
    const float origin = 1.0f / 32.0f;
    const float float_scale = 1.0f / 65536.0f;
    const float int_scale = 256.0f;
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
