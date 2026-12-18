// Surface reconstruction at a hit, and ray-origin offsetting.

#ifndef PARHELION_KERNEL_GEOMETRY_H
#define PARHELION_KERNEL_GEOMETRY_H

#include "scene_data.h"
#include "gsplat.h"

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
    bool curve; // a curve hit (Cycles' PRIMITIVE_CURVE: closures use their own N as Ng)
    float time; // the ray's shutter time (Hit::time): moving instances are shaded there (instance_at)
    uint mflags; // the material's K_MATF_* (Cycles' sd->shader_flag)
    float rand_wavelength; // K_MATF_DISPERSION: the path's wavelength number (Cycles' sd->rand_wavelength)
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

// Instance i at shutter time `time` (0 to 1): its own transform, or for a
// moving instance (K_VIS_MOTION) Cycles' transform_motion_array_interpolate
// over its decomposed keys and transform_compose. Rotation is interpolated
// as Cycles' GPU ray tracing does it (quat_interpolate under
// __KERNEL_GPU_RAYTRACING__: linear, normalised), as Metal interpolates the
// motion instances it intersects.
K_INLINE KInstance instance_at(KernelScene sc, uint i, float time)
{
    KInstance in = sc.instances[i];
    if (!K_HAS2(K_FEAT2_MOTION) || (in.pad2 & K_VIS_MOTION) == 0u)
        return in;
    const uint first = sc.inst_motion[i * 2u], n = sc.inst_motion[i * 2u + 1u];
    const int maxstep = int(n) - 1;
    int step = int(time * float(maxstep));
    if (step > maxstep - 1)
        step = maxstep - 1;
    const float t = time * float(maxstep) - float(step);
    const uint a = (first + uint(step)) * 4u, b = a + 4u;
    float4 q = sc.motion[a] * (1.0f - t) + sc.motion[b] * t;
    q = q * (1.0f / sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w));
    const float4 y = sc.motion[a + 1u] * (1.0f - t) + sc.motion[b + 1u] * t;
    const float4 z = sc.motion[a + 2u] * (1.0f - t) + sc.motion[b + 2u] * t;
    const float4 w = sc.motion[a + 3u] * (1.0f - t) + sc.motion[b + 3u] * t;
    const float s2 = 1.41421356237309504880f;
    const float q0 = s2 * q.w, q1 = s2 * q.x, q2 = s2 * q.y, q3 = s2 * q.z;
    const float qda = q0 * q1, qdb = q0 * q2, qdc = q0 * q3, qaa = q1 * q1, qab = q1 * q2, qac = q1 * q3,
                qbb = q2 * q2, qbc = q2 * q3, qcc = q3 * q3;
    const float3 rx = make_float3(1.0f - qbb - qcc, -qdc + qab, qdb + qac);
    const float3 ry = make_float3(qdc + qab, 1.0f - qaa - qcc, -qda + qbc);
    const float3 rz = make_float3(-qdb + qac, qda + qbc, 1.0f - qaa - qbb);
    const float3 sx = make_float3(y.w, z.z, w.y), sy = make_float3(z.x, z.w, w.z), sz = make_float3(z.y, w.x, w.w);
    in.xform[0] = make_float4(dot(rx, sx), dot(rx, sy), dot(rx, sz), y.x);
    in.xform[1] = make_float4(dot(ry, sx), dot(ry, sy), dot(ry, sz), y.y);
    in.xform[2] = make_float4(dot(rz, sx), dot(rz, sy), dot(rz, sz), y.z);
    // Inverse transpose of the 3x3 part: cofactors over the determinant.
    const float3 a0 = in.xform[0].xyz, a1 = in.xform[1].xyz, a2 = in.xform[2].xyz;
    const float3 c0 = cross(a1, a2), c1 = cross(a2, a0), c2 = cross(a0, a1);
    const float det = dot(a0, c0);
    const float inv = det != 0.0f ? 1.0f / det : 0.0f;
    in.nxform[0] = make_float4(c0.x * inv, c0.y * inv, c0.z * inv, 0.0f);
    in.nxform[1] = make_float4(c1.x * inv, c1.y * inv, c1.z * inv, 0.0f);
    in.nxform[2] = make_float4(c2.x * inv, c2.y * inv, c2.z * inv, 0.0f);
    return in;
}

// A deforming mesh (K_MESH_MOTION) at a ray's time: Cycles'
// motion_triangle_compute_info, the two motion steps around the time and
// the weight between them. vertex_at and normal_at take a vertex's index in
// KernelScene::positions (KMesh::first_vertex + local index).
struct MeshTime {
    uint a, b;   // positions of step and step + 1, offset so that + i gives vertex i
    uint na, nb; // their normals
    float t;
    uint on;
};

// mesh_time_flags: from the mesh's flags alone, for Metal intersection
// functions (their library has no feature function constants).
K_INLINE MeshTime mesh_time_flags(KernelScene sc, KMesh mesh, uint m, float time)
{
    MeshTime mt;
    mt.a = mt.b = mt.na = mt.nb = 0u;
    mt.t = 0.0f;
    mt.on = 0u;
    if ((mesh.flags & K_MESH_MOTION) == 0u)
        return mt;
    const uint first = sc.mesh_motion[m * 4u], n = sc.mesh_motion[m * 4u + 1u];
    const uint nv = sc.mesh_motion[m * 4u + 2u], nrm = sc.mesh_motion[m * 4u + 3u];
    const int maxstep = int(n) - 1;
    int step = int(time * float(maxstep));
    if (step > maxstep - 1)
        step = maxstep - 1;
    mt.t = time * float(maxstep) - float(step);
    // Unsigned wrap-around: + i (>= first_vertex) lands in the step's range.
    mt.a = first + uint(step) * nv - mesh.first_vertex;
    mt.b = mt.a + nv;
    mt.na = nrm + uint(step) * nv - mesh.first_vertex;
    mt.nb = mt.na + nv;
    mt.on = 1u;
    return mt;
}

K_INLINE MeshTime mesh_time(KernelScene sc, KMesh mesh, uint m, float time)
{
    if (!K_HAS2(K_FEAT2_MOTION))
        mesh.flags &= ~K_MESH_MOTION;
    return mesh_time_flags(sc, mesh, m, time);
}

// Cycles' motion_triangle_vertices: linear between the two steps.
K_INLINE float3 vertex_at(KernelScene sc, MeshTime mt, uint i)
{
    if (mt.on == 0u)
        return sc.positions[i].xyz;
    return sc.motion_verts[mt.a + i].xyz * (1.0f - mt.t) + sc.motion_verts[mt.b + i].xyz * mt.t;
}

// Cycles' motion_triangle_normals: linear between the steps, normalised.
K_INLINE float3 normal_at(KernelScene sc, MeshTime mt, uint i)
{
    if (mt.on == 0u)
        return sc.normals[i].xyz;
    float3 n = sc.motion_verts[mt.na + i].xyz * (1.0f - mt.t) + sc.motion_verts[mt.nb + i].xyz * mt.t;
    float l = dot(n, n);
    return l > 0.0f ? n * (1.0f / sqrt(l)) : n;
}

// Cycles' motion_curve_keys: a curve key (position, radius in w) linear
// between the two steps. Curve meshes with K_MESH_MOTION keep each step in
// motion_verts laid out as the control points in positions (pack_curves).
K_INLINE float4 curve_key_at(KernelScene sc, MeshTime mt, uint i)
{
    if (mt.on == 0u)
        return sc.positions[i];
    return sc.motion_verts[mt.a + i] * (1.0f - mt.t) + sc.motion_verts[mt.b + i] * mt.t;
}

// A point of a K_MESH_POINTS mesh (centre, radius in w) at a ray's time:
// Cycles' motion_point, linear between the two steps around it. `m` is the
// mesh's index, `i` the point's index in KernelScene::positions.
// The motion library's k_isect_point passes flags_only (no feature constants there).
K_INLINE float4 point_at(KernelScene sc, KMesh mesh, uint m, float time, uint i, bool flags_only = false)
{
    return curve_key_at(sc, flags_only ? mesh_time_flags(sc, mesh, m, time) : mesh_time(sc, mesh, m, time), i);
}

// The four control points of the segment starting at key k0 (Metal's
// Catmull-Rom window: k0 - 1 to k0 + 2), at the ray's time.
K_INLINE void curve_segment_keys(KernelScene sc, KMesh m, uint mesh_index, float time, uint k0, K_OUT(float4) c0,
                                 K_OUT(float4) c1, K_OUT(float4) c2, K_OUT(float4) c3)
{
    const MeshTime mt = mesh_time(sc, m, mesh_index, time);
    c0 = curve_key_at(sc, mt, k0 - 1u);
    c1 = curve_key_at(sc, mt, k0);
    c2 = curve_key_at(sc, mt, k0 + 1u);
    c3 = curve_key_at(sc, mt, k0 + 2u);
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
    float4 c0, c1, c2, c3;
    curve_segment_keys(sc, mesh, inst.mesh, h.time, k0, c0, c1, c2, c3);
    bool linear = (mesh.flags & K_MESH_CURVE_LINEAR) != 0u;
    float4 P4 = linear ? c1 + (c2 - c1) * h.u : catmull_rom_eval(c0, c1, c2, c3, h.u);
    float4 dPdu4 = linear ? c2 - c1 : catmull_rom_derivative(c0, c1, c2, c3, h.u);
    float3 dPdu = xform_vector(inst, dPdu4.xyz);
    float r = P4.w * instance_scale(inst);
    Surface s;
    s.curve = true;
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
    s.mflags = sc.materials[s.material].flags;
    s.rand_wavelength = 0.0f;
    s.prim = h.prim;
    s.bu = h.u;
    s.bv = h.v;
    s.time = h.time;
    // Rays leaving a curve: Cycles skips the primitive itself and any ribbon
    // hit nearer than 2 r. Ribbons: the origin stays on the ribbon and the
    // intersectors apply that 2 r rule. Thick curves: the origin moves a bit
    // over a diameter along the side's normal (offset_surface), so a ray
    // through the curve starts just outside its far side.
    s.p_err = (mesh.flags & K_MESH_CURVE_RIBBON) != 0u ? 0.0f : 2.1f * r;
    return s;
}

// A hit on a K_MESH_POINTS mesh (Cycles' point_shader_setup): the normal
// from the sphere's centre, no UV. Rays leaving a point skip it (RaySelf,
// as Cycles' self primitive), so the origin needs no offset.
K_INLINE Surface surface_from_point_hit(KernelScene sc, Hit h, float3 ro, float3 rd, KInstance inst, KMesh mesh)
{
    uint prim = mesh.first_triangle + h.prim;
    float4 c = point_at(sc, mesh, inst.mesh, h.time, mesh.first_vertex + sc.indices[prim * 3u]);
    Surface s;
    s.curve = false;
    s.p = ro + rd * h.t;
    s.backfacing = false; // only the sphere's front is hit
    if ((mesh.flags & K_MESH_GSPLAT) != 0u) {
        // Cycles' gsplat_normal through object_normal_transform, then shader_setup_from_ray's
        // backfacing test (Ng towards the incoming ray).
        float3 nb = gsplat_normal(sc, inst.mesh, sc.indices[prim * 3u]);
        float3 nw = xform_normal(inst, gs_from_blender(nb));
        s.ng = dot(nw, nw) > 0.0f ? normalize(nw) : -normalize(rd);
        if (dot(s.ng, rd) > 0.0f) {
            s.ng = -s.ng;
            s.backfacing = true;
        }
    } else {
        float3 d = s.p - xform_point(inst, c.xyz);
        s.ng = dot(d, d) > 0.0f ? normalize(d) : -normalize(rd);
    }
    s.ns = s.ng;
    // Object space: M^T n is along the object-space normal (n = M^-T n_obj); authored side.
    const float3 na = s.backfacing ? -s.ng : s.ng;
    float3 no = inst.xform[0].xyz * na.x + inst.xform[1].xyz * na.y + inst.xform[2].xyz * na.z;
    s.n_obj = dot(no, no) > 0.0f ? normalize(no) : na;
    s.t_obj = make_float3(0.0f, 0.0f, 0.0f);
    s.t_sign = 1.0f;
    s.instance = h.instance;
    s.uv = make_float2(0.0f, 0.0f);
    s.material = sc.tri_material[prim];
    s.mflags = sc.materials[s.material].flags;
    s.rand_wavelength = 0.0f;
    s.prim = h.prim;
    s.bu = 0.0f;
    s.bv = 0.0f;
    s.time = h.time;
    s.p_err = 0.0f;
    return s;
}

// Cycles' point_intersect_test (geom/point_intersect.h): the front of the
// sphere c (xyz centre, w radius) only, t in [tmin, tmax].
K_INLINE bool point_sphere_hit(float4 c, float3 ro, float3 rd, float tmin, float tmax, K_OUT(float) t)
{
    const float rd2 = 1.0f / dot(rd, rd);
    const float3 c0 = c.xyz - ro;
    const float projC0 = dot(c0, rd) * rd2;
    const float3 perp = c0 - projC0 * rd;
    const float l2 = dot(perp, perp);
    const float r2 = c.w * c.w;
    if (!(l2 <= r2))
        return false;
    const float t_front = projC0 - sqrt((r2 - l2) * rd2);
    if (!(tmin <= t_front && t_front <= tmax))
        return false;
    t = t_front;
    return true;
}

K_INLINE Surface surface_from_hit(KernelScene sc, Hit h, float3 ro, float3 rd)
{
    KInstance inst = instance_at(sc, h.instance, h.time);
    KMesh mesh = sc.meshes[inst.mesh];
    if (K_HAS2(K_FEAT2_HAIR) && (mesh.flags & K_MESH_CURVES) != 0u)
        return surface_from_curve_hit(sc, h, ro, rd, inst, mesh);
    if (K_HAS2(K_FEAT2_POINTS) && (mesh.flags & K_MESH_POINTS) != 0u)
        return surface_from_point_hit(sc, h, ro, rd, inst, mesh);
    uint tri = mesh.first_triangle + h.prim;
    uint i0 = sc.indices[tri * 3u + 0u] + mesh.first_vertex;
    uint i1 = sc.indices[tri * 3u + 1u] + mesh.first_vertex;
    uint i2 = sc.indices[tri * 3u + 2u] + mesh.first_vertex;
    const MeshTime mt = mesh_time(sc, mesh, inst.mesh, h.time);
    float3 p0 = vertex_at(sc, mt, i0);
    float3 p1 = vertex_at(sc, mt, i1);
    float3 p2 = vertex_at(sc, mt, i2);
    float w = 1.0f - h.u - h.v;

    Surface s;
    s.curve = false;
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
        float3 n = normal_at(sc, mt, i0) * w + normal_at(sc, mt, i1) * h.u + normal_at(sc, mt, i2) * h.v;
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
    s.mflags = sc.materials[s.material].flags;
    s.rand_wavelength = 0.0f;
    s.prim = h.prim;
    s.bu = h.u;
    s.bv = h.v;
    s.time = h.time;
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
K_INLINE RaySelf ray_self_none(float time)
{
    RaySelf r;
    r.inst = 0u;
    r.prim = K_NO_SELF;
    r.time = time;
    return r;
}

K_INLINE RaySelf ray_self_of(Surface s)
{
    RaySelf r;
    r.inst = s.instance;
    r.prim = s.prim;
    r.time = s.time;
    return r;
}

// The curve (index into the packed curves) a ray must ignore, or K_NO_SELF:
// the ray leaves a curve segment.
K_INLINE uint ray_self_curve(KernelScene sc, RaySelf self)
{
    if (!K_HAS2(K_FEAT2_HAIR | K_FEAT2_POINTS) || self.prim == K_NO_SELF)
        return K_NO_SELF;
    KMesh m = sc.meshes[sc.instances[self.inst].mesh];
    if ((m.flags & (K_MESH_CURVES | K_MESH_POINTS)) == 0u)
        return K_NO_SELF; // points: the point's index (its indices), skipped as Cycles' self primitive
    return sc.indices[(m.first_triangle + self.prim) * 3u + 1u];
}

K_INLINE float3 offset_surface(Surface s, float3 n)
{
    return offset_ray(s.p + n * s.p_err, n);
}

K_NAMESPACE_END

#endif
