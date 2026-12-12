// Metal ray tracing backend for the kernel (MSL only).

#ifndef PARHELION_KERNEL_INTERSECT_METAL_H
#define PARHELION_KERNEL_INTERSECT_METAL_H

#include "geometry.h"
#include "scene_data.h"

#define KG_PARAMS KernelScene sc, instance_acceleration_structure accel
#define KG_ARGS sc, accel

// The across-ribbon coordinate of a flat-curve hit, -1 to 1 (Cycles'
// device/metal/bvh.h curve_ribbon_v, in world space).
K_INLINE float curve_ribbon_v(KernelScene sc, uint inst, uint prim, float u, float t, float3 ro, float3 rd)
{
    KInstance in = sc.instances[inst];
    KMesh m = sc.meshes[in.mesh];
    uint k0 = sc.indices[(m.first_triangle + prim) * 3u];
    float4 c0 = sc.positions[k0 - 1u], c1 = sc.positions[k0], c2 = sc.positions[k0 + 1u], c3 = sc.positions[k0 + 2u];
    float4 P4 = catmull_rom_eval(c0, c1, c2, c3, u);
    float3 T = normalize(xform_vector(in, catmull_rom_derivative(c0, c1, c2, c3, u).xyz));
    float3 B = normalize(cross(T, -rd));
    float v = dot(ro + rd * t - xform_point(in, P4.xyz), B) / (P4.w * instance_scale(in));
    return clamp(v, -1.0f, 1.0f);
}

// Scenes with curves (K_FEAT2_HAIR) intersect triangles and curves.
template <typename R>
K_INLINE void hit_from_curve_result(KernelScene sc, R res, float3 ro, float3 rd, thread Hit& hit)
{
    hit.t = res.distance;
    hit.instance = res.instance_id;
    hit.prim = res.primitive_id;
    if (res.type == intersection_type::curve) {
        hit.u = res.curve_parameter;
        uint flags = sc.meshes[sc.instances[hit.instance].mesh].flags;
        hit.v = (flags & K_MESH_CURVE_RIBBON) != 0u ? curve_ribbon_v(sc, hit.instance, hit.prim, hit.u, hit.t, ro, rd) : 0.0f;
    } else {
        hit.u = res.triangle_barycentric_coord.x;
        hit.v = res.triangle_barycentric_coord.y;
    }
}

// All geometry is opaque to Metal: alpha is handled by the integrator, which
// uses instance masks (K_MASK_*) to separate transparent meshes.
K_INLINE bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, thread Hit& hit)
{
    if (K_HAS2(K_FEAT2_HAIR)) {
        ray r(ro, rd, 0.0f, tmax);
        intersector<triangle_data, curve_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle | geometry_type::curve);
        isect.force_opacity(forced_opacity::opaque);
        intersection_result<triangle_data, curve_data, instancing> res = isect.intersect(r, accel, mask);
        if (res.type == intersection_type::none)
            return false;
        hit_from_curve_result(sc, res, ro, rd, hit);
        return true;
    }
    ray r;
    r.origin = ro;
    r.direction = rd;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data, instancing> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    intersection_result<triangle_data, instancing> res = isect.intersect(r, accel, mask);
    if (res.type != intersection_type::triangle)
        return false;
    hit.t = res.distance;
    hit.instance = res.instance_id;
    hit.prim = res.primitive_id;
    hit.u = res.triangle_barycentric_coord.x;
    hit.v = res.triangle_barycentric_coord.y;
    return true;
}

// Closest hit on instance `inst` only: the ray goes into the instance's
// object space and against its mesh's own structure, as Cycles' local BVH
// query does. Affine, so t is the same in both spaces.
K_INLINE bool intersect_local(KG_PARAMS, float3 ro, float3 rd, float tmax, uint inst, thread Hit& hit)
{
    KInstance in = sc.instances[inst];
    if (K_HAS2(K_FEAT2_HAIR) && (sc.meshes[in.mesh].flags & K_MESH_CURVES) != 0u)
        return false; // local queries (subsurface, Bevel) see triangles only
    float3 o = ro - float3(in.xform[0].w, in.xform[1].w, in.xform[2].w);
    // nxform is the inverse transpose, so its transpose inverts the 3x3 part.
    ray r;
    r.origin = in.nxform[0].xyz * o.x + in.nxform[1].xyz * o.y + in.nxform[2].xyz * o.z;
    r.direction = in.nxform[0].xyz * rd.x + in.nxform[1].xyz * rd.y + in.nxform[2].xyz * rd.z;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    intersection_result<triangle_data> res = isect.intersect(r, sc.mesh_as[in.mesh].as);
    if (res.type != intersection_type::triangle)
        return false;
    hit.t = res.distance;
    hit.instance = inst;
    hit.prim = res.primitive_id;
    hit.u = res.triangle_barycentric_coord.x;
    hit.v = res.triangle_barycentric_coord.y;
    return true;
}

K_INLINE bool intersect_any(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask)
{
    if (K_HAS2(K_FEAT2_HAIR)) {
        ray r(ro, rd, 0.0f, tmax);
        intersector<triangle_data, curve_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle | geometry_type::curve);
        isect.force_opacity(forced_opacity::opaque);
        isect.accept_any_intersection(true);
        return isect.intersect(r, accel, mask).type != intersection_type::none;
    }
    ray r;
    r.origin = ro;
    r.direction = rd;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data, instancing> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(true);
    intersection_result<triangle_data, instancing> res = isect.intersect(r, accel, mask);
    return res.type != intersection_type::none;
}

#endif
