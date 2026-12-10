// Metal ray tracing backend for the kernel (MSL only).

#ifndef HELIOS_KERNEL_INTERSECT_METAL_H
#define HELIOS_KERNEL_INTERSECT_METAL_H

#include "scene_data.h"

#define KG_PARAMS KernelScene sc, instance_acceleration_structure accel
#define KG_ARGS sc, accel

// All geometry is opaque to Metal: alpha is handled by the integrator, which
// uses instance masks (K_MASK_*) to separate transparent meshes.
K_INLINE bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, thread Hit& hit)
{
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
