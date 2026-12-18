// Metal ray tracing backend for the kernel (MSL only).

#ifndef PARHELION_KERNEL_INTERSECT_METAL_H
#define PARHELION_KERNEL_INTERSECT_METAL_H

#include "geometry.h"
#include "scene_data.h"

// Scenes with moving instances (K_FEAT2_MOTION) use a library compiled with
// K_MOTION (device/metal: Cycles' __METALRT_MOTION__ variant): a motion
// instance structure, intersected at the ray's time (RaySelf::time).
// Deforming meshes (K_MESH_MOTION) have motion triangle structures
// (primitive_motion; Cycles' METALRT_TAGS and METALRT_BLAS_TAGS).
//
// Kernels take the structure as K_ACCEL_PARAM and open with K_ACCEL_INIT.
// In the motion library `accel` also carries the pipeline's intersection
// function table (buffer 14: kernel.metal k_isect_point, for point clouds;
// Cycles' METALRT motion kernels), and K_AS(accel) is the structure.
#ifdef K_MOTION
#define K_ISECT_TAGS instancing, instance_motion, primitive_motion
#define K_ISECT_TIME(t) , t
#define K_BLAS_TAGS , primitive_motion
typedef intersection_function_table<triangle_data, curve_data, K_ISECT_TAGS> k_ift_t;
struct KAccel {
    acceleration_structure<K_ISECT_TAGS> as;
    k_ift_t ift;
};
struct KPointPayload {
    uint inst, prim; // RaySelf: the point a ray leaves
    uint excl;       // K_EXCL_* and K_RAY_SKIP_POINTS bits of the ray's mask: what it does not see
};
#define K_ACCEL_T KAccel
#define K_ACCEL_PARAM acceleration_structure<K_ISECT_TAGS> accel_as [[buffer(3)]], k_ift_t accel_ift [[buffer(14)]]
#define K_ACCEL_INIT KAccel accel{accel_as, accel_ift};
#define K_AS(a) (a).as
#else
// Without motion, the same table (K_FEAT2_PTABLE: specialised point-cloud
// kernels; the generic kernels leave buffer 14 unbound and unused).
#define K_ISECT_TAGS instancing
#define K_ISECT_TIME(t)
#define K_BLAS_TAGS
typedef intersection_function_table<triangle_data, curve_data, K_ISECT_TAGS> k_ift_t;
struct KAccel {
    instance_acceleration_structure as;
    k_ift_t ift;
};
struct KPointPayload {
    uint inst, prim; // RaySelf: the point a ray leaves
    uint excl;       // K_EXCL_* and K_RAY_SKIP_POINTS bits of the ray's mask: what it does not see
};
#define K_ACCEL_T KAccel
#define K_ACCEL_PARAM instance_acceleration_structure accel_as [[buffer(3)]], k_ift_t accel_ift [[buffer(14)]]
#define K_ACCEL_INIT KAccel accel{accel_as, accel_ift};
#define K_AS(a) (a).as
#endif

// A trace through the instance structure; in the motion library, with point
// clouds, through the intersection function table too.
#ifdef K_MOTION
#define K_HIT_CALL(isect, r, mask, self)                                                                       \
    (K_HAS2(K_FEAT2_POINTS) ? isect.intersect(r, K_AS(accel), mask & K_MASK_ALL, self.time, accel.ift, pl)                 \
                            : isect.intersect(r, K_AS(accel), mask & K_MASK_ALL, self.time))
#define K_POINT_PAYLOAD(self) KPointPayload pl{self.inst, self.prim, mask & (K_EXCL_ALL | K_RAY_SKIP_POINTS)};
#define K_FEAT2_MOTION_POINTS K_FEAT2_POINTS // point clouds take the curve-capable intersector
#else
#define K_HIT_CALL(isect, r, mask, self)                                                                       \
    (K_HAS2(K_FEAT2_PTABLE) ? isect.intersect(r, K_AS(accel), mask & K_MASK_ALL, accel.ift, pl)                            \
                            : isect.intersect(r, K_AS(accel), mask & K_MASK_ALL))
#define K_POINT_PAYLOAD(self) KPointPayload pl{self.inst, self.prim, mask & (K_EXCL_ALL | K_RAY_SKIP_POINTS)};
#define K_FEAT2_MOTION_POINTS K_FEAT2_PTABLE // point clouds take the curve-capable intersector
#endif

// The type by name, for code appended after preprocessing (scene/svm_msl.cpp).
typedef K_ACCEL_T k_accel_t;

#define KG_PARAMS KernelScene sc, K_ACCEL_T accel
#define KG_ARGS sc, accel

// The across-ribbon coordinate of a flat-curve hit, -1 to 1 (Cycles'
// device/metal/bvh.h curve_ribbon_v, in world space).
K_INLINE float curve_ribbon_v(KernelScene sc, uint inst, uint prim, float u, float t, float3 ro, float3 rd, float time)
{
    KInstance in = instance_at(sc, inst, time);
    KMesh m = sc.meshes[in.mesh];
    uint k0 = sc.indices[(m.first_triangle + prim) * 3u];
    float4 c0, c1, c2, c3;
    curve_segment_keys(sc, m, in.mesh, time, k0, c0, c1, c2, c3);
    float4 P4 = catmull_rom_eval(c0, c1, c2, c3, u);
    float3 T = normalize(xform_vector(in, catmull_rom_derivative(c0, c1, c2, c3, u).xyz));
    float3 B = normalize(cross(T, -rd));
    float v = dot(ro + rd * t - xform_point(in, P4.xyz), B) / (P4.w * instance_scale(in));
    return clamp(v, -1.0f, 1.0f);
}

// Cycles' ribbon self-intersection rule (device/metal/bvh.h
// curve_ribbon_accept; geom/curve_intersect.h on the CPU): a ray ignores any
// ribbon hit nearer than twice that ribbon's radius there. Ray origins stay
// on the ribbon (Surface::p_err 0), so this also skips the ribbon itself.
K_INLINE bool ribbon_too_close(KernelScene sc, uint inst, uint prim, float u, float dist, float time)
{
    KInstance in = instance_at(sc, inst, time);
    KMesh m = sc.meshes[in.mesh];
    if ((m.flags & K_MESH_CURVE_RIBBON) == 0u)
        return false;
    uint k0 = sc.indices[(m.first_triangle + prim) * 3u];
    float4 c0, c1, c2, c3;
    curve_segment_keys(sc, m, in.mesh, time, k0, c0, c1, c2, c3);
    float r = catmull_rom_eval(c0, c1, c2, c3, u).w;
    return !(dist > 2.0f * r * instance_scale(in));
}

// A curve hit the ray must pass: an end cap, a segment of the curve it
// leaves (self: instance, curve), or a ribbon nearer than 2 r.
K_INLINE bool curve_hit_rejected(KernelScene sc, uint inst, uint prim, float u, float dist, uint self_inst,
                                 uint self_curve, float time)
{
    // Cycles' metalrt_curve_skip_end_cap: hits on the end-cap disks of
    // Catmull-Rom curves (u exactly 0 or 1) are passed, so segments meet
    // and end open; linear thick curves keep theirs.
    if ((u == 0.0f || u == 1.0f) && (sc.meshes[sc.instances[inst].mesh].flags & K_MESH_CURVE_LINEAR) == 0u)
        return true;
    if (self_curve != K_NO_SELF && inst == self_inst) {
        KMesh m = sc.meshes[sc.instances[inst].mesh];
        if (sc.indices[(m.first_triangle + prim) * 3u + 1u] == self_curve)
            return true;
    }
    return ribbon_too_close(sc, inst, prim, u, dist, time);
}

// A rejected curve hit is passed by tracing again from just beyond it (the
// same origin, a larger minimum distance), at most this many times.
#define K_RIBBON_RETRIES 16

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
        hit.v = (flags & K_MESH_CURVE_RIBBON) != 0u ? curve_ribbon_v(sc, hit.instance, hit.prim, hit.u, hit.t, ro, rd, hit.time) : 0.0f;
    } else if (res.type == intersection_type::bounding_box) { // a point (sphere)
        hit.u = hit.v = 0.0f;
    } else {
        hit.u = res.triangle_barycentric_coord.x;
        hit.v = res.triangle_barycentric_coord.y;
    }
}

// Point clouds (K_FEAT2_POINTS): spheres in bounding-box geometry. Not in
// the motion library: intersection queries take no motion tags (Cycles uses
// intersection functions there); the add-on leaves point clouds out of
// motion-blurred renders, with a warning.
#ifndef K_MOTION Metal
// reports bounding boxes to an intersection query, which tests the sphere
// (Cycles does this in an intersection function: kernel.metal
// __intersection__point; same test, same self rule). The candidate ray is
// in the instance's object space, with the same t.
typedef intersection_query<triangle_data, curve_data, K_ISECT_TAGS> k_query_t;

K_INLINE bool point_candidate(KernelScene sc, thread k_query_t& q, float tmin, float tmax, RaySelf self, thread float& t)
{
    const uint inst = q.get_candidate_instance_id(), prim = q.get_candidate_primitive_id();
    if (inst == self.inst && prim == self.prim)
        return false; // the point the ray leaves (Cycles' intersection_skip_self)
    const uint mi = sc.instances[inst].mesh;
    KMesh m = sc.meshes[mi];
    const uint pi = sc.indices[(m.first_triangle + prim) * 3u];
    float4 c = sc.positions[m.first_vertex + pi];
    if (q.get_committed_intersection_type() != intersection_type::none)
        tmax = q.get_committed_distance();
    if ((m.flags & K_MESH_GSPLAT) != 0u)
        return gsplat_hit(sc, mi, pi, c, q.get_candidate_ray_origin(), q.get_candidate_ray_direction(), tmin, tmax, t);
    return point_sphere_hit(c, q.get_candidate_ray_origin(), q.get_candidate_ray_direction(), tmin, tmax, t);
}

// One query from tmin: the closest hit (any: the first found), with curves
// and triangles committed by Metal and points by point_candidate.
K_INLINE intersection_type point_query(KG_PARAMS, thread k_query_t& q, float3 ro, float3 rd, float tmin, float tmax,
                                       uint mask, RaySelf self, bool any)
{
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle | geometry_type::bounding_box |
                           (K_HAS2(K_FEAT2_HAIR) ? geometry_type::curve : geometry_type::none));
    p.force_opacity(forced_opacity::opaque);
    p.accept_any_intersection(any);
    ray r(ro, rd, tmin, tmax);
    q.reset(r, K_AS(accel), mask & K_MASK_ALL K_ISECT_TIME(self.time), p);
    while (q.next()) {
        float t;
        if (q.get_candidate_intersection_type() == intersection_type::bounding_box &&
            point_candidate(sc, q, tmin, tmax, self, t)) {
            q.commit_bounding_box_intersection(t);
            if (any)
                q.abort();
        }
    }
    return q.get_committed_intersection_type();
}

K_INLINE bool intersect_closest_points(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, thread Hit& hit,
                                       RaySelf self)
{
    const uint self_curve = ray_self_curve(sc, self);
    const float len = length(rd);
    float tmin = 0.0f;
    for (int i = 0; i <= K_RIBBON_RETRIES; ++i) {
        k_query_t q;
        intersection_type ty = point_query(KG_ARGS, q, ro, rd, tmin, tmax, mask, self, false);
        if (ty == intersection_type::none)
            return false;
        const float dist = q.get_committed_distance();
        if (K_HAS2(K_FEAT2_HAIR) && ty == intersection_type::curve &&
            curve_hit_rejected(sc, q.get_committed_instance_id(), q.get_committed_primitive_id(),
                               q.get_committed_curve_parameter(), dist * len, self.inst, self_curve, self.time)) {
            tmin = dist + max(dist * 1e-6f, 1e-9f);
            continue;
        }
        hit.t = dist;
        hit.instance = q.get_committed_instance_id();
        hit.prim = q.get_committed_primitive_id();
        hit.time = self.time;
        hit.u = hit.v = 0.0f;
        if (ty == intersection_type::triangle) {
            hit.u = q.get_committed_triangle_barycentric_coord().x;
            hit.v = q.get_committed_triangle_barycentric_coord().y;
        } else if (K_HAS2(K_FEAT2_HAIR) && ty == intersection_type::curve) {
            hit.u = q.get_committed_curve_parameter();
            uint flags = sc.meshes[sc.instances[hit.instance].mesh].flags;
            hit.v = (flags & K_MESH_CURVE_RIBBON) != 0u ? curve_ribbon_v(sc, hit.instance, hit.prim, hit.u, hit.t, ro, rd, hit.time)
                                                        : 0.0f;
        }
        return true;
    }
    return false;
}

#endif // K_MOTION

// All geometry is opaque to Metal: alpha is handled by the integrator, which
// uses instance masks (K_MASK_*) to separate transparent meshes.
K_INLINE bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, thread Hit& hit, RaySelf self)
{
#ifndef K_MOTION
    if (K_HAS2(K_FEAT2_POINTS) && !K_HAS2(K_FEAT2_PTABLE))
        return intersect_closest_points(KG_ARGS, ro, rd, tmax, mask, hit, self);
#endif
    if (K_HAS2(K_FEAT2_HAIR | K_FEAT2_MOTION_POINTS)) {
        const uint self_curve = ray_self_curve(sc, self);
        K_POINT_PAYLOAD(self)
        intersector<triangle_data, curve_data, K_ISECT_TAGS> isect;
        isect.assume_geometry_type(geometry_type::triangle | geometry_type::curve |
                                   (K_HAS2(K_FEAT2_MOTION_POINTS) ? geometry_type::bounding_box : geometry_type::none));
        isect.force_opacity(forced_opacity::opaque);
        const float len = length(rd);
        float tmin = 0.0f;
        for (int i = 0; i <= K_RIBBON_RETRIES; ++i) {
            ray r(ro, rd, tmin, tmax);
            auto res = K_HIT_CALL(isect, r, mask, self);
            if (res.type == intersection_type::none)
                return false;
            if (res.type == intersection_type::curve &&
                curve_hit_rejected(sc, res.instance_id, res.primitive_id, res.curve_parameter, res.distance * len,
                                   self.inst, self_curve, self.time)) {
                tmin = res.distance + max(res.distance * 1e-6f, 1e-9f);
                continue;
            }
            hit.time = self.time;
            hit_from_curve_result(sc, res, ro, rd, hit);
            return true;
        }
        return false;
    }
    ray r;
    r.origin = ro;
    r.direction = rd;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data, K_ISECT_TAGS> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    auto res = isect.intersect(r, K_AS(accel), mask & K_MASK_ALL K_ISECT_TIME(self.time));
    if (res.type != intersection_type::triangle)
        return false;
    hit.t = res.distance;
    hit.instance = res.instance_id;
    hit.prim = res.primitive_id;
    hit.u = res.triangle_barycentric_coord.x;
    hit.v = res.triangle_barycentric_coord.y;
    hit.time = self.time;
    return true;
}

// Closest hit on instance `inst` only: the ray goes into the instance's
// object space and against its mesh's own structure, as Cycles' local BVH
// query does. Affine, so t is the same in both spaces.
K_INLINE bool intersect_local(KG_PARAMS, float3 ro, float3 rd, float tmax, uint inst, float time, thread Hit& hit)
{
    KInstance in = instance_at(sc, inst, time);
    if ((K_HAS2(K_FEAT2_HAIR) && (sc.meshes[in.mesh].flags & K_MESH_CURVES) != 0u) ||
        (K_HAS2(K_FEAT2_POINTS) && (sc.meshes[in.mesh].flags & K_MESH_POINTS) != 0u))
        return false; // local queries (subsurface, Bevel) see triangles only
    float3 o = ro - float3(in.xform[0].w, in.xform[1].w, in.xform[2].w);
    // nxform is the inverse transpose, so its transpose inverts the 3x3 part.
    ray r;
    r.origin = in.nxform[0].xyz * o.x + in.nxform[1].xyz * o.y + in.nxform[2].xyz * o.z;
    r.direction = in.nxform[0].xyz * rd.x + in.nxform[1].xyz * rd.y + in.nxform[2].xyz * rd.z;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data K_BLAS_TAGS> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    auto res = isect.intersect(r, sc.mesh_as[in.mesh].as K_ISECT_TIME(time));
    if (res.type != intersection_type::triangle)
        return false;
    hit.t = res.distance;
    hit.instance = inst;
    hit.prim = res.primitive_id;
    hit.u = res.triangle_barycentric_coord.x;
    hit.v = res.triangle_barycentric_coord.y;
    hit.time = time;
    return true;
}

K_INLINE bool intersect_any(KG_PARAMS, float3 ro, float3 rd, float tmax, uint mask, RaySelf self)
{
#ifndef K_MOTION
    if (K_HAS2(K_FEAT2_POINTS) && !K_HAS2(K_FEAT2_PTABLE)) {
        k_query_t q;
        intersection_type ty = point_query(KG_ARGS, q, ro, rd, 0.0f, tmax, mask, self, true);
        if (ty == intersection_type::none)
            return false;
        if (!K_HAS2(K_FEAT2_HAIR) || ty != intersection_type::curve ||
            !curve_hit_rejected(sc, q.get_committed_instance_id(), q.get_committed_primitive_id(),
                                q.get_committed_curve_parameter(), q.get_committed_distance() * length(rd), self.inst,
                                ray_self_curve(sc, self), self.time))
            return true;
        Hit h; // past a rejected curve hit, the closest-hit loop decides
        return intersect_closest(KG_ARGS, ro, rd, tmax, mask, h, self);
    }
#endif
    if (K_HAS2(K_FEAT2_HAIR | K_FEAT2_MOTION_POINTS)) {
        const uint self_curve = ray_self_curve(sc, self);
        K_POINT_PAYLOAD(self)
        ray r(ro, rd, 0.0f, tmax);
        intersector<triangle_data, curve_data, K_ISECT_TAGS> isect;
        isect.assume_geometry_type(geometry_type::triangle | geometry_type::curve |
                                   (K_HAS2(K_FEAT2_MOTION_POINTS) ? geometry_type::bounding_box : geometry_type::none));
        isect.force_opacity(forced_opacity::opaque);
        isect.accept_any_intersection(true);
        auto res = K_HIT_CALL(isect, r, mask, self);
        if (res.type == intersection_type::none)
            return false;
        if (res.type != intersection_type::curve ||
            !curve_hit_rejected(sc, res.instance_id, res.primitive_id, res.curve_parameter, res.distance * length(rd),
                                self.inst, self_curve, self.time))
            return true;
        // An any-hit query may report a far hit: past a rejected one, the
        // closest-hit loop decides (it passes rejected hits in order).
        Hit h;
        return intersect_closest(KG_ARGS, ro, rd, tmax, mask, h, self);
    }
    ray r;
    r.origin = ro;
    r.direction = rd;
    r.min_distance = 0.0f;
    r.max_distance = tmax;
    intersector<triangle_data, K_ISECT_TAGS> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(true);
    auto res = isect.intersect(r, K_AS(accel), mask & K_MASK_ALL K_ISECT_TIME(self.time));
    return res.type != intersection_type::none;
}

#endif
