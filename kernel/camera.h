// Panoramic cameras: Cycles' kernel/camera/projection.h (each projection both
// ways) and camera_sample_panorama (kernel/camera/camera.h), with its depth
// of field. Camera::pano.x holds the K_PANO_* type (0: perspective).
//
// Panorama space is Cycles' camera space for these cameras: +x looks ahead,
// +y left, +z up; the mirror ball looks along -y instead (Cycles' blender
// sync turns the Blender camera so; camera_pano_axes).

#ifndef PARHELION_KERNEL_CAMERA_H
#define PARHELION_KERNEL_CAMERA_H

#include "types.h"
#include "scene_data.h"

K_NAMESPACE_BEGIN

// The panorama type (K_PANO_*), K_PANO_NONE for a perspective or orthographic camera.
K_INLINE uint camera_pano_type(Camera cam)
{
    uint t = uint(K_FLOAT_AS_INT(cam.pano.x));
    return t == K_CAM_ORTHO ? K_PANO_NONE : t;
}

K_INLINE bool camera_is_ortho(Camera cam) { return uint(K_FLOAT_AS_INT(cam.pano.x)) == K_CAM_ORTHO; }

// Quaternions (x, y, z, w) for camera motion.
K_INLINE float3 camera_quat_rotate(float4 q, float3 v)
{
    float3 u = make_float3(q.x, q.y, q.z);
    return v + cross(u, cross(u, v) + v * q.w) * 2.0f;
}

// Cycles' quat_interpolate (its CPU kernel's slerp).
K_INLINE float4 camera_quat_slerp(float4 a, float4 b, float t)
{
    float c = dot(a, b);
    if (c > 0.9995f)
        return normalize(a * (1.0f - t) + b * t);
    float th = acos(kclamp(c, -1.0f, 1.0f)) * t;
    float4 perp = normalize(b - a * c);
    return a * cos(th) + perp * sin(th);
}

// Cycles' transform_motion_array_interpolate over its three camera steps
// (shutter open, the frame, shutter close at times 0, 0.5, 1): rotation by
// slerp, translation and the field of view's scale linearly. The steps are
// relative to the frame's camera, which gives the same result.
// More steps (the camera's Steps; Camera::shutter.w of them): `steps` holds each step's rotation
// and translation | scale, and the two steps around the time are interpolated alike.
K_INLINE Camera camera_at_time(Camera c, float time, const K_GLOBAL float4* steps)
{
    float4 one = make_float4(0.0f, 0.0f, 0.0f, 1.0f), q;
    float3 t;
    float k;
    const uint n = uint(c.shutter.w);
    if (n > 3u && steps) {
        float ft = time * float(n - 1u);
        uint i = min(uint(max(ft, 0.0f)), n - 2u);
        float s = ft - float(i);
        float4 t0 = steps[i * 2u + 1u], t1 = steps[i * 2u + 3u];
        q = camera_quat_slerp(steps[i * 2u], steps[i * 2u + 2u], s);
        t = make_float3(t0.x, t0.y, t0.z) * (1.0f - s) + make_float3(t1.x, t1.y, t1.z) * s;
        k = t0.w * (1.0f - s) + t1.w * s;
    } else if (time < 0.5f) {
        float s = time * 2.0f;
        q = camera_quat_slerp(c.motion_q_pre, one, s);
        t = make_float3(c.motion_t_pre.x, c.motion_t_pre.y, c.motion_t_pre.z) * (1.0f - s);
        k = c.motion_t_pre.w * (1.0f - s) + s;
    } else {
        float s = (time - 0.5f) * 2.0f;
        q = camera_quat_slerp(one, c.motion_q_post, s);
        t = make_float3(c.motion_t_post.x, c.motion_t_post.y, c.motion_t_post.z) * s;
        k = (1.0f - s) + c.motion_t_post.w * s;
    }
    float lr = length(c.right.xyz), lu = length(c.up.xyz);
    float3 R = c.right.xyz / lr, U = c.up.xyz / lu, B = -c.forward.xyz;
    float3 r = camera_quat_rotate(q, make_float3(1.0f, 0.0f, 0.0f));
    float3 u = camera_quat_rotate(q, make_float3(0.0f, 1.0f, 0.0f));
    float3 b = camera_quat_rotate(q, make_float3(0.0f, 0.0f, 1.0f));
    float3 o = c.origin.xyz + R * t.x + U * t.y + B * t.z;
    float3 Rn = R * r.x + U * r.y + B * r.z, Un = R * u.x + U * u.y + B * u.z, Bn = R * b.x + U * b.y + B * b.z;
    c.origin = make_float4(o.x, o.y, o.z, c.origin.w);
    c.right = make_float4(Rn.x * lr * k, Rn.y * lr * k, Rn.z * lr * k, c.right.w);
    c.up = make_float4(Un.x * lu * k, Un.y * lu * k, Un.z * lu * k, c.up.w);
    c.forward = make_float4(-Bn.x, -Bn.y, -Bn.z, c.forward.w);
    return c;
}

// Cycles' spherical_stereo_transform: the ray (P, D) of one eye, offset
// sideways (around `up`) by the interocular offset, faded towards the
// poles by the pole merge, and turned to meet the centre ray at the
// convergence distance (none for parallel convergence).
K_INLINE void camera_spherical_stereo(Camera cam, float3 up, K_OUT(float3) P, K_OUT(float3) D)
{
    float off = cam.stereo.x;
    if (cam.stereo.w > 0.0f) {
        float alt = fabs(asin(kclamp(dot(D, up), -1.0f, 1.0f)));
        if (alt > cam.stereo.w)
            off = 0.0f;
        else if (alt > cam.stereo.z)
            off *= cos((alt - cam.stereo.z) / (cam.stereo.w - cam.stereo.z) * (0.5f * K_PI));
    }
    float3 so = normalize(cross(D, up)) * off;
    P += so;
    if (cam.stereo.y > 0.0f)
        D = normalize(D * cam.stereo.y - so);
}

// Cycles' far clip for a camera ray (bounce 0, and on through pass-through
// surfaces, which keep its line) now at ro along rd: the ray's tmax there.
// Cycles gives the ray tmax = clip end - clip start from the near-clip
// point (divided by the pinhole ray's cosine for a perspective camera), so
// it ends at the far plane (a sphere for a panorama); with depth of field
// this takes the plane, a difference of a fraction of the lens's tilt.
K_INLINE float camera_clip_tmax(Camera cam, float3 ro, float3 rd)
{
    float far = cam.pano_sensor.w;
    if (!(far > 0.0f))
        return K_RAY_INF;
    float3 o = ro - cam.origin.xyz;
    if (camera_pano_type(cam) != K_PANO_NONE)
        return max(far - dot(o, rd), 0.0f);
    float c = dot(rd, cam.forward.xyz);
    return c > 0.0f ? max((far - dot(o, cam.forward.xyz)) / c, 0.0f) : K_RAY_INF;
}

K_INLINE float pano_safe_acos(float x)
{
    return acos(kclamp(x, -1.0f, 1.0f));
}

K_INLINE float pano_safe_divide(float a, float b)
{
    return b != 0.0f ? a / b : 0.0f;
}

K_INLINE float2 pano_safe_normalize2(float2 v)
{
    float l = sqrt(v.x * v.x + v.y * v.y);
    return l != 0.0f ? make_float2(v.x / l, v.y / l) : make_float2(0.0f, 0.0f);
}

// ---- Equirectangular, central cylindrical

K_INLINE float3 equirectangular_range_to_direction(float u, float v, float4 range)
{
    float phi = range.x * u + range.y;
    float theta = range.z * v + range.w;
    return make_float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
}

K_INLINE float2 direction_to_equirectangular_range(float3 dir, float4 range)
{
    if (dir.x == 0.0f && dir.y == 0.0f && dir.z == 0.0f)
        return make_float2(0.0f, 0.0f);
    float u = (atan2(dir.y, dir.x) - range.y) / range.x;
    float v = (acos(dir.z / length(dir)) - range.w) / range.z;
    return make_float2(u, v);
}

K_INLINE float3 central_cylindrical_to_direction(float u, float v, float4 range)
{
    float theta = range.x + (range.y - range.x) * u;
    float z = range.z + (range.w - range.z) * v;
    return make_float3(cos(theta), sin(theta), z);
}

K_INLINE float2 direction_to_central_cylindrical(float3 dir, float4 range)
{
    float z = dir.z / sqrt(dir.x * dir.x + dir.y * dir.y);
    float theta = atan2(dir.y, dir.x);
    return make_float2((theta - range.x) / (range.y - range.x), (z - range.z) / (range.w - range.z));
}

// ---- Fisheyes

K_INLINE float3 fisheye_to_direction(float theta, float u, float v, float r)
{
    float phi = pano_safe_acos(pano_safe_divide(u, r));
    if (v < 0.0f)
        phi = -phi;
    return make_float3(cos(theta), -cos(phi) * sin(theta), sin(phi) * sin(theta));
}

K_INLINE float3 fisheye_equidistant_to_direction(float u, float v, float fov)
{
    u = (u - 0.5f) * 2.0f;
    v = (v - 0.5f) * 2.0f;
    float r = sqrt(u * u + v * v);
    if (r > 1.0f)
        return make_float3(0.0f, 0.0f, 0.0f);
    return fisheye_to_direction(r * fov * 0.5f, u, v, r);
}

K_INLINE float2 direction_to_fisheye_equidistant(float3 dir, float fov)
{
    float r = atan2(sqrt(dir.y * dir.y + dir.z * dir.z), dir.x) / fov;
    float2 uv = pano_safe_normalize2(make_float2(dir.y, dir.z));
    return make_float2(0.5f - r * uv.x, r * uv.y + 0.5f);
}

K_INLINE float3 fisheye_equisolid_to_direction(float u, float v, float lens, float fov, float width, float height)
{
    u = (u - 0.5f) * width;
    v = (v - 0.5f) * height;
    float rmax = 2.0f * lens * sin(fov * 0.25f);
    float r = sqrt(u * u + v * v);
    if (r > rmax)
        return make_float3(0.0f, 0.0f, 0.0f);
    float theta = 2.0f * asin(r / (2.0f * lens));
    return fisheye_to_direction(theta, u, v, r);
}

K_INLINE float2 direction_to_fisheye_equisolid(float3 dir, float lens, float width, float height)
{
    float theta = pano_safe_acos(dir.x);
    float r = 2.0f * lens * sin(theta * 0.5f);
    float2 uv = pano_safe_normalize2(make_float2(dir.y, dir.z));
    return make_float2(0.5f - r * uv.x / width, r * uv.y / height + 0.5f);
}

// theta = -(k0 + k1 r + k2 r^2 + k3 r^3 + k4 r^4), r in millimetres.
K_INLINE float3 fisheye_lens_polynomial_to_direction(float u, float v, float k0, float4 k, float fov, float width,
                                                     float height)
{
    u = (u - 0.5f) * width;
    v = (v - 0.5f) * height;
    float r = sqrt(u * u + v * v);
    float r2 = r * r;
    float theta = -(k0 + k.x * r + k.y * r2 + k.z * r2 * r + k.w * r2 * r2);
    if (fabs(theta) > 0.5f * fov)
        return make_float3(0.0f, 0.0f, 0.0f);
    return fisheye_to_direction(theta, u, v, r);
}

K_INLINE float2 direction_to_fisheye_lens_polynomial(float3 dir, float k0, float4 k, float width, float height)
{
    float theta = -pano_safe_acos(dir.x);
    // Newton's method on F(r) = theta - polynomial(r), from the closed form
    // for k2 = k3 = k4 = 0.
    float r = (theta - k0) / k.x;
    for (int i = 0; i < 20; i++) {
        float old_r = r;
        float r2 = r * r;
        float F = theta - (k0 + k.x * r + k.y * r2 + k.z * r2 * r + k.w * r2 * r2);
        float dF = k.x + 2.0f * k.y * r + 3.0f * k.z * r2 + 4.0f * k.w * r2 * r;
        r += F / dF;
        if (fabs(r - old_r) < 1e-6f)
            break;
    }
    float2 uv = pano_safe_normalize2(make_float2(dir.y, dir.z));
    return make_float2(0.5f - r * uv.x / width, r * uv.y / height + 0.5f);
}

// ---- Mirror ball, equiangular cubemap face

K_INLINE float3 mirrorball_to_direction(float u, float v)
{
    float3 dir;
    dir.x = 2.0f * u - 1.0f;
    dir.z = 2.0f * v - 1.0f;
    if (dir.x * dir.x + dir.z * dir.z > 1.0f)
        return make_float3(0.0f, 0.0f, 0.0f);
    dir.y = -sqrt(max(1.0f - dir.x * dir.x - dir.z * dir.z, 0.0f));
    // The reflection of a view along -y.
    float3 I = make_float3(0.0f, -1.0f, 0.0f);
    return dir * (2.0f * dot(dir, I)) - I;
}

K_INLINE float2 direction_to_mirrorball(float3 dir)
{
    dir.y -= 1.0f;
    float div = 2.0f * sqrt(max(-0.5f * dir.y, 0.0f));
    if (div > 0.0f)
        dir = dir / div;
    return make_float2(0.5f * (dir.x + 1.0f), 0.5f * (dir.z + 1.0f));
}

K_INLINE float3 equiangular_cubemap_face_to_direction(float u, float v)
{
    u = tan((0.5f - u) * (0.5f * K_PI));
    v = tan((v - 0.5f) * (0.5f * K_PI));
    return normalize(make_float3(1.0f, u, v));
}

K_INLINE float2 direction_to_equiangular_cubemap_face(float3 dir)
{
    float u = 0.5f - atan2(dir.y, dir.x) * 2.0f / K_PI;
    float v = atan2(dir.z, dir.x) * 2.0f / K_PI + 0.5f;
    return make_float2(u, v);
}

// ---- Dispatch. (u, v): the image position, (0, 0) bottom left, (1, 1) top
// right. A zero direction: outside the lens (a fisheye's circle).

K_INLINE float3 panorama_to_direction(Camera cam, float u, float v)
{
    switch (camera_pano_type(cam)) {
    case K_PANO_EQUIRECTANGULAR: return equirectangular_range_to_direction(u, v, cam.pano_range);
    case K_PANO_EQUIANGULAR_CUBEMAP_FACE: return equiangular_cubemap_face_to_direction(u, v);
    case K_PANO_MIRRORBALL: return mirrorball_to_direction(u, v);
    case K_PANO_FISHEYE_EQUIDISTANT: return fisheye_equidistant_to_direction(u, v, cam.pano.y);
    case K_PANO_FISHEYE_LENS_POLYNOMIAL:
        return fisheye_lens_polynomial_to_direction(u, v, cam.pano.w, cam.pano_range, cam.pano.y, cam.pano_sensor.x,
                                                    cam.pano_sensor.y);
    case K_PANO_CENTRAL_CYLINDRICAL: return central_cylindrical_to_direction(u, v, cam.pano_range);
    case K_PANO_FISHEYE_EQUISOLID:
    default:
        return fisheye_equisolid_to_direction(u, v, cam.pano.z, cam.pano.y, cam.pano_sensor.x, cam.pano_sensor.y);
    }
}

K_INLINE float2 direction_to_panorama(Camera cam, float3 dir)
{
    switch (camera_pano_type(cam)) {
    case K_PANO_EQUIRECTANGULAR: return direction_to_equirectangular_range(dir, cam.pano_range);
    case K_PANO_EQUIANGULAR_CUBEMAP_FACE: return direction_to_equiangular_cubemap_face(dir);
    case K_PANO_MIRRORBALL: return direction_to_mirrorball(dir);
    case K_PANO_FISHEYE_EQUIDISTANT: return direction_to_fisheye_equidistant(dir, cam.pano.y);
    case K_PANO_FISHEYE_LENS_POLYNOMIAL:
        return direction_to_fisheye_lens_polynomial(dir, cam.pano.w, cam.pano_range, cam.pano_sensor.x,
                                                     cam.pano_sensor.y);
    case K_PANO_CENTRAL_CYLINDRICAL: return direction_to_central_cylindrical(dir, cam.pano_range);
    case K_PANO_FISHEYE_EQUISOLID:
    default: return direction_to_fisheye_equisolid(dir, cam.pano.z, cam.pano_sensor.x, cam.pano_sensor.y);
    }
}

// The world directions of Cycles' camera-space axes (its worldtocamera):
// for a perspective camera x right, y up, z ahead; for a panoramic one the
// panorama space above. Camera texture coordinates, Vector Transform and
// Camera Data use them.
K_INLINE void camera_space_axes(Camera cam, K_OUT(float3) X, K_OUT(float3) Y, K_OUT(float3) Z)
{
    float3 R = normalize(cam.right.xyz), U = normalize(cam.up.xyz), F = cam.forward.xyz;
    uint t = camera_pano_type(cam);
    if (t == K_PANO_NONE) {
        X = R;
        Y = U;
        Z = F;
    } else if (t == K_PANO_MIRRORBALL) {
        X = R;
        Y = -F;
        Z = U;
    } else {
        X = F;
        Y = -R;
        Z = U;
    }
}

K_INLINE float3 camera_pano_to_world(Camera cam, float3 p)
{
    float3 X, Y, Z;
    camera_space_axes(cam, X, Y, Z);
    return X * p.x + Y * p.y + Z * p.z;
}

K_INLINE float3 camera_world_to_pano(Camera cam, float3 d)
{
    float3 X, Y, Z;
    camera_space_axes(cam, X, Y, Z);
    return make_float3(dot(d, X), dot(d, Y), dot(d, Z));
}

K_NAMESPACE_END

#endif // PARHELION_KERNEL_CAMERA_H
