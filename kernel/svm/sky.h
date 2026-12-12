// Sky Texture (M5 sky step): Preetham and the Nishita LUT types.
//
// The kernel half is ported from Cycles 5.2 kernel/svm/sky.h (Apache-2.0,
// porting approved as D17). The host precompute that feeds it, the
// Preetham coefficients and the Nishita LUT and sun disc, is Parhelion's
// own (scene/sky.cpp). Hosek-Wilkie is not supported.
//
// Directions are in Blender's frame (Z up) and are not normalised, as in
// Cycles. Program layout after the op word and `dir|out`:
//   Preetham: phi, theta, radiance x/y/z, Perez coefficients Y[5], x[5], y[5]
//   Nishita:  texture (a uint word), then sun elevation, sun rotation,
//             angular diameter (< 0: no disc), sun intensity, earth
//             intersection angle, disc bottom XYZ, disc top XYZ

#ifndef PARHELION_KERNEL_SVM_SKY_H
#define PARHELION_KERNEL_SVM_SKY_H

#include "../compat.h"
#include "math.h"
#include "textures.h"

K_NAMESPACE_BEGIN

#define K_SKY_PREETHAM 0u
#define K_SKY_NISHITA 1u
#define K_SKY_PREETHAM_WORDS 20u
#define K_SKY_NISHITA_WORDS 11u // after the texture word

K_INLINE float svm_sky_safe_acos(float x) { return acos(kclamp(x, -1.0f, 1.0f)); }

// Perez et al.'s all-weather luminance distribution, coefficients A..E.
K_INLINE float svm_sky_perez(float c0, float c1, float c2, float c3, float c4, float theta, float gamma)
{
    float ct = cos(theta), cg = cos(gamma);
    return (1.0f + c0 * exp(c1 / ct)) * (1.0f + c2 * exp(c3 * gamma) + c4 * cg * cg);
}

// Cycles' xyY_to_xyz.
K_INLINE float3 svm_sky_xyY_to_xyz(float x, float y, float Y)
{
    float X = y != 0.0f ? (x / y) * Y : 0.0f;
    float Z = (y != 0.0f && Y != 0.0f) ? (1.0f - x - y) / y * Y : 0.0f;
    return make_float3(X, Y, Z);
}

K_INLINE float3 svm_sky_rgb_clamped(float3 xyz)
{
    float3 c = svm_xyz_to_rec709(xyz);
    return make_float3(max(c.x, 0.0f), max(c.y, 0.0f), max(c.z, 0.0f));
}

// "A Practical Analytic Model for Daylight" (Preetham, Shirley, Smits).
// `w` holds the K_SKY_PREETHAM_WORDS floats in program order.
K_INLINE float3 svm_sky_preetham(float3 dir, K_THREAD const float* w)
{
    float theta = svm_sky_safe_acos(dir.z);
    float phi = -atan2(dir.y, dir.x) + 0.5f * K_PI;
    float sunphi = w[0], suntheta = w[1];
    float cospsi = sin(theta) * sin(suntheta) * cos(sunphi - phi) + cos(theta) * cos(suntheta);
    float gamma = svm_sky_safe_acos(cospsi);
    theta = min(theta, 0.5f * K_PI - 0.001f);
    float x = w[3] * svm_sky_perez(w[10], w[11], w[12], w[13], w[14], theta, gamma);
    float y = w[4] * svm_sky_perez(w[15], w[16], w[17], w[18], w[19], theta, gamma);
    float Y = w[2] * svm_sky_perez(w[5], w[6], w[7], w[8], w[9], theta, gamma);
    return svm_sky_rgb_clamped(svm_sky_xyY_to_xyz(x, y, Y));
}

// Cycles' precise_angle.
K_INLINE float svm_sky_angle(float3 a, float3 b) { return 2.0f * atan2(length(a - b), length(a + b)); }

// Nishita: the sun disc in XYZ (zero outside it) and the LUT coordinates of
// `dir`. `w` holds the K_SKY_NISHITA_WORDS floats after the texture word.
K_INLINE float3 svm_sky_nishita_disc(float3 dir, K_THREAD const float* w, K_OUT(float2) uv)
{
    float sun_elevation = w[0], sun_rotation = w[1], angular_diameter = w[2];
    float sun_intensity = w[3], earth_intersection_angle = w[4];
    float theta = svm_sky_safe_acos(dir.z), phi = atan2(dir.y, dir.x);
    float st = sun_elevation - 0.5f * K_PI, sp = sun_rotation - 0.5f * K_PI;
    float3 sun_dir = make_float3(sin(st) * cos(sp), sin(st) * sin(sp), cos(st));
    float sun_dir_angle = svm_sky_angle(dir, sun_dir);
    float half_angular = angular_diameter * 0.5f;
    float dir_elevation = 0.5f * K_PI - theta;
    float3 xyz = make_float3(0.0f, 0.0f, 0.0f);
    if (angular_diameter >= 0.0f && sun_dir_angle < half_angular && dir_elevation > earth_intersection_angle) {
        float y = (dir_elevation - sun_elevation) / angular_diameter + 0.5f;
        float r = sun_dir_angle / half_angular;
        float limb = 1.0f - 0.6f * (1.0f - sqrt(1.0f - r * r));
        float3 bottom = make_float3(w[5], w[6], w[7]), top = make_float3(w[8], w[9], w[10]);
        xyz = (bottom + (top - bottom) * y) * (sun_intensity * limb);
    }
    float u = svm_fract((-phi - 0.5f * K_PI + sun_rotation) * (1.0f / K_2PI));
    float e = sqrt(fabs(dir_elevation) * (2.0f / K_PI));
    float v = (dir_elevation < 0.0f ? -e : e) * 0.5f + 0.5f;
    uv = make_float2(u, v);
    return xyz;
}

K_NAMESPACE_END

#endif
