#pragma once

// Sky Texture host precompute (M5 sky step); PARHELION's own, written from
// the published models and calibrated against Cycles 5.3 renders
// (docs/PLAN.md, the sky step). The kernel half is kernel/svm/sky.h.

#include "scene/scene.h"

#include <vector>

namespace parhelion {

// Preetham et al. 1999: the K_SKY_PREETHAM_WORDS floats the kernel reads
// (sun phi, theta, zenith xyY, Perez coefficients Y, x, y).
void sky_preetham(float3 sun_direction, float turbidity, float out[20]);

// Hosek-Wilkie (XYZ) for the kernel's K_SKY_HOSEK: sun phi and theta, the
// radiance of X, Y, Z, then the nine parameters of X, of Y, of Z.
void sky_hosek(float3 sun_direction, float turbidity, float ground_albedo, float out[32]);

struct SkySingleScattering {
    float sun_elevation = 0.2617994f;
    float sun_size = 0.009512f;
    float altitude = 100.0f; // metres
    float air_density = 1.0f;
    float aerosol_density = 1.0f;
    float ozone_density = 1.0f;
};

constexpr uint32_t kSkyLutWidth = 512, kSkyLutHeight = 256;

// Nishita et al. 1993 single scattering in Cycles' LUT layout: XYZ,
// kSkyLutWidth x kSkyLutHeight, rows top first (as scene images are).
void sky_single_scattering_lut(const SkySingleScattering& p, std::vector<float4>& out);

// The sun disc's XYZ radiance at its bottom and top edge (the kernel
// interpolates between them), and the elevation below which the ground
// hides it.
void sky_single_scattering_sun(const SkySingleScattering& p, float bottom[3], float top[3]);
float sky_earth_intersection_angle(float altitude, bool multiple_scattering = false);

// Multiple Scattering (Blender's default sky), the same layout and
// parameters: an approximation fitted to Cycles 5.3 (docs/PLAN.md, step 8b).
void sky_multiple_scattering_lut(const SkySingleScattering& p, std::vector<float4>& out);
void sky_multiple_scattering_sun(const SkySingleScattering& p, float bottom[3], float top[3]);

} // namespace parhelion
