// Pure functions of the simpler procedural texture nodes (Checker,
// Gradient, Brick, Magic, Wave) and the colour and vector utility nodes
// (Hue/Saturation/Value, Gamma, Brightness/Contrast, Invert, Blackbody,
// Wavelength, Vector Rotate), ported from Cycles 5.2 (kernel/svm/checker.h,
// gradient.h, brick.h, magic.h, wave.h, hsv.h, gamma.h, brightness.h,
// invert.h, blackbody.h, wavelength.h, vector_rotate.h, math_util.h,
// color_util.h, kernel/tables.h, util/math_float3.h; Apache-2.0, porting
// approved as D17). Noise, Voronoi, Gabor and Radial Tiling have their own
// headers; ramps, curves and Vector Transform read program data or scene
// transforms and live in svm.h.

#ifndef PARHELION_KERNEL_SVM_TEXTURES_H
#define PARHELION_KERNEL_SVM_TEXTURES_H

#include "../compat.h"
#include "math.h"
#include "noise.h"

K_NAMESPACE_BEGIN

// Node enums (Cycles' values).
#define K_GRADIENT_LINEAR 0u
#define K_GRADIENT_QUADRATIC 1u
#define K_GRADIENT_EASING 2u
#define K_GRADIENT_DIAGONAL 3u
#define K_GRADIENT_RADIAL 4u
#define K_GRADIENT_QUADRATIC_SPHERE 5u
#define K_GRADIENT_SPHERICAL 6u

#define K_WAVE_BANDS 0u
#define K_WAVE_RINGS 1u
#define K_WAVE_DIR_X 0u
#define K_WAVE_DIR_Y 1u
#define K_WAVE_DIR_Z 2u
#define K_WAVE_DIR_DIAGONAL 3u  // bands
#define K_WAVE_DIR_SPHERICAL 3u // rings
#define K_WAVE_PROFILE_SIN 0u
#define K_WAVE_PROFILE_SAW 1u
#define K_WAVE_PROFILE_TRI 2u

#define K_VROT_AXIS 0u
#define K_VROT_X 1u
#define K_VROT_Y 2u
#define K_VROT_Z 3u
#define K_VROT_EULER_XYZ 4u

#define K_VXF_VECTOR 0u
#define K_VXF_POINT 1u
#define K_VXF_NORMAL 2u
#define K_VXF_WORLD 0u
#define K_VXF_OBJECT 1u
#define K_VXF_CAMERA 2u

// Cycles' smoothstepf.
K_INLINE float svm_smoothstepf(float f)
{
    if (f <= 0.0f)
        return 0.0f;
    if (f >= 1.0f)
        return 1.0f;
    float ff = f * f;
    return 3.0f * ff - 2.0f * ff * f;
}

// ---------------------------------------------------------------- Checker

K_INLINE float svm_checker(float3 p)
{
    // Avoid precision issues on unit coordinates.
    p.x = (p.x + 0.000001f) * 0.999999f;
    p.y = (p.y + 0.000001f) * 0.999999f;
    p.z = (p.z + 0.000001f) * 0.999999f;
    int xi = abs(int(floor(p.x)));
    int yi = abs(int(floor(p.y)));
    int zi = abs(int(floor(p.z)));
    return ((xi % 2 == yi % 2) == (zi % 2 != 0)) ? 1.0f : 0.0f;
}

// ---------------------------------------------------------------- Gradient

K_INLINE float svm_gradient(float3 p, uint type)
{
    float x = p.x, y = p.y, z = p.z;
    if (type == K_GRADIENT_LINEAR)
        return x;
    if (type == K_GRADIENT_QUADRATIC) {
        float r = max(x, 0.0f);
        return r * r;
    }
    if (type == K_GRADIENT_EASING) {
        float r = min(max(x, 0.0f), 1.0f);
        float t = r * r;
        return 3.0f * t - 2.0f * t * r;
    }
    if (type == K_GRADIENT_DIAGONAL)
        return (x + y) * 0.5f;
    if (type == K_GRADIENT_RADIAL)
        return atan2(y, x) / K_2PI + 0.5f;
    // Biased so a unit-length p gives exactly zero.
    float r = max(0.999999f - sqrt(x * x + y * y + z * z), 0.0f);
    if (type == K_GRADIENT_QUADRATIC_SPHERE)
        return r * r;
    if (type == K_GRADIENT_SPHERICAL)
        return r;
    return 0.0f;
}

// ---------------------------------------------------------------- Brick

K_INLINE float svm_brick_noise(uint n) // fast integer noise
{
    n = (n + 1013u) & 0x7fffffffu;
    n = (n >> 13u) ^ n;
    uint nn = (n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
    return 0.5f * (float(nn) / 1073741824.0f);
}

// (tint, mortar)
K_INLINE float2 svm_brick(float3 p, float mortar_size, float mortar_smooth, float bias, float brick_width,
                          float row_height, float offset_amount, int offset_frequency, float squash_amount,
                          int squash_frequency)
{
    float offset = 0.0f;
    int rownum = int(floor(p.y / row_height));
    if (offset_frequency != 0 && squash_frequency != 0) {
        brick_width *= (rownum % squash_frequency) != 0 ? 1.0f : squash_amount;           // squash
        offset = (rownum % offset_frequency) != 0 ? 0.0f : (brick_width * offset_amount); // offset
    }
    int bricknum = int(floor((p.x + offset) / brick_width));
    float x = (p.x + offset) - brick_width * float(bricknum);
    float y = p.y - row_height * float(rownum);
    uint seed = (uint(rownum) << 16u) + uint(bricknum & 0xFFFF);
    float tint = svm_saturate(svm_brick_noise(seed) + bias);
    float min_dist = min(min(x, y), min(brick_width - x, row_height - y));
    float mortar;
    if (min_dist >= mortar_size)
        mortar = 0.0f;
    else if (mortar_smooth == 0.0f)
        mortar = 1.0f;
    else {
        min_dist = 1.0f - min_dist / mortar_size;
        mortar = svm_smoothstepf(min_dist / mortar_smooth);
    }
    return make_float2(tint, mortar);
}

// ---------------------------------------------------------------- Magic

K_INLINE float3 svm_magic(float3 p, float scale, int n, float distortion)
{
    // fmod keeps sin/cos arguments small (no NaN or banding for large p).
    float px = fmod(p.x * scale, K_2PI);
    float py = fmod(p.y * scale, K_2PI);
    float pz = fmod(p.z * scale, K_2PI);
    float x = sin((px + py + pz) * 5.0f);
    float y = cos((-px + py - pz) * 5.0f);
    float z = -cos((-px - py + pz) * 5.0f);
    if (n > 0) {
        x *= distortion;
        y *= distortion;
        z *= distortion;
        y = -cos(x - y + z);
        y *= distortion;
        if (n > 1) {
            x = cos(x - y - z);
            x *= distortion;
            if (n > 2) {
                z = sin(-x - y - z);
                z *= distortion;
                if (n > 3) {
                    x = -cos(-x + y - z);
                    x *= distortion;
                    if (n > 4) {
                        y = -sin(-x + y + z);
                        y *= distortion;
                        if (n > 5) {
                            y = -cos(-x + y + z);
                            y *= distortion;
                            if (n > 6) {
                                x = cos(x + y + z);
                                x *= distortion;
                                if (n > 7) {
                                    z = sin(x + y - z);
                                    z *= distortion;
                                    if (n > 8) {
                                        x = -cos(-x - y + z);
                                        x *= distortion;
                                        if (n > 9) {
                                            y = -sin(x - y + z);
                                            y *= distortion;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (distortion != 0.0f) {
        distortion *= 2.0f;
        x /= distortion;
        y /= distortion;
        z /= distortion;
    }
    return make_float3(0.5f - x, 0.5f - y, 0.5f - z);
}

// ---------------------------------------------------------------- Wave

K_INLINE float svm_wave(uint type, uint bands_dir, uint rings_dir, uint profile, float3 p, float distortion,
                        float detail, float dscale, float droughness, float phase)
{
    // Prevent precision issues on unit coordinates.
    p = (p + svm_f3(0.000001f)) * 0.999999f;
    float n;
    if (type == K_WAVE_BANDS) {
        if (bands_dir == K_WAVE_DIR_X)
            n = p.x * 20.0f;
        else if (bands_dir == K_WAVE_DIR_Y)
            n = p.y * 20.0f;
        else if (bands_dir == K_WAVE_DIR_Z)
            n = p.z * 20.0f;
        else
            n = (p.x + p.y + p.z) * 10.0f;
    } else {
        float3 rp = p;
        if (rings_dir == K_WAVE_DIR_X)
            rp *= make_float3(0.0f, 1.0f, 1.0f);
        else if (rings_dir == K_WAVE_DIR_Y)
            rp *= make_float3(1.0f, 0.0f, 1.0f);
        else if (rings_dir == K_WAVE_DIR_Z)
            rp *= make_float3(1.0f, 1.0f, 0.0f);
        n = sqrt(rp.x * rp.x + rp.y * rp.y + rp.z * rp.z) * 20.0f;
    }
    n += phase;
    if (distortion != 0.0f)
        n += distortion * (noise_fbm(p * dscale, detail, droughness, 2.0f, true) * 2.0f - 1.0f);
    if (profile == K_WAVE_PROFILE_SIN)
        return 0.5f + 0.5f * sin(n - 0.5f * K_PI);
    if (profile == K_WAVE_PROFILE_SAW) {
        n /= K_2PI;
        return n - floor(n);
    }
    n /= K_2PI;
    return fabs(n - floor(n + 0.5f)) * 2.0f;
}

// ---------------------------------------------------------------- colour

K_INLINE float3 svm_hsv_node(float3 in_color, float hue, float sat, float val, float fac)
{
    float3 color = svm_rgb_to_hsv(in_color);
    color.x = svm_fract(color.x + hue + 0.5f);
    color.y = svm_saturate(color.y * sat);
    color.z *= val;
    color = svm_hsv_to_rgb(color);
    color.x = fac * color.x + (1.0f - fac) * in_color.x;
    color.y = fac * color.y + (1.0f - fac) * in_color.y;
    color.z = fac * color.z + (1.0f - fac) * in_color.z;
    // No negative values from over-saturation.
    return make_float3(max(color.x, 0.0f), max(color.y, 0.0f), max(color.z, 0.0f));
}

K_INLINE float3 svm_gamma_color(float3 color, float gamma)
{
    if (gamma == 0.0f)
        return make_float3(1.0f, 1.0f, 1.0f);
    if (color.x > 0.0f)
        color.x = pow(color.x, gamma);
    if (color.y > 0.0f)
        color.y = pow(color.y, gamma);
    if (color.z > 0.0f)
        color.z = pow(color.z, gamma);
    return color;
}

K_INLINE float3 svm_brightness_contrast(float3 color, float brightness, float contrast)
{
    float a = 1.0f + contrast;
    float b = brightness - contrast * 0.5f;
    return make_float3(max(a * color.x + b, 0.0f), max(a * color.y + b, 0.0f), max(a * color.z + b, 0.0f));
}

K_INLINE float svm_invert1(float color, float factor) { return factor * (1.0f - color) + (1.0f - factor) * color; }

// Blackbody in Rec.709 (scene linear in PARHELION): Cycles'
// svm_math_blackbody_color_rec709, fitted curves a/t + b t + c for red and
// green and a cubic for blue. Not clamped (the Principled Volume uses it so).
K_INLINE float3 svm_blackbody_rec709(float t)
{
    float3 c;
    if (t >= 12000.0f)
        c = make_float3(0.8262954810464208f, 0.9945080501520986f, 1.566307710274283f);
    else if (t < 800.0f)
        c = make_float3(5.413294490189271f, -0.20319390035873933f, -0.0822535242887164f);
    else {
        float r0, r1, r2, g0, g1, g2, b0, b1, b2, b3;
        if (t >= 6365.0f) {
            r0 = 3.78717450e+03f; r1 = 9.35907826e-06f; r2 = 3.99075871e-01f;
            g0 = -5.00799571e+02f; g1 = -4.59832026e-06f; g2 = 1.09098763e+00f;
            b0 = 6.72650283e-13f; b1 = -2.73078809e-08f; b2 = 4.24098264e-04f; b3 = -7.52335691e-01f;
        } else if (t >= 3315.0f) {
            r0 = 4.59509185e+03f; r1 = 2.87495649e-05f; r2 = 1.50345020e-01f;
            g0 = -1.17554822e+03f; g1 = -2.16378048e-05f; g2 = 1.30408023e+00f;
            b0 = -1.61997957e-13f; b1 = -1.64216008e-08f; b2 = 3.86216271e-04f; b3 = -7.38077418e-01f;
        } else if (t >= 1902.0f) {
            r0 = 4.67028036e+03f; r1 = 2.91258199e-05f; r2 = 1.26703442e-01f;
            g0 = -1.42529332e+03f; g1 = -4.01150431e-05f; g2 = 1.43972784e+00f;
            b0 = -1.97075738e-11f; b1 = 1.75359352e-07f; b2 = -2.50542825e-04f; b3 = -2.22783266e-02f;
        } else if (t >= 1449.0f) {
            r0 = 4.09461742e+03f; r1 = -1.27446582e-04f; r2 = 7.25731635e-01f;
            g0 = -1.26571316e+03f; g1 = 4.87340896e-06f; g2 = 1.27054498e+00f;
            b0 = -3.61460868e-11f; b1 = 2.84822009e-07f; b2 = -4.93211319e-04f; b3 = 1.56723440e-01f;
        } else if (t >= 1167.0f) {
            r0 = 3.34143193e+03f; r1 = -4.86551192e-04f; r2 = 1.76486769e+00f;
            g0 = -1.02363977e+03f; g1 = 1.20223470e-04f; g2 = 9.36662319e-01f;
            b0 = -1.40949732e-11f; b1 = 1.89878968e-07f; b2 = -3.56632824e-04f; b3 = 9.10767778e-02f;
        } else if (t >= 965.0f) {
            r0 = 2.48845471e+03f; r1 = -1.11330907e-03f; r2 = 3.22621544e+00f;
            g0 = -7.55994277e+02f; g1 = 3.16730098e-04f; g2 = 4.78306139e-01f;
            b0 = 2.40430366e-11f; b1 = 5.55021075e-08f; b2 = -1.98503712e-04f; b3 = 2.89312858e-02f;
        } else {
            r0 = 1.61919106e+03f; r1 = -2.05010916e-03f; r2 = 5.02995757e+00f;
            g0 = -4.88999748e+02f; g1 = 6.04330754e-04f; g2 = -7.55807526e-02f;
            b0 = 5.96945309e-11f; b1 = -4.85742887e-08f; b2 = -9.70622247e-05f; b3 = -4.07936148e-03f;
        }
        float t_inv = 1.0f / t;
        c = make_float3(r0 * t_inv + r1 * t + r2, g0 * t_inv + g1 * t + g2, ((b0 * t + b1) * t + b2) * t + b3);
    }
    return c;
}

// The Blackbody node: clamped at 0.
K_INLINE float3 svm_blackbody(float t)
{
    float3 c = svm_blackbody_rec709(t);
    return make_float3(max(c.x, 0.0f), max(c.y, 0.0f), max(c.z, 0.0f));
}

// CIE XYZ (D65) to linear Rec.709, as Blender 5.2's OCIO config gives it
// (cie_xyz_d65_interchange -> scene_linear); Cycles' film.xyz_to_r/g/b.
K_INLINE float3 svm_xyz_to_rec709(float3 xyz)
{
    return make_float3(3.2409698963165283f * xyz.x - 1.5373831987380981f * xyz.y - 0.49861079454421997f * xyz.z,
                       -0.969243586063385f * xyz.x + 1.8759675025939941f * xyz.y + 0.041555099189281464f * xyz.z,
                       0.05563009902834892f * xyz.x - 0.20397700369358063f * xyz.y + 1.056971549987793f * xyz.z);
}

// Wavelength: `c0`, `c1` are the CIE colour-matching rows at and after the
// wavelength's 5 nm step i (svm_wavelength_index), `f` the fraction.
K_INLINE int svm_wavelength_index(float lambda_nm, K_OUT(float) f)
{
    float ii = (lambda_nm - 380.0f) * (1.0f / 5.0f); // 0..80
    int i = int(ii);
    f = ii - float(i);
    return i;
}

K_INLINE float3 svm_wavelength_rgb(float3 xyz)
{
    float3 c = svm_xyz_to_rec709(xyz) * (1.0f / 2.52f); // Cycles' empirical scale
    return make_float3(max(c.x, 0.0f), max(c.y, 0.0f), max(c.z, 0.0f));
}

// ---------------------------------------------------------------- Fresnel, Layer Weight

// Cycles' fresnel_dielectric_cos (closure/bsdf_util.h).
K_INLINE float svm_fresnel_dielectric_cos(float cosi, float eta)
{
    float c = fabs(cosi);
    float g = eta * eta - 1.0f + c * c;
    if (g > 0.0f) {
        g = sqrt(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
        return 0.5f * A * A * (1.0f + B * B);
    }
    return 1.0f; // total internal reflection
}

// cos_wn: dot(wi, N); backfacing: the ray hit the back of the surface.
K_INLINE float svm_fresnel_node(float eta, float cos_wn, bool backfacing)
{
    eta = max(eta, 1e-5f);
    eta = backfacing ? 1.0f / eta : eta;
    return svm_fresnel_dielectric_cos(cos_wn, eta);
}

K_INLINE float svm_layer_weight(bool facing, float blend, float cos_wn, bool backfacing)
{
    if (!facing) {
        float eta = max(1.0f - blend, 1e-5f);
        eta = backfacing ? eta : 1.0f / eta;
        return svm_fresnel_dielectric_cos(cos_wn, eta);
    }
    float f = fabs(cos_wn);
    if (blend != 0.5f) {
        blend = min(max(blend, 0.0f), 1.0f - 1e-5f);
        blend = (blend < 0.5f) ? 2.0f * blend : 0.5f / (1.0f - blend);
        f = pow(f, blend);
    }
    return 1.0f - f;
}

// ---------------------------------------------------------------- Vector Rotate

// Cycles' rotate_around_axis (util/math_float3.h), in its operation order.
K_INLINE float3 svm_rotate_around_axis(float3 p, float3 axis, float angle)
{
    float costheta = cos(angle);
    float sintheta = sin(angle);
    float3 r;
    r.x = ((costheta + (1.0f - costheta) * axis.x * axis.x) * p.x) +
          (((1.0f - costheta) * axis.x * axis.y - axis.z * sintheta) * p.y) +
          (((1.0f - costheta) * axis.x * axis.z + axis.y * sintheta) * p.z);
    r.y = (((1.0f - costheta) * axis.x * axis.y + axis.z * sintheta) * p.x) +
          ((costheta + (1.0f - costheta) * axis.y * axis.y) * p.y) +
          (((1.0f - costheta) * axis.y * axis.z - axis.x * sintheta) * p.z);
    r.z = (((1.0f - costheta) * axis.x * axis.z - axis.y * sintheta) * p.x) +
          (((1.0f - costheta) * axis.y * axis.z + axis.x * sintheta) * p.y) +
          ((costheta + (1.0f - costheta) * axis.z * axis.z) * p.z);
    return r;
}

K_INLINE float3 svm_vector_rotate(uint type, bool invert, float3 vector, float3 center, float3 axis, float angle,
                                  float3 rotation)
{
    if (type == K_VROT_EULER_XYZ)
        return svm_euler_rotate(rotation, vector - center, invert) + center;
    float axis_length;
    if (type == K_VROT_X) {
        axis = make_float3(1.0f, 0.0f, 0.0f);
        axis_length = 1.0f;
    } else if (type == K_VROT_Y) {
        axis = make_float3(0.0f, 1.0f, 0.0f);
        axis_length = 1.0f;
    } else if (type == K_VROT_Z) {
        axis = make_float3(0.0f, 0.0f, 1.0f);
        axis_length = 1.0f;
    } else
        axis_length = sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    angle = invert ? -angle : angle;
    return axis_length != 0.0f ? svm_rotate_around_axis(vector - center, axis / axis_length, angle) + center : vector;
}

K_NAMESPACE_END

#endif
