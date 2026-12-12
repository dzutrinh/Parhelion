// Noise Texture and White Noise Texture nodes, ported from Cycles 5.2
// (Apache-2.0; porting approved). Sources, under
// intern/cycles/kernel/svm/ (addons_core/cycles/source/kernel/svm/):
//   noise.h          Perlin noise 1D-4D, snoise_* / noise_* (adapted by
//                    Cycles from Open Shading Language, BSD-3-Clause)
//   fractal_noise.h  fBM, multifractal, hetero terrain, hybrid and ridged
//                    multifractal
//   noisetex.h       random offsets, noise_texture_*d, svm_node_tex_noise
//   white_noise.h    svm_node_tex_white_noise
//   types.h          NodeNoiseType values
//   util/math_base.h, util/math_float*.h: mix, floorfrac, fmod helpers
//
// Only Cycles' scalar (GPU) code paths are ported; the SSE/AVX variants are
// ignored. Operation order and constants follow Cycles so results match.

#ifndef PARHELION_KERNEL_SVM_NOISE_H
#define PARHELION_KERNEL_SVM_NOISE_H

#include "../compat.h"
#include "hash.h"
#include "math.h"

K_NAMESPACE_BEGIN

// Cycles NodeNoiseType values.
#define K_NOISE_MULTIFRACTAL 0u
#define K_NOISE_FBM 1u
#define K_NOISE_HYBRID_MULTIFRACTAL 2u
#define K_NOISE_RIDGED_MULTIFRACTAL 3u
#define K_NOISE_HETERO_TERRAIN 4u

// ---------------------------------------------------------------- helpers

// Cycles mix(): a + t * (b - a).
K_INLINE float noise_mix(float a, float b, float t) { return a + t * (b - a); }

// Cycles floorfrac(): integer part (truncated floor) and fraction.
K_INLINE float noise_floorfrac(float x, K_OUT(int) i)
{
    float f = floor(x);
    i = int(f);
    return x - f;
}

// ---------------------------------------------------------------- Perlin noise

K_INLINE float noise_fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

K_INLINE float noise_negate_if(float val, uint condition) { return (condition != 0u) ? -val : val; }

K_INLINE float noise_grad1(uint hash, float x)
{
    uint h = hash & 15u;
    float g = float(1u + (h & 7u));
    return noise_negate_if(g, h & 8u) * x;
}

K_INLINE float noise_grad2(uint hash, float x, float y)
{
    uint h = hash & 7u;
    float u = h < 4u ? x : y;
    float v = 2.0f * (h < 4u ? y : x);
    return noise_negate_if(u, h & 1u) + noise_negate_if(v, h & 2u);
}

K_INLINE float noise_grad3(uint hash, float x, float y, float z)
{
    uint h = hash & 15u;
    float u = h < 8u ? x : y;
    float vt = ((h == 12u) || (h == 14u)) ? x : z;
    float v = h < 4u ? y : vt;
    return noise_negate_if(u, h & 1u) + noise_negate_if(v, h & 2u);
}

K_INLINE float noise_grad4(uint hash, float x, float y, float z, float w)
{
    uint h = hash & 31u;
    float u = h < 24u ? x : y;
    float v = h < 16u ? y : z;
    float s = h < 8u ? z : w;
    return noise_negate_if(u, h & 1u) + noise_negate_if(v, h & 2u) + noise_negate_if(s, h & 4u);
}

K_INLINE float noise_bi_mix(float v0, float v1, float v2, float v3, float x, float y)
{
    float x1 = 1.0f - x;
    return (1.0f - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x);
}

K_INLINE float noise_tri_mix(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                             float v7, float x, float y, float z)
{
    float x1 = 1.0f - x;
    float y1 = 1.0f - y;
    float z1 = 1.0f - z;
    return z1 * (y1 * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x)) +
           z * (y1 * (v4 * x1 + v5 * x) + y * (v6 * x1 + v7 * x));
}

K_INLINE float noise_quad_mix(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                              float v7, float v8, float v9, float v10, float v11, float v12,
                              float v13, float v14, float v15, float x, float y, float z, float w)
{
    return noise_mix(noise_tri_mix(v0, v1, v2, v3, v4, v5, v6, v7, x, y, z),
                     noise_tri_mix(v8, v9, v10, v11, v12, v13, v14, v15, x, y, z), w);
}

K_INLINE float perlin_1d(float x)
{
    int X;
    float fx = noise_floorfrac(x, X);
    float u = noise_fade(fx);
    return noise_mix(noise_grad1(hash_uint(uint(X)), fx), noise_grad1(hash_uint(uint(X + 1)), fx - 1.0f), u);
}

K_INLINE float perlin_2d(float x, float y)
{
    int X;
    int Y;
    float fx = noise_floorfrac(x, X);
    float fy = noise_floorfrac(y, Y);
    float u = noise_fade(fx);
    float v = noise_fade(fy);
    uint X0 = uint(X), X1 = uint(X + 1);
    uint Y0 = uint(Y), Y1 = uint(Y + 1);
    return noise_bi_mix(noise_grad2(hash_uint2(X0, Y0), fx, fy),
                        noise_grad2(hash_uint2(X1, Y0), fx - 1.0f, fy),
                        noise_grad2(hash_uint2(X0, Y1), fx, fy - 1.0f),
                        noise_grad2(hash_uint2(X1, Y1), fx - 1.0f, fy - 1.0f), u, v);
}

K_INLINE float perlin_3d(float x, float y, float z)
{
    int X;
    int Y;
    int Z;
    float fx = noise_floorfrac(x, X);
    float fy = noise_floorfrac(y, Y);
    float fz = noise_floorfrac(z, Z);
    float u = noise_fade(fx);
    float v = noise_fade(fy);
    float w = noise_fade(fz);
    uint X0 = uint(X), X1 = uint(X + 1);
    uint Y0 = uint(Y), Y1 = uint(Y + 1);
    uint Z0 = uint(Z), Z1 = uint(Z + 1);
    return noise_tri_mix(noise_grad3(hash_uint3(X0, Y0, Z0), fx, fy, fz),
                         noise_grad3(hash_uint3(X1, Y0, Z0), fx - 1.0f, fy, fz),
                         noise_grad3(hash_uint3(X0, Y1, Z0), fx, fy - 1.0f, fz),
                         noise_grad3(hash_uint3(X1, Y1, Z0), fx - 1.0f, fy - 1.0f, fz),
                         noise_grad3(hash_uint3(X0, Y0, Z1), fx, fy, fz - 1.0f),
                         noise_grad3(hash_uint3(X1, Y0, Z1), fx - 1.0f, fy, fz - 1.0f),
                         noise_grad3(hash_uint3(X0, Y1, Z1), fx, fy - 1.0f, fz - 1.0f),
                         noise_grad3(hash_uint3(X1, Y1, Z1), fx - 1.0f, fy - 1.0f, fz - 1.0f),
                         u, v, w);
}

K_INLINE float perlin_4d(float x, float y, float z, float w)
{
    int X;
    int Y;
    int Z;
    int W;
    float fx = noise_floorfrac(x, X);
    float fy = noise_floorfrac(y, Y);
    float fz = noise_floorfrac(z, Z);
    float fw = noise_floorfrac(w, W);
    float u = noise_fade(fx);
    float v = noise_fade(fy);
    float t = noise_fade(fz);
    float s = noise_fade(fw);
    uint X0 = uint(X), X1 = uint(X + 1);
    uint Y0 = uint(Y), Y1 = uint(Y + 1);
    uint Z0 = uint(Z), Z1 = uint(Z + 1);
    uint W0 = uint(W), W1 = uint(W + 1);
    float gx = fx - 1.0f, gy = fy - 1.0f, gz = fz - 1.0f, gw = fw - 1.0f;
    return noise_quad_mix(noise_grad4(hash_uint4(X0, Y0, Z0, W0), fx, fy, fz, fw),
                          noise_grad4(hash_uint4(X1, Y0, Z0, W0), gx, fy, fz, fw),
                          noise_grad4(hash_uint4(X0, Y1, Z0, W0), fx, gy, fz, fw),
                          noise_grad4(hash_uint4(X1, Y1, Z0, W0), gx, gy, fz, fw),
                          noise_grad4(hash_uint4(X0, Y0, Z1, W0), fx, fy, gz, fw),
                          noise_grad4(hash_uint4(X1, Y0, Z1, W0), gx, fy, gz, fw),
                          noise_grad4(hash_uint4(X0, Y1, Z1, W0), fx, gy, gz, fw),
                          noise_grad4(hash_uint4(X1, Y1, Z1, W0), gx, gy, gz, fw),
                          noise_grad4(hash_uint4(X0, Y0, Z0, W1), fx, fy, fz, gw),
                          noise_grad4(hash_uint4(X1, Y0, Z0, W1), gx, fy, fz, gw),
                          noise_grad4(hash_uint4(X0, Y1, Z0, W1), fx, gy, fz, gw),
                          noise_grad4(hash_uint4(X1, Y1, Z0, W1), gx, gy, fz, gw),
                          noise_grad4(hash_uint4(X0, Y0, Z1, W1), fx, fy, gz, gw),
                          noise_grad4(hash_uint4(X1, Y0, Z1, W1), gx, fy, gz, gw),
                          noise_grad4(hash_uint4(X0, Y1, Z1, W1), fx, gy, gz, gw),
                          noise_grad4(hash_uint4(X1, Y1, Z1, W1), gx, gy, gz, gw),
                          u, v, t, s);
}

// Remap noise to about [-1, 1] (OSL's experimental scales).
K_INLINE float noise_scale1(float result) { return 0.2500f * result; }
K_INLINE float noise_scale2(float result) { return 0.6616f * result; }
K_INLINE float noise_scale3(float result) { return 0.9820f * result; }
K_INLINE float noise_scale4(float result) { return 0.8344f * result; }

// ---------------------------------------------------------------- signed / unsigned noise

// Repeat every 100000 per axis to avoid float precision issues; components
// with |p| >= 1e6 get a 0.5 offset (Cycles' precision_correction).
K_INLINE float noise_wrap(float p)
{
    float precision_correction = 0.5f * float(fabs(p) >= 1000000.0f);
    return fmod(p, 100000.0f) + precision_correction;
}

K_INLINE float snoise_1d(float p) { return noise_scale1(perlin_1d(noise_wrap(p))); }
K_INLINE float noise_1d(float p) { return 0.5f * snoise_1d(p) + 0.5f; }

K_INLINE float snoise_2d(float2 p) { return noise_scale2(perlin_2d(noise_wrap(p.x), noise_wrap(p.y))); }
K_INLINE float noise_2d(float2 p) { return 0.5f * snoise_2d(p) + 0.5f; }

K_INLINE float snoise_3d(float3 p)
{
    return noise_scale3(perlin_3d(noise_wrap(p.x), noise_wrap(p.y), noise_wrap(p.z)));
}
K_INLINE float noise_3d(float3 p) { return 0.5f * snoise_3d(p) + 0.5f; }

K_INLINE float snoise_4d(float4 p)
{
    return noise_scale4(perlin_4d(noise_wrap(p.x), noise_wrap(p.y), noise_wrap(p.z), noise_wrap(p.w)));
}
K_INLINE float noise_4d(float4 p) { return 0.5f * snoise_4d(p) + 0.5f; }

// Dimension-overloaded snoise, so the fractal functions read like Cycles'.
K_INLINE float snoise_nd(float p) { return snoise_1d(p); }
K_INLINE float snoise_nd(float2 p) { return snoise_2d(p); }
K_INLINE float snoise_nd(float3 p) { return snoise_3d(p); }
K_INLINE float snoise_nd(float4 p) { return snoise_4d(p); }

// ---------------------------------------------------------------- fractal noise
//
// Each fractal function is written once as a macro body over the point type
// T and instantiated for float/float2/float3/float4 (no templates).

// Fractal Brownian motion.
#define NOISE_FBM_BODY(T)                                                                          \
    K_INLINE float noise_fbm(T p, float detail, float roughness, float lacunarity, bool normalize) \
    {                                                                                              \
        float fscale = 1.0f;                                                                       \
        float amp = 1.0f;                                                                          \
        float maxamp = 0.0f;                                                                       \
        float sum = 0.0f;                                                                          \
        for (int i = 0; i <= int(detail); i++) {                                                   \
            float t = snoise_nd(fscale * p);                                                       \
            sum += t * amp;                                                                        \
            maxamp += amp;                                                                         \
            amp *= roughness;                                                                      \
            fscale *= lacunarity;                                                                  \
        }                                                                                          \
        float rmd = detail - floor(detail);                                                        \
        if (rmd != 0.0f) {                                                                         \
            float t = snoise_nd(fscale * p);                                                       \
            float sum2 = sum + t * amp;                                                            \
            return normalize ? noise_mix(0.5f * sum / maxamp + 0.5f,                               \
                                         0.5f * sum2 / (maxamp + amp) + 0.5f, rmd)                 \
                             : noise_mix(sum, sum2, rmd);                                          \
        }                                                                                          \
        return normalize ? 0.5f * sum / maxamp + 0.5f : sum;                                       \
    }

// Multifractal.
#define NOISE_MULTI_FRACTAL_BODY(T)                                                                \
    K_INLINE float noise_multi_fractal(T p, float detail, float roughness, float lacunarity)       \
    {                                                                                              \
        float value = 1.0f;                                                                        \
        float pwr = 1.0f;                                                                          \
        for (int i = 0; i <= int(detail); i++) {                                                   \
            value *= (pwr * snoise_nd(p) + 1.0f);                                                  \
            pwr *= roughness;                                                                      \
            p *= lacunarity;                                                                       \
        }                                                                                          \
        float rmd = detail - floor(detail);                                                        \
        if (rmd != 0.0f) {                                                                         \
            value *= (rmd * pwr * snoise_nd(p) + 1.0f);                                            \
        }                                                                                          \
        return value;                                                                              \
    }

// Heterogeneous terrain.
#define NOISE_HETERO_TERRAIN_BODY(T)                                                               \
    K_INLINE float noise_hetero_terrain(T p, float detail, float roughness, float lacunarity,      \
                                        float offset)                                              \
    {                                                                                              \
        float pwr = roughness;                                                                     \
        /* first unscaled octave of function; later octaves are scaled */                         \
        float value = offset + snoise_nd(p);                                                       \
        p *= lacunarity;                                                                           \
        for (int i = 1; i <= int(detail); i++) {                                                   \
            float increment = (snoise_nd(p) + offset) * pwr * value;                               \
            value += increment;                                                                    \
            pwr *= roughness;                                                                      \
            p *= lacunarity;                                                                       \
        }                                                                                          \
        float rmd = detail - floor(detail);                                                        \
        if (rmd != 0.0f) {                                                                         \
            float increment = (snoise_nd(p) + offset) * pwr * value;                               \
            value += rmd * increment;                                                              \
        }                                                                                          \
        return value;                                                                              \
    }

// Hybrid additive/multiplicative multifractal terrain.
#define NOISE_HYBRID_MULTI_FRACTAL_BODY(T)                                                         \
    K_INLINE float noise_hybrid_multi_fractal(T p, float detail, float roughness,                  \
                                              float lacunarity, float offset, float gain)          \
    {                                                                                              \
        float pwr = 1.0f;                                                                          \
        float value = 0.0f;                                                                        \
        float weight = 1.0f;                                                                       \
        for (int i = 0; (weight > 0.001f) && (i <= int(detail)); i++) {                            \
            weight = min(weight, 1.0f);                                                            \
            float signal = (snoise_nd(p) + offset) * pwr;                                          \
            pwr *= roughness;                                                                      \
            value += weight * signal;                                                              \
            weight *= gain * signal;                                                               \
            p *= lacunarity;                                                                       \
        }                                                                                          \
        float rmd = detail - floor(detail);                                                        \
        if ((rmd != 0.0f) && (weight > 0.001f)) {                                                  \
            weight = min(weight, 1.0f);                                                            \
            float signal = (snoise_nd(p) + offset) * pwr;                                          \
            value += rmd * weight * signal;                                                        \
        }                                                                                          \
        return value;                                                                              \
    }

// Ridged multifractal terrain.
#define NOISE_RIDGED_MULTI_FRACTAL_BODY(T)                                                         \
    K_INLINE float noise_ridged_multi_fractal(T p, float detail, float roughness,                  \
                                              float lacunarity, float offset, float gain)          \
    {                                                                                              \
        float pwr = roughness;                                                                     \
        float signal = offset - fabs(snoise_nd(p));                                                \
        signal *= signal;                                                                          \
        float value = signal;                                                                      \
        float weight = 1.0f;                                                                       \
        for (int i = 1; i <= int(detail); i++) {                                                   \
            p *= lacunarity;                                                                       \
            weight = svm_saturate(signal * gain);                                                  \
            signal = offset - fabs(snoise_nd(p));                                                  \
            signal *= signal;                                                                      \
            signal *= weight;                                                                      \
            value += signal * pwr;                                                                 \
            pwr *= roughness;                                                                      \
        }                                                                                          \
        return value;                                                                              \
    }

// Dispatch on NodeNoiseType (Cycles' noise_select template).
#define NOISE_SELECT_BODY(T)                                                                       \
    K_INLINE float noise_select(T p, float detail, float roughness, float lacunarity, float offset, \
                                float gain, uint type, bool normalize)                             \
    {                                                                                              \
        switch (type) {                                                                            \
            case K_NOISE_MULTIFRACTAL:                                                             \
                return noise_multi_fractal(p, detail, roughness, lacunarity);                      \
            case K_NOISE_FBM:                                                                      \
                return noise_fbm(p, detail, roughness, lacunarity, normalize);                     \
            case K_NOISE_HYBRID_MULTIFRACTAL:                                                      \
                return noise_hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain); \
            case K_NOISE_RIDGED_MULTIFRACTAL:                                                      \
                return noise_ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain); \
            case K_NOISE_HETERO_TERRAIN:                                                           \
                return noise_hetero_terrain(p, detail, roughness, lacunarity, offset);             \
            default:                                                                               \
                return 0.0f;                                                                       \
        }                                                                                          \
    }

#define NOISE_FRACTALS(T)                                                                          \
    NOISE_FBM_BODY(T)                                                                              \
    NOISE_MULTI_FRACTAL_BODY(T)                                                                    \
    NOISE_HETERO_TERRAIN_BODY(T)                                                                   \
    NOISE_HYBRID_MULTI_FRACTAL_BODY(T)                                                             \
    NOISE_RIDGED_MULTI_FRACTAL_BODY(T)                                                             \
    NOISE_SELECT_BODY(T)

NOISE_FRACTALS(float)
NOISE_FRACTALS(float2)
NOISE_FRACTALS(float3)
NOISE_FRACTALS(float4)

#undef NOISE_FRACTALS
#undef NOISE_SELECT_BODY
#undef NOISE_RIDGED_MULTI_FRACTAL_BODY
#undef NOISE_HYBRID_MULTI_FRACTAL_BODY
#undef NOISE_HETERO_TERRAIN_BODY
#undef NOISE_MULTI_FRACTAL_BODY
#undef NOISE_FBM_BODY

// ---------------------------------------------------------------- noise texture

// Seed offsets in [100, 200] for distortion and colour channels.
K_INLINE float random_float_offset(float seed) { return 100.0f + hash_float_to_float(seed) * 100.0f; }

K_INLINE float2 random_float2_offset(float seed)
{
    return make_float2(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f);
}

K_INLINE float3 random_float3_offset(float seed)
{
    return make_float3(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f);
}

K_INLINE float4 random_float4_offset(float seed)
{
    return make_float4(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f,
                       100.0f + hash_float2_to_float(make_float2(seed, 3.0f)) * 100.0f);
}

K_INLINE void noise_texture_1d(float co, float detail, float roughness, float lacunarity, float offset,
                               float gain, float distortion, uint type, bool normalize,
                               bool color_is_needed, K_OUT(float) value, K_OUT(float3) color)
{
    float p = co;
    if (distortion != 0.0f) {
        p += snoise_1d(p + random_float_offset(0.0f)) * distortion;
    }
    value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
    if (color_is_needed) {
        float g = noise_select(p + random_float_offset(1.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        float b = noise_select(p + random_float_offset(2.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        color = make_float3(value, g, b);
    }
}

K_INLINE void noise_texture_2d(float2 co, float detail, float roughness, float lacunarity, float offset,
                               float gain, float distortion, uint type, bool normalize,
                               bool color_is_needed, K_OUT(float) value, K_OUT(float3) color)
{
    float2 p = co;
    if (distortion != 0.0f) {
        float dx = snoise_2d(p + random_float2_offset(0.0f)) * distortion;
        float dy = snoise_2d(p + random_float2_offset(1.0f)) * distortion;
        p += make_float2(dx, dy);
    }
    value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
    if (color_is_needed) {
        float g = noise_select(p + random_float2_offset(2.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        float b = noise_select(p + random_float2_offset(3.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        color = make_float3(value, g, b);
    }
}

K_INLINE void noise_texture_3d(float3 co, float detail, float roughness, float lacunarity, float offset,
                               float gain, float distortion, uint type, bool normalize,
                               bool color_is_needed, K_OUT(float) value, K_OUT(float3) color)
{
    float3 p = co;
    if (distortion != 0.0f) {
        float dx = snoise_3d(p + random_float3_offset(0.0f)) * distortion;
        float dy = snoise_3d(p + random_float3_offset(1.0f)) * distortion;
        float dz = snoise_3d(p + random_float3_offset(2.0f)) * distortion;
        p += make_float3(dx, dy, dz);
    }
    value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
    if (color_is_needed) {
        float g = noise_select(p + random_float3_offset(3.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        float b = noise_select(p + random_float3_offset(4.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        color = make_float3(value, g, b);
    }
}

K_INLINE void noise_texture_4d(float4 co, float detail, float roughness, float lacunarity, float offset,
                               float gain, float distortion, uint type, bool normalize,
                               bool color_is_needed, K_OUT(float) value, K_OUT(float3) color)
{
    float4 p = co;
    if (distortion != 0.0f) {
        float dx = snoise_4d(p + random_float4_offset(0.0f)) * distortion;
        float dy = snoise_4d(p + random_float4_offset(1.0f)) * distortion;
        float dz = snoise_4d(p + random_float4_offset(2.0f)) * distortion;
        float dw = snoise_4d(p + random_float4_offset(3.0f)) * distortion;
        p += make_float4(dx, dy, dz, dw);
    }
    value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
    if (color_is_needed) {
        float g = noise_select(p + random_float4_offset(4.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        float b = noise_select(p + random_float4_offset(5.0f), detail, roughness, lacunarity, offset,
                               gain, type, normalize);
        color = make_float3(value, g, b);
    }
}

// svm_node_tex_noise without stack I/O. `color` is zero when !want_color
// (Cycles skips it when the Color socket is unlinked).
K_INLINE void svm_noise_texture(uint dims, uint type, bool normalize, bool want_color, float3 co, float w,
                                float scale, float detail, float roughness, float lacunarity,
                                float offset, float gain, float distortion, K_OUT(float) fac,
                                K_OUT(float3) color)
{
    detail = kclamp(detail, 0.0f, 15.0f);
    roughness = max(roughness, 0.0f);

    float3 vector = co * scale;
    w *= scale;

    float value = 0.0f;
    float3 col = make_float3(0.0f, 0.0f, 0.0f);
    switch (dims) {
        case 1u:
            noise_texture_1d(w, detail, roughness, lacunarity, offset, gain, distortion, type, normalize,
                             want_color, value, col);
            break;
        case 2u:
            noise_texture_2d(make_float2(vector.x, vector.y), detail, roughness, lacunarity, offset, gain,
                             distortion, type, normalize, want_color, value, col);
            break;
        case 3u:
            noise_texture_3d(vector, detail, roughness, lacunarity, offset, gain, distortion, type,
                             normalize, want_color, value, col);
            break;
        case 4u:
            noise_texture_4d(make_float4(vector.x, vector.y, vector.z, w), detail, roughness, lacunarity,
                             offset, gain, distortion, type, normalize, want_color, value, col);
            break;
        default:
            break;
    }
    fac = value;
    color = col;
}

// ---------------------------------------------------------------- white noise

// svm_node_tex_white_noise without stack I/O.
K_INLINE void svm_white_noise(uint dims, float3 co, float w, K_OUT(float) value, K_OUT(float3) color)
{
    switch (dims) {
        case 1u:
            color = hash_float_to_float3(w);
            value = hash_float_to_float(w);
            break;
        case 2u:
            color = hash_float2_to_float3(make_float2(co.x, co.y));
            value = hash_float2_to_float(make_float2(co.x, co.y));
            break;
        case 3u:
            color = hash_float3_to_float3(co);
            value = hash_float3_to_float(co);
            break;
        case 4u:
            color = hash_float4_to_float3(make_float4(co.x, co.y, co.z, w));
            value = hash_float4_to_float(make_float4(co.x, co.y, co.z, w));
            break;
        default:
            color = make_float3(1.0f, 0.0f, 1.0f);
            value = 0.0f;
            break;
    }
}

K_NAMESPACE_END

#endif
