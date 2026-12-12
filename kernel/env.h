// Equirectangular environment: lookup, importance sampling, pdf.
//
// Mapping matches Cycles' Environment Texture with default settings, after
// converting from glTF's Y-up to Blender's Z-up (bx = x, by = -z, bz = y):
//   u = 0.5 - atan2(by, bx) / 2pi,  v = 0.5 + atan2(bz, hypot(bx, by)) / pi
// v = 1 is the top row of the image (row 0 in env_pixels).
//
// Sampling is piecewise constant per pixel (luminance * sin(theta)), via a
// marginal CDF over rows and a conditional CDF per row. Radiance lookup is
// bilinear; MIS stays unbiased because the pdf only has to describe how
// directions are sampled.

#ifndef PARHELION_KERNEL_ENV_H
#define PARHELION_KERNEL_ENV_H

#include "scene_data.h"

K_NAMESPACE_BEGIN

K_INLINE float2 env_direction_to_uv(float3 d)
{
    float bx = d.x, by = -d.z, bz = d.y;
    // Straight up or down, atan2(0, 0) is NaN on Metal (0 on the CPU).
    // A cosine sample with u1 == 0 on a level floor hits this exactly.
    float phi = (bx == 0.0f && by == 0.0f) ? 0.0f : atan2(by, bx);
    float u = 0.5f - phi * (1.0f / K_2PI);
    float v = 0.5f + atan2(bz, sqrt(bx * bx + by * by)) * K_INV_PI;
    return make_float2(u, v);
}

K_INLINE float3 env_uv_to_direction(float u, float v)
{
    float phi = (0.5f - u) * K_2PI;
    float el = (v - 0.5f) * K_PI;
    float ce = cos(el);
    float bx = cos(phi) * ce;
    float by = sin(phi) * ce;
    float bz = sin(el);
    return make_float3(bx, bz, -by);
}

K_INLINE float3 env_texel(KernelScene sc, uint w, int x, int y)
{
    return sc.env_pixels[uint(y) * w + uint(x)].xyz;
}

K_INLINE float3 env_lookup(KernelScene sc, KernelParams kp, float3 d)
{
    float2 uv = env_direction_to_uv(d);
    int w = int(kp.env_width), h = int(kp.env_height);
    float x = uv.x * float(w) - 0.5f;
    float y = (1.0f - uv.y) * float(h) - 0.5f;
    float fx0 = floor(x), fy0 = floor(y);
    float fx = x - fx0, fy = y - fy0;
    int x0 = int(fx0), y0 = int(fy0);
    // Wrap both axes, as Cycles' image textures do (REPEAT extension): near
    // the poles the top and bottom rows blend, which is wrong but matches.
    int xa = ((x0 % w) + w) % w;
    int xb = (xa + 1) % w;
    int ya = ((y0 % h) + h) % h;
    int yb = (ya + 1) % h;
    float3 top = env_texel(sc, uint(w), xa, ya) * (1.0f - fx) + env_texel(sc, uint(w), xb, ya) * fx;
    float3 bot = env_texel(sc, uint(w), xa, yb) * (1.0f - fx) + env_texel(sc, uint(w), xb, yb) * fx;
    return top * (1.0f - fy) + bot * fy;
}

// Index i with cdf[i] <= u < cdf[i + 1]; cdf has n + 1 entries, 0 to 1.
K_INLINE uint cdf_search(const K_GLOBAL float* cdf, uint n, float u)
{
    uint lo = 0u, hi = n;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) / 2u;
        if (cdf[mid] <= u)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

K_INLINE float env_pdf_texel(KernelScene sc, KernelParams kp, uint row, uint col, float sin_theta)
{
    if (sin_theta <= 0.0f)
        return 0.0f;
    uint w = kp.env_width, h = kp.env_height;
    float pr = (sc.env_marginal[row + 1u] - sc.env_marginal[row]) * float(h);
    uint base = row * (w + 1u);
    float pc = (sc.env_conditional[base + col + 1u] - sc.env_conditional[base + col]) * float(w);
    return pr * pc / (2.0f * K_PI * K_PI * sin_theta);
}

// Solid-angle pdf of env_sample() producing direction d.
K_INLINE float env_pdf(KernelScene sc, KernelParams kp, float3 d)
{
    float2 uv = env_direction_to_uv(d);
    uint col = min(uint(max(uv.x, 0.0f) * float(kp.env_width)), kp.env_width - 1u);
    uint row = min(uint(max(1.0f - uv.y, 0.0f) * float(kp.env_height)), kp.env_height - 1u);
    float sin_theta = sqrt(max(0.0f, 1.0f - d.y * d.y));
    return env_pdf_texel(sc, kp, row, col, sin_theta);
}

K_INLINE float3 env_sample(KernelScene sc, KernelParams kp, float u1, float u2, K_OUT(float) pdf)
{
    uint w = kp.env_width, h = kp.env_height;
    uint row = cdf_search(sc.env_marginal, h, u1);
    float m0 = sc.env_marginal[row], m1 = sc.env_marginal[row + 1u];
    float dv = m1 > m0 ? (u1 - m0) / (m1 - m0) : 0.5f;

    const K_GLOBAL float* cond = sc.env_conditional + row * (w + 1u);
    uint col = cdf_search(cond, w, u2);
    float c0 = cond[col], c1 = cond[col + 1u];
    float du = c1 > c0 ? (u2 - c0) / (c1 - c0) : 0.5f;

    float u = (float(col) + du) / float(w);
    float v = 1.0f - (float(row) + dv) / float(h);
    float3 d = env_uv_to_direction(u, v);
    pdf = env_pdf_texel(sc, kp, row, col, sqrt(max(0.0f, 1.0f - d.y * d.y)));
    return d;
}

K_NAMESPACE_END

#endif
