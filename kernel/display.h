// View transforms, shared by the viewer's fragment shader and PNG output.
//
// Standard: linear Rec.709 shown as is (sRGB encoding is done by the
// drawable or the PNG writer), clipped to [0, 1] unless EDR is on.
//
// AgX: Blender's "AgX" view on an sRGB display (config.ocio, view transform
// "AgX Base Rec.1886"):
//   linear Rec.709 -> linear FilmLight E-Gamut (3x3)
//   -> lg2 allocation: (log2(x) + 12.47393) / 25 stops, clamped to the LUT
//   -> AgX_Base_sRGB.cube, tetrahedral interpolation
//   -> output is Rec.709 with a 2.4 power; returned display-linear, so the
//      caller's sRGB encoding completes Blender's sRGB display transform.
// The LUT itself is read from the installed Blender (film/view.h).

#ifndef PARHELION_KERNEL_DISPLAY_H
#define PARHELION_KERNEL_DISPLAY_H

#include "types.h"

K_NAMESPACE_BEGIN

#define K_AGX_LG2_MIN (-12.47393f)
#define K_AGX_LG2_MAX 12.5260688117f

K_INLINE float3 lut3d_at(const K_GLOBAL float4* lut, uint n, uint r, uint g, uint b)
{
    return lut[(b * n + g) * n + r].xyz; // .cube order: red fastest
}

// Tetrahedral interpolation, as OpenColorIO does it.
K_INLINE float3 lut3d_tetrahedral(const K_GLOBAL float4* lut, uint n, float3 c)
{
    float s = float(n - 1u);
    float3 p = make_float3(kclamp(c.x, 0.0f, 1.0f), kclamp(c.y, 0.0f, 1.0f), kclamp(c.z, 0.0f, 1.0f)) * s;
    float3 f0 = make_float3(floor(p.x), floor(p.y), floor(p.z));
    uint r0 = min(uint(f0.x), n - 1u), g0 = min(uint(f0.y), n - 1u), b0 = min(uint(f0.z), n - 1u);
    uint r1 = min(r0 + 1u, n - 1u), g1 = min(g0 + 1u, n - 1u), b1 = min(b0 + 1u, n - 1u);
    float fr = p.x - f0.x, fg = p.y - f0.y, fb = p.z - f0.z;
    float3 c000 = lut3d_at(lut, n, r0, g0, b0);
    float3 c111 = lut3d_at(lut, n, r1, g1, b1);
    float3 out;
    if (fr > fg) {
        if (fg > fb) { // r > g > b
            float3 c100 = lut3d_at(lut, n, r1, g0, b0), c110 = lut3d_at(lut, n, r1, g1, b0);
            out = c000 * (1.0f - fr) + c100 * (fr - fg) + c110 * (fg - fb) + c111 * fb;
        } else if (fr > fb) { // r > b >= g
            float3 c100 = lut3d_at(lut, n, r1, g0, b0), c101 = lut3d_at(lut, n, r1, g0, b1);
            out = c000 * (1.0f - fr) + c100 * (fr - fb) + c101 * (fb - fg) + c111 * fg;
        } else { // b >= r > g
            float3 c001 = lut3d_at(lut, n, r0, g0, b1), c101 = lut3d_at(lut, n, r1, g0, b1);
            out = c000 * (1.0f - fb) + c001 * (fb - fr) + c101 * (fr - fg) + c111 * fg;
        }
    } else {
        if (fb > fg) { // b > g >= r
            float3 c001 = lut3d_at(lut, n, r0, g0, b1), c011 = lut3d_at(lut, n, r0, g1, b1);
            out = c000 * (1.0f - fb) + c001 * (fb - fg) + c011 * (fg - fr) + c111 * fr;
        } else if (fb > fr) { // g >= b > r
            float3 c010 = lut3d_at(lut, n, r0, g1, b0), c011 = lut3d_at(lut, n, r0, g1, b1);
            out = c000 * (1.0f - fg) + c010 * (fg - fb) + c011 * (fb - fr) + c111 * fr;
        } else { // g >= r >= b
            float3 c010 = lut3d_at(lut, n, r0, g1, b0), c110 = lut3d_at(lut, n, r1, g1, b0);
            out = c000 * (1.0f - fg) + c010 * (fg - fr) + c110 * (fr - fb) + c111 * fb;
        }
    }
    return out;
}

K_INLINE float display_srgb_decode(float v)
{
    v = kclamp(v, 0.0f, 1.0f);
    return v <= 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f);
}

K_INLINE float agx_log2_alloc(float x)
{
    // OpenColorIO's log op clamps to the smallest normal float first.
    float l = log2(max(x, 1.17549435e-38f));
    return (l - K_AGX_LG2_MIN) / (K_AGX_LG2_MAX - K_AGX_LG2_MIN);
}

// Scene-linear Rec.709 (exposure applied) -> display-linear Rec.709.
K_INLINE float3 view_transform(DisplayParams dp, const K_GLOBAL float4* lut, float3 c)
{
    c = c * dp.exposure;
    if ((dp.edr & K_DISPLAY_IN_MATRIX) != 0u)
        c = make_float3(dot(dp.agx_in[0].xyz, c), dot(dp.agx_in[1].xyz, c), dot(dp.agx_in[2].xyz, c));
    if (dp.view == K_VIEW_AGX && dp.lut_size >= 2u) {
        float3 e = make_float3(dot(dp.agx_in[0].xyz, c), dot(dp.agx_in[1].xyz, c), dot(dp.agx_in[2].xyz, c));
        float3 l = make_float3(agx_log2_alloc(e.x), agx_log2_alloc(e.y), agx_log2_alloc(e.z));
        float3 v = lut3d_tetrahedral(lut, dp.lut_size, l);
        return make_float3(pow(max(v.x, 0.0f), 2.4f), pow(max(v.y, 0.0f), 2.4f), pow(max(v.z, 0.0f), 2.4f));
    }
    if (dp.view == K_VIEW_LUT && dp.lut_size >= 2u) {
        // Blender's own view transform, look, gamma and curves, baked by
        // blender/parhelion/blend_export.py; the output is sRGB-encoded.
        float off = exp2(dp.lut_lo), span = dp.lut_hi - dp.lut_lo;
        float3 l = make_float3((log2(max(c.x, 0.0f) + off) - dp.lut_lo) / span,
                               (log2(max(c.y, 0.0f) + off) - dp.lut_lo) / span,
                               (log2(max(c.z, 0.0f) + off) - dp.lut_lo) / span);
        if (!isfinite(l.x) || !isfinite(l.y) || !isfinite(l.z))
            return make_float3(1.0f, 0.0f, 1.0f);
        float3 v = lut3d_tetrahedral(lut, dp.lut_size, l);
        return make_float3(display_srgb_decode(v.x), display_srgb_decode(v.y), display_srgb_decode(v.z));
    }
    if (!isfinite(c.x) || !isfinite(c.y) || !isfinite(c.z))
        return make_float3(1.0f, 0.0f, 1.0f); // make bad pixels obvious
    if (dp.view == K_VIEW_FILMIC) {
        // Jim Hejl and Richard Burgess-Dawson's filmic curve (as in Tungsten):
        // a toe, a shoulder that rolls highlights off, and the display
        // encoding built in, so it is decoded here like the LUT views.
        float3 x = make_float3(max(c.x - 0.004f, 0.0f), max(c.y - 0.004f, 0.0f), max(c.z - 0.004f, 0.0f));
        float3 v = (x * (6.2f * x + 0.5f)) / (x * (6.2f * x + 1.7f) + 0.06f);
        return make_float3(display_srgb_decode(v.x), display_srgb_decode(v.y), display_srgb_decode(v.z));
    }
    float hi = (dp.edr & 1u) != 0u ? 1.0e30f : 1.0f;
    return make_float3(kclamp(c.x, 0.0f, hi), kclamp(c.y, 0.0f, hi), kclamp(c.z, 0.0f, hi));
}

K_NAMESPACE_END

#endif
