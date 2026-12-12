// Image texture lookup: bilinear filtering on RGBA8 texels with glTF wrap
// modes, texel centres at (i + 0.5) / size, glTF uv (v = 0 is the top row).
// Matches Cycles' Linear interpolation without mipmaps (its texture cache is
// off in the reference renders).

#ifndef PARHELION_KERNEL_TEXTURE_H
#define PARHELION_KERNEL_TEXTURE_H

#include "scene_data.h"

K_NAMESPACE_BEGIN

K_INLINE int texture_wrap(int i, int n, uint clamp_flag, uint mirror_flag, uint flags)
{
    if ((flags & clamp_flag) != 0u)
        return kclampi(i, 0, n - 1);
    if ((flags & mirror_flag) != 0u) {
        int period = 2 * n;
        int m = i % period;
        if (m < 0)
            m += period;
        return m < n ? m : period - 1 - m;
    }
    int m = i % n;
    return m < 0 ? m + n : m;
}

K_INLINE float4 texel_rgba8(uint t)
{
    return make_float4(float(t & 0xFFu), float((t >> 8u) & 0xFFu), float((t >> 16u) & 0xFFu),
                       float(t >> 24u)) *
           (1.0f / 255.0f);
}

// A straight-alpha byte texel premultiplied as Cycles stores it: in 8 bits,
// c * a / 255 truncated (measured on Cycles renders: rounding or float
// products differ by up to 14% on dark texels).
K_INLINE float4 texel_rgba8_premul(uint t)
{
    uint a = t >> 24u;
    return make_float4(float((t & 0xFFu) * a / 255u), float(((t >> 8u) & 0xFFu) * a / 255u),
                       float(((t >> 16u) & 0xFFu) * a / 255u), float(a)) *
           (1.0f / 255.0f);
}

// Filtered texture value in [0, 1], as stored (no colour conversion). With
// `premul`, colour is multiplied by alpha before filtering, as Cycles stores
// byte images (premultiplied in the encoded domain).
K_INLINE float4 texture_lookup(KernelScene sc, uint index, float2 uv, bool premul)
{
    KTexture t = sc.textures[index];
    int w = int(t.width), h = int(t.height);
    float x = uv.x * float(w) - 0.5f;
    float y = uv.y * float(h) - 0.5f;
    float fx0 = floor(x), fy0 = floor(y);
    float fx = x - fx0, fy = y - fy0;
    // Wrap in float first so huge uv values cannot overflow int.
    int ix = int(fx0 - floor(fx0 / float(w)) * float(w));
    int iy = int(fy0 - floor(fy0 / float(h)) * float(h));
    if ((t.flags & (K_TEX_WRAP_S_CLAMP | K_TEX_WRAP_S_MIRROR)) != 0u)
        ix = int(kclamp(fx0, -2.0f, float(w) + 1.0f));
    if ((t.flags & (K_TEX_WRAP_T_CLAMP | K_TEX_WRAP_T_MIRROR)) != 0u)
        iy = int(kclamp(fy0, -2.0f, float(h) + 1.0f));
    int x0 = texture_wrap(ix, w, K_TEX_WRAP_S_CLAMP, K_TEX_WRAP_S_MIRROR, t.flags);
    int x1 = texture_wrap(ix + 1, w, K_TEX_WRAP_S_CLAMP, K_TEX_WRAP_S_MIRROR, t.flags);
    int y0 = texture_wrap(iy, h, K_TEX_WRAP_T_CLAMP, K_TEX_WRAP_T_MIRROR, t.flags);
    int y1 = texture_wrap(iy + 1, h, K_TEX_WRAP_T_CLAMP, K_TEX_WRAP_T_MIRROR, t.flags);
    const K_GLOBAL uint* px = sc.texels + t.offset;
    uint ta = px[uint(y0 * w + x0)], tb = px[uint(y0 * w + x1)];
    uint tc = px[uint(y1 * w + x0)], td = px[uint(y1 * w + x1)];
    float4 a = premul ? texel_rgba8_premul(ta) : texel_rgba8(ta);
    float4 b = premul ? texel_rgba8_premul(tb) : texel_rgba8(tb);
    float4 c = premul ? texel_rgba8_premul(tc) : texel_rgba8(tc);
    float4 d = premul ? texel_rgba8_premul(td) : texel_rgba8(td);
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
}

K_INLINE float srgb_to_linear(float c)
{
    if (c < 0.04045f)
        return c < 0.0f ? 0.0f : c * (1.0f / 12.92f);
    return pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

K_INLINE float3 srgb_to_linear3(float3 c)
{
    return make_float3(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z));
}

K_NAMESPACE_END

#endif
