// Hash functions of the procedural texture nodes, ported from Cycles 5.2
// (util/hash.h; Apache-2.0): Jenkins lookup3 on uints and on the bits of
// floats, and PCG 2D/3D/4D on signed ints. Integer vectors are passed as
// separate components (int2/int3/int4 differ between MSL and simd C++).
//
// PCG wraps on overflow as Cycles' does; the arithmetic is done on uints,
// where wrapping is defined in both languages, and only the right shift is
// signed (arithmetic), as in Cycles.

#ifndef PARHELION_KERNEL_SVM_HASH_H
#define PARHELION_KERNEL_SVM_HASH_H

#include "../compat.h"

K_NAMESPACE_BEGIN

#ifdef K_MSL
#define K_FLOAT_AS_UINT(x) as_type<uint>(float(x))
#define K_UINT_AS_INT(x) as_type<int>(uint(x))
#define K_INT_AS_UINT(x) as_type<uint>(int(x))
#else
#define K_FLOAT_AS_UINT(x) std::bit_cast<uint>(float(x))
#define K_UINT_AS_INT(x) std::bit_cast<int>(uint(x))
#define K_INT_AS_UINT(x) std::bit_cast<uint>(int(x))
#endif

// [0, uint_max] -> [0, 1]
K_INLINE float hash_uint_to_unit(uint n) { return float(n) * (1.0f / float(0xFFFFFFFFu)); }

// ---------------------------------------------------------------- Jenkins lookup3

K_INLINE uint hash_rot(uint x, uint k) { return (x << k) | (x >> (32u - k)); }

#define K_HASH_MIX(a, b, c)                                                                        \
    {                                                                                              \
        a -= c; a ^= hash_rot(c, 4u); c += b;                                                      \
        b -= a; b ^= hash_rot(a, 6u); a += c;                                                      \
        c -= b; c ^= hash_rot(b, 8u); b += a;                                                      \
        a -= c; a ^= hash_rot(c, 16u); c += b;                                                     \
        b -= a; b ^= hash_rot(a, 19u); a += c;                                                     \
        c -= b; c ^= hash_rot(b, 4u); b += a;                                                      \
    }

#define K_HASH_FINAL(a, b, c)                                                                      \
    {                                                                                              \
        c ^= b; c -= hash_rot(b, 14u);                                                             \
        a ^= c; a -= hash_rot(c, 11u);                                                             \
        b ^= a; b -= hash_rot(a, 25u);                                                             \
        c ^= b; c -= hash_rot(b, 16u);                                                             \
        a ^= c; a -= hash_rot(c, 4u);                                                              \
        b ^= a; b -= hash_rot(a, 14u);                                                             \
        c ^= b; c -= hash_rot(b, 24u);                                                             \
    }

K_INLINE uint hash_uint(uint kx)
{
    uint a, b, c;
    a = b = c = 0xdeadbeefu + (1u << 2u) + 13u;
    a += kx;
    K_HASH_FINAL(a, b, c);
    return c;
}

K_INLINE uint hash_uint2(uint kx, uint ky)
{
    uint a, b, c;
    a = b = c = 0xdeadbeefu + (2u << 2u) + 13u;
    b += ky;
    a += kx;
    K_HASH_FINAL(a, b, c);
    return c;
}

K_INLINE uint hash_uint3(uint kx, uint ky, uint kz)
{
    uint a, b, c;
    a = b = c = 0xdeadbeefu + (3u << 2u) + 13u;
    c += kz;
    b += ky;
    a += kx;
    K_HASH_FINAL(a, b, c);
    return c;
}

K_INLINE uint hash_uint4(uint kx, uint ky, uint kz, uint kw)
{
    uint a, b, c;
    a = b = c = 0xdeadbeefu + (4u << 2u) + 13u;
    a += kx;
    b += ky;
    c += kz;
    K_HASH_MIX(a, b, c);
    a += kw;
    K_HASH_FINAL(a, b, c);
    return c;
}

#undef K_HASH_MIX
#undef K_HASH_FINAL

K_INLINE float hash_uint_to_float(uint kx) { return hash_uint_to_unit(hash_uint(kx)); }
K_INLINE float hash_uint2_to_float(uint kx, uint ky) { return hash_uint_to_unit(hash_uint2(kx, ky)); }
K_INLINE float hash_uint3_to_float(uint kx, uint ky, uint kz) { return hash_uint_to_unit(hash_uint3(kx, ky, kz)); }
K_INLINE float hash_uint4_to_float(uint kx, uint ky, uint kz, uint kw)
{
    return hash_uint_to_unit(hash_uint4(kx, ky, kz, kw));
}

// Floats hash by their bits.
K_INLINE float hash_float_to_float(float k) { return hash_uint_to_float(K_FLOAT_AS_UINT(k)); }
K_INLINE float hash_float2_to_float(float2 k) { return hash_uint2_to_float(K_FLOAT_AS_UINT(k.x), K_FLOAT_AS_UINT(k.y)); }
K_INLINE float hash_float3_to_float(float3 k)
{
    return hash_uint3_to_float(K_FLOAT_AS_UINT(k.x), K_FLOAT_AS_UINT(k.y), K_FLOAT_AS_UINT(k.z));
}
K_INLINE float hash_float4_to_float(float4 k)
{
    return hash_uint4_to_float(K_FLOAT_AS_UINT(k.x), K_FLOAT_AS_UINT(k.y), K_FLOAT_AS_UINT(k.z),
                               K_FLOAT_AS_UINT(k.w));
}

K_INLINE float2 hash_float2_to_float2(float2 k)
{
    return make_float2(hash_float2_to_float(k), hash_float3_to_float(make_float3(k.x, k.y, 1.0f)));
}

K_INLINE float3 hash_float3_to_float3(float3 k)
{
    return make_float3(hash_float3_to_float(k), hash_float4_to_float(make_float4(k.x, k.y, k.z, 1.0f)),
                       hash_float4_to_float(make_float4(k.x, k.y, k.z, 2.0f)));
}

K_INLINE float4 hash_float4_to_float4(float4 k)
{
    return make_float4(hash_float4_to_float(k), hash_float4_to_float(make_float4(k.w, k.x, k.y, k.z)),
                       hash_float4_to_float(make_float4(k.z, k.w, k.x, k.y)),
                       hash_float4_to_float(make_float4(k.y, k.z, k.w, k.x)));
}

K_INLINE float3 hash_float_to_float3(float k)
{
    return make_float3(hash_float_to_float(k), hash_float2_to_float(make_float2(k, 1.0f)),
                       hash_float2_to_float(make_float2(k, 2.0f)));
}

K_INLINE float3 hash_float2_to_float3(float2 k)
{
    return make_float3(hash_float2_to_float(k), hash_float3_to_float(make_float3(k.x, k.y, 1.0f)),
                       hash_float3_to_float(make_float3(k.x, k.y, 2.0f)));
}

K_INLINE float3 hash_float4_to_float3(float4 k)
{
    return make_float3(hash_float4_to_float(k), hash_float4_to_float(make_float4(k.z, k.x, k.w, k.y)),
                       hash_float4_to_float(make_float4(k.w, k.z, k.y, k.x)));
}

K_INLINE float2 hash_float_to_float2(float k)
{
    return make_float2(hash_float_to_float(k), hash_float2_to_float(make_float2(k, 1.0f)));
}

K_INLINE float2 hash_float3_to_float2(float3 k)
{
    return make_float2(hash_float3_to_float(make_float3(k.x, k.y, k.z)),
                       hash_float3_to_float(make_float3(k.z, k.x, k.y)));
}

K_INLINE float2 hash_float4_to_float2(float4 k)
{
    return make_float2(hash_float4_to_float(make_float4(k.x, k.y, k.z, k.w)),
                       hash_float4_to_float(make_float4(k.z, k.x, k.w, k.y)));
}

// ---------------------------------------------------------------- PCG (signed, as in Cycles)

// Arithmetic right shift by 16 of a uint holding an int's bits.
K_INLINE uint hash_sra16(uint v) { return K_INT_AS_UINT(K_UINT_AS_INT(v) >> 16); }

#define K_PCG_SCALE (1.0f / float(0x7FFFFFFFu))

K_INLINE float2 hash_int2_to_float2(int ix, int iy)
{
    uint x = K_INT_AS_UINT(ix) * 1664525u + 1013904223u;
    uint y = K_INT_AS_UINT(iy) * 1664525u + 1013904223u;
    x += y * 1664525u;
    y += x * 1664525u;
    x ^= hash_sra16(x);
    y ^= hash_sra16(y);
    x += y * 1664525u;
    y += x * 1664525u;
    return make_float2(float(int(x & 0x7FFFFFFFu)), float(int(y & 0x7FFFFFFFu))) * K_PCG_SCALE;
}

K_INLINE float3 hash_int3_to_float3(int ix, int iy, int iz)
{
    uint x = K_INT_AS_UINT(ix) * 1664525u + 1013904223u;
    uint y = K_INT_AS_UINT(iy) * 1664525u + 1013904223u;
    uint z = K_INT_AS_UINT(iz) * 1664525u + 1013904223u;
    x += y * z;
    y += z * x;
    z += x * y;
    x ^= hash_sra16(x);
    y ^= hash_sra16(y);
    z ^= hash_sra16(z);
    x += y * z;
    y += z * x;
    z += x * y;
    return make_float3(float(int(x & 0x7FFFFFFFu)), float(int(y & 0x7FFFFFFFu)), float(int(z & 0x7FFFFFFFu))) *
           K_PCG_SCALE;
}

K_INLINE float4 hash_int4_to_float4(int ix, int iy, int iz, int iw)
{
    uint x = K_INT_AS_UINT(ix) * 1664525u + 1013904223u;
    uint y = K_INT_AS_UINT(iy) * 1664525u + 1013904223u;
    uint z = K_INT_AS_UINT(iz) * 1664525u + 1013904223u;
    uint w = K_INT_AS_UINT(iw) * 1664525u + 1013904223u;
    x += y * w;
    y += z * x;
    z += x * y;
    w += y * z;
    x ^= hash_sra16(x);
    y ^= hash_sra16(y);
    z ^= hash_sra16(z);
    w ^= hash_sra16(w);
    x += y * w;
    y += z * x;
    z += x * y;
    w += y * z;
    return make_float4(float(int(x & 0x7FFFFFFFu)), float(int(y & 0x7FFFFFFFu)), float(int(z & 0x7FFFFFFFu)),
                       float(int(w & 0x7FFFFFFFu))) *
           K_PCG_SCALE;
}

K_INLINE float3 hash_int2_to_float3(int ix, int iy) { return hash_int3_to_float3(ix, iy, 0); }

K_INLINE float3 hash_int4_to_float3(int ix, int iy, int iz, int iw)
{
    float4 h = hash_int4_to_float4(ix, iy, iz, iw);
    return make_float3(h.x, h.y, h.z);
}

K_NAMESPACE_END

#endif
