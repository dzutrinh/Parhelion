// Owen-scrambled, shuffled Sobol samples with blue-noise pixel ordering:
// Cycles 5.2's "Blue-Noise (Pure)" pattern, ported from
// kernel/sample/sobol_burley.h, kernel/sample/util.h, kernel/sample/pattern.h,
// kernel/tables.h (sobol_burley_table) and util/hash.h (hash_hp_uint)
// (Blender Foundation, Apache-2.0; D17). Burley 2020, "Practical Hash-based
// Owen Scrambling", JCGT 9(4); pixel ordering after
// psychopath.io/post/2022_07_24_owen_scrambling_based_dithered_blue_noise_sampling.
//
// One Sobol sequence (padded to more dimensions by shuffling) is shared by
// all pixels. Each pixel owns a run of `sequence_length` consecutive
// indices, placed along a base-4 Owen-scrambled Morton curve, so that
// neighbouring pixels' errors are negatively correlated (blue noise).
// Integer-only: the CPU and GPU produce identical samples.

#ifndef PARHELION_KERNEL_SAMPLE_PATTERN_H
#define PARHELION_KERNEL_SAMPLE_PATTERN_H

#include "compat.h"

K_NAMESPACE_BEGIN

#ifdef K_MSL
#define K_SOBOL_TABLE constant uint
K_INLINE uint sp_reverse_bits(uint x) { return reverse_bits(x); }
K_INLINE uint sp_clz(uint x) { return clz(x); }
#else
#define K_SOBOL_TABLE inline constexpr uint
K_INLINE uint sp_reverse_bits(uint x) { return __builtin_bitreverse32(x); }
K_INLINE uint sp_clz(uint x) { return x == 0u ? 32u : uint(__builtin_clz(x)); }
#endif

// Generator matrices of the first four Sobol dimensions, bit-reversed
// (Cycles' sobol_burley_table).
K_SOBOL_TABLE k_sobol_burley[4 * 32] = {
    0x00000001, 0x00000002, 0x00000004, 0x00000008, 0x00000010, 0x00000020, 0x00000040, 0x00000080,
    0x00000100, 0x00000200, 0x00000400, 0x00000800, 0x00001000, 0x00002000, 0x00004000, 0x00008000,
    0x00010000, 0x00020000, 0x00040000, 0x00080000, 0x00100000, 0x00200000, 0x00400000, 0x00800000,
    0x01000000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000,

    0x00000001, 0x00000003, 0x00000005, 0x0000000f, 0x00000011, 0x00000033, 0x00000055, 0x000000ff,
    0x00000101, 0x00000303, 0x00000505, 0x00000f0f, 0x00001111, 0x00003333, 0x00005555, 0x0000ffff,
    0x00010001, 0x00030003, 0x00050005, 0x000f000f, 0x00110011, 0x00330033, 0x00550055, 0x00ff00ff,
    0x01010101, 0x03030303, 0x05050505, 0x0f0f0f0f, 0x11111111, 0x33333333, 0x55555555, 0xffffffff,

    0x00000001, 0x00000003, 0x00000006, 0x00000009, 0x00000017, 0x0000003a, 0x00000071, 0x000000a3,
    0x00000116, 0x00000339, 0x00000677, 0x000009aa, 0x00001601, 0x00003903, 0x00007706, 0x0000aa09,
    0x00010117, 0x0003033a, 0x00060671, 0x000909a3, 0x00171616, 0x003a3939, 0x00717777, 0x00a3aaaa,
    0x01170001, 0x033a0003, 0x06710006, 0x09a30009, 0x16160017, 0x3939003a, 0x77770071, 0xaaaa00a3,

    0x00000001, 0x00000003, 0x00000004, 0x0000000a, 0x0000001f, 0x0000002e, 0x00000045, 0x000000c9,
    0x0000011b, 0x000002a4, 0x0000079a, 0x00000b67, 0x0000101e, 0x0000302d, 0x00004041, 0x0000a0c3,
    0x0001f104, 0x0002e28a, 0x000457df, 0x000c9bae, 0x0011a105, 0x002a7289, 0x0079e7db, 0x00b6dba4,
    0x0100011a, 0x030002a7, 0x0400079e, 0x0a000b6d, 0x1f001001, 0x2e003003, 0x45004004, 0xc900a00a,
};

// Hash Prospector mixing function (util/hash.h hash_hp_uint).
K_INLINE uint sp_hash_hp(uint i)
{
    i ^= i >> 16u;
    i *= 0x21f0aaadu;
    i ^= i >> 15u;
    i *= 0xd35a2d97u;
    i ^= i >> 15u;
    return i ^ 0xe6fe3bebu;
}

// Base-2 Owen scrambling of a bit-reversed integer.
K_INLINE uint sp_reversed_bit_owen(uint n, uint seed)
{
    n ^= n * 0x3d20adeau;
    n += seed;
    n *= (seed >> 16u) | 1u;
    n ^= n * 0x05526c56u;
    n ^= n * 0x53a22864u;
    return n;
}

// Base-4 Owen scrambling of a bit-reversed integer.
K_INLINE uint sp_reversed_bit_owen_base4(uint n, uint seed)
{
    n ^= n * 0x3d20adeau;
    n ^= (n >> 1u) & (n << 1u) & 0x55555555u;
    n += seed;
    n *= (seed >> 16u) | 1u;
    n ^= (n >> 1u) & (n << 1u) & 0x55555555u;
    n ^= n * 0x05526c56u;
    n ^= n * 0x53a22864u;
    return n;
}

K_INLINE uint sp_expand_bits(uint x)
{
    x &= 0x0000ffffu;
    x = (x ^ (x << 8u)) & 0x00ff00ffu;
    x = (x ^ (x << 4u)) & 0x0f0f0f0fu;
    x = (x ^ (x << 2u)) & 0x33333333u;
    x = (x ^ (x << 1u)) & 0x55555555u;
    return x;
}

K_INLINE uint sp_morton2d(uint x, uint y) { return (sp_expand_bits(x) << 1u) | sp_expand_bits(y); }

// [0, 2^32) -> [0, 1) in steps of 2^-24, like the PCG sampler (kernel/rng.h).
// Cycles keeps all 32 bits (uint_to_float_excl); the coarser steps cost
// nothing visible and keep the specialised and generic kernels byte-identical:
// they may compute a lobe or alpha threshold one float ulp apart, and a
// full-precision sample can fall between the two (tests/specialise_*).
K_INLINE float sp_uint_to_float_excl(uint n) { return float(n >> 8u) * (1.0f / 16777216.0f); }

// Cycles' table walk: for each set bit of `rev` (from the top), XOR in a
// generator column. Kept as the reference the fast paths are tested against
// (tests/sample_pattern_test.cpp).
K_INLINE uint sobol_burley_table_walk(uint rev, uint dimension)
{
    uint result = 0u;
    uint i = 0u;
    while (rev != 0u) {
        uint j = sp_clz(rev);
        result ^= k_sobol_burley[dimension * 32u + i + j];
        i += j + 1u;
        rev <<= j;
        rev <<= 1u;
    }
    return result;
}

// One dimension (0 to 3) of the scrambled Sobol point with bit-reversed
// index `rev`. Same values as Cycles, computed without its data-dependent
// loop, which on the GPU made lanes diverge and read the table at
// different addresses:
// - dimension 0 is the bit reversal (van der Corput);
// - dimension 1's generator is Pascal's triangle mod 2, so bit i of the
//   result is the XOR of the index bits j with i a bit-subset of j (Lucas):
//   a superset-sum transform in five shift steps;
// - dimensions 2 and 3 walk all 32 columns with a mask per bit, so every
//   lane reads the same table entry.
K_INLINE float sobol_burley(uint rev, uint dimension, uint scramble)
{
    uint x = sp_reverse_bits(rev); // bit j selects generator column j
    uint result;
    if (dimension == 0u) {
        result = x;
    } else if (dimension == 1u) {
        result = x;
        result ^= (result >> 1u) & 0x55555555u;
        result ^= (result >> 2u) & 0x33333333u;
        result ^= (result >> 4u) & 0x0f0f0f0fu;
        result ^= (result >> 8u) & 0x00ff00ffu;
        result ^= (result >> 16u) & 0x0000ffffu;
    } else {
        result = 0u;
        K_UNROLL
        for (uint j = 0u; j < 32u; j++)
            result ^= (0u - ((x >> j) & 1u)) & k_sobol_burley[dimension * 32u + j];
    }
    result = sp_reverse_bits(sp_reversed_bit_owen(result, scramble));
    return sp_uint_to_float_excl(result);
}

K_INLINE float sobol_burley_1d(uint index, uint dimension, uint seed)
{
    seed ^= sp_hash_hp(dimension);
    index = sp_reversed_bit_owen(sp_reverse_bits(index), seed ^ 0xbff95bfeu);
    return sobol_burley(index, 0u, seed ^ 0x635c77bdu);
}

// Dimensions within one set are stratified together; different sets are
// uncorrelated (padding).
K_INLINE float2 sobol_burley_2d(uint index, uint dimension_set, uint seed)
{
    seed ^= sp_hash_hp(dimension_set);
    index = sp_reversed_bit_owen(sp_reverse_bits(index), seed ^ 0xf8ade99au);
    return make_float2(sobol_burley(index, 0u, seed ^ 0xe0aaaf76u), sobol_burley(index, 1u, seed ^ 0x94964d4eu));
}

K_INLINE float3 sobol_burley_3d(uint index, uint dimension_set, uint seed)
{
    seed ^= sp_hash_hp(dimension_set);
    index = sp_reversed_bit_owen(sp_reverse_bits(index), seed ^ 0xcaa726acu);
    return make_float3(sobol_burley(index, 0u, seed ^ 0x9e78e391u), sobol_burley(index, 1u, seed ^ 0x67c33241u),
                       sobol_burley(index, 2u, seed ^ 0x78c395c5u));
}

// Index of sample `sample` of pixel (x, y) in the shared sequence
// (Cycles' path_rng_pixel_init and blue_noise_indexing for Blue-Noise
// Pure). `sequence_length` is a power of two at least the pixel's sample
// count; the sequence seed is 0.
K_INLINE uint sobol_rng_pixel(uint x, uint y, uint seed)
{
    return sp_reverse_bits(sp_reversed_bit_owen_base4(sp_reverse_bits(sp_morton2d(x, y)), seed));
}

K_INLINE uint sobol_pixel_index(uint x, uint y, uint sample, uint seed, uint sequence_length)
{
    return sample + sobol_rng_pixel(x, y, seed) * sequence_length;
}

K_NAMESPACE_END

#endif
