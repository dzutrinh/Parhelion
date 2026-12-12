// PCG-based random numbers. Integer-only state, so the CPU and GPU produce
// the same sequence for the same (pixel, sample, seed).
// Replaced by a blue-noise Sobol sampler later (docs/PLAN.md 3.6).

#ifndef PARHELION_KERNEL_RNG_H
#define PARHELION_KERNEL_RNG_H

#include "compat.h"

K_NAMESPACE_BEGIN

struct Rng {
    uint state;
};

K_INLINE uint hash_u32(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

K_INLINE Rng rng_init(uint px, uint py, uint sample, uint seed)
{
    Rng r;
    r.state = hash_u32(px + hash_u32(py + hash_u32(sample + hash_u32(seed))));
    return r;
}

// Uniform in [0, 1).
K_INLINE float rng_next(K_OUT(Rng) r)
{
    r.state = r.state * 747796405u + 2891336453u;
    uint word = ((r.state >> ((r.state >> 28u) + 4u)) ^ r.state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0f / 16777216.0f);
}

K_NAMESPACE_END

#endif
