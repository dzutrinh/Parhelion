// Gabor Texture node. Ported from Cycles 5.2 (kernel/svm/gabor.h, kernel/svm/types.h,
// util/projection.h, util/math_float*.h; Apache-2.0, porting approved). Operation order and
// constants follow Cycles so results match Cycles renders.
//
// Gabor noise after Lagae et al. 2009, with Tavernier et al. 2019 (stratified impulses,
// Bernoulli weights, sine part for zero mean) and Tricard et al. 2019 (phasor phase/intensity).
// Random variables come straight from per-impulse float hashes (no RNG sequence), as in Cycles.

#ifndef PARHELION_KERNEL_SVM_GABOR_H
#define PARHELION_KERNEL_SVM_GABOR_H

#include "../compat.h"
#include "hash.h"
#include "math.h"

K_NAMESPACE_BEGIN

// NodeGaborType (Cycles kernel/svm/types.h).
#define K_GABOR_2D 0u
#define K_GABOR_3D 1u

// Constant impulses per cell (stratified sampling).
#define K_GABOR_IMPULSES_COUNT 8

// Cycles' M_PI_F and M_SQRT2_F.
#define K_GABOR_PI 3.1415926535897932f
#define K_GABOR_SQRT2 1.4142135623730950f

// ---------------------------------------------------------------- helpers (Cycles scalar order)

K_INLINE float gabor_dot2(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
K_INLINE float gabor_dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
K_INLINE float gabor_len2(float2 a) { return sqrt(gabor_dot2(a, a)); }
K_INLINE float gabor_len3(float3 a) { return sqrt(gabor_dot3(a, a)); }
K_INLINE float3 gabor_normalize3(float3 a) { return a / gabor_len3(a); }

// util/projection.h
K_INLINE float2 gabor_polar_to_cartesian(float r, float phi)
{
    return make_float2(r * cos(phi), r * sin(phi));
}

K_INLINE float3 gabor_spherical_to_direction(float theta, float phi)
{
    return make_float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
}

// ---------------------------------------------------------------- 2D

// Hann-windowed Gaussian Gabor kernel as a phasor (K = 1, a = 1).
K_INLINE float2 gabor_kernel_2d(float2 position, float frequency, float orientation)
{
    const float distance_squared = gabor_dot2(position, position);
    const float hann_window = 0.5f + 0.5f * cos(K_GABOR_PI * distance_squared);
    const float gaussian_envelop = exp(-K_GABOR_PI * distance_squared);
    const float windowed_gaussian_envelope = gaussian_envelop * hann_window;

    const float angle = 2.0f * K_GABOR_PI *
                        gabor_dot2(position, gabor_polar_to_cartesian(frequency, orientation));
    return gabor_polar_to_cartesian(windowed_gaussian_envelope, angle);
}

K_INLINE float gabor_standard_deviation_2d()
{
    const float integral_of_gabor_squared = 0.25f;
    const float second_moment = 0.5f;
    return sqrt(K_GABOR_IMPULSES_COUNT * second_moment * integral_of_gabor_squared);
}

K_INLINE float2 gabor_noise_cell_2d(float2 cell, float2 position, float frequency, float isotropy,
                                    float base_orientation)
{
    float2 noise = make_float2(0.0f, 0.0f);
    for (int i = 0; i < K_GABOR_IMPULSES_COUNT; ++i) {
        // Unique seeds per random variable.
        const float3 seed_for_orientation = make_float3(cell.x, cell.y, float(i * 3));
        const float3 seed_for_kernel_center = make_float3(cell.x, cell.y, float(i * 3 + 1));
        const float3 seed_for_weight = make_float3(cell.x, cell.y, float(i * 3 + 2));

        // Random orientation spans pi (kernel is symmetric), blended by isotropy.
        const float random_orientation = (hash_float3_to_float(seed_for_orientation) - 0.5f) *
                                         K_GABOR_PI;
        const float orientation = base_orientation + random_orientation * isotropy;

        const float2 kernel_center = hash_float3_to_float2(seed_for_kernel_center);
        const float2 position_in_kernel_space = position - kernel_center;

        // Kernel is zero beyond unit distance.
        if (gabor_dot2(position_in_kernel_space, position_in_kernel_space) >= 1.0f) {
            continue;
        }

        // Bernoulli weight.
        const float weight = hash_float3_to_float(seed_for_weight) < 0.5f ? -1.0f : 1.0f;

        noise += weight * gabor_kernel_2d(position_in_kernel_space, frequency, orientation);
    }
    return noise;
}

// Sum over the 3x3 cell neighbourhood.
K_INLINE float2 gabor_noise_2d(float2 coordinates, float frequency, float isotropy,
                               float base_orientation)
{
    const float2 cell_position = make_float2(floor(coordinates.x), floor(coordinates.y));
    const float2 local_position = coordinates - cell_position;

    float2 sum = make_float2(0.0f, 0.0f);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            const float2 cell_offset = make_float2(float(i), float(j));
            const float2 current_cell_position = cell_position + cell_offset;
            const float2 position_in_cell_space = local_position - cell_offset;
            sum += gabor_noise_cell_2d(current_cell_position, position_in_cell_space, frequency,
                                       isotropy, base_orientation);
        }
    }
    return sum;
}

// ---------------------------------------------------------------- 3D

// Orientation is already a unit frequency direction.
K_INLINE float2 gabor_kernel_3d(float3 position, float frequency, float3 orientation)
{
    const float distance_squared = gabor_dot3(position, position);
    const float hann_window = 0.5f + 0.5f * cos(K_GABOR_PI * distance_squared);
    const float gaussian_envelop = exp(-K_GABOR_PI * distance_squared);
    const float windowed_gaussian_envelope = gaussian_envelop * hann_window;

    const float3 frequency_vector = frequency * orientation;
    const float angle = 2.0f * K_GABOR_PI * gabor_dot3(position, frequency_vector);
    return gabor_polar_to_cartesian(windowed_gaussian_envelope, angle);
}

K_INLINE float gabor_standard_deviation_3d()
{
    const float integral_of_gabor_squared = 1.0f / (4.0f * K_GABOR_SQRT2);
    const float second_moment = 0.5f;
    return sqrt(K_GABOR_IMPULSES_COUNT * second_moment * integral_of_gabor_squared);
}

// Randomise the orientation in spherical coordinates, blended by isotropy.
K_INLINE float3 gabor_orientation_3d(float3 orientation, float isotropy, float4 seed)
{
    if (isotropy == 0.0f) {
        return orientation;
    }

    float inclination = acos(orientation.z);
    float azimuth = (orientation.y < 0.0f ? -1.0f : 1.0f) *
                    acos(orientation.x / gabor_len2(make_float2(orientation.x, orientation.y)));

    const float2 random_angles = hash_float4_to_float2(seed) * K_GABOR_PI;
    inclination += random_angles.x * isotropy;
    azimuth += random_angles.y * isotropy;

    return gabor_spherical_to_direction(inclination, azimuth);
}

K_INLINE float2 gabor_noise_cell_3d(float3 cell, float3 position, float frequency, float isotropy,
                                    float3 base_orientation)
{
    float2 noise = make_float2(0.0f, 0.0f);
    for (int i = 0; i < K_GABOR_IMPULSES_COUNT; ++i) {
        const float4 seed_for_orientation = make_float4(cell.x, cell.y, cell.z, float(i * 3));
        const float4 seed_for_kernel_center = make_float4(cell.x, cell.y, cell.z, float(i * 3 + 1));
        const float4 seed_for_weight = make_float4(cell.x, cell.y, cell.z, float(i * 3 + 2));

        const float3 orientation = gabor_orientation_3d(base_orientation, isotropy,
                                                        seed_for_orientation);

        const float3 kernel_center = hash_float4_to_float3(seed_for_kernel_center);
        const float3 position_in_kernel_space = position - kernel_center;

        if (gabor_dot3(position_in_kernel_space, position_in_kernel_space) >= 1.0f) {
            continue;
        }

        const float weight = hash_float4_to_float(seed_for_weight) < 0.5f ? -1.0f : 1.0f;

        noise += weight * gabor_kernel_3d(position_in_kernel_space, frequency, orientation);
    }
    return noise;
}

// Sum over the 3x3x3 cell neighbourhood.
K_INLINE float2 gabor_noise_3d(float3 coordinates, float frequency, float isotropy,
                               float3 base_orientation)
{
    const float3 cell_position = make_float3(floor(coordinates.x), floor(coordinates.y),
                                             floor(coordinates.z));
    const float3 local_position = coordinates - cell_position;

    float2 sum = make_float2(0.0f, 0.0f);
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                const float3 cell_offset = make_float3(float(i), float(j), float(k));
                const float3 current_cell_position = cell_position + cell_offset;
                const float3 position_in_cell_space = local_position - cell_offset;
                sum += gabor_noise_cell_3d(current_cell_position, position_in_cell_space,
                                           frequency, isotropy, base_orientation);
            }
        }
    }
    return sum;
}

// ---------------------------------------------------------------- node

// svm_node_tex_gabor without stack I/O. Value and Phase are in [0, 1].
K_INLINE void svm_gabor_texture(uint type, float3 co, float scale, float frequency,
                                float anisotropy, float orientation_2d, float3 orientation_3d,
                                K_OUT(float) value, K_OUT(float) phase, K_OUT(float) intensity)
{
    const float3 scaled_coordinates = co * scale;
    const float isotropy = 1.0f - min(max(anisotropy, 0.0f), 1.0f);
    frequency = max(0.001f, frequency);

    float2 phasor = make_float2(0.0f, 0.0f);
    float standard_deviation = 1.0f;
    if (type == K_GABOR_2D) {
        phasor = gabor_noise_2d(make_float2(scaled_coordinates.x, scaled_coordinates.y),
                                frequency, isotropy, orientation_2d);
        standard_deviation = gabor_standard_deviation_2d();
    }
    else if (type == K_GABOR_3D) {
        const float3 orientation = gabor_normalize3(orientation_3d);
        phasor = gabor_noise_3d(scaled_coordinates, frequency, isotropy, orientation);
        standard_deviation = gabor_standard_deviation_3d();
    }

    // Empirical normalisation: six standard deviations.
    const float normalization_factor = 6.0f * standard_deviation;

    // Imaginary part, remapped from [-1, 1] to [0, 1].
    value = (phasor.y / normalization_factor) * 0.5f + 0.5f;

    // Phase (Tricard eq. 9), remapped to [0, 1].
    phase = (atan2(phasor.y, phasor.x) + K_GABOR_PI) / (2.0f * K_GABOR_PI);

    // Intensity (Tricard eq. 8).
    intensity = gabor_len2(phasor) / normalization_factor;
}

K_NAMESPACE_END

#endif
