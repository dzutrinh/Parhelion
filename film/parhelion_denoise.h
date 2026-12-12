/* PARHELION denoiser plugin ABI (C).
 *
 * A plugin is a shared library (.dylib) that exports parhelion_denoise_v1.
 * PARHELION loads it with `--denoiser plugin:/path/to/lib.dylib` (or any path
 * ending in .dylib), calls the function once per frame and unloads it on
 * exit. The plugin owns no PARHELION memory: every buffer belongs to the
 * caller and is valid only during the call.
 *
 * Images are width * height pixels of 3 floats (RGB or XYZ), row 0 at the
 * top, no padding. Colour is linear, scene-referred HDR (values above 1 are
 * normal). The guides are the Cycles-style denoising passes:
 *   albedo  "Denoising Albedo", in [0, 1]
 *   normal  "Denoising Normal", world space, unit length (zero where the
 *           camera ray hit nothing)
 * Either may be NULL; a plugin that needs one fails with a message.
 */
#ifndef PARHELION_DENOISE_H
#define PARHELION_DENOISE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PARHELION_DENOISE_ABI_VERSION 1u

typedef struct ParhelionDenoiseImages {
    uint32_t abi_version; /* PARHELION_DENOISE_ABI_VERSION */
    uint32_t width;
    uint32_t height;
    const float* color;   /* width * height * 3 */
    const float* albedo;  /* same layout, or NULL */
    const float* normal;  /* same layout, or NULL */
    float* output;        /* width * height * 3, written by the plugin */
} ParhelionDenoiseImages;

/* Returns 0 on success. On failure returns non-zero and writes a
 * NUL-terminated message of at most error_size bytes to error. */
typedef int (*ParhelionDenoiseFn)(const ParhelionDenoiseImages* images, char* error, size_t error_size);

int parhelion_denoise_v1(const ParhelionDenoiseImages* images, char* error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
