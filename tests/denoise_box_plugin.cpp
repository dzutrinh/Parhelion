// Test denoiser plugin (film/parhelion_denoise.h): a cross-bilateral filter
// guided by albedo and normal. Small and slow; it exists to exercise the
// plugin ABI and the external-command path, not to denoise well.

#include "film/parhelion_denoise.h"

#include <cmath>
#include <cstdio>

extern "C" int parhelion_denoise_v1(const ParhelionDenoiseImages* im, char* error, size_t error_size)
{
    if (!im || im->abi_version != PARHELION_DENOISE_ABI_VERSION) {
        std::snprintf(error, error_size, "ABI version mismatch");
        return 1;
    }
    if (!im->albedo || !im->normal) {
        std::snprintf(error, error_size, "needs albedo and normal guides");
        return 1;
    }
    const int w = int(im->width), h = int(im->height), r = 4;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float* a0 = im->albedo + (size_t(y) * w + x) * 3;
            const float* n0 = im->normal + (size_t(y) * w + x) * 3;
            float sum[3] = {0, 0, 0}, wsum = 0;
            for (int dy = -r; dy <= r; dy++)
                for (int dx = -r; dx <= r; dx++) {
                    int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h)
                        continue;
                    size_t j = (size_t(yy) * w + xx) * 3;
                    const float* a = im->albedo + j;
                    const float* n = im->normal + j;
                    float da = (a[0] - a0[0]) * (a[0] - a0[0]) + (a[1] - a0[1]) * (a[1] - a0[1]) +
                               (a[2] - a0[2]) * (a[2] - a0[2]);
                    float dn = 1.0f - (n[0] * n0[0] + n[1] * n0[1] + n[2] * n0[2]);
                    float wt = std::exp(-da / 0.01f - dn / 0.05f - float(dx * dx + dy * dy) / 8.0f);
                    for (int c = 0; c < 3; c++)
                        sum[c] += wt * im->color[j + c];
                    wsum += wt;
                }
            for (int c = 0; c < 3; c++)
                im->output[(size_t(y) * w + x) * 3 + c] = wsum > 0 ? sum[c] / wsum : 0.0f;
        }
    return 0;
}
