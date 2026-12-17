#pragma once

// Images out of a finished render, shared by the CLI (app/render_main.cpp)
// and the render server (app/serve.cpp).

#include "device/device.h"
#include "film/denoise.h"
#include "film/exr.h"

#include <vector>

namespace parhelion {

// Combined as R, G, B plus the passes in `passes` as Blender-style layers
// ("Depth.Z", "Normal.X", ...), and "Noisy Image" if the frame was
// denoised. Sums are divided by the sample count; Depth and Position hold
// sample 0 (kernel/passes.h).
// The extended passes' channels (K_FEAT2_PASSES), appended to im.
void append_extended_passes(ExrImage& im, Device& dev, const std::vector<kernel::float4>& accum,
                            const RenderSettings& rs);

ExrImage exr_with_passes(Device& dev, const std::vector<kernel::float4>& accum,
                         const std::vector<kernel::float3>& rgb, const RenderSettings& rs, uint32_t passes,
                         const std::vector<kernel::float3>* noisy);

// Cycles' combined alpha (film_transparency_to_alpha): 1 - transparency /
// samples, clamped, from the K_PASS_ALPHA sums; empty without that pass.
std::vector<float> resolve_alpha(Device& dev, const std::vector<kernel::float4>& accum, uint32_t passes);

// The denoiser's inputs from the accumulated frame and its passes.
DenoiseImages denoise_inputs(Device& dev, const std::vector<kernel::float4>& accum,
                             const std::vector<kernel::float3>& rgb, const RenderSettings& rs,
                             const kernel::Camera& kc, bool depth);

} // namespace parhelion
