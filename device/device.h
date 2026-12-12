#pragma once

#include "kernel/lut.h"
#include "kernel/types.h"
#include "scene/pack.h"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace parhelion {

static_assert(sizeof(kernel::KMesh) == 16, "KMesh layout must match MSL");
static_assert(sizeof(kernel::KCurve) == 16, "KCurve layout must match MSL");
static_assert(sizeof(kernel::KInstance) == 112, "KInstance layout must match MSL");
static_assert(sizeof(kernel::KMaterial) == 288, "KMaterial layout must match MSL");
static_assert(sizeof(kernel::KTexture) == 16, "KTexture layout must match MSL");
static_assert(sizeof(kernel::KLight) == 64, "KLight layout must match MSL");
static_assert(sizeof(kernel::Camera) == 64, "Camera layout must match MSL");
static_assert(sizeof(kernel::KernelParams) == 192, "KernelParams layout must match MSL");
static_assert(sizeof(kernel::DisplayParams) == 80, "DisplayParams layout must match MSL");

struct RenderSettings {
    uint32_t width = 960;
    uint32_t height = 540;
    uint32_t max_bounces = 8; // Cycles semantics
    uint32_t max_transparent_bounces = 8;
    uint32_t max_volume_bounces = 0; // Cycles' Volume bounces (its default is 0: single scattering)
    uint32_t seed = 0;
    // Metal only: wavefront integrator (kernel/wavefront.h) or the single
    // render kernel. Auto picks the wavefront when the scene has more than
    // one material class (docs/benchmarks.md). The CPU device always runs
    // the single-kernel loop.
    enum class Integrator { Auto, Megakernel, Wavefront };
    Integrator integrator = Integrator::Auto;
    // K_PASS_* (kernel/passes.h): passes besides Combined. Metal only.
    uint32_t passes = 0;
    // Adaptive sampling (Metal only): pixels whose noise estimate falls
    // below the threshold stop sampling. 0 = off. Min samples 0 = automatic
    // (adaptive_min_samples()).
    float adaptive_threshold = 0.0f;
    uint32_t adaptive_min_samples = 0;
    // Cycles' caustics controls (docs/PLAN.md 3.11). Defaults leave them
    // off, as the reference scenes render.
    float blur_glossy = 0.0f;    // Filter Glossy; 0 = off
    float clamp_direct = 0.0f;   // 0 = off
    float clamp_indirect = 0.0f; // 0 = off
    bool caustics_reflective = true;
    bool caustics_refractive = true;
    // Sampler: Cycles' Blue-Noise (Pure) Owen-scrambled Sobol
    // (kernel/sample_pattern.h), or the PCG generator. `sample_budget` is
    // the samples a pixel will get (0 = open-ended), which sizes each
    // pixel's run of the shared sequence.
    bool sobol = true;
    uint32_t sample_budget = 0;
    // Depth of field, in Cycles' terms (its camera sync): aperture radius in
    // scene units (focal length / (2 f-stop)), 0 = pinhole; focus distance
    // along the view axis; blades (< 3 = round); blade rotation (radians);
    // aperture ratio (anamorphic).
    float aperture = 0.0f;
    float focus_distance = 10.0f;
    uint32_t blades = 0;
    float blade_rotation = 0.0f;
    float aperture_ratio = 1.0f;
    // Pixel filter, as Cycles: type and width in pixels (Blackman-Harris
    // 1.5 px is Cycles' default; a box is plain jitter whatever its width).
    // Cycles' per-type bounce limits; at or above max_bounces they never apply.
    uint32_t max_diffuse_bounces = 1024;
    uint32_t max_glossy_bounces = 1024;
    uint32_t max_transmission_bounces = 1024;
    enum class Filter { Box, Gaussian, BlackmanHarris };
    Filter filter = Filter::Box;
    float filter_width = 1.0f;
};

// The filter needs its table. A box is uniform jitter over the pixel at
// any width: Cycles ignores the width for it (verified against Cycles 5.3).
inline bool uses_filter_table(const RenderSettings& s)
{
    return s.filter != RenderSettings::Filter::Box;
}

// Cycles' filter_table (scene/film.cpp) and util_cdf_inverted with
// make_symmetric (util/math_cdf.h), K_LUT_FILTER_SIZE entries: pixel
// offsets in [0.5 - w / 2, 0.5 + w / 2], read at a uniform number. As in
// Cycles the last entry stays 0 (an even table size; its TODO).
inline std::vector<float> filter_table(RenderSettings::Filter type, float width)
{
    const int res = K_LUT_FILTER_SIZE;
    if (type == RenderSettings::Filter::Gaussian)
        width *= 3.0f;
    else if (type == RenderSettings::Filter::BlackmanHarris)
        width *= 2.0f;
    auto f = [&](float v) {
        if (type == RenderSettings::Filter::Gaussian) {
            v *= 6.0f / width;
            return std::exp(-2.0f * v * v);
        }
        if (type == RenderSettings::Filter::BlackmanHarris) {
            v = 2.0f * float(M_PI) * (v / width + 0.5f);
            return 0.35875f - 0.48829f * std::cos(v) + 0.14128f * std::cos(2.0f * v) - 0.01168f * std::cos(3.0f * v);
        }
        return 1.0f;
    };
    const float from = 0.0f, to = width * 0.5f, range = to - from;
    std::vector<float> cdf(res + 1);
    cdf[0] = 0.0f;
    for (int i = 0; i < res; i++)
        cdf[i + 1] = cdf[i] + std::fabs(f(from + range * float(i) / float(res - 1)));
    for (int i = 0; i <= res; i++)
        cdf[i] /= cdf[res];
    std::vector<float> inv(res, 0.0f);
    const int half = (res - 1) / 2;
    for (int i = 0; i <= half; i++) {
        float x = float(i) / float(half);
        int index = int(std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
        float t;
        if (index < res) {
            t = (x - cdf[index]) / (cdf[index + 1] - cdf[index]);
        } else {
            t = 0.0f;
            index = res;
        }
        float y = ((float(index) + t) / float(res - 1)) * (2.0f * range);
        inv[half + i] = 0.5f * (1.0f + y);
        inv[half - i] = 0.5f * (1.0f - y);
    }
    return inv;
}

// K_FEAT_CAUSTICS when any caustics control is in use, else 0.
inline uint32_t caustics_features(const RenderSettings& s)
{
    bool on = s.blur_glossy > 0.0f || s.clamp_direct > 0.0f || s.clamp_indirect > 0.0f ||
              !s.caustics_reflective || !s.caustics_refractive;
    return on ? K_FEAT_CAUSTICS : 0u;
}

inline void fill_caustics_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    kp.caustics = (s.caustics_reflective ? 0u : K_CAUSTICS_NO_REFLECTIVE) |
                  (s.caustics_refractive ? 0u : K_CAUSTICS_NO_REFRACTIVE);
    kp.filter_glossy = s.blur_glossy > 0.0f ? 1.0f / s.blur_glossy : 0.0f;
    // Cycles' host code (scene/integrator.cpp) multiplies the UI values by 3:
    // the limit applies to the sum of the three channels (verified against
    // the caustics_clamp reference).
    kp.clamp_direct = 3.0f * std::max(s.clamp_direct, 0.0f);
    kp.clamp_indirect = 3.0f * std::max(s.clamp_indirect, 0.0f);
}

// After kp.cam is set: the lens in the camera's spare components.
inline void fill_lens_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    kp.cam.origin.w = std::max(s.aperture, 0.0f);
    kp.cam.forward.w = std::max(s.focus_distance, 1e-5f);
    kp.cam.right.w = s.blades < 3 ? 0.0f : float(s.blades);
    kp.cam.up.w = s.blade_rotation;
    kp.lens_inv_ratio = s.aperture_ratio > 0.0f ? 1.0f / s.aperture_ratio : 1.0f;
}

// K_FEAT2_BOUNCES when a per-type limit is below max_bounces.
inline uint32_t bounce_limit_features(const RenderSettings& s)
{
    return std::min({s.max_diffuse_bounces, s.max_glossy_bounces, s.max_transmission_bounces}) < s.max_bounces
               ? K_FEAT2_BOUNCES
               : 0u;
}

inline void fill_bounce_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    kp.bounce_limits = std::min(s.max_diffuse_bounces, 1023u) | (std::min(s.max_glossy_bounces, 1023u) << 10) |
                       (std::min(s.max_transmission_bounces, 1023u) << 20);
}

inline void fill_filter_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    kp.filter = uses_filter_table(s) ? 1u : 0u;
}

// Writes the filter table into a scene's tables (K_LUT_FILTER).
inline void write_filter_table(const RenderSettings& s, float* lut)
{
    if (!lut || !uses_filter_table(s))
        return;
    std::vector<float> t = filter_table(s.filter, s.filter_width);
    std::copy(t.begin(), t.end(), lut + K_LUT_FILTER);
}

inline void fill_sampler_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    uint32_t n = s.sample_budget > 0 ? s.sample_budget : 65536u;
    uint32_t len = 1;
    while (len < n && len < (1u << 24))
        len <<= 1;
    kp.sobol_length = s.sobol ? len : 0u;
}

// Samples every pixel gets before adaptive sampling may stop it: the
// setting, or 4 / sqrt(threshold) (40 at Cycles' default 0.01), at least 16.
inline uint32_t adaptive_min_samples(const RenderSettings& s)
{
    if (s.adaptive_min_samples > 0)
        return s.adaptive_min_samples;
    if (!(s.adaptive_threshold > 0.0f))
        return 0;
    return std::max<uint32_t>(16, uint32_t(4.0f / std::sqrt(s.adaptive_threshold)));
}

// A render device owns an accumulation buffer: rgb = radiance sum,
// a = sample count. The CPU and Metal devices run the same kernel code.
// GPU work failed, so the accumulation is incomplete. `retryable`: the
// failure need not repeat (e.g. the command buffer was discarded because
// another process's work reset the GPU), unlike a fault in our own kernels.
struct GpuError : std::runtime_error {
    bool retryable;
    GpuError(const std::string& what, bool r) : std::runtime_error(what), retryable(r) {}
};

class Device {
public:
    virtual ~Device() = default;
    virtual std::string name() const = 0;

    // Uploads the scene and builds acceleration structures. Waits for
    // earlier work first.
    virtual void set_scene(const PackedScene& scene) = 0;
    // Resizes if needed and clears the accumulation.
    virtual void reset(const RenderSettings& settings) = 0;
    // Adds `num_samples` samples per pixel. May return before the work is
    // done on the GPU; read_accum() and finish() wait for it.
    virtual void render(const kernel::Camera& cam, uint32_t num_samples) = 0;
    // Waits for the GPU. Throws GpuError if any work since reset() failed
    // (the accumulation would be missing samples).
    virtual void finish() = 0;
    // Non-throwing check for the same failure; clears it. The viewer uses
    // it to restart the accumulation.
    virtual bool take_gpu_error(std::string& msg)
    {
        (void)msg;
        return false;
    }

    virtual uint32_t samples() const = 0;
    virtual void read_accum(std::vector<kernel::float4>& out) = 0;
    // K_PASS_SLOTS float4 per pixel, raw sums (kernel/passes.h). False if
    // the device renders no passes.
    virtual bool read_passes(std::vector<kernel::float4>& out)
    {
        out.clear();
        return false;
    }
};

std::unique_ptr<Device> create_cpu_device(unsigned num_threads = 0);

} // namespace parhelion
