#pragma once

#include "kernel/types.h"
#include "scene/pack.h"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace helios {

static_assert(sizeof(kernel::KMesh) == 16, "KMesh layout must match MSL");
static_assert(sizeof(kernel::KInstance) == 112, "KInstance layout must match MSL");
static_assert(sizeof(kernel::KMaterial) == 288, "KMaterial layout must match MSL");
static_assert(sizeof(kernel::KTexture) == 16, "KTexture layout must match MSL");
static_assert(sizeof(kernel::KLight) == 64, "KLight layout must match MSL");
static_assert(sizeof(kernel::Camera) == 64, "Camera layout must match MSL");
static_assert(sizeof(kernel::KernelParams) == 144, "KernelParams layout must match MSL");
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
};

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
    virtual void finish() = 0;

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

} // namespace helios
