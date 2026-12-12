// CPU reference device: runs kernel/integrator.h on host threads with the
// CPU BVH. Exists for correctness (debugger, sanitizers, CPU-vs-GPU tests),
// not speed.

#include "device/cpu/cpu_intersect.h"
#include "device/device.h"
#include "kernel/integrator.h"

#include <algorithm>
#include <atomic>
#include <thread>

namespace parhelion {

namespace {

template <typename T>
const T* data_or_null(const std::vector<T>& v)
{
    return v.empty() ? nullptr : v.data();
}

class CpuDevice final : public Device {
public:
    explicit CpuDevice(unsigned num_threads)
        : threads_(num_threads ? num_threads : std::max(1u, std::thread::hardware_concurrency()))
    {
    }

    std::string name() const override { return "CPU (" + std::to_string(threads_) + " threads)"; }

    void set_scene(const PackedScene& scene) override
    {
        scene_ = scene;
        bvh_.build(scene_);
#define K_POINT_AT(T, name) ks_.name = data_or_null(scene_.name);
        K_SCENE_ARRAYS(K_POINT_AT)
#undef K_POINT_AT
        ks_.bvh = &bvh_;
        if (scene_.lut.size() >= K_LUT_SIZE)
            write_filter_table(settings_, scene_.lut.data());
    }

    void reset(const RenderSettings& s) override
    {
        settings_ = s;
        if (scene_.lut.size() >= K_LUT_SIZE)
            write_filter_table(settings_, scene_.lut.data());
        accum_.assign(size_t(s.width) * s.height, kernel::float4{0, 0, 0, 0});
        samples_ = 0;
    }

    void render(const kernel::Camera& cam, uint32_t num_samples) override
    {
        kernel::KernelParams kp{};
        kp.cam = cam;
        kp.width = settings_.width;
        kp.height = settings_.height;
        kp.sample_offset = samples_;
        kp.num_samples = num_samples;
        kp.max_bounces = settings_.max_bounces;
        kp.max_transparent_bounces = settings_.max_transparent_bounces;
        kp.max_volume_bounces = settings_.max_volume_bounces;
        kp.seed = settings_.seed;
        fill_caustics_params(settings_, kp);
        fill_sampler_params(settings_, kp);
        fill_lens_params(settings_, kp);
        fill_filter_params(settings_, kp);
        fill_bounce_params(settings_, kp);
        scene_.fill_params(kp);

        std::atomic<uint32_t> next_row{0};
        auto worker = [&] {
            for (uint32_t y; (y = next_row.fetch_add(1)) < kp.height;) {
                for (uint32_t x = 0; x < kp.width; x++) {
                    kernel::float3 sum{0, 0, 0};
                    kernel::PassSample unused; // kp.passes is 0: the CPU device renders Combined only
                    for (uint32_t s = 0; s < num_samples; s++)
                        sum += kernel::render_sample(kp, ks_, x, y, kp.sample_offset + s, unused);
                    accum_[size_t(y) * kp.width + x] +=
                        kernel::float4{sum.x, sum.y, sum.z, float(num_samples)};
                }
            }
        };

        std::vector<std::thread> pool;
        for (unsigned i = 1; i < threads_; i++)
            pool.emplace_back(worker);
        worker();
        for (auto& t : pool)
            t.join();

        samples_ += num_samples;
    }

    void finish() override {}

    uint32_t samples() const override { return samples_; }

    void read_accum(std::vector<kernel::float4>& out) override { out = accum_; }

private:
    unsigned threads_;
    RenderSettings settings_;
    PackedScene scene_;
    CpuBvh bvh_;
    kernel::KernelScene ks_{};
    std::vector<kernel::float4> accum_;
    uint32_t samples_ = 0;
};

} // namespace

std::unique_ptr<Device> create_cpu_device(unsigned num_threads)
{
    return std::make_unique<CpuDevice>(num_threads);
}

} // namespace parhelion
