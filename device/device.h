#pragma once

#include <functional>
#include "kernel/lut.h"
#include "kernel/passes.h"
#include "kernel/types.h"
#include "scene/pack.h"

#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <vector>

namespace parhelion {

static_assert(sizeof(kernel::KMesh) == 16, "KMesh layout must match MSL");
static_assert(sizeof(kernel::KCurve) == 16, "KCurve layout must match MSL");
static_assert(sizeof(kernel::KInstance) == 112, "KInstance layout must match MSL");
static_assert(sizeof(kernel::KMaterial) == 304, "KMaterial layout must match MSL");
static_assert(sizeof(kernel::KTexture) == 16, "KTexture layout must match MSL");
static_assert(sizeof(kernel::KLight) == 80, "KLight layout must match MSL");
static_assert(sizeof(kernel::Camera) == 224, "Camera layout must match MSL");
static_assert(sizeof(kernel::KernelParams) == 624, "KernelParams layout must match MSL");
static_assert(sizeof(kernel::DisplayParams) == 80, "DisplayParams layout must match MSL");

struct RenderSettings {
    uint32_t width = 960;
    uint32_t height = 540;
    // Render region (KernelParams full_*): width x height is the part of a
    // full_width x full_height frame at full_x, full_y (rows from the top).
    // full_width 0: the whole frame.
    uint32_t full_width = 0, full_height = 0, full_x = 0, full_y = 0;
    // Cycles' Film > Exposure (film_exposure): scales the image when it is
    // read (resolve), and adaptive sampling's error, as Cycles' film.
    float film_exposure = 1.0f;
    // Film > Transparent (Blender's render.film_transparent) and Transparent
    // Glass's roughness threshold (< 0: off). The alpha needs K_PASS_ALPHA.
    bool film_transparent = false;
    float transparent_glass_roughness = -1.0f;
    // Shadow catchers (K_PASS_CATCHER): Combined is Cycles' matte with the shadow composited
    // (use_approximate_shadow_catcher), or with the view layer's Shadow Catcher pass enabled,
    // the matte alone (blender/sync.cpp).
    bool shadow_catcher_pass = false;
    // Cycles' Min Light Bounces: Russian roulette starts after it.
    uint32_t min_light_bounces = 0;
    // Fast GI (Cycles' integrator ao_bounces, ao_factor, ao_additive_factor, ao_distance; its
    // Blender sync: Replace sets ao_factor, Add ao_additive_factor, to the world's AO Factor).
    uint32_t ao_bounces = 0;
    float ao_factor = 0.0f;
    float ao_additive_factor = 0.0f;
    float ao_distance = 10.0f;
    // Cycles' Sample Subset (final renders): sample indices start here.
    uint32_t sample_subset_offset = 0;
    uint32_t max_bounces = 8; // Cycles semantics
    uint32_t max_transparent_bounces = 8;
    uint32_t max_volume_bounces = 0; // Cycles' Volume bounces (its default is 0: single scattering)
    uint32_t seed = 0;
    // Metal only: wavefront integrator (kernel/wavefront.h) or the single
    // render kernel. Auto picks the wavefront when the scene has more than
    // one material class. The CPU device always runs
    // the single-kernel loop.
    enum class Integrator { Auto, Megakernel, Wavefront };
    Integrator integrator = Integrator::Auto;
    // K_PASS_* (kernel/passes.h): passes besides Combined. Metal only.
    uint32_t passes = 0;
    // Cycles' view layer denoising_pass_follow_reflections and
    // denoising_pass_use_albedo_roughness_weighting (the denoising feature passes).
    bool denoise_follow_reflections = true;
    bool denoise_roughness_weighting = true;
    // Extended passes (K_FEAT2_PASSES; Metal's single render kernel): 1 << K_FP_* bits, the
    // AOV outputs (name, colour), Cryptomatte (K_CRYPTO_* types and Cycles' levels / 2
    // slots per type), light groups, and the film settings they read.
    uint32_t fpasses = 0;
    struct Aov {
        std::string name;
        bool color = true;
    };
    std::vector<Aov> aovs;
    uint32_t crypto_types = 0;
    uint32_t crypto_depth = 0;
    std::vector<std::string> light_groups;
    float mist_start = 5.0f, mist_depth = 25.0f, mist_falloff = 2.0f; // the world's Mist Pass
    float pass_alpha_threshold = 0.5f;
    bool sample_count_pass = false; // Debug Sample Count (from the accumulation's sample counts)
    // Render Time (Cycles' PASS_RENDER_TIME): only Cycles' CPU device times pixels; its GPU
    // devices leave the pass at zero, and so does Parhelion.
    bool render_time_pass = false;
    // Vector (Cycles' PASS_MOTION): requested; K_FP_MOTION is on only with the scene's motion pass
    // data (Scene::motion_pass), else the pass is zero as in Cycles with motion blur on.
    bool vector_pass = false;
    // Baking (Cycles' bake, app/bake.h): K_BAKE_* type and flags (0: a render), K_BAKE_NO_* and
    // K_EXCL_* closure filter bits. The film is the bake's texels (Scene::bake_px).
    uint32_t bake = 0;
    uint32_t bake_filter = 0;
    uint32_t bake_filter_blender = 0; // Blender's pass filter (kBakeFilter*): the readout's direct, indirect, colour
    // Adaptive sampling (Metal only): pixels whose noise estimate falls
    // below the threshold stop sampling. 0 = off. Min samples 0 = automatic
    // (adaptive_min_samples()).
    float adaptive_threshold = 0.0f;
    uint32_t adaptive_min_samples = 0;
    // Cycles' caustics controls. Defaults leave them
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
    // Cycles' Sampling Pattern (blender/sync.cpp): 0 Blue-Noise (pure), 1
    // Blue-Noise (first), 2 Automatic: first for interactive renders (the
    // viewport), else pure.
    uint8_t blue_noise_first = 2;
    // Cycles' Tabulated Sobol: each pixel its own scrambled Sobol sequence (rather than a part of
    // one blue-noise sequence), and its Scrambling Distance (blender/sync.cpp's final value).
    bool tabulated_sobol = false;
    float light_threshold = 0.0f; // Cycles' Light Threshold (light_sampling_threshold); 0: off
    uint32_t min_transparent_bounces = 0; // Cycles' Min Transparent Bounces
    float scrambling_distance = 1.0f;
    bool interactive = false; // set by the viewport's server (render "interactive")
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

// Blender's bake pass filter (R_BAKE_PASS_FILTER_*), as Cycles' bake_setup_pass reads it.
constexpr uint32_t kBakeFilterEmit = 2u, kBakeFilterDiffuse = 4u, kBakeFilterGlossy = 8u,
                   kBakeFilterTransmission = 16u, kBakeFilterDirect = 64u, kBakeFilterIndirect = 128u,
                   kBakeFilterColor = 256u;

// Whether the extended pass layout is in use (the single render kernel only).
inline bool has_extended_passes(const RenderSettings& s)
{
    return s.fpasses != 0u || !s.aovs.empty() || s.crypto_types != 0u || !s.light_groups.empty() || s.bake != 0u;
}

// Cycles' film pass offsets (scene/film.cpp update_passes): the extended passes in float4
// slots after the K_PASS_SLOTS fixed ones. A direct or indirect light pass brings its colour
// pass (Cycles' divide_type, added as an auto pass); Vector its weight.
struct PassLayout {
    uint32_t fpass[K_FP_COUNT];
    uint32_t stride = K_PASS_SLOTS;
    uint32_t aov_first = 0, crypto_first = 0, lgroup_first = 0;
};

inline uint32_t extended_pass_bits(const RenderSettings& s)
{
    uint32_t b = s.fpasses;
    auto need = [&](uint32_t a, uint32_t c) {
        if (b & ((1u << a) | (1u << (a + 1u))))
            b |= 1u << c;
    };
    need(K_FP_DIFF_DIR, K_FP_DIFF_COL);
    need(K_FP_GLOSS_DIR, K_FP_GLOSS_COL);
    need(K_FP_TRANS_DIR, K_FP_TRANS_COL);
    if (b & (1u << K_FP_MOTION))
        b |= 1u << K_FP_MOTION_WEIGHT;
    if (s.bake != 0u)
        b |= 1u << K_FP_BAKE;
    return b;
}

inline PassLayout pass_layout(const RenderSettings& s)
{
    PassLayout l;
    uint32_t next = K_PASS_SLOTS;
    uint32_t bits = extended_pass_bits(s);
    for (uint32_t i = 0; i < K_FP_COUNT; i++)
        l.fpass[i] = (bits & (1u << i)) ? next++ : K_FP_UNUSED;
    l.aov_first = next;
    next += uint32_t(s.aovs.size());
    l.crypto_first = next;
    next += s.crypto_depth * uint32_t(__builtin_popcount(s.crypto_types));
    l.lgroup_first = next;
    next += uint32_t(s.light_groups.size());
    l.stride = s.passes != 0u || has_extended_passes(s) ? next : K_PASS_SLOTS;
    return l;
}

inline void fill_pass_params(const RenderSettings& s, kernel::KernelParams& kp)
{
    PassLayout l = pass_layout(s);
    for (uint32_t i = 0; i < K_FP_COUNT; i++)
        kp.fpass[i] = l.fpass[i];
    kp.pass_stride = l.stride;
    kp.aov_first = l.aov_first;
    kp.aov_count = uint32_t(s.aovs.size());
    kp.crypto_first = l.crypto_first;
    kp.crypto_depth = s.crypto_depth;
    kp.crypto_types = s.crypto_types;
    kp.lgroup_first = l.lgroup_first;
    kp.lgroup_count = uint32_t(s.light_groups.size());
    kp.mist_start = s.mist_start;
    kp.mist_inv_depth = s.mist_depth > 0.0f ? 1.0f / s.mist_depth : 0.0f;
    kp.mist_falloff = s.mist_falloff;
    kp.pass_alpha_threshold = s.pass_alpha_threshold;
    kp.bake = s.bake;
    kp.bake_filter = s.bake_filter;
}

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

// Kernel features from the render settings: K_FEAT2_BOUNCES when a
// per-type limit is below max_bounces, K_FEAT2_HOLDOUT for Film > Transparent
// (the transparent-background path flag).
inline uint32_t settings_features2(const RenderSettings& s)
{
    return (std::min({s.max_diffuse_bounces, s.max_glossy_bounces, s.max_transmission_bounces}) < s.max_bounces
                ? K_FEAT2_BOUNCES
                : 0u) |
           (s.film_transparent ? K_FEAT2_HOLDOUT : 0u) |
           // Fast GI counts glossy and transmission bounces (Cycles' path_state_ao_bounce).
           ((s.ao_bounces > 0u && s.ao_factor != 0.0f) || s.ao_additive_factor != 0.0f ? K_FEAT2_FAST_GI | K_FEAT2_BOUNCES
                                                                                       : 0u) |
           // Extended passes: colour and data passes follow Cycles' PATH_RAY_TRANSPARENT_BACKGROUND.
           (has_extended_passes(s) ? K_FEAT2_PASSES | K_FEAT2_HOLDOUT : 0u) |
           (s.bake != 0u ? K_FEAT2_BAKE : 0u);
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
    kp.film_exposure = s.film_exposure;
    kp.min_bounce = s.min_light_bounces + 1u;
    kp.film_transparent = s.film_transparent ? 1u : 0u;
    // Cycles' background.cpp: squared twice (roughness to alpha, alpha_x * alpha_y).
    kp.transparent_roughness_sq = s.film_transparent && s.transparent_glass_roughness >= 0.0f
                                      ? s.transparent_glass_roughness * s.transparent_glass_roughness *
                                            s.transparent_glass_roughness * s.transparent_glass_roughness
                                      : -1.0f;
    kp.full_width = s.full_width;
    kp.full_height = s.full_width ? s.full_height : 0u;
    kp.full_x = s.full_width ? s.full_x : 0u;
    kp.full_y = s.full_width ? s.full_y : 0u;
    kp.sobol_pixel_seed = s.sobol && s.tabulated_sobol ? 1u : 0u;
    // Cycles' Integrator::device_update (the kernel uses it only without the light tree).
    kp.light_inv_rr_threshold = s.light_threshold > 0.0f ? s.film_exposure / s.light_threshold : 0.0f;
    kp.min_transparent_bounce = s.min_transparent_bounces;
    kp.scrambling_distance = kp.sobol_pixel_seed != 0u ? s.scrambling_distance : 1.0f;
    kp.sobol_first = s.sobol && !s.tabulated_sobol &&
                             (s.blue_noise_first == 1 || (s.blue_noise_first == 2 && s.interactive))
                         ? 1u
                         : 0u;
    // Cycles' Integrator::device_update: no AO bounces without an AO factor.
    kp.ao_bounces = s.ao_factor != 0.0f ? s.ao_bounces : 0u;
    kp.ao_additive = s.ao_additive_factor != 0.0f ? 1u : 0u;
    kp.ao_factor = kp.ao_additive != 0u ? s.ao_additive_factor : s.ao_factor;
    kp.ao_distance = s.ao_distance;
}

// Samples every pixel gets before adaptive sampling may stop it, as Cycles
// (scene/integrator.cpp:511-520): the setting, or ceil(16 / threshold^0.3)
// (64 at the default 0.01), at least 4.
inline uint32_t adaptive_min_samples(const RenderSettings& s)
{
    if (!(s.adaptive_threshold > 0.0f))
        return 0;
    if (s.adaptive_min_samples > 0)
        return std::max<uint32_t>(4, s.adaptive_min_samples);
    return std::max<uint32_t>(4, uint32_t(std::ceil(16.0f / std::pow(s.adaptive_threshold, 0.3f))));
}

// The threshold the convergence check compares against: Cycles multiplies
// the setting by 5 (scene/integrator.cpp:523-525).
inline float adaptive_kernel_threshold(const RenderSettings& s)
{
    return s.adaptive_threshold * 5.0f;
}

// Cycles' shadow catcher composite (kernel/film/read.h film_calculate_shadow_catcher and
// film_calculate_shadow_catcher_matte_with_shadow, as BufferParams::get_actual_display_pass
// shows the matte for Combined): rewrites the accumulation's rgb sums and the transparency sums
// (K_PASS_SLOT_ALBEDO w) from the catcher slots, so every reader gets the composite. With the
// Shadow Catcher pass (final renders), K_PASS_SLOT_BACKGROUND then holds that pass's value.
inline void compose_shadow_catcher(const RenderSettings& s, std::vector<kernel::float4>& accum,
                                   std::vector<kernel::float4>& passes)
{
    if ((s.passes & K_PASS_CATCHER) == 0u || passes.size() < accum.size() * K_PASS_SLOTS)
        return;
    const bool approximate = !s.shadow_catcher_pass || s.interactive; // the viewport: always (blender/sync.cpp)
    for (size_t i = 0; i < accum.size(); i++) {
        kernel::float4* p = &passes[i * K_PASS_SLOTS];
        const float n = accum[i].w;
        if (!(n > 0.0f))
            continue;
        const kernel::float4 c = accum[i], m = p[K_PASS_SLOT_MATTE], k = p[K_PASS_SLOT_CATCHER];
        const kernel::float4 b = p[K_PASS_SLOT_BACKGROUND];
        const float c_t = p[K_PASS_SLOT_ALBEDO].w;
        // film_calculate_shadow_catcher: (combined - matte) / catcher, alpha-overed on white.
        float sc[3] = {1.0f, 1.0f, 1.0f};
        if (k.w != 0.0f) {
            const float num[3] = {c.x - m.x, c.y - m.y, c.z - m.z}, den[3] = {k.x, k.y, k.z};
            const float alpha = std::clamp(1.0f - c_t / n, 0.0f, 1.0f);
            for (int j = 0; j < 3; j++)
                sc[j] = (1.0f - alpha) + alpha * (den[j] != 0.0f ? num[j] / den[j] : 1.0f);
        }
        const float matte_t = m.w / n;
        float out_t;
        kernel::float3 rgb{m.x, m.y, m.z}; // sums
        if (approximate) {
            const float alpha = std::clamp(1.0f - matte_t, 0.0f, 1.0f);
            const float shadow = std::clamp((sc[0] + sc[1] + sc[2]) / 3.0f, 0.0f, 1.0f);
            const float alpha_matte = (1.0f - alpha) * (1.0f - shadow) + alpha;
            if (!s.film_transparent) {
                rgb = rgb + kernel::float3{b.x, b.y, b.z} * (1.0f - alpha_matte);
                out_t = 0.0f;
            } else {
                out_t = 1.0f - alpha_matte;
            }
        } else {
            out_t = matte_t; // get_pass_combined: the matte's transparency
            p[K_PASS_SLOT_BACKGROUND] = kernel::float4{sc[0], sc[1], sc[2], 1.0f}; // Shadow Catcher pass
        }
        accum[i] = kernel::float4{rgb.x, rgb.y, rgb.z, n};
        p[K_PASS_SLOT_ALBEDO].w = out_t * n;
    }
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

// Thrown by render() when set_abort_check's function says to stop: the
// accumulation holds part of a sample, so reset() before using it again.
struct RenderAborted {};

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
    // Splits each sample's GPU work into about n command buffers (bands of
    // the image), so no single one holds the GPU long: macOS cannot draw
    // other apps' windows while one runs (the viewport, app/serve.cpp).
    // Images are the same. Devices without a GPU ignore it.
    virtual void set_dispatch_splits(uint32_t n) { (void)n; }
    // Called after each command buffer of a split render (Cycles' render loop
    // checks is_cancel_requested between kernel steps); true throws
    // RenderAborted. Empty: never.
    virtual void set_abort_check(std::function<bool()> f) { (void)f; }
    // The longest GPU time of one command buffer of the last render(), in
    // ms, once it has finished (0: unknown).
    virtual double last_max_command_buffer_ms() const { return 0.0; }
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
    // Cycles' display path (PathTraceWork::copy_to_display, the GPU film
    // convert to half floats): the accumulation as half4 RGBA (rgb times
    // exposure over the sample count, alpha from K_PASS_ALPHA or 1, clamped
    // to [0, 65504] as float4_to_half4_display), rows bottom first, written
    // to dst (page-aligned, capacity a multiple of the page size) on the
    // device, waiting for it. False: not supported (the caller converts on
    // the CPU).
    virtual bool write_display(void* dst, size_t capacity, float exposure)
    {
        (void)dst;
        (void)capacity;
        (void)exposure;
        return false;
    }
    // K_PASS_SLOTS float4 per pixel, raw sums (kernel/passes.h). False if
    // the device renders no passes.
    // The whole film: stride float4 per pixel (pass_layout), raw sums, the shadow catcher
    // composed into the fixed slots as read_passes. False without passes.
    virtual bool read_film(std::vector<kernel::float4>& out, uint32_t& stride)
    {
        (void)out;
        (void)stride;
        return false;
    }
    virtual bool read_passes(std::vector<kernel::float4>& out)
    {
        out.clear();
        return false;
    }
};

std::unique_ptr<Device> create_cpu_device(unsigned num_threads = 0);

} // namespace parhelion
