#include "app/render_output.h"

#include "kernel/passes.h"

namespace parhelion {

// Combined as R, G, B plus the passes in `passes` as Blender-style layers
// ("Depth.Z", "Normal.X", ...), and "Noisy Image" if the frame was
// denoised. Sums are divided by the sample count; Depth and Position hold
// sample 0 (kernel/passes.h).
ExrImage exr_with_passes(Device& dev, const std::vector<kernel::float4>& accum,
                                const std::vector<kernel::float3>& rgb, const RenderSettings& rs, uint32_t passes,
                                const std::vector<kernel::float3>* noisy)
{
    ExrImage im;
    im.width = rs.width;
    im.height = rs.height;
    size_t n = size_t(rs.width) * rs.height;
    auto add = [&](const char* name, auto get) {
        ExrChannel c{name, std::vector<float>(n)};
        for (size_t i = 0; i < n; i++)
            c.data[i] = get(i);
        im.channels.push_back(std::move(c));
    };
    add("R", [&](size_t i) { return rgb[i].x; });
    add("G", [&](size_t i) { return rgb[i].y; });
    add("B", [&](size_t i) { return rgb[i].z; });
    if (noisy) {
        add("Noisy Image.R", [&](size_t i) { return (*noisy)[i].x; });
        add("Noisy Image.G", [&](size_t i) { return (*noisy)[i].y; });
        add("Noisy Image.B", [&](size_t i) { return (*noisy)[i].z; });
    }
    std::vector<kernel::float4> p;
    if (!dev.read_passes(p))
        return im;
    auto slot = [&](size_t i, uint32_t s) { return p[i * K_PASS_SLOTS + s]; };
    auto avg = [&](size_t i, uint32_t s, int c) {
        float k = accum[i].w > 0.0f ? 1.0f / accum[i].w : 0.0f;
        kernel::float4 v = slot(i, s);
        return (c == 0 ? v.x : c == 1 ? v.y : v.z) * k;
    };
    if (passes & K_PASS_DEPTH)
        add("Depth.Z", [&](size_t i) {
            float z = slot(i, K_PASS_SLOT_POSDEPTH).w;
            return z == 0.0f ? 1e10f : z; // background, as Cycles writes it
        });
    if (passes & K_PASS_POSITION) {
        add("Position.X", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).x; });
        add("Position.Y", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).y; });
        add("Position.Z", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).z; });
    }
    if (passes & K_PASS_NORMAL) {
        add("Normal.X", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 0); });
        add("Normal.Y", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 1); });
        add("Normal.Z", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 2); });
    }
    if (passes & K_PASS_DENOISE) {
        add("Denoising Albedo.R", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 0); });
        add("Denoising Albedo.G", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 1); });
        add("Denoising Albedo.B", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 2); });
        add("Denoising Normal.X", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 0); });
        add("Denoising Normal.Y", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 1); });
        add("Denoising Normal.Z", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 2); });
    }
    return im;
}

// The denoiser's inputs from the accumulated frame and its passes.
DenoiseImages denoise_inputs(Device& dev, const std::vector<kernel::float4>& accum,
                                    const std::vector<kernel::float3>& rgb, const RenderSettings& rs,
                                    const kernel::Camera& kc, bool depth)
{
    DenoiseImages im;
    im.width = rs.width;
    im.height = rs.height;
    im.color = rgb;
    std::vector<kernel::float4> p;
    if (!dev.read_passes(p))
        return im;
    size_t n = accum.size();
    im.albedo.resize(n);
    im.normal.resize(n);
    for (size_t i = 0; i < n; i++) {
        float k = accum[i].w > 0.0f ? 1.0f / accum[i].w : 0.0f;
        kernel::float4 a = p[i * K_PASS_SLOTS + K_PASS_SLOT_ALBEDO], nn = p[i * K_PASS_SLOTS + K_PASS_SLOT_DNORMAL];
        im.albedo[i] = kernel::float3{a.x, a.y, a.z} * k;
        im.normal[i] = kernel::float3{nn.x, nn.y, nn.z} * k;
    }
    if (depth) {
        im.depth.resize(n);
        for (size_t i = 0; i < n; i++)
            im.depth[i] = p[i * K_PASS_SLOTS + K_PASS_SLOT_POSDEPTH].w;
        simd_float3 o = simd_make_float3(kc.origin), f = simd_make_float3(kc.forward);
        simd_float3 r = simd_make_float3(kc.right), u = simd_make_float3(kc.up);
        float xs = 1.0f / simd_length(r), ys = 1.0f / simd_length(u);
        r = simd_normalize(r);
        u = simd_normalize(u);
        im.world_to_view = simd_matrix_from_rows(simd_make_float4(r, -simd_dot(r, o)), simd_make_float4(u, -simd_dot(u, o)),
                                                 simd_make_float4(-f, simd_dot(f, o)), simd_make_float4(0, 0, 0, 1));
        float zn = kDenoiseNear, zf = kDenoiseFar;
        im.view_to_clip = simd_matrix_from_rows(simd_make_float4(xs, 0, 0, 0), simd_make_float4(0, ys, 0, 0),
                                                simd_make_float4(0, 0, zf / (zn - zf), zn * zf / (zn - zf)),
                                                simd_make_float4(0, 0, -1, 0));
    }
    return im;
}

} // namespace parhelion
