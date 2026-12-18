#include "app/render_output.h"

#include "kernel/passes.h"

#include <algorithm>
#include <cstdio>

namespace parhelion {

// Cycles' safe_divide_even_color (util/color.h): a / b per channel, a zero divisor's channel
// taking the others' value.
static kernel::float3 safe_divide_even_color(kernel::float3 a, kernel::float3 b)
{
    float x = b.x != 0.0f ? a.x / b.x : 0.0f, y = b.y != 0.0f ? a.y / b.y : 0.0f, z = b.z != 0.0f ? a.z / b.z : 0.0f;
    if (b.x == 0.0f) {
        if (b.y == 0.0f)
            x = y = z;
        else if (b.z == 0.0f)
            x = z = y;
        else
            x = 0.5f * (y + z);
    } else if (b.y == 0.0f) {
        if (b.z == 0.0f)
            y = z = x;
        else
            y = 0.5f * (x + z);
    } else if (b.z == 0.0f) {
        z = 0.5f * (x + y);
    }
    return kernel::float3{x, y, z};
}

// The extended passes (K_FEAT2_PASSES) as Cycles' film convert reads them (scene/pass.cpp
// get_info, kernel/film/read.h), named as its list_render_passes.
void append_extended_passes(ExrImage& im, Device& dev, const std::vector<kernel::float4>& accum,
                            const RenderSettings& rs)
{
    if (!has_extended_passes(rs))
        return;
    std::vector<kernel::float4> f;
    uint32_t stride = 0;
    if (!dev.read_film(f, stride))
        return;
    const PassLayout l = pass_layout(rs);
    const uint32_t bits = rs.fpasses;
    const size_t n = size_t(rs.width) * rs.height;
    const float exposure = rs.film_exposure;
    const float max_samples = float(std::max(dev.samples(), 1u));
    auto at = [&](size_t i, uint32_t slot) { return f[i * stride + slot]; };
    auto inv = [&](size_t i) { return accum[i].w > 0.0f ? 1.0f / accum[i].w : 0.0f; };
    auto add = [&](std::string name, auto get) {
        ExrChannel c{std::move(name), std::vector<float>(n)};
        for (size_t i = 0; i < n; i++)
            c.data[i] = get(i);
        im.channels.push_back(std::move(c));
    };
    auto comp = [](kernel::float4 v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; };
    // Filtered: sum / samples, times the exposure for light passes.
    auto rgb = [&](const char* name, uint32_t pass, bool exp) {
        if ((bits & (1u << pass)) == 0u)
            return;
        const uint32_t s = l.fpass[pass];
        static const char* ch[3] = {"R", "G", "B"};
        for (int c = 0; c < 3; c++)
            add(std::string(name) + "." + ch[c],
                [&](size_t i) { return comp(at(i, s), c) * inv(i) * (exp ? exposure : 1.0f); });
    };
    // Direct and indirect light divided by its colour pass (Cycles' divide_type, include_albedo off).
    auto light = [&](const char* name, uint32_t pass, uint32_t color) {
        if ((bits & (1u << pass)) == 0u)
            return;
        const uint32_t s = l.fpass[pass], d = l.fpass[color];
        std::vector<kernel::float3> v(n);
        for (size_t i = 0; i < n; i++) {
            kernel::float4 a = at(i, s), b = at(i, d);
            v[i] = safe_divide_even_color(kernel::float3{a.x, a.y, a.z}, kernel::float3{b.x, b.y, b.z}) * exposure;
        }
        add(std::string(name) + ".R", [&](size_t i) { return v[i].x; });
        add(std::string(name) + ".G", [&](size_t i) { return v[i].y; });
        add(std::string(name) + ".B", [&](size_t i) { return v[i].z; });
    };
    // Vector (Cycles' film_get_pass_pixel_motion): over its weight (zero without motion pass
    // data: exr_with_passes).
    if (bits & (1u << K_FP_MOTION)) {
        static const char* ch[4] = {"Vector.X", "Vector.Y", "Vector.Z", "Vector.W"};
        for (int c = 0; c < 4; c++)
            add(ch[c], [&](size_t i) {
                const float w = at(i, l.fpass[K_FP_MOTION_WEIGHT]).x;
                return w > 0.0f ? comp(at(i, l.fpass[K_FP_MOTION]), c) / w : 0.0f;
            });
    }
    // Cycles' Denoising Data beyond Albedo and Normal: averages over the samples.
    if (bits & (1u << K_FP_DN_SPEC)) {
        static const char* ch[3] = {"R", "G", "B"};
        for (int c = 0; c < 3; c++)
            add(std::string("Denoising Specular Albedo.") + ch[c], [&](size_t i) { return comp(at(i, l.fpass[K_FP_DN_SPEC]), c) * inv(i); });
    }
    if (bits & (1u << K_FP_DN_RD)) {
        add("Denoising Roughness.X", [&](size_t i) { return at(i, l.fpass[K_FP_DN_RD]).x * inv(i); });
        add("Denoising Depth.Z", [&](size_t i) { return at(i, l.fpass[K_FP_DN_RD]).y * inv(i); });
    }
    if (bits & (1u << K_FP_MIST))
        add("Mist.Z", [&](size_t i) { return std::clamp(1.0f - at(i, l.fpass[K_FP_MIST]).x * inv(i), 0.0f, 1.0f); });
    if (bits & (1u << K_FP_UV)) {
        static const char* ch[3] = {"U", "V", "A"};
        for (int c = 0; c < 3; c++)
            add(std::string("UV.") + ch[c], [&](size_t i) { return comp(at(i, l.fpass[K_FP_UV]), c) * inv(i); });
    }
    if (bits & (1u << K_FP_OBJECT_ID))
        add("Object Index.X", [&](size_t i) { return at(i, l.fpass[K_FP_OBJECT_ID]).x; });
    if (bits & (1u << K_FP_MATERIAL_ID))
        add("Material Index.X", [&](size_t i) { return at(i, l.fpass[K_FP_MATERIAL_ID]).x; });
    light("Diffuse Direct", K_FP_DIFF_DIR, K_FP_DIFF_COL);
    light("Diffuse Indirect", K_FP_DIFF_IND, K_FP_DIFF_COL);
    rgb("Diffuse Color", K_FP_DIFF_COL, false);
    light("Glossy Direct", K_FP_GLOSS_DIR, K_FP_GLOSS_COL);
    light("Glossy Indirect", K_FP_GLOSS_IND, K_FP_GLOSS_COL);
    rgb("Glossy Color", K_FP_GLOSS_COL, false);
    light("Transmission Direct", K_FP_TRANS_DIR, K_FP_TRANS_COL);
    light("Transmission Indirect", K_FP_TRANS_IND, K_FP_TRANS_COL);
    rgb("Transmission Color", K_FP_TRANS_COL, false);
    rgb("Volume Direct", K_FP_VOL_DIR, true);
    rgb("Volume Indirect", K_FP_VOL_IND, true);
    rgb("Emission", K_FP_EMISSION, true);
    rgb("Environment", K_FP_BACKGROUND, true);
    rgb("Ambient Occlusion", K_FP_AO, false);
    // Debug Sample Count: the pixel's samples over the render's (Cycles' scale 1 / num_samples).
    if (rs.sample_count_pass)
        add("Debug Sample Count.X", [&](size_t i) { return accum[i].w / max_samples; });
    // Cryptomatte: ids as written, weights over the samples, pairs sorted by weight (Cycles'
    // film_cryptomatte_post).
    const char* crypto_names[3] = {"CryptoObject", "CryptoMaterial", "CryptoAsset"};
    uint32_t first = l.crypto_first;
    for (uint32_t t = 0; t < 3; t++) {
        if ((rs.crypto_types & (1u << t)) == 0u)
            continue;
        const uint32_t depth = rs.crypto_depth;
        std::vector<std::pair<float, float>> pairs(size_t(n) * depth * 2);
        for (size_t i = 0; i < n; i++) {
            auto* pp = &pairs[i * depth * 2];
            for (uint32_t k = 0; k < depth; k++) {
                kernel::float4 v = at(i, first + k);
                pp[k * 2] = {float(v.x), float(v.y) * inv(i)};
                pp[k * 2 + 1] = {float(v.z), float(v.w) * inv(i)};
            }
            std::stable_sort(pp, pp + depth * 2, [](auto a, auto b) {
                return (a.first != 0.0f) > (b.first != 0.0f) || ((a.first != 0.0f) == (b.first != 0.0f) && a.second > b.second);
            });
        }
        for (uint32_t k = 0; k < depth; k++) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "%s%02u", crypto_names[t], k);
            add(std::string(nm) + ".r", [&](size_t i) { return pairs[i * depth * 2 + k * 2].first; });
            add(std::string(nm) + ".g", [&](size_t i) { return pairs[i * depth * 2 + k * 2].second; });
            add(std::string(nm) + ".b", [&](size_t i) { return pairs[i * depth * 2 + k * 2 + 1].first; });
            add(std::string(nm) + ".a", [&](size_t i) { return pairs[i * depth * 2 + k * 2 + 1].second; });
        }
        first += depth;
    }
    // AOVs (Cycles' PASS_AOV_COLOR, PASS_AOV_VALUE): filtered, no exposure.
    for (size_t a = 0; a < rs.aovs.size(); a++) {
        const uint32_t s = l.aov_first + uint32_t(a);
        if (rs.aovs[a].color) {
            static const char* ch[4] = {"R", "G", "B", "A"};
            for (int c = 0; c < 4; c++)
                add(rs.aovs[a].name + "." + ch[c], [&](size_t i) { return comp(at(i, s), c) * inv(i); });
        } else {
            add(rs.aovs[a].name + ".X", [&](size_t i) { return at(i, s).x * inv(i); });
        }
    }
    // Light groups: Combined_<name>, with the exposure.
    for (size_t g = 0; g < rs.light_groups.size(); g++) {
        const uint32_t s = l.lgroup_first + uint32_t(g);
        static const char* ch[3] = {"R", "G", "B"};
        for (int c = 0; c < 3; c++)
            add("Combined_" + rs.light_groups[g] + "." + ch[c],
                [&](size_t i) { return comp(at(i, s), c) * inv(i) * exposure; });
    }
}

// Combined as R, G, B plus the passes in `passes` as Blender-style layers
// ("Depth.Z", "Normal.X", ...), and "Noisy Image" if the frame was
// denoised. Sums are divided by the sample count; Depth and Position hold
// sample 0 (kernel/passes.h).
// A bake's image (Cycles' bake pass, named Combined, as its film convert reads it; scene/pass.cpp
// get_info): R, G, B, A in the texels' order (KernelScene::bake_px).
static ExrImage bake_image(Device& dev, const std::vector<kernel::float4>& accum, const std::vector<kernel::float3>& rgb,
                           const RenderSettings& rs)
{
    ExrImage im;
    im.width = rs.width;
    im.height = rs.height;
    const size_t n = size_t(rs.width) * rs.height;
    std::vector<kernel::float4> out(n, kernel::float4{0.0f, 0.0f, 0.0f, 1.0f});
    std::vector<kernel::float4> f, p;
    uint32_t stride = 0;
    const bool have_f = dev.read_film(f, stride) && f.size() >= n * stride;
    const bool have_p = dev.read_passes(p) && p.size() >= n * K_PASS_SLOTS;
    const PassLayout l = pass_layout(rs);
    const float exposure = rs.film_exposure;
    const uint32_t type = rs.bake & K_BAKE_TYPE_MASK;
    const uint32_t filter = rs.bake_filter_blender;
    const bool direct = (filter & kBakeFilterDirect) != 0u, indirect = (filter & kBakeFilterIndirect) != 0u;
    const bool color = (filter & kBakeFilterColor) != 0u;
    // Parhelion's world is Y-up (scene/blend_data axes_matrix); Blender's bake wants its Z-up world.
    auto to_blender = [](kernel::float3 q) { return kernel::float3{q.x, -q.z, q.y}; };
    auto slot = [&](size_t i, uint32_t fp) {
        kernel::float4 v = have_f && l.fpass[fp] != K_FP_UNUSED ? f[i * stride + l.fpass[fp]] : kernel::float4{0, 0, 0, 0};
        return kernel::float3{v.x, v.y, v.z};
    };
    for (size_t i = 0; i < n; i++) {
        const float spp = accum[i].w, inv = spp > 0.0f ? 1.0f / spp : 0.0f;
        kernel::float3 v{0.0f, 0.0f, 0.0f};
        float a = 1.0f;
        switch (type) {
        case K_BAKE_COMBINED:
            v = rgb[i];
            if (have_p) // Film > Transparent, as Cycles' bake always is
                a = std::clamp(1.0f - p[i * K_PASS_SLOTS + K_PASS_SLOT_ALBEDO].w * inv, 0.0f, 1.0f);
            break;
        case K_BAKE_POSITION: // summed, not filtered (Cycles' fast path adds every sample; PASS_POSITION)
            v = to_blender(slot(i, K_FP_BAKE));
            break;
        case K_BAKE_NORMAL: // world space; Blender turns it into the bake's normal space
            v = to_blender(slot(i, K_FP_BAKE) * inv);
            break;
        case K_BAKE_ROUGHNESS: {
            const float r = slot(i, K_FP_BAKE).x * inv;
            v = kernel::float3{r, r, r};
            break;
        }
        case K_BAKE_UV: // Cycles' bake requests no UV map, so its UV pass is zero
            break;
        case K_BAKE_AO:
            v = slot(i, K_FP_AO) * inv;
            break;
        case K_BAKE_EMIT:
            v = slot(i, K_FP_EMISSION) * (inv * exposure);
            break;
        case K_BAKE_ENVIRONMENT:
            v = slot(i, K_FP_BACKGROUND) * (inv * exposure);
            break;
        case K_BAKE_SHADOW: {
            // Cycles' film_calculate_shadow_catcher (compose_shadow_catcher put it in the
            // Background slot); one where no catcher sample landed.
            kernel::float4 s = have_p ? p[i * K_PASS_SLOTS + K_PASS_SLOT_BACKGROUND] : kernel::float4{1, 1, 1, 0};
            v = s.w == 0.0f ? kernel::float3{1.0f, 1.0f, 1.0f} : kernel::float3{s.x, s.y, s.z};
            break;
        }
        case K_BAKE_DIFFUSE:
        case K_BAKE_GLOSSY:
        case K_BAKE_TRANSMISSION: {
            const uint32_t base = type == K_BAKE_DIFFUSE ? K_FP_DIFF_DIR : type == K_BAKE_GLOSSY ? K_FP_GLOSS_DIR : K_FP_TRANS_DIR;
            const kernel::float3 col = slot(i, base + 2u);
            if (!direct && !indirect) { // the Color pass
                v = col * inv;
                break;
            }
            kernel::float3 light = (direct ? slot(i, base) : kernel::float3{0, 0, 0}) +
                                   (indirect ? slot(i, base + 1u) : kernel::float3{0, 0, 0});
            // include_albedo: the light as it left the surface; else divided by its colour.
            v = (color ? light * inv : safe_divide_even_color(light, col)) * exposure;
            break;
        }
        default:
            break;
        }
        out[i] = kernel::float4{v.x, v.y, v.z, a};
    }
    static const char* names[4] = {"R", "G", "B", "A"};
    for (int c = 0; c < 4; c++) {
        ExrChannel ch{names[c], std::vector<float>(n)};
        for (size_t i = 0; i < n; i++)
            ch.data[i] = c == 0 ? out[i].x : c == 1 ? out[i].y : c == 2 ? out[i].z : out[i].w;
        im.channels.push_back(std::move(ch));
    }
    return im;
}

ExrImage exr_with_passes(Device& dev, const std::vector<kernel::float4>& accum,
                                const std::vector<kernel::float3>& rgb, const RenderSettings& rs, uint32_t passes,
                                const std::vector<kernel::float3>* noisy)
{
    if (rs.bake != 0u)
        return bake_image(dev, accum, rgb, rs);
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
    if (passes & K_PASS_ALPHA) {
        std::vector<float> a = resolve_alpha(dev, accum, passes);
        if (a.size() == n)
            add("A", [&](size_t i) { return a[i]; });
    }
    if (noisy) {
        add("Noisy Image.R", [&](size_t i) { return (*noisy)[i].x; });
        add("Noisy Image.G", [&](size_t i) { return (*noisy)[i].y; });
        add("Noisy Image.B", [&](size_t i) { return (*noisy)[i].z; });
    }
    append_extended_passes(im, dev, accum, rs);
    // Vector without the scene's motion pass data (motion blur on, a glTF scene): zero, as Cycles.
    if (rs.vector_pass && (rs.fpasses & (1u << K_FP_MOTION)) == 0u)
        for (const char* c : {"Vector.X", "Vector.Y", "Vector.Z", "Vector.W"})
            add(c, [](size_t) { return 0.0f; });
    // Render Time: zero, as Cycles' GPU devices leave it (only its CPU device times pixels).
    if (rs.render_time_pass)
        add("Render Time.X", [](size_t) { return 0.0f; });
    std::vector<kernel::float4> p;
    const bool have_p = dev.read_passes(p) && p.size() >= n * K_PASS_SLOTS;
    // Shadow Catcher (Cycles' film_calculate_shadow_catcher, composed in compose_shadow_catcher):
    // one where no catcher was seen, everywhere in a scene without catchers.
    if (rs.shadow_catcher_pass) {
        const bool catchers = have_p && (rs.passes & K_PASS_CATCHER) != 0u;
        static const char* ch[3] = {"Shadow Catcher.R", "Shadow Catcher.G", "Shadow Catcher.B"};
        for (int c = 0; c < 3; c++)
            add(ch[c], [&](size_t i) {
                if (!catchers)
                    return 1.0f;
                kernel::float4 v = p[i * K_PASS_SLOTS + K_PASS_SLOT_BACKGROUND];
                return v.w == 0.0f ? 1.0f : (c == 0 ? v.x : c == 1 ? v.y : v.z);
            });
    }
    if (!have_p)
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

std::vector<float> resolve_alpha(Device& dev, const std::vector<kernel::float4>& accum, uint32_t passes)
{
    std::vector<float> a;
    std::vector<kernel::float4> p;
    if ((passes & K_PASS_ALPHA) == 0u || !dev.read_passes(p) || p.size() < accum.size() * K_PASS_SLOTS)
        return a;
    a.resize(accum.size());
    for (size_t i = 0; i < accum.size(); i++) {
        float n = std::max(accum[i].w, 1.0f);
        a[i] = std::clamp(1.0f - p[i * K_PASS_SLOTS + K_PASS_SLOT_ALBEDO].w / n, 0.0f, 1.0f);
    }
    return a;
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
