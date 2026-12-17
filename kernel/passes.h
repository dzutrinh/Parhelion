// Render passes besides Combined (docs/PLAN.md section 3.8).
//
// Data passes follow Cycles' definitions (kernel/film/data_passes.h):
//   Depth    camera-space z of the first surface, sample 0 only; 0 in the
//            buffer (background) is written out as 1e10, as Cycles does
//   Position world position of the same surface, sample 0 only
//   Normal   shading normal averaged over the BSDF's lobes, at the first
//            surface with alpha >= 0.5, averaged over samples
// Denoising guides (Denoising Albedo, Denoising Normal) follow the structure
// of Cycles' film_write_denoising_features_surface: near-specular lobes
// defer the features to the next bounce. The per-lobe albedo is the lobe's
// sample weight, not Cycles' bsdf_albedo, so these two passes are guides
// for the denoiser and are compared with Cycles only loosely. Denoising
// Normal is in camera space (x right, y up, z forward), like Cycles'.
//
// Layout: K_PASS_SLOTS float4 per pixel (film_passes buffer), sums over
// samples except slot 3 (sample 0 only).

#ifndef PARHELION_KERNEL_PASSES_H
#define PARHELION_KERNEL_PASSES_H

#include "bsdf.h"

K_NAMESPACE_BEGIN

#define K_PASS_DEPTH 1u
#define K_PASS_POSITION 2u
#define K_PASS_NORMAL 4u
#define K_PASS_DENOISE 8u // Denoising Albedo and Denoising Normal
#define K_PASS_ALPHA 16u  // Cycles' combined alpha: transparency (1 - alpha) in K_PASS_SLOT_ALBEDO's w
#define K_PASS_CATCHER 32u // shadow catcher sums (K_PASS_SLOT_MATTE, _CATCHER, _BACKGROUND); megakernel only

#define K_PASS_SLOTS 7u
#define K_PASS_SLOT_ALBEDO 0u   // rgb: Denoising Albedo; w: transparency (K_PASS_ALPHA)
#define K_PASS_SLOT_DNORMAL 1u  // xyz: Denoising Normal
#define K_PASS_SLOT_NORMAL 2u   // xyz: Normal
#define K_PASS_SLOT_POSDEPTH 3u // xyz: Position, w: Depth (sample 0)
// Cycles' shadow catcher passes (kernel/film/light_passes.h), as sums:
#define K_PASS_SLOT_MATTE 4u      // rgb: Shadow Catcher Matte (paths before a catcher split); w: its transparency
#define K_PASS_SLOT_CATCHER 5u    // rgb: Shadow Catcher (the split paths that see only catchers); w: sample count
#define K_PASS_SLOT_BACKGROUND 6u // rgb: Background along the camera rays that split (behind the catcher)

#define K_PASS_ALPHA_THRESHOLD 0.5f // Cycles' pass_alpha_threshold default

// What one path_shade call adds to the passes of its pixel.
struct PassSample {
    float3 albedo;
    float3 dnormal;
    float3 normal;
    float4 pos_depth;
    uint has_pos_depth; // pos_depth replaces the stored value at sample 0
    float transparent;  // Cycles' film_write_transparent: 1 - alpha this sample adds
    // Shadow catcher (render_sample only): matte rgb and transparency, catcher rgb and
    // split count, background behind the catcher.
    float4 matte;
    float4 catcher;
    float3 background;
};

K_INLINE void pass_clear(K_OUT(PassSample) po)
{
    po.albedo = zero3();
    po.dnormal = zero3();
    po.normal = zero3();
    po.pos_depth = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    po.has_pos_depth = 0u;
    po.transparent = 0.0f;
    po.matte = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    po.catcher = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    po.background = zero3();
}

K_INLINE float k_smoothstep(float e0, float e1, float x)
{
    float t = kclamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Albedo colour of a lobe: its weight scaled so the average is the sample
// weight.
K_INLINE float3 pass_lobe_albedo(Lobe l)
{
    float a = avg3(l.weight);
    return a > 0.0f ? l.weight * (l.sample_weight / a) : zero3();
}

K_INLINE void pass_add_lobe(Lobe l, float3 n, K_OUT(float3) diffuse, K_OUT(float3) specular, K_OUT(float3) normal,
                            K_OUT(float) sum_w, K_OUT(float) sum_nonspec)
{
    float w = l.sample_weight;
    if (!(w > 0.0f))
        return;
    float3 c = pass_lobe_albedo(l);
    float dw = k_smoothstep(0.0f, 0.15f, sqrt(l.alpha * l.alpha_y));
    diffuse += c * dw;
    specular += c * (1.0f - dw);
    normal += n * w;
    sum_w += w;
    sum_nonspec += w * dw;
}

// Average shading normal over the lobes (Cycles' surface_shader_average_normal).
K_INLINE float3 pass_average_normal(Bsdf b, K_THREAD_REF(ClosureList) L)
{
    float3 n = b.N * b.diffuse_sample_weight;
    if (K_HAS(K_FEAT_COAT))
        n += b.Nc * b.coat.sample_weight;
    if (K_HAS(K_FEAT_METAL))
        n += b.Nv * b.metal.sample_weight;
    if (K_HAS(K_FEAT_GLASS))
        n += b.Nv * b.glass.sample_weight;
    if (K_HAS(K_FEAT_SPECULAR))
        n += b.Nv * b.spec.sample_weight;
    if (K_HAS(K_FEAT_SHEEN))
        n += b.N_sheen * b.sheen.sample_weight;
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++)
            n += L.cl[k].N * L.cl[k].sample_weight;
    if (K_HAS(K_FEAT_SSS))
        n += b.Nv * b.sss_sample_weight;
    float l = length(n);
    return l > 0.0f ? n / l : b.N;
}

// World direction to camera space as Cycles writes Denoising Normal:
// x right, y up, z forward.
K_INLINE float3 pass_to_camera(Camera cam, float3 n)
{
    return make_float3(dot(n, normalize(cam.right.xyz)), dot(n, normalize(cam.up.xyz)),
                       dot(n, normalize(cam.forward.xyz)));
}

// Denoising features at a scattering surface. Returns false when the
// features are complete (nothing deferred to the next bounce).
K_INLINE bool pass_denoise_surface(Camera cam, Bsdf b, K_THREAD_REF(ClosureList) L, K_OUT(float3) feat_tp, K_OUT(PassSample) po)
{
    float3 diffuse = b.diffuse_weight;
    float3 specular = zero3();
    float sw = b.diffuse_sample_weight;
    float3 normal = b.N * sw;
    float sum_w = sw, sum_nonspec = sw;
    if (K_HAS(K_FEAT_COAT))
        pass_add_lobe(b.coat, b.Nc, diffuse, specular, normal, sum_w, sum_nonspec);
    if (K_HAS(K_FEAT_METAL))
        pass_add_lobe(b.metal, b.Nv, diffuse, specular, normal, sum_w, sum_nonspec);
    if (K_HAS(K_FEAT_GLASS))
        pass_add_lobe(b.glass, b.Nv, diffuse, specular, normal, sum_w, sum_nonspec);
    if (K_HAS(K_FEAT_SPECULAR))
        pass_add_lobe(b.spec, b.Nv, diffuse, specular, normal, sum_w, sum_nonspec);
    if (K_HAS(K_FEAT_SHEEN)) {
        Lobe sh = b.sheen;
        sh.alpha = 1.0f; // sheen counts as diffuse (alpha, alpha_y hold the LTC)
        sh.alpha_y = 1.0f;
        pass_add_lobe(sh, b.N_sheen, diffuse, specular, normal, sum_w, sum_nonspec);
    }
    // The closure list: Lambert and sheen count as diffuse.
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            Closure c = L.cl[k];
            Lobe l = lobe_from_closure(c);
            if (c.type == K_CL_LAMBERT || c.type == K_CL_SHEEN ||
                (K_HAS(K_FEAT_CL_EXTRA) && (c.type == K_CL_TRANSLUCENT || c.type == K_CL_OREN_NAYAR ||
                                            c.type == K_CL_ROUGH_TRANSLUCENT || c.type == K_CL_DIFFUSE_TOON ||
                                            c.type == K_CL_VELVET))) {
                l.alpha = 1.0f;
                l.alpha_y = 1.0f;
            }
            pass_add_lobe(l, c.N, diffuse, specular, normal, sum_w, sum_nonspec);
        }
    // Subsurface counts as diffuse; Cycles' albedo for it is the closure
    // weight itself.
    if (K_HAS(K_FEAT_SSS) && b.sss_sample_weight > 0.0f) {
        diffuse += b.sss_weight;
        normal += b.Nv * b.sss_sample_weight;
        sum_w += b.sss_sample_weight;
        sum_nonspec += b.sss_sample_weight;
    }
    float fw = 0.0f;
    if (sum_w > 0.0f) {
        normal = normal * (1.0f / sum_w);
        fw = k_smoothstep(0.0f, 0.5f, sum_nonspec / sum_w);
    }
    if (fw > 0.0f) {
        po.albedo += diffuse * fw * feat_tp;
        po.dnormal += pass_to_camera(cam, normal) * (fw * avg3(feat_tp));
    }
    float3 deferred = specular * (1.0f - fw);
    if (max3(deferred) > 1e-4f) {
        feat_tp *= deferred;
        return true;
    }
    return false;
}

K_NAMESPACE_END

#endif
