// Render passes besides Combined.
//
// Data passes follow Cycles' definitions (kernel/film/data_passes.h):
//   Depth    camera-space z of the first surface, sample 0 only; 0 in the
//            buffer (background) is written out as 1e10, as Cycles does
//   Position world position of the same surface, sample 0 only
//   Normal   shading normal averaged over the BSDF's lobes, at the first
//            surface with alpha >= 0.5, averaged over samples
// Denoising guides (Denoising Albedo, Normal, Specular Albedo, Roughness and
// Depth) follow Cycles' film_write_denoising_features_*: near-specular lobes
// defer the features to the next bounce (Follow Reflections). The per-lobe
// albedo is the lobe's sample weight, not Cycles' bsdf_albedo, so these
// passes are guides for the denoiser and are compared with Cycles only
// loosely. Denoising Normal is in camera space (x right, y up, z forward),
// like Cycles'.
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
// Cycles' denoising feature options (view layer denoising_pass_follow_reflections and
// denoising_pass_use_albedo_roughness_weighting, both on by default): set when off.
#define K_PASS_DN_NO_FOLLOW 64u
#define K_PASS_DN_NO_ROUGH_WEIGHT 128u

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

// The features' sums over the closures (Cycles' film_write_denoising_features_surface loop).
struct DenoiseSums {
    float3 diffuse;
    float3 specular;
    float3 normal;
    float sum_w;
    float sum_nonspec;
    float rough; // perceptual roughness, weighted
};

// One lobe. `diffuse_class`: a diffuse-like closure (Cycles' CLOSURE_IS_BSDF_DIFFUSE or BSSRDF),
// whose roughness counts as 1; `rw`: albedo roughness weighting on.
K_INLINE void pass_add_lobe(Lobe l, float3 n, bool diffuse_class, bool rw, K_OUT(DenoiseSums) d)
{
    float w = l.sample_weight;
    if (!(w > 0.0f))
        return;
    float3 c = pass_lobe_albedo(l);
    float r = diffuse_class ? 1.0f : sqrt(l.alpha * l.alpha_y); // GGX alpha
    float dw = k_smoothstep(0.0f, 0.15f, r);
    if (rw) {
        d.diffuse += c * dw;
        d.specular += c * (1.0f - dw);
    } else if (diffuse_class) {
        d.diffuse += c;
    } else {
        d.specular += c;
    }
    d.normal += n * w;
    d.rough += sqrt(r) * w;
    d.sum_w += w;
    d.sum_nonspec += w * dw;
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

// Denoising features at a scattering surface (Cycles' film_write_denoising_features_surface).
// Albedo and Normal go to po; at the first bounce `spec_rough` gets Denoising Specular Albedo
// (rgb) and Roughness (w). `rough_scale`: 1 over the probability the surface was not passed
// through (stochastic alpha stands in for Cycles' transparent closures, which leave the roughness
// unscaled). Returns false when the features are complete (nothing deferred to the next bounce).
K_INLINE bool pass_denoise_surface(Camera cam, uint passes, bool first, float rough_scale, Bsdf b,
                                   K_THREAD_REF(ClosureList) L, K_OUT(float3) feat_tp, K_OUT(PassSample) po,
                                   K_OUT(float4) spec_rough)
{
    const bool rw = (passes & K_PASS_DN_NO_ROUGH_WEIGHT) == 0u;
    const bool follow = (passes & K_PASS_DN_NO_FOLLOW) == 0u;
    DenoiseSums d;
    d.diffuse = zero3();
    d.specular = zero3();
    d.normal = zero3();
    d.sum_w = 0.0f;
    d.sum_nonspec = 0.0f;
    d.rough = 0.0f;
    const float sw = b.diffuse_sample_weight;
    if (sw > 0.0f) {
        d.diffuse = b.diffuse_weight;
        d.normal = b.N * sw;
        d.rough = sw;
        d.sum_w = sw;
        d.sum_nonspec = sw;
    }
    if (K_HAS(K_FEAT_COAT))
        pass_add_lobe(b.coat, b.Nc, false, rw, d);
    if (K_HAS(K_FEAT_METAL))
        pass_add_lobe(b.metal, b.Nv, false, rw, d);
    if (K_HAS(K_FEAT_GLASS))
        pass_add_lobe(b.glass, b.Nv, false, rw, d);
    if (K_HAS(K_FEAT_SPECULAR))
        pass_add_lobe(b.spec, b.Nv, false, rw, d);
    if (K_HAS(K_FEAT_SHEEN))
        pass_add_lobe(b.sheen, b.N_sheen, true, rw, d); // alpha, alpha_y hold the LTC
    // The closure list: Lambert, sheen and the other diffuse closures count as diffuse; Huang
    // hair as diffuse too (Cycles' diffuse_weight 1 for it).
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            Closure c = L.cl[k];
            Lobe l = lobe_from_closure(c);
            const bool dc = c.type == K_CL_LAMBERT || c.type == K_CL_SHEEN ||
                            (K_HAS(K_FEAT_CL_EXTRA) && (c.type == K_CL_TRANSLUCENT || c.type == K_CL_OREN_NAYAR ||
                                                        c.type == K_CL_ROUGH_TRANSLUCENT || c.type == K_CL_DIFFUSE_TOON ||
                                                        c.type == K_CL_VELVET));
            if (K_HAS2(K_FEAT2_HAIR) && c.type == K_CL_HAIR_HUANG) {
                // Diffuse weight 1 whatever the roughness (albedo all diffuse).
                const float w = l.sample_weight;
                if (w > 0.0f) {
                    d.diffuse += pass_lobe_albedo(l);
                    d.normal += c.N * w;
                    d.rough += sqrt(sqrt(l.alpha * l.alpha_y)) * w;
                    d.sum_w += w;
                    d.sum_nonspec += w;
                }
                continue;
            }
            pass_add_lobe(l, c.N, dc, rw, d);
        }
    // Subsurface counts as diffuse; Cycles' albedo for it is the closure
    // weight itself.
    if (K_HAS(K_FEAT_SSS) && b.sss_sample_weight > 0.0f) {
        d.diffuse += b.sss_weight;
        d.normal += b.Nv * b.sss_sample_weight;
        d.rough += b.sss_sample_weight;
        d.sum_w += b.sss_sample_weight;
        d.sum_nonspec += b.sss_sample_weight;
    }
    float fw = 0.0f;
    float rough = 0.0f;
    if (d.sum_w > 0.0f) {
        d.normal = d.normal * (1.0f / d.sum_w);
        rough = d.rough / d.sum_w;
        fw = k_smoothstep(0.0f, 0.5f, d.sum_nonspec / d.sum_w);
    }
    const float deferred_w = 1.0f - fw;
    if (!follow)
        fw = 1.0f;
    if (fw > 0.0f) {
        po.albedo += d.diffuse * fw * feat_tp;
        po.dnormal += pass_to_camera(cam, d.normal) * (fw * avg3(feat_tp));
    }
    if (first)
        spec_rough = make_float4(d.specular.x * feat_tp.x, d.specular.y * feat_tp.y, d.specular.z * feat_tp.z,
                                 rough * rough_scale * avg3(feat_tp));
    // Without Follow Reflections only transparency would pass on (here: alpha, before this).
    float3 deferred = follow ? d.specular * deferred_w : zero3();
    if (max3(deferred) > 1e-4f) {
        feat_tp *= deferred;
        return true;
    }
    return false;
}

K_NAMESPACE_END

#endif
