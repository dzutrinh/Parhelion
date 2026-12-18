// BSDF closures, ported from Cycles 5.2 and updated to 5.3 (closure/bsdf_microfacet.h,
// bsdf_diffuse.h, bsdf_util.h, bsdf.h) so that PARHELION converges to the same
// images. Conventions as in Cycles:
//   wi  points towards the viewer (previous vertex), wo towards the light;
//   eval returns f(wi, wo) * |cos(N, wo)| (the cosine is folded in);
//   a closure's weight multiplies its eval; lobes are picked in proportion
//   to sample_weight and combined by one-sample MIS.

#ifndef PARHELION_KERNEL_BSDF_H
#define PARHELION_KERNEL_BSDF_H

#include "lut.h"

K_NAMESPACE_BEGIN

#define K_CL_LAMBERT 0u
#define K_CL_GGX 1u       // GGX reflection
#define K_CL_GGX_GLASS 2u // GGX reflection + refraction
#define K_CL_SHEEN 3u     // microfiber sheen (Zeltner et al. 2022, LTC)
// Node closures (M5 step 4; bsdf_microfacet.h, bsdf_diffuse.h,
// bsdf_oren_nayar.h, bsdf_toon.h, bsdf_ashikhmin_velvet.h,
// bsdf_ashikhmin_shirley.h), compiled in with K_FEAT_CL_EXTRA. Field uses
// other than the generic ones are noted.
#define K_CL_GGX_REFRACTION 4u    // microfacet refraction only (Refraction BSDF)
#define K_CL_THIN_GLASS_T 5u      // thin glass transmission: GGX reflection about N (= -surface N) of wi mirrored
#define K_CL_TRANSLUCENT 6u       // Lambert through the surface
#define K_CL_OREN_NAYAR 7u        // energy-preserving Oren-Nayar: alpha = a, alpha_y = b, f0 = multiscatter term
#define K_CL_ROUGH_TRANSLUCENT 8u // Oren-Nayar through the surface (N = -surface N)
#define K_CL_DIFFUSE_TOON 9u      // alpha = size, alpha_y = smooth (radians)
#define K_CL_GLOSSY_TOON 10u      // as DIFFUSE_TOON
#define K_CL_VELVET 11u           // Ashikhmin velvet: alpha = 1 / sigma^2
#define K_CL_ASHIKHMIN_SHIRLEY 12u
#define K_CL_TRANSPARENT_PASS 13u // straight through, a transparent bounce (Cycles 5.3: smooth thin glass off
                                  // camera rays; svm_push_thin_glass)
#define K_CL_HAIR_CHIANG 14u       // Principled Hair, Chiang model (K_FEAT2_HAIR)
#define K_CL_HAIR_REFLECTION 15u   // old Hair BSDF, reflection
#define K_CL_HAIR_TRANSMISSION 16u // old Hair BSDF, transmission
#define K_CL_HAIR_HUANG 17u        // Principled Hair, Huang model (K_FEAT2_HAIR)

// Microfacet distribution (Closure::dist).
#define K_DIST_GGX 0u
#define K_DIST_BECKMANN 1u // K_FEAT_CL_EXTRA

#define K_FR_NONE 0u
#define K_FR_DIELECTRIC 1u  // real Fresnel; Principled coat
#define K_FR_SCHLICK_IOR 2u // generalised Schlick, exponent < 0 (real-Fresnel remap)
#define K_FR_F82 3u         // F82-tint metal
#define K_FR_CONDUCTOR 4u   // n + ik conductor, f0 = n, b = k (K_FEAT_CL_EXTRA)

// One closure, as the generic microfacet code sees it. Principled shading
// keeps its lobes in fixed fields (struct Bsdf below) and builds a Closure
// for one lobe at a time: each lobe's type is then known at compile time,
// so its evaluation is specialised and lobes a scene lacks compile out.
// Other closures (node graphs, M5) go into Bsdf's closure list, compiled in
// only with K_FEAT_CLOSURE_LIST. Moving all lobes to the list cost 11 to
// 43% on the reference scenes, so the fixed
// lobes stay. Reflection tint is always 1 in Principled and is not stored.
struct Closure {
    float3 weight;
    float3 N;
    float3 f0;         // SCHLICK_IOR: F0 (f90 = 1); F82: F0
    float3 b;          // F82: B term
    float3 trans_tint; // SCHLICK_IOR
    uint type;
    uint fresnel;
    float3 T;           // anisotropy tangent (used when alpha != alpha_y)
    float alpha;        // GGX alpha along T (alpha_x); sheen: sheen roughness
    float alpha_y;      // GGX alpha across T; equal to alpha when isotropic
    float ior;          // relative IOR (glass: inverted on backfaces)
    float energy_scale; // multiscatter compensation, 1 if off
    float sample_weight;
    float film_thickness; // thin film, nm; <= K_THIN_FILM_CUTOFF: none
    float film_ior;
    float refl_tint;      // SCHLICK_IOR glass: 0 when Reflective Caustics drops its
                          // reflection (Cycles' reflection_tint), else 1
    uint dist;            // K_DIST_*
};

#define K_THIN_FILM_CUTOFF 0.1f // Cycles' THINFILM_THICKNESS_CUTOFF

// ---------------------------------------------------------------- helpers

K_INLINE float sqr(float x) { return x * x; }
K_INLINE float saturatef(float x) { return kclamp(x, 0.0f, 1.0f); }
K_INLINE float3 saturate3(float3 c) { return make_float3(saturatef(c.x), saturatef(c.y), saturatef(c.z)); }
K_INLINE float avg3(float3 c) { return (c.x + c.y + c.z) * (1.0f / 3.0f); }
K_INLINE float3 mix3(float3 a, float3 b, float t) { return a + (b - a) * t; }
K_INLINE float3 one3() { return make_float3(1.0f, 1.0f, 1.0f); }
K_INLINE float3 zero3() { return make_float3(0.0f, 0.0f, 0.0f); }
K_INLINE bool is_zero3(float3 c) { return c.x == 0.0f && c.y == 0.0f && c.z == 0.0f; }
K_INLINE bool is_one3(float3 c) { return c.x == 1.0f && c.y == 1.0f && c.z == 1.0f; }
K_INLINE bool equal3(float3 a, float3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

K_INLINE float F0_from_ior(float ior) { return sqr((ior - 1.0f) / (ior + 1.0f)); }

K_INLINE float ior_from_F0(float f0)
{
    float s = sqrt(kclamp(f0, 0.0f, 0.99f));
    return (1.0f + s) / (1.0f - s);
}

// Unpolarised dielectric Fresnel. cos_t gets the (negative) cosine of the
// refracted direction; it is left untouched on total internal reflection.
K_INLINE float fresnel_dielectric(float cos_i, float eta, K_OUT(float) cos_t)
{
    float e = eta * eta - (1.0f - cos_i * cos_i);
    if (e <= 0.0f)
        return 1.0f;
    float ci = fabs(cos_i);
    float ct = -sqrt(max(e, 0.0f)) / eta;
    cos_t = ct;
    float rs = (ci + eta * ct) / (ci - eta * ct);
    float rp = (ct + eta * ci) / (eta * ci - ct);
    return 0.5f * (rs * rs + rp * rp);
}

K_INLINE float fresnel_dielectric_Fss(float eta)
{
    if (eta < 1.0f)
        return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
    return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}

K_INLINE float3 fresnel_f82tint_B(float3 F0, float3 tint)
{
    const float f = 6.0f / 7.0f;
    const float f5 = sqr(sqr(f)) * f;
    float3 fs = mix3(F0, one3(), f5);
    return fs * (7.0f / (f5 * f)) * (one3() - tint);
}

K_INLINE float3 fresnel_f82(float cosi, float3 F0, float3 B)
{
    float s = saturatef(1.0f - cosi);
    float s5 = sqr(sqr(s)) * s;
    return saturate3(mix3(F0, one3(), s5) - B * (cosi * s5 * s));
}

K_INLINE float3 fresnel_f82_Fss(float3 F0, float3 B)
{
    return mix3(F0, one3(), 1.0f / 21.0f) - B * (1.0f / 126.0f);
}

K_INLINE void make_basis(float3 n, K_OUT(float3) a, K_OUT(float3) b)
{
    float sgn = n.z < 0.0f ? -1.0f : 1.0f;
    float k = -1.0f / (sgn + n.z);
    float m = n.x * n.y * k;
    a = make_float3(1.0f + sgn * n.x * n.x * k, sgn * m, -sgn * n.x);
    b = make_float3(m, sgn + n.y * n.y * k, -n.y);
}

// Cycles' make_orthonormals_tangent: X along T projected onto the plane of N.
K_INLINE void make_basis_tangent(float3 n, float3 t, K_OUT(float3) a, K_OUT(float3) b)
{
    b = normalize(cross(n, t));
    a = cross(b, n);
}

// Cycles' rotate_around_axis (unit axis).
K_INLINE float3 rotate_around_axis(float3 p, float3 axis, float angle)
{
    float c = cos(angle), s = sin(angle);
    return p * c + cross(axis, p) * s + axis * (dot(axis, p) * (1.0f - c));
}

// Shirley-Chiu concentric map, as Cycles' sample_uniform_disk.
K_INLINE float2 sample_disk(float u1, float u2)
{
    float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f)
        return make_float2(0.0f, 0.0f);
    float r, phi;
    if (a * a > b * b) {
        r = a;
        phi = 0.25f * K_PI * (b / a);
    } else {
        r = b;
        phi = 0.5f * K_PI - 0.25f * K_PI * (a / b);
    }
    return make_float2(r * cos(phi), r * sin(phi));
}

// ---------------------------------------------------------------- GGX

K_INLINE float ggx_D(float alpha2, float cos_NH)
{
    float c2 = min(cos_NH * cos_NH, 1.0f);
    return alpha2 / (K_PI * sqr((1.0f - c2) + alpha2 * c2));
}

K_INLINE float ggx_lambda(float alpha2, float cos_N)
{
    float t = alpha2 * max(1.0f / (cos_N * cos_N) - 1.0f, 0.0f);
    return 0.5f * (sqrt(1.0f + t) - 1.0f);
}

K_INLINE float ggx_G1(float alpha2, float cos_N) { return 1.0f / (1.0f + ggx_lambda(alpha2, cos_N)); }

K_INLINE bool roughness_is_almost_specular(float ax, float ay) { return ax * ay <= 2e-10f; }

// Anisotropic GGX in the local frame (x along the tangent), as Cycles'
// bsdf_aniso_D / bsdf_aniso_lambda.
K_INLINE float ggx_aniso_D(float ax, float ay, float3 H)
{
    H = make_float3(H.x / ax, H.y / ay, H.z);
    return K_INV_PI / (ax * ay * sqr(dot(H, H)));
}

K_INLINE float ggx_aniso_lambda(float ax, float ay, float3 V)
{
    float t = (sqr(ax * V.x) + sqr(ay * V.y)) / sqr(V.z);
    return 0.5f * (sqrt(1.0f + t) - 1.0f);
}

// Heitz 2018, "Sampling the GGX Distribution of Visible Normals".
K_INLINE float3 ggx_sample_vndf(float3 wi, float ax, float ay, float u1, float u2)
{
    float3 v = normalize(make_float3(ax * wi.x, ay * wi.y, wi.z));
    float lensq = v.x * v.x + v.y * v.y;
    float3 t1, t2;
    if (lensq > 1e-7f) {
        t1 = make_float3(-v.y, v.x, 0.0f) * (1.0f / sqrt(lensq));
        t2 = cross(v, t1);
    } else {
        t1 = make_float3(1.0f, 0.0f, 0.0f);
        t2 = make_float3(0.0f, 1.0f, 0.0f);
    }
    float2 t = sample_disk(u1, u2);
    float s = 0.5f * (1.0f + v.z);
    t.y = sqrt(max(1.0f - t.x * t.x, 0.0f)) * (1.0f - s) + t.y * s;
    float tz = sqrt(max(0.0f, 1.0f - dot(t, t)));
    float3 h = t1 * t.x + t2 * t.y + v * tz;
    return normalize(make_float3(ax * h.x, ay * h.y, max(0.0f, h.z)));
}

// ---------------------------------------------------------------- Beckmann
// Cycles' Beckmann branches of bsdf_microfacet.h and util/math_fast.h.

K_INLINE float fast_erff(float x)
{
    const float a1 = 0.0705230784f, a2 = 0.0422820123f, a3 = 0.0092705272f;
    const float a4 = 0.0001520143f, a5 = 0.0002765672f, a6 = 0.0000430638f;
    float a = fabs(x);
    if (a >= 12.3f)
        return x < 0.0f ? -1.0f : 1.0f;
    float b = 1.0f - (1.0f - a);
    float r = ((((((a6 * b + a5) * b + a4) * b + a3) * b + a2) * b + a1) * b + 1.0f);
    float t = sqr(sqr(r));
    float v = sqr(sqr(t));
    float e = 1.0f - 1.0f / v;
    return x < 0.0f ? -e : e;
}

// Mike Giles, "Approximating the erfinv function".
K_INLINE float fast_ierff(float x)
{
    float a = min(fabs(x), 0.99999994f);
    float w = -log((1.0f - a) * (1.0f + a));
    float p;
    if (w < 5.0f) {
        w = w - 2.5f;
        p = 2.81022636e-08f;
        p = p * w + 3.43273939e-07f;
        p = p * w + -3.5233877e-06f;
        p = p * w + -4.39150654e-06f;
        p = p * w + 0.00021858087f;
        p = p * w + -0.00125372503f;
        p = p * w + -0.00417768164f;
        p = p * w + 0.246640727f;
        p = p * w + 1.50140941f;
    } else {
        w = sqrt(w) - 3.0f;
        p = -0.000200214257f;
        p = p * w + 0.000100950558f;
        p = p * w + 0.00134934322f;
        p = p * w + -0.00367342844f;
        p = p * w + 0.00573950773f;
        p = p * w + -0.0076224613f;
        p = p * w + 0.00943887047f;
        p = p * w + 1.00167406f;
        p = p * w + 2.83297682f;
    }
    return p * x;
}

K_INLINE float beckmann_lambda_t(float sqr_alpha_tan_n)
{
    if (sqr_alpha_tan_n < 0.39f)
        return 0.0f;
    float a = 1.0f / sqrt(sqr_alpha_tan_n);
    return ((0.396f * a - 1.259f) * a + 1.0f) / ((2.181f * a + 3.535f) * a);
}

K_INLINE bool dist_beckmann(uint dist) { return K_HAS(K_FEAT_CL_EXTRA) && dist == K_DIST_BECKMANN; }

K_INLINE float mf_D(uint dist, float alpha2, float cos_NH)
{
    if (dist_beckmann(dist)) {
        float c2 = min(cos_NH * cos_NH, 1.0f);
        return 1.0f / (exp((1.0f - c2) / (c2 * alpha2)) * K_PI * alpha2 * sqr(c2));
    }
    return ggx_D(alpha2, cos_NH);
}

K_INLINE float mf_lambda(uint dist, float alpha2, float cos_N)
{
    if (dist_beckmann(dist))
        return beckmann_lambda_t(alpha2 * max(1.0f / (cos_N * cos_N) - 1.0f, 0.0f));
    return ggx_lambda(alpha2, cos_N);
}

K_INLINE float mf_aniso_D(uint dist, float ax, float ay, float3 H)
{
    if (dist_beckmann(dist)) {
        H = make_float3(H.x / ax, H.y / ay, H.z);
        float c2 = sqr(H.z);
        return exp(-(sqr(H.x) + sqr(H.y)) / c2) / (K_PI * ax * ay * sqr(c2));
    }
    return ggx_aniso_D(ax, ay, H);
}

K_INLINE float mf_aniso_lambda(uint dist, float ax, float ay, float3 V)
{
    if (dist_beckmann(dist))
        return beckmann_lambda_t((sqr(ax * V.x) + sqr(ay * V.y)) / sqr(V.z));
    return ggx_aniso_lambda(ax, ay, V);
}

// Heitz and d'Eon 2014, with Jakob's improved routine (Cycles'
// microfacet_beckmann_sample_vndf).
K_INLINE float3 beckmann_sample_vndf(float3 wi, float ax, float ay, float u1, float u2)
{
    float3 v = normalize(make_float3(ax * wi.x, ay * wi.y, wi.z));
    float2 slope;
    float cos_phi = 1.0f, sin_phi = 0.0f;
    if (v.z >= 0.99999f) {
        float r = sqrt(-log(u1));
        float phi = 2.0f * K_PI * u2;
        slope = make_float2(r * cos(phi), r * sin(phi));
    } else {
        float cos_t = v.z;
        float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
        float tan_t = sin_t / cos_t;
        float cot_t = 1.0f / tan_t;
        float erf_a = fast_erff(cot_t);
        float exp_a2 = exp(-cot_t * cot_t);
        const float SQRT_PI_INV = 0.56418958354f;
        float invlen = 1.0f / sin_t;
        cos_phi = v.x * invlen;
        sin_phi = v.y * invlen;
        float K = tan_t * SQRT_PI_INV;
        float y_approx = u1 * (1.0f + erf_a + K * (1.0f - erf_a * erf_a));
        float y_exact = u1 * (1.0f + erf_a + K * exp_a2);
        float b = K > 0.0f ? (0.5f - sqrt(K * (K - y_approx + 1.0f) + 0.25f)) / K : y_approx - 1.0f;
        float inv_erf = fast_ierff(b);
        float2 begin = make_float2(-1.0f, -y_exact);
        float2 end = make_float2(erf_a, 1.0f + erf_a + K * exp_a2 - y_exact);
        float2 cur = make_float2(b, 1.0f + b + K * exp(-sqr(inv_erf)) - y_exact);
        int iter = 0;
        while (fabs(cur.y) > 1e-6f && iter++ < 3) {
            if ((begin.y < 0.0f) == (cur.y < 0.0f)) // Cycles' signf (0 counts as positive)
                begin = cur;
            else
                end.x = cur.x;
            float newton_x = cur.x - cur.y / (1.0f - inv_erf * tan_t);
            cur.x = (newton_x >= begin.x && newton_x <= end.x) ? newton_x : 0.5f * (begin.x + end.x);
            inv_erf = fast_ierff(cur.x);
            cur.y = 1.0f + cur.x + K * exp(-sqr(inv_erf)) - y_exact;
        }
        slope = make_float2(inv_erf, fast_ierff(2.0f * u2 - 1.0f));
    }
    slope = make_float2(cos_phi * slope.x - sin_phi * slope.y, sin_phi * slope.x + cos_phi * slope.y);
    slope = make_float2(slope.x * ax, slope.y * ay);
    return normalize(make_float3(-slope.x, -slope.y, 1.0f));
}

// ---------------------------------------------------------------- thin film
// Belcour and Barla 2017, "A Practical Extension to Microfacet Theory for
// the Modeling of Varying Iridescence", as Cycles 5.2 implements it
// (closure/bsdf_util.h). Complex numbers are float2 (re, im).

K_INLINE float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// Reflectance for s and p polarisation; cos_phi gets the sign of each
// amplitude (the reflection phase, 0 or pi), cos_t the refracted cosine.
K_INLINE float2 fresnel_dielectric_polarized(float cos_i, float eta, K_OUT(float) cos_t, K_OUT(float2) cos_phi)
{
    float e = sqr(eta) - (1.0f - sqr(cos_i));
    if (e <= 0.0f) {
        cos_phi = make_float2(1.0f, 1.0f);
        return make_float2(1.0f, 1.0f);
    }
    cos_i = fabs(cos_i);
    float ct = -sqrt(max(e, 0.0f)) / eta;
    cos_t = ct;
    float rs = (cos_i + eta * ct) / (cos_i - eta * ct);
    float rp = (ct + eta * cos_i) / (eta * cos_i - ct);
    cos_phi = make_float2(rs >= 0.0f ? 1.0f : -1.0f, rp >= 0.0f ? 1.0f : -1.0f);
    return make_float2(rs * rs, rp * rp);
}

K_INLINE float fresnel_f82_scalar(float cosi, float F0, float B)
{
    float s = saturatef(1.0f - cosi);
    float s5 = sqr(sqr(s)) * s;
    return saturatef(F0 + (1.0f - F0) * s5 - B * (cosi * s5 * s));
}

// B term from F0 and the reflectance at cos = 1/7 (Cycles' fresnel_f82_B).
K_INLINE float fresnel_f82_B_from_F82(float F0, float F82)
{
    const float f = 6.0f / 7.0f;
    const float f5 = sqr(sqr(f)) * f;
    return (7.0f / (f5 * f)) * (F0 + (1.0f - F0) * f5 - F82);
}

K_INLINE float safe_div(float a, float b) { return b != 0.0f ? a / b : 0.0f; }

// Dielectric (eta1) to conductor (n + ik) interface; with F82 >= 0 the
// reflectance comes from the F82 model instead (Cycles'
// fresnel_conductor_polarized).
K_INLINE void fresnel_conductor_polarized(float cosi, float eta1, float n2, float k2, float F82, K_OUT(float) Rs,
                                          K_OUT(float) Rp, K_OUT(float2) phasor_s, K_OUT(float2) phasor_p)
{
    float eta1_sq = sqr(eta1), eta2_sq = sqr(n2), k2_sq = sqr(k2);
    float two_eta2_k2 = 2.0f * n2 * k2;
    float t1 = eta2_sq - k2_sq - eta1_sq * (1.0f - sqr(cosi));
    float t2 = sqrt(sqr(t1) + sqr(two_eta2_k2));
    float u_sq = max(0.5f * (t2 + t1), 0.0f);
    float v_sq = max(0.5f * (t2 - t1), 0.0f);
    float u = sqrt(u_sq), v = sqrt(v_sq);
    if (F82 >= 0.0f) {
        float n = n2 / eta1;
        float k_sq = sqr(k2 / eta1);
        float F0 = (sqr(n - 1.0f) + k_sq) / (sqr(n + 1.0f) + k_sq);
        Rs = fresnel_f82_scalar(cosi, F0, fresnel_f82_B_from_F82(F0, F82));
        Rp = Rs;
    } else {
        Rs = safe_div(sqr(eta1 * cosi - u) + v_sq, sqr(eta1 * cosi + u) + v_sq);
        float t3 = (eta2_sq - k2_sq) * cosi;
        float t4 = two_eta2_k2 * cosi;
        Rp = safe_div(sqr(t3 - eta1 * u) + sqr(t4 - eta1 * v), sqr(t3 + eta1 * u) + sqr(t4 + eta1 * v));
    }
    float re_s = -u_sq - v_sq + sqr(eta1 * cosi);
    float im_s = -2.0f * eta1 * cosi * v;
    float mag_s = sqrt(sqr(re_s) + sqr(im_s));
    phasor_s = mag_s == 0.0f ? make_float2(1.0f, 0.0f) : make_float2(re_s / mag_s, im_s / mag_s);
    float re_p = sqr((eta2_sq + k2_sq) * cosi) - eta1_sq * (u_sq + v_sq);
    float im_p = 2.0f * eta1 * cosi * (two_eta2_k2 * u - (eta2_sq - k2_sq) * v);
    float mag_p = sqrt(sqr(re_p) + sqr(im_p));
    phasor_p = mag_p == 0.0f ? make_float2(1.0f, 0.0f) : make_float2(re_p / mag_p, im_p / mag_p);
}

K_INLINE float2 iridescence_sensitivity(const K_GLOBAL float* lut, int channel, float OPD)
{
    float x = 2.0f * K_PI * OPD / 60000.0f;
    return make_float2(lut_read(lut, x, K_LUT_THIN_FILM + channel * K_LUT_THIN_FILM_SIZE, K_LUT_THIN_FILM_SIZE),
                       lut_read(lut, x, K_LUT_THIN_FILM + (channel + 3) * K_LUT_THIN_FILM_SIZE,
                                K_LUT_THIN_FILM_SIZE));
}

// Airy summation (3 orders) for the s and p polarisations together: they
// share the sensitivity reads, which depend only on the channel and OPD.
K_INLINE float2 iridescence_airy_summation(const K_GLOBAL float* lut, int channel, float2 R12, float2 R23, float OPD,
                                           float2 phasor_s, float2 phasor_p)
{
    float2 T121 = make_float2(1.0f - R12.x, 1.0f - R12.y);
    float2 R123 = make_float2(R12.x * R23.x, R12.y * R23.y);
    float2 r123 = make_float2(sqrt(R123.x), sqrt(R123.y));
    float Rs_s = sqr(T121.x) * R23.x / (1.0f - R123.x);
    float Rs_p = sqr(T121.y) * R23.y / (1.0f - R123.y);
    float2 acc_s = phasor_s, acc_p = phasor_p;
    float R_s = Rs_s + R12.x, R_p = Rs_p + R12.y;
    float Cm_s = Rs_s - T121.x, Cm_p = Rs_p - T121.y;
    for (int m = 1; m < 4; m++) {
        Cm_s *= r123.x;
        Cm_p *= r123.y;
        float2 S = iridescence_sensitivity(lut, channel, float(m) * OPD);
        R_s += Cm_s * 2.0f * (acc_s.x * S.x + acc_s.y * S.y);
        R_p += Cm_p * 2.0f * (acc_p.x * S.x + acc_p.y * S.y);
        acc_s = cmul(acc_s, phasor_s);
        acc_p = cmul(acc_p, phasor_p);
    }
    return make_float2(R_s, R_p);
}

// Thin-film iridescence, split so that what does not depend on the colour
// channel runs once per evaluation (microfacet_fresnel) rather than once
// per channel. iridescence_film: the film's effective IOR, the refracted
// cosine in the film and the ambient-film interface; false on total
// reflection there (reflectance 1). The film-substrate interface comes
// from fresnel_dielectric_polarized (dielectric substrate, the same for
// all channels) or fresnel_conductor_polarized (n + ik per channel).
K_INLINE bool iridescence_film(float ambient_ior, float thickness, K_OUT(float) film_ior, float cos_1,
                               K_OUT(float) cos_2, K_OUT(float2) R12, K_OUT(float2) phasor12)
{
    if (thickness < 1.0f)
        film_ior = ambient_ior + (film_ior - ambient_ior) * (thickness * thickness * (3.0f - 2.0f * thickness));
    cos_2 = 0.0f;
    R12 = fresnel_dielectric_polarized(cos_1, film_ior / ambient_ior, cos_2, phasor12);
    return !(R12.x == 1.0f && R12.y == 1.0f);
}

// Reflectance of one RGB channel given both interfaces and the optical
// path difference OPD = -2 film_ior thickness cos_2.
K_INLINE float iridescence_channel(const K_GLOBAL float* lut, int channel, float2 R12, float2 phasor12, float R23_s,
                                   float R23_p, float2 ph23_s, float2 ph23_p, float OPD)
{
    float2 R = iridescence_airy_summation(lut, channel, R12, make_float2(R23_s, R23_p), OPD, ph23_s * -phasor12.x,
                                          ph23_p * -phasor12.y);
    return saturatef(0.5f * (R.x + R.y));
}

K_INLINE float f3_get(float3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

// ---------------------------------------------------------------- sheen
// Cycles 5.2's sheen (bsdf_sheen.h): the microfiber model of Zeltner, Burley
// and Chiang 2022, "Practical Multiple-Scattering Sheen Using Linearly
// Transformed Cosines", evaluated through Cycles' fitted table (kernel/lut.h,
// K_LUT_SHEEN_LTC). The lobe is a normalised LTC (eval == pdf); its albedo
// goes in the lobe weight. a and b are the LTC coefficients read at setup.

// Cycles' make_orthonormals_safe_tangent(N, wi): X along wi in the plane of N.
K_INLINE void sheen_frame(float3 N, float3 wi, K_OUT(float3) X, K_OUT(float3) Y)
{
    float3 c = cross(N, wi);
    float l2 = dot(c, c);
    Y = l2 > 0.0f ? c * (1.0f / sqrt(l2)) : zero3();
    if (dot(Y, Y) < 0.99f)
        make_basis(N, X, Y);
    else
        X = cross(Y, N);
}

// LTC value for a local direction o (z along N): pdf and eval * cos.
K_INLINE float sheen_ltc(float a, float b, float3 o)
{
    float len2 = sqr(a * o.x + b * o.z) + sqr(a * o.y) + sqr(o.z);
    return K_INV_PI * max(o.z, 0.0f) * sqr(a / len2);
}

K_INLINE float sheen_eval(float3 N, float a, float b, float3 wi, float3 wo, K_OUT(float) pdf)
{
    float3 X, Y;
    sheen_frame(N, wi, X, Y);
    float v = sheen_ltc(a, b, make_float3(dot(wo, X), dot(wo, Y), dot(wo, N)));
    pdf = v;
    return v;
}

// Samples wo; returns false when it falls below the geometric surface.
K_INLINE bool sheen_sample(float3 N, float3 Ng, float a, float b, float3 wi, float u1, float u2,
                           K_OUT(float3) wo, K_OUT(float) pdf)
{
    float3 X, Y;
    sheen_frame(N, wi, X, Y);
    float2 d = sample_disk(u1, u2);
    float dz = sqrt(max(0.0f, 1.0f - dot(d, d)));
    float3 o = normalize(make_float3(d.x - dz * b, d.y, dz * a));
    wo = X * o.x + Y * o.y + N * o.z;
    pdf = 0.0f;
    if (!(dot(Ng, wo) > 0.0f))
        return false;
    pdf = K_INV_PI * o.z * sqr(a / (sqr(a * o.x + b * o.z) + sqr(a * o.y) + sqr(o.z)));
    return true;
}

K_INLINE bool closure_has_film(Closure c) { return K_HAS(K_FEAT_THIN_FILM) && c.film_thickness > K_THIN_FILM_CUTOFF; }

K_INLINE void microfacet_fresnel(const K_GLOBAL float* lut, Closure c, float cos_HI, K_OUT(float) cos_HO,
                                 K_OUT(float3) R, K_OUT(float3) T)
{
    bool has_r = !(K_HAS(K_FEAT_CL_EXTRA) && c.type == K_CL_GGX_REFRACTION);
    bool has_t = (K_HAS(K_FEAT_GLASS) && c.type == K_CL_GGX_GLASS) || !has_r;
    if (K_HAS(K_FEAT_COAT) && c.fresnel == K_FR_DIELECTRIC) {
        float F = fresnel_dielectric(cos_HI, c.ior, cos_HO);
        R = make_float3(F, F, F);
        T = one3() - R;
    } else if (K_HAS(K_FEAT_GLASS | K_FEAT_SPECULAR) && c.fresnel == K_FR_SCHLICK_IOR && closure_has_film(c)) {
        // Iridescence per channel, then Cycles' F0 / F0_real scaling.
        float F[3] = {1.0f, 1.0f, 1.0f};
        float film_ior = c.film_ior, cos_2;
        float2 R12, ph12;
        if (iridescence_film(1.0f, c.film_thickness, film_ior, cos_HI, cos_2, R12, ph12)) {
            float2 ph;
            float2 R23 = fresnel_dielectric_polarized(-cos_2, c.ior / film_ior, cos_HO, ph);
            if (!(R23.x == 1.0f && R23.y == 1.0f)) {
                float OPD = -2.0f * film_ior * c.film_thickness * cos_2;
                for (int i = 0; i < 3; i++)
                    F[i] = iridescence_channel(lut, i, R12, ph12, R23.x, R23.y, make_float2(ph.x, 0.0f),
                                               make_float2(ph.y, 0.0f), OPD);
            }
        }
        float F0_real = F0_from_ior(c.ior);
        if (F0_real > 1e-5f && !(F[0] == 1.0f && F[1] == 1.0f && F[2] == 1.0f))
            for (int i = 0; i < 3; i++) {
                float s = saturatef((F[i] - 1.0f) / (F0_real - 1.0f));
                float factor = f3_get(c.f0, i) / F0_real;
                F[i] *= 1.0f + (factor - 1.0f) * s;
            }
        R = make_float3(F[0], F[1], F[2]);
        T = (one3() - R) * c.trans_tint;
        if (K_HAS(K_FEAT_CAUSTICS))
            R = R * c.refl_tint;
    } else if (K_HAS(K_FEAT_GLASS | K_FEAT_SPECULAR) && c.fresnel == K_FR_SCHLICK_IOR) {
        float F_real = fresnel_dielectric(cos_HI, c.ior, cos_HO);
        float F0_real = F0_from_ior(c.ior);
        float s = saturatef((F_real - F0_real) / (1.0f - F0_real));
        float3 F = mix3(c.f0, one3(), s);
        R = K_HAS(K_FEAT_CAUSTICS) ? F * c.refl_tint : F;
        T = (one3() - F) * c.trans_tint;
    } else if (K_HAS(K_FEAT_METAL) && c.fresnel == K_FR_F82 && closure_has_film(c)) {
        // n and k from F0 and F82 ("Artist Friendly Metallic Fresnel").
        float F[3] = {1.0f, 1.0f, 1.0f};
        float film_ior = c.film_ior, cos_2;
        float2 R12, ph12;
        if (iridescence_film(1.0f, c.film_thickness, film_ior, cos_HI, cos_2, R12, ph12)) {
            float OPD = -2.0f * film_ior * c.film_thickness * cos_2;
            for (int i = 0; i < 3; i++) {
                float f0 = f3_get(c.f0, i);
                float r = min(f0, 0.999f);
                float g = fresnel_f82_scalar(1.0f / 7.0f, f0, f3_get(c.b, i));
                float sr = sqrt(r);
                float n = (1.0f + sr) / (1.0f - sr) + ((1.0f - r) / (1.0f + r) - (1.0f + sr) / (1.0f - sr)) * g;
                float k = sqrt(max((r * sqr(n + 1.0f) - sqr(n - 1.0f)) / (1.0f - r), 0.0f));
                float R23_s, R23_p;
                float2 ph23_s, ph23_p;
                fresnel_conductor_polarized(-cos_2, film_ior, n, k, g, R23_s, R23_p, ph23_s, ph23_p);
                F[i] = iridescence_channel(lut, i, R12, ph12, R23_s, R23_p, ph23_s, ph23_p, OPD);
            }
        }
        R = make_float3(F[0], F[1], F[2]);
        T = zero3();
    } else if (K_HAS(K_FEAT_METAL) && c.fresnel == K_FR_F82) {
        R = fresnel_f82(cos_HI, c.f0, c.b);
        T = zero3();
    } else if (K_HAS(K_FEAT_CL_EXTRA) && c.fresnel == K_FR_CONDUCTOR) {
        // n + ik per channel (Cycles' fresnel_conductor), with a thin film
        // the iridescent reflectance.
        float F[3] = {1.0f, 1.0f, 1.0f};
        if (closure_has_film(c)) {
            float film_ior = c.film_ior, cos_2;
            float2 R12, ph12;
            if (iridescence_film(1.0f, c.film_thickness, film_ior, cos_HI, cos_2, R12, ph12)) {
                float OPD = -2.0f * film_ior * c.film_thickness * cos_2;
                for (int i = 0; i < 3; i++) {
                    float R23_s, R23_p;
                    float2 ph23_s, ph23_p;
                    fresnel_conductor_polarized(-cos_2, film_ior, f3_get(c.f0, i), f3_get(c.b, i), -1.0f, R23_s,
                                                R23_p, ph23_s, ph23_p);
                    F[i] = iridescence_channel(lut, i, R12, ph12, R23_s, R23_p, ph23_s, ph23_p, OPD);
                }
            }
        } else {
            for (int i = 0; i < 3; i++) {
                float Rs, Rp;
                float2 ps, pp;
                fresnel_conductor_polarized(cos_HI, 1.0f, f3_get(c.f0, i), f3_get(c.b, i), -1.0f, Rs, Rp, ps, pp);
                F[i] = 0.5f * (Rs + Rp);
            }
        }
        R = make_float3(F[0], F[1], F[2]);
        T = zero3();
    } else {
        R = one3();
        T = one3();
        if (has_t && fresnel_dielectric(cos_HI, c.ior, cos_HO) == 1.0f)
            T = zero3();
    }
    if (!has_r)
        R = zero3();
    if (!has_t)
        T = zero3();
}

K_INLINE float3 microfacet_eval(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    pdf = 0.0f;
    float3 N = c.N;
    float cos_NI = dot(N, wi);
    float cos_NO = dot(N, wo);
    bool is_t = cos_NO < 0.0f;
    bool refr_only = K_HAS(K_FEAT_CL_EXTRA) && c.type == K_CL_GGX_REFRACTION;
    bool has_t = (K_HAS(K_FEAT_GLASS) && c.type == K_CL_GGX_GLASS) || refr_only;
    if (cos_NI <= 0.0f || roughness_is_almost_specular(c.alpha, c.alpha_y) || (is_t && !has_t) ||
        (!is_t && refr_only))
        return zero3();
    float3 H = is_t ? -(wo * c.ior + wi) : (wi + wo);
    float lenH = length(H);
    float inv_len_H = lenH > 0.0f ? 1.0f / lenH : 0.0f;
    H = H * inv_len_H;
    float cos_HI = dot(H, wi);
    float cos_HO_unused = 0.0f;
    float3 R, T;
    microfacet_fresnel(lut, c, cos_HI, cos_HO_unused, R, T);
    if (is_zero3(R) && is_zero3(T))
        return zero3();
    float D, lI, lO;
    if (!K_HAS(K_FEAT_ANISO) || c.alpha == c.alpha_y || is_t) {
        float alpha2 = c.alpha * c.alpha_y;
        D = mf_D(c.dist, alpha2, dot(N, H));
        lI = mf_lambda(c.dist, alpha2, cos_NI);
        lO = mf_lambda(c.dist, alpha2, cos_NO);
    } else {
        float3 X, Y;
        make_basis_tangent(N, c.T, X, Y);
        D = mf_aniso_D(c.dist, c.alpha, c.alpha_y, make_float3(dot(X, H), dot(Y, H), dot(N, H)));
        lI = mf_aniso_lambda(c.dist, c.alpha, c.alpha_y, make_float3(dot(X, wi), dot(Y, wi), cos_NI));
        lO = mf_aniso_lambda(c.dist, c.alpha, c.alpha_y, make_float3(dot(X, wo), dot(Y, wo), cos_NO));
    }
    float common = D / cos_NI *
                   (is_t ? sqr(c.ior * inv_len_H) * fabs(cos_HI * dot(H, wo)) : 0.25f);
    float pdf_reflect = avg3(R) / avg3(R + T);
    float lobe = is_t ? 1.0f - pdf_reflect : pdf_reflect;
    pdf = common * lobe / (1.0f + lI);
    return (is_t ? T : R) * (common / (1.0f + lO + lI) * c.energy_scale);
}

// Returns false if no direction was produced. `singular` reports a delta
// lobe (eval and pdf are then both scaled by 1e6 and cancel).
K_INLINE bool microfacet_sample(const K_GLOBAL float* lut, Closure c, float3 Ng, float3 wi, float u1, float u2, float u3,
                                K_OUT(float3) eval, K_OUT(float3) wo, K_OUT(float) pdf, K_OUT(bool) singular)
{
    float3 N = c.N;
    float cos_NI = dot(N, wi);
    if (cos_NI <= 0.0f)
        return false;
    float inv_eta = c.ior != 0.0f ? 1.0f / c.ior : 0.0f;
    singular = roughness_is_almost_specular(c.alpha, c.alpha_y);
    bool aniso = K_HAS(K_FEAT_ANISO) && c.alpha != c.alpha_y;
    float3 H;
    float3 lH = make_float3(0.0f, 0.0f, 1.0f);
    float3 X = make_float3(1.0f, 0.0f, 0.0f), Y = make_float3(0.0f, 1.0f, 0.0f);
    float3 lI = make_float3(0.0f, 0.0f, cos_NI);
    if (singular) {
        H = N;
    } else {
        if (aniso)
            make_basis_tangent(N, c.T, X, Y);
        else
            make_basis(N, X, Y);
        lI = make_float3(dot(X, wi), dot(Y, wi), cos_NI);
        lH = dist_beckmann(c.dist) ? beckmann_sample_vndf(lI, c.alpha, c.alpha_y, u1, u2)
                                   : ggx_sample_vndf(lI, c.alpha, c.alpha_y, u1, u2);
        H = X * lH.x + Y * lH.y + N * lH.z;
    }
    float cos_HI = dot(H, wi);
    float cos_HO = 0.0f;
    float3 R, T;
    microfacet_fresnel(lut, c, cos_HI, cos_HO, R, T);
    if (is_zero3(R) && is_zero3(T))
        return false;
    float pdf_reflect = avg3(R) / avg3(R + T);
    bool refract = K_HAS(K_FEAT_GLASS | K_FEAT_CL_EXTRA) && u3 >= pdf_reflect;
    // Cycles' refract_angle: (inv_eta * dot(H, wi) + cos_HO) * H - inv_eta * wi.
    wo = refract ? H * (inv_eta * cos_HI + cos_HO) - wi * inv_eta : H * (2.0f * cos_HI) - wi;
    float cos_NO = dot(N, wo);
    if ((dot(Ng, wo) < 0.0f) != refract || (cos_NO < 0.0f) != refract)
        return false;
    if (refract) {
        eval = T;
        pdf = 1.0f - pdf_reflect;
        singular = singular || fabs(c.ior - 1.0f) < 1e-4f;
    } else {
        eval = R;
        pdf = pdf_reflect;
    }
    if (singular) {
        pdf *= 1e6f;
        eval = eval * 1e6f;
    } else {
        float D, lO, lI_;
        if (!aniso || refract) {
            float alpha2 = c.alpha * c.alpha_y;
            D = mf_D(c.dist, alpha2, lH.z);
            lO = mf_lambda(c.dist, alpha2, cos_NO);
            lI_ = mf_lambda(c.dist, alpha2, cos_NI);
        } else {
            D = mf_aniso_D(c.dist, c.alpha, c.alpha_y, lH);
            lO = mf_aniso_lambda(c.dist, c.alpha, c.alpha_y, make_float3(dot(X, wo), dot(Y, wo), cos_NO));
            lI_ = mf_aniso_lambda(c.dist, c.alpha, c.alpha_y, lI);
        }
        float lI = lI_;
        float common = D / cos_NI *
                       (refract ? fabs(cos_HI * cos_HO) / sqr(cos_HO + cos_HI * inv_eta) : 0.25f);
        pdf *= common / (1.0f + lI);
        eval = eval * (common / (1.0f + lI + lO));
    }
    eval = eval * c.energy_scale;
    return true;
}

// Albedo of the closure's Fresnel for view direction wi (not including
// weight), as Cycles' bsdf_microfacet_estimate_albedo.
K_INLINE float closure_lut_roughness(Closure c) { return sqrt(sqrt(c.alpha * c.alpha_y)); }

K_INLINE float3 microfacet_estimate_albedo(const K_GLOBAL float* lut, Closure c, float3 wi)
{
    float cos_NI = dot(wi, c.N);
    float rough = closure_lut_roughness(c);
    // With a thin film Cycles falls back to the Fresnel at normal incidence
    // to the shading normal (below).
    bool film = closure_has_film(c);
    if (c.fresnel == K_FR_SCHLICK_IOR && !film) {
        float z = sqrt(fabs((c.ior - 1.0f) / (c.ior + 1.0f)));
        float s = lut_read_3d(lut, rough, cos_NI, z, K_LUT_SCHLICK_IOR_S, 16, 16, 16);
        float3 F = mix3(c.f0, one3(), s);
        bool has_t = c.type == K_CL_GGX_GLASS;
        return (K_HAS(K_FEAT_CAUSTICS) ? F * c.refl_tint : F) + (has_t ? (one3() - F) * c.trans_tint : zero3());
    }
    if (c.fresnel == K_FR_F82 && !film) {
        float s = lut_read_3d(lut, rough, cos_NI, 0.5f, K_LUT_SCHLICK_S, 16, 16, 16);
        return mix3(c.f0, one3(), s);
    }
    if (c.fresnel == K_FR_DIELECTRIC && c.ior > 1.0f) {
        float z = sqrt(fabs((c.ior - 1.0f) / (c.ior + 1.0f)));
        float s = lut_read_3d(lut, rough, cos_NI, z, K_LUT_SCHLICK_IOR_S, 16, 16, 16);
        float F = F0_from_ior(c.ior) + (1.0f - F0_from_ior(c.ior)) * s;
        bool has_t = c.type == K_CL_GGX_GLASS;
        return make_float3(F, F, F) + (has_t ? make_float3(1.0f - F, 1.0f - F, 1.0f - F) : zero3());
    }
    float cos_HO = 0.0f;
    float3 R, T;
    microfacet_fresnel(lut, c, cos_NI, cos_HO, R, T);
    return R + T;
}

// Multiple-scattering energy compensation (Kulla and Conty, as Cycles'
// microfacet_ggx_preserve_energy).
K_INLINE void microfacet_preserve_energy(const K_GLOBAL float* lut, K_OUT(Closure) c, float3 wi, float3 Fss)
{
    float mu = dot(wi, c.N);
    float rough = closure_lut_roughness(c);
    float E, E_avg;
    if (c.type != K_CL_GGX_GLASS) { // GGX, thin glass transmission
        E = lut_read_2d(lut, rough, mu, K_LUT_GGX_E, 32, 32);
        E_avg = lut_read(lut, rough, K_LUT_GGX_EAVG, 32);
    } else {
        int ofs = K_LUT_GLASS_E, avg_ofs = K_LUT_GLASS_EAVG;
        float ior = c.ior;
        if (ior < 1.0f) {
            ior = 1.0f / ior;
            ofs = K_LUT_GLASS_INV_E;
            avg_ofs = K_LUT_GLASS_INV_EAVG;
        }
        float z = sqrt(fabs((ior - 1.0f) / (ior + 1.0f)));
        E = lut_read_3d(lut, rough, mu, z, ofs, 16, 16, 16);
        E_avg = lut_read_2d(lut, rough, z, avg_ofs, 16, 16);
    }
    float missing = (1.0f - E) / E;
    c.energy_scale = 1.0f + missing;
    if (!is_one3(Fss)) {
        float3 Fms = Fss * E_avg / (one3() - Fss * (1.0f - E_avg));
        float3 darkening = (one3() + Fms * missing) / c.energy_scale;
        c.weight = c.weight * darkening;
        c.sample_weight *= avg3(darkening);
    }
}

// Raise a shading normal towards Ng until its specular reflection of I is
// just above the surface (Cycles' ensure_valid_specular_reflection).
K_INLINE float3 ensure_valid_specular_reflection(float3 Ng, float3 I, float3 N)
{
    float3 R = N * (2.0f * dot(N, I)) - I;
    float Iz = dot(I, Ng);
    float threshold = min(0.9f * Iz, 0.01f);
    if (dot(Ng, R) >= threshold)
        return N;
    float3 X = N - Ng * dot(N, Ng);
    float lx = length(X);
    X = lx > 0.0f ? X / lx : N;
    float Ix = dot(I, X);
    float a = sqr(Ix) + sqr(Iz);
    float b = 2.0f * (a + Iz * threshold);
    float c = sqr(threshold + Iz);
    float disc = sqrt(max(sqr(b) - 4.0f * a * c, 0.0f));
    float Nz2 = Ix < 0.0f ? 0.25f * (b + disc) / a : 0.25f * (b - disc) / a;
    float Nx = sqrt(max(1.0f - Nz2, 0.0f));
    float Nz = sqrt(max(Nz2, 0.0f));
    return X * Nx + Ng * Nz;
}

// Cycles' maybe_ensure_valid_specular_reflection: not with the material's
// Bump Map Correction off (mflags: Surface::mflags).
K_INLINE float3 maybe_valid_specular_N(uint mflags, float3 Ng, float3 I, float3 N)
{
    if ((mflags & K_MATF_NO_BUMP_CORR) != 0u)
        return N;
    return equal3(Ng, N) ? N : ensure_valid_specular_reflection(Ng, I, N);
}

// ---------------------------------------------------------------- Principled lobes

#define K_LOBE_COAT 0u
#define K_LOBE_METAL 1u
#define K_LOBE_GLASS 2u
#define K_LOBE_SPEC 3u
#define K_LOBE_DIFFUSE 4u
#define K_LOBE_SHEEN 5u
#define K_NUM_LOBES 6u

// One lobe's state at a shading point. An absent lobe has sample_weight 0.
struct Lobe {
    float3 weight;
    float3 f0; // METAL, GLASS, SPEC
    float3 x;  // METAL: F82 B term; GLASS: transmission tint
    float alpha;   // alpha_x; SHEEN: LTC a
    float alpha_y; // SHEEN: LTC b
    float ior;
    float film_ior; // thin film IOR (GLASS: adjusted on backfaces)
    float energy_scale;
    float sample_weight;
};

// Capacity of the closure list. Closures past it are dropped, as in Cycles.
#ifndef K_MAX_CLOSURES
#define K_MAX_CLOSURES 8
#endif

struct Bsdf {
    Lobe coat;  // GGX, real Fresnel
    Lobe metal; // GGX, F82 tint
    Lobe glass; // GGX glass, generalised Schlick (real-Fresnel remap)
    Lobe spec;  // GGX, generalised Schlick (real-Fresnel remap)
    Lobe sheen; // microfiber sheen (LTC), on top
    float3 diffuse_weight; // Lambert
    float diffuse_sample_weight;
    float3 T;              // anisotropy tangent (METAL, SPEC)
    float film_thickness;  // nm (METAL, GLASS, SPEC)
    const K_GLOBAL float* lut;
    float3 N;        // shading normal (diffuse)
    float3 Nv;       // N raised for valid specular reflection (microfacet lobes)
    float3 Nc;       // coat normal, valid for specular reflection
    float3 N_sheen;  // sheen normal
    float3 N_smooth; // Cycles' sd->N: interpolated normal, before normal maps
    float term_freq; // Cycles' shadow_terminator_shading_offset multiplier (1: off)
    float3 Ng;       // facing wi
    bool curve;      // a curve hit: each closure samples with its own N as Ng, no bump term (Cycles)
    bool bump_corr;  // the material's Bump Map Correction (Cycles' SD_USE_BUMP_MAP_CORRECTION)
    bool dispersion; // a dispersive glass lobe (Cycles' SR_BSDF_HAS_DISPERSION): the path becomes spectral
    // Random-walk subsurface (kernel/subsurface.h); entry normal Nv. Not
    // evaluated, only sampled: sss_sample_weight 0 means none.
    float3 sss_weight;
    float sss_sample_weight;
    float3 sss_albedo;
    float3 sss_radius; // mean free path per channel (0: channel is diffuse)
    float sss_aniso;
    float sss_ior;
    float sss_alpha;   // GGX alpha of the entry interface
    uint sss_method;   // K_SSS_METHOD_*
    float glass_refl;  // the glass lobe's refl_tint (K_FEAT_CAUSTICS only)
};

// Closures beyond the fixed lobes (K_FEAT_CLOSURE_LIST), picked after them.
// A separate struct passed by reference: inside Bsdf, which is passed by
// value, every call copied the array to stack memory (20x slower), and
// passing Bsdf by reference instead cost the fixed path 6% (advanced).
struct ClosureList {
    Closure cl[K_MAX_CLOSURES];
    uint n;
};

K_INLINE Lobe lobe_none()
{
    Lobe l;
    l.weight = zero3();
    l.f0 = zero3();
    l.x = zero3();
    l.alpha = 0.0f;
    l.alpha_y = 0.0f;
    l.ior = 1.0f;
    l.film_ior = 0.0f;
    l.energy_scale = 1.0f;
    l.sample_weight = 0.0f;
    return l;
}

// Cycles' bsdf_alloc test: negative channels clamp to 0, and a closure whose
// average weight is below 1e-5 is not created. Returns the sample weight.
K_INLINE float lobe_alloc_weight(K_OUT(float3) weight)
{
    weight = make_float3(max(weight.x, 0.0f), max(weight.y, 0.0f), max(weight.z, 0.0f));
    float sw = avg3(weight);
    return sw < 1e-5f ? 0.0f : sw;
}

K_INLINE Closure closure_from_lobe(Lobe l, uint type, uint fresnel, float3 N)
{
    Closure c;
    c.weight = l.weight;
    c.N = N;
    c.f0 = l.f0;
    c.b = fresnel == K_FR_F82 ? l.x : zero3();
    c.trans_tint = fresnel == K_FR_SCHLICK_IOR ? l.x : zero3();
    c.type = type;
    c.fresnel = fresnel;
    c.T = zero3();
    c.alpha = l.alpha;
    c.alpha_y = l.alpha_y;
    c.ior = l.ior;
    c.energy_scale = l.energy_scale;
    c.sample_weight = l.sample_weight;
    c.film_thickness = 0.0f;
    c.film_ior = l.film_ior;
    c.refl_tint = 1.0f;
    c.dist = K_DIST_GGX;
    return c;
}

K_INLINE Lobe lobe_from_closure(Closure c)
{
    Lobe l;
    l.weight = c.weight;
    l.f0 = c.f0;
    l.x = c.fresnel == K_FR_F82 ? c.b : c.trans_tint;
    l.alpha = c.alpha;
    l.alpha_y = c.alpha_y;
    l.ior = c.ior;
    l.film_ior = c.film_ior;
    l.energy_scale = c.energy_scale;
    l.sample_weight = c.sample_weight;
    return l;
}

// Lobe k as a Closure. Call with a constant k where possible: the compiler
// then reduces this to the fields that lobe uses.
K_INLINE Closure bsdf_lobe(Bsdf b, uint k)
{
    // Lobes of features the pipeline was built without are absent.
    if (k == K_LOBE_COAT)
        return closure_from_lobe(K_HAS(K_FEAT_COAT) ? b.coat : lobe_none(), K_CL_GGX, K_FR_DIELECTRIC, b.Nc);
    if (k == K_LOBE_SHEEN)
        return closure_from_lobe(K_HAS(K_FEAT_SHEEN) ? b.sheen : lobe_none(), K_CL_SHEEN, K_FR_NONE, b.N_sheen);
    Closure c;
    if (k == K_LOBE_METAL) {
        c = closure_from_lobe(K_HAS(K_FEAT_METAL) ? b.metal : lobe_none(), K_CL_GGX, K_FR_F82, b.Nv);
        c.T = b.T;
        c.film_thickness = b.film_thickness;
        return c;
    }
    if (k == K_LOBE_GLASS) {
        c = closure_from_lobe(K_HAS(K_FEAT_GLASS) ? b.glass : lobe_none(), K_CL_GGX_GLASS, K_FR_SCHLICK_IOR, b.Nv);
        c.film_thickness = b.film_thickness;
        if (K_HAS(K_FEAT_CAUSTICS))
            c.refl_tint = b.glass_refl;
        return c;
    }
    if (k == K_LOBE_SPEC) {
        c = closure_from_lobe(K_HAS(K_FEAT_SPECULAR) ? b.spec : lobe_none(), K_CL_GGX, K_FR_SCHLICK_IOR, b.Nv);
        c.T = b.T;
        c.film_thickness = b.film_thickness;
        return c;
    }
    Lobe d = lobe_none();
    d.weight = b.diffuse_weight;
    d.sample_weight = b.diffuse_sample_weight;
    return closure_from_lobe(d, K_CL_LAMBERT, K_FR_NONE, b.N);
}

K_INLINE Closure closure_none()
{
    return closure_from_lobe(lobe_none(), K_CL_LAMBERT, K_FR_NONE, make_float3(0.0f, 0.0f, 1.0f));
}

// Appends c to the closure list if it has a sample weight and there is room.
K_INLINE void bsdf_push(K_OUT(ClosureList) L, Closure c)
{
    if (c.sample_weight > 0.0f && L.n < uint(K_MAX_CLOSURES)) {
        L.cl[L.n] = c;
        L.n++;
    }
}

// Moves the fixed lobes into the closure list, in pick order (--closure-list,
// to test the list against the fixed path).
K_INLINE void bsdf_move_lobes_to_list(K_OUT(Bsdf) b, K_OUT(ClosureList) L)
{
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        if (k == K_LOBE_DIFFUSE) {
            c.alpha = 1.0f; // diffuse for the denoising passes
            c.alpha_y = 1.0f;
        }
        bsdf_push(L, c);
    }
    b.coat = lobe_none();
    b.metal = lobe_none();
    b.glass = lobe_none();
    b.spec = lobe_none();
    b.sheen = lobe_none();
    b.diffuse_weight = zero3();
    b.diffuse_sample_weight = 0.0f;
}

// Cycles' bump_shadowing_term (Conty Estevez et al., bump terminator);
// correction: the material's Bump Map Correction (else no smoothing).
K_INLINE float bump_shadowing_term(float3 N_smooth, bool correction, Closure c, float3 wo, bool is_eval)
{
    if (equal3(c.N, N_smooth))
        return 1.0f;
    // Cycles skips it on curves; the hair closures' N is their frame's Y.
    if (K_HAS2(K_FEAT2_HAIR) && c.type >= K_CL_HAIR_CHIANG)
        return 1.0f;
    float cosNsI = dot(N_smooth, wo);
    float cosNsN = dot(N_smooth, c.N);
    float cosNI = dot(c.N, wo);
    bool diffuse = c.type == K_CL_LAMBERT || c.type == K_CL_SHEEN ||
                   (K_HAS(K_FEAT_CL_EXTRA) && (c.type == K_CL_TRANSLUCENT || c.type == K_CL_OREN_NAYAR ||
                                               c.type == K_CL_ROUGH_TRANSLUCENT || c.type == K_CL_DIFFUSE_TOON));
    if (cosNsI * cosNsN * cosNI < 0.0f && (is_eval || diffuse))
        return 0.0f;
    if (!diffuse || !correction)
        return 1.0f;
    float cos_i = fabs(cosNsI);
    float cos_d = fabs(cosNsN);
    if (cos_d >= 1.0f || cos_i >= 1.0f)
        return 1.0f;
    if (cos_i < 1e-6f)
        return 0.0f;
    float tan2_d = 1.0f / sqr(cos_d) - 1.0f;
    float bump_alpha2 = saturatef(0.125f * tan2_d);
    return ggx_G1(bump_alpha2, cos_i);
}

// ---------------------------------------------------------------- node closures
// The closures of K_FEAT_CL_EXTRA other than microfacet refraction.

K_INLINE float3 reflect3(float3 I, float3 N) { return I - N * (2.0f * dot(I, N)); }

K_INLINE float one_minus_cos(float angle) { return angle > 0.02f ? 1.0f - cos(angle) : 0.5f * sqr(angle); }

// Cosine-weighted direction about N (Cycles' sample_cos_hemisphere).
K_INLINE float3 sample_cos_hemisphere(float3 N, float u1, float u2, K_OUT(float) pdf)
{
    float2 d = sample_disk(u1, u2);
    float3 X, Y;
    make_basis(N, X, Y);
    float z = sqrt(max(0.0f, 1.0f - dot(d, d)));
    pdf = z * K_INV_PI;
    return X * d.x + Y * d.y + N * z;
}

// Uniform in the cone of angle acos(1 - omc) about N (Cycles' sample_uniform_cone).
K_INLINE float3 sample_uniform_cone(float3 N, float omc, float u1, float u2, K_OUT(float) cos_theta, K_OUT(float) pdf)
{
    if (omc > 0.0f) {
        float2 d = sample_disk(u1, u2);
        float r2 = dot(d, d);
        cos_theta = 1.0f - r2 * omc;
        d = d * sqrt(max(omc * (2.0f - omc * r2), 0.0f));
        float3 X, Y;
        make_basis(N, X, Y);
        pdf = (0.5f * K_INV_PI) / omc;
        return X * d.x + Y * d.y + N * cos_theta;
    }
    cos_theta = 1.0f;
    pdf = 1.0f;
    return N;
}

// Energy-preserving Oren-Nayar (Fujii's improved model plus OpenPBR's
// multiple-scattering term, as Cycles 5.3's bsdf_oren_nayar.h).
K_INLINE float oren_nayar_G(float c)
{
    if (c < 1e-6f)
        return (0.5f * K_PI - 2.0f / 3.0f) - c;
    float s = sqrt(max(1.0f - c * c, 0.0f));
    float theta = acos(kclamp(c, -1.0f, 1.0f));
    return s * (theta - 2.0f / 3.0f - s * c) + 2.0f / 3.0f * (s / c) * (1.0f - sqr(s) * s);
}

// An Oren-Nayar closure (Cycles' bsdf_oren_nayar_param); `color` is the
// albedo the multiple-scattering term assumes.
K_INLINE Closure closure_oren_nayar(float3 weight, float3 N, float roughness, float3 color, float3 wi)
{
    Lobe l = lobe_none();
    l.weight = weight;
    l.sample_weight = lobe_alloc_weight(l.weight);
    Closure c = closure_from_lobe(l, K_CL_OREN_NAYAR, K_FR_NONE, N);
    float sigma = saturatef(roughness);
    float a = 1.0f / (K_PI + sigma * (0.5f * K_PI - 2.0f / 3.0f));
    float b = sigma * a;
    float3 albedo = saturate3(color);
    float Eavg = a * K_PI + ((2.0f * K_PI - 5.6f) / 3.0f) * b;
    // Cycles 5.3: one albedo factor (5.2 squared it).
    float3 Ems = albedo * (K_INV_PI * (Eavg / (1.0f - Eavg)));
    Ems = make_float3(Ems.x / (1.0f - albedo.x * (1.0f - Eavg)), Ems.y / (1.0f - albedo.y * (1.0f - Eavg)),
                      Ems.z / (1.0f - albedo.z * (1.0f - Eavg)));
    float Ev = a * K_PI + b * oren_nayar_G(max(dot(N, wi), 0.0f));
    c.alpha = a;
    c.alpha_y = b;
    c.f0 = Ems * (1.0f - Ev);
    return c;
}

K_INLINE float3 oren_nayar_intensity(Closure c, float3 v, float3 l)
{
    float nl = max(dot(c.N, l), 0.0f);
    if (c.alpha_y <= 0.0f)
        return make_float3(nl * K_INV_PI, nl * K_INV_PI, nl * K_INV_PI);
    float nv = max(dot(c.N, v), 0.0f);
    float t = dot(l, v) - nl * nv;
    if (t > 0.0f)
        t /= max(nl, nv) + 1.17549435e-38f;
    float single = c.alpha + c.alpha_y * t;
    float El = c.alpha * K_PI + c.alpha_y * oren_nayar_G(nl);
    return (make_float3(single, single, single) + c.f0 * (1.0f - El)) * nl;
}

K_INLINE float toon_intensity(float max_angle, float smooth, float angle)
{
    if (angle < max_angle)
        return 1.0f;
    if (angle < max_angle + smooth && smooth != 0.0f)
        return 1.0f - (angle - max_angle) / smooth;
    return 0.0f;
}

K_INLINE float velvet_value(float invsigma2, float3 N, float3 wi, float3 wo, float cosNI, float cosNO)
{
    float3 H = normalize(wi + wo);
    float cosNH = dot(N, H);
    float cosHI = fabs(dot(wi, H));
    if (!(fabs(cosNH) < 1.0f - 1e-5f && cosHI > 1e-5f))
        return -1.0f;
    float q = max(cosNH / cosHI, 1e-5f);
    float fac1 = 2.0f * fabs(q * cosNI);
    float fac2 = 2.0f * fabs(q * cosNO);
    float sinNH2 = 1.0f - cosNH * cosNH;
    float cot2 = (cosNH * cosNH) / sinNH2;
    float D = exp(-cot2 * invsigma2) * invsigma2 * K_INV_PI / (sinNH2 * sinNH2);
    float G = min(1.0f, min(fac1, fac2));
    return 0.25f * (D * G) / cosNI;
}

K_INLINE float as_exponent(float r) { return 2.0f / (r * r) - 2.0f; }

K_INLINE float ashikhmin_shirley_eval(Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    pdf = 0.0f;
    float3 N = c.N;
    float NdotI = dot(N, wi), NdotO = dot(N, wo);
    if (max(c.alpha, c.alpha_y) <= 1e-4f || NdotI < 0.0f || NdotO < 0.0f)
        return 0.0f;
    NdotI = max(NdotI, 1e-6f);
    NdotO = max(NdotO, 1e-6f);
    float3 H = normalize(wi + wo);
    float HdotI = max(fabs(dot(H, wi)), 1e-6f);
    float HdotN = max(dot(H, N), 1e-6f);
    float pump = 1.0f / max(1e-6f, HdotI * max(NdotI, NdotO));
    float n_x = as_exponent(c.alpha), n_y = as_exponent(c.alpha_y);
    float lobe, norm;
    if (n_x == n_y) {
        lobe = pow(HdotN, n_x);
        norm = (n_x + 1.0f) / (8.0f * K_PI);
    } else {
        float3 X, Y;
        make_basis_tangent(N, c.T, X, Y);
        float HdotX = dot(H, X), HdotY = dot(H, Y);
        lobe = HdotN < 1.0f ? pow(HdotN, (n_x * HdotX * HdotX + n_y * HdotY * HdotY) / (1.0f - HdotN * HdotN)) : 1.0f;
        norm = sqrt((n_x + 1.0f) * (n_y + 1.0f)) / (8.0f * K_PI);
    }
    pdf = norm * lobe / HdotI;
    return NdotO * norm * lobe * pump;
}

K_INLINE void as_first_quadrant(float n_x, float n_y, float u1, float u2, K_OUT(float) phi, K_OUT(float) cos_theta)
{
    phi = atan(sqrt((n_x + 1.0f) / (n_y + 1.0f)) * tan(0.5f * K_PI * u1));
    float cp = cos(phi), sp = sin(phi);
    cos_theta = pow(u2, 1.0f / (n_x * cp * cp + n_y * sp * sp + 1.0f));
}

// Eval (without weight) and pdf of the closures above; Thin glass
// transmission goes through microfacet_eval.
// ---------------------------------------------------------------- hair
// Cycles' Principled Hair (Chiang et al. 2016; bsdf_principled_hair_chiang.h)
// and the old Hair BSDF (bsdf_hair.h). Chiang: N = Y (the frame normal),
// T = X (the curve tangent), f0 = sigma, alpha = v, alpha_y = s (mapped),
// b = (m0 roughness, h, -tilt), ior = eta. Old Hair: T = tangent,
// alpha/alpha_y = roughness 1/2, ior = offset.

#define K_HAIR_SQRT_PI_8 0.626657069f
#define K_HAIR_LN_2PI 1.837877066f
#define K_HAIR_1_2PI 0.159154943f

K_INLINE float hair_cos_from_sin(float s) { return sqrt(max(1.0f - s * s, 0.0f)); }
K_INLINE float hair_safe_asin(float x) { return asin(kclamp(x, -1.0f, 1.0f)); }
K_INLINE float hair_safe_acos(float x) { return acos(kclamp(x, -1.0f, 1.0f)); }
K_INLINE float3 hair_safe_normalize(float3 v)
{
    float l = length(v);
    return l > 0.0f ? v * (1.0f / l) : v;
}
K_INLINE float hair_pow20(float x) { float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4; return x8 * x8 * x4; }
K_INLINE float hair_pow22(float x) { return hair_pow20(x) * x * x; }

K_INLINE float hair_fresnel_dielectric_cos(float cosi, float eta)
{
    float c = fabs(cosi);
    float g = eta * eta - 1.0f + c * c;
    if (g > 0.0f) {
        g = sqrt(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
        return 0.5f * A * A * (1.0f + B * B);
    }
    return 1.0f;
}

K_INLINE float hair_delta_phi(int p, float gamma_o, float gamma_t)
{
    return 2.0f * float(p) * gamma_t - 2.0f * gamma_o + float(p) * K_PI;
}
K_INLINE float hair_wrap_angle(float a)
{
    return (a + K_PI) - 2.0f * K_PI * floor((a + K_PI) / (2.0f * K_PI)) - K_PI;
}
K_INLINE float hair_logistic(float x, float s)
{
    float v = exp(-fabs(x) / s);
    return v / (s * sqr(1.0f + v));
}
K_INLINE float hair_logistic_cdf(float x, float s)
{
    float arg = -x / s;
    if (arg > 88.0f)
        return 0.0f;
    return 1.0f / (1.0f + exp(arg));
}
K_INLINE float hair_bessel_I0(float x)
{
    x = x * x;
    float val = 1.0f + 0.25f * x;
    float pow_x_2i = x * x;
    float i_fac_2 = 1.0f;
    float pow_4_i = 16.0f;
    for (int i = 2; i < 10; i++) {
        i_fac_2 *= float(i * i);
        float newval = val + pow_x_2i / (pow_4_i * i_fac_2);
        if (val == newval)
            return val;
        val = newval;
        pow_x_2i *= x;
        pow_4_i *= 4.0f;
    }
    return val;
}
K_INLINE float hair_log_bessel_I0(float x)
{
    if (x > 12.0f)
        return x + 0.5f * (1.0f / (8.0f * x) - K_HAIR_LN_2PI - log(x));
    return log(hair_bessel_I0(x));
}
K_INLINE float hair_trimmed_logistic(float x, float s)
{
    float scaling = 1.0f - 2.0f * hair_logistic_cdf(-K_PI, s);
    float val = hair_logistic(x, s);
    return scaling != 0.0f ? val / scaling : 0.0f;
}
K_INLINE float hair_sample_trimmed_logistic(float u, float s)
{
    float cdf_minuspi = hair_logistic_cdf(-K_PI, s);
    float x = -s * log(1.0f / (u * (1.0f - 2.0f * cdf_minuspi) + cdf_minuspi) - 1.0f);
    return kclamp(x, -K_PI, K_PI);
}
K_INLINE float hair_azimuthal(float phi, int p, float s, float gamma_o, float gamma_t)
{
    return hair_trimmed_logistic(hair_wrap_angle(phi - hair_delta_phi(p, gamma_o, gamma_t)), s);
}
K_INLINE float hair_longitudinal(float sin_theta_i, float cos_theta_i, float sin_theta_o, float cos_theta_o, float v)
{
    float inv_v = 1.0f / v;
    float cos_arg = cos_theta_i * cos_theta_o * inv_v;
    float sin_arg = sin_theta_i * sin_theta_o * inv_v;
    if (v <= 0.1f) {
        float i0 = hair_log_bessel_I0(cos_arg);
        return exp(i0 - sin_arg - inv_v + 0.6931f + log(0.5f * inv_v));
    }
    float i0 = hair_bessel_I0(cos_arg);
    return (exp(-sin_arg) * i0) / (sinh(inv_v) * 2.0f * v);
}

// The closure (Cycles' bsdf_hair_chiang_setup): v, s and m0 as given by the
// node (roughness, radial roughness, 1 - coat), alpha the tilt (offset), h
// the ribbon's v (or the thick curve's sin of the azimuth from Ng).
K_INLINE Closure hair_chiang_setup(Closure c, float3 dPdu, float3 wi, float3 Ng, bool ribbon, float ribbon_v,
                                   float v, float s, float m0, float tilt, float eta, float3 sigma)
{
    v = kclamp(v, 0.001f, 1.0f);
    s = kclamp(s, 0.001f, 1.0f);
    m0 = kclamp(m0 * v, 0.001f, 1.0f);
    c.alpha = sqr(0.726f * v + 0.812f * sqr(v) + 3.700f * hair_pow20(v));
    c.alpha_y = (0.265f * s + 1.194f * sqr(s) + 5.372f * hair_pow22(s)) * K_HAIR_SQRT_PI_8;
    float m0r = sqr(0.726f * m0 + 0.812f * sqr(m0) + 3.700f * hair_pow20(m0));
    float3 X = hair_safe_normalize(dPdu);
    float3 Y = hair_safe_normalize(cross(X, wi));
    float3 Z = hair_safe_normalize(cross(X, Y));
    float h = ribbon ? -ribbon_v : dot(cross(Ng, X), Z);
    c.N = Y;
    c.T = X;
    c.b = make_float3(m0r, h, -tilt);
    c.ior = eta;
    c.f0 = sigma;
    return c;
}

// Cycles' hair_attenuation: lobe weights by the working space's luminance (spectrum_to_gray).
K_INLINE void hair_attenuation(const K_GLOBAL float* lut, float f, float3 T, K_THREAD float3* Ap, K_THREAD float* Ap_energy)
{
    Ap[0] = make_float3(f, f, f);
    Ap_energy[0] = f;
    float3 col = T * sqr(1.0f - f);
    Ap[1] = col;
    Ap_energy[1] = ws_gray(lut, col);
    col = col * T * f;
    Ap[2] = col;
    Ap_energy[2] = ws_gray(lut, col);
    float3 Tf = T * f;
    float3 d = one3() - Tf;
    col = col * make_float3(d.x != 0.0f ? Tf.x / d.x : 0.0f, d.y != 0.0f ? Tf.y / d.y : 0.0f,
                            d.z != 0.0f ? Tf.z / d.z : 0.0f);
    Ap[3] = col;
    Ap_energy[3] = ws_gray(lut, col);
    float tot = Ap_energy[0] + Ap_energy[1] + Ap_energy[2] + Ap_energy[3];
    float fac = tot != 0.0f ? 1.0f / tot : 0.0f;
    for (int i = 0; i < 4; i++)
        Ap_energy[i] *= fac;
}

K_INLINE void hair_alpha_angles(float sin_theta_o, float cos_theta_o, float alpha, K_THREAD float* angles)
{
    float sin_1 = sin(alpha);
    float cos_1 = hair_cos_from_sin(sin_1);
    float sin_2 = 2.0f * sin_1 * cos_1;
    float cos_2 = sqr(cos_1) - sqr(sin_1);
    float sin_4 = 2.0f * sin_2 * cos_2;
    float cos_4 = sqr(cos_2) - sqr(sin_2);
    angles[0] = sin_theta_o * cos_2 - cos_theta_o * sin_2;
    angles[1] = fabs(cos_theta_o * cos_2 + sin_theta_o * sin_2);
    angles[2] = sin_theta_o * cos_1 + cos_theta_o * sin_1;
    angles[3] = fabs(cos_theta_o * cos_1 - sin_theta_o * sin_1);
    angles[4] = sin_theta_o * cos_4 + cos_theta_o * sin_4;
    angles[5] = fabs(cos_theta_o * cos_4 - sin_theta_o * sin_4);
}

// The shared part of eval and sample: frame, angles, attenuation.
struct HairChiangCtx {
    float3 X, Y, Z;
    float sin_theta_o, cos_theta_o, phi_o, gamma_o, gamma_t;
    float3 Ap[4];
    float Ap_energy[4];
    float angles[6];
};

K_INLINE HairChiangCtx hair_chiang_ctx(const K_GLOBAL float* lut, Closure c, float3 wi)
{
    HairChiangCtx k;
    k.Y = c.N;
    k.X = c.T;
    k.Z = hair_safe_normalize(cross(k.X, k.Y));
    float3 lo = make_float3(dot(wi, k.X), dot(wi, k.Y), dot(wi, k.Z));
    k.sin_theta_o = lo.x;
    k.cos_theta_o = hair_cos_from_sin(k.sin_theta_o);
    k.phi_o = atan2(lo.z, lo.y);
    float eta = c.ior;
    float sin_theta_t = k.sin_theta_o / eta;
    float cos_theta_t = hair_cos_from_sin(sin_theta_t);
    float sin_gamma_o = c.b.y;
    float cos_gamma_o = hair_cos_from_sin(sin_gamma_o);
    k.gamma_o = hair_safe_asin(sin_gamma_o);
    float sin_gamma_t = sin_gamma_o * k.cos_theta_o / sqrt(sqr(eta) - sqr(k.sin_theta_o));
    float cos_gamma_t = hair_cos_from_sin(sin_gamma_t);
    k.gamma_t = hair_safe_asin(sin_gamma_t);
    float tl = 2.0f * cos_gamma_t / cos_theta_t;
    float3 T = make_float3(exp(-c.f0.x * tl), exp(-c.f0.y * tl), exp(-c.f0.z * tl));
    hair_attenuation(lut, hair_fresnel_dielectric_cos(k.cos_theta_o * cos_gamma_o, eta), T, k.Ap, k.Ap_energy);
    hair_alpha_angles(k.sin_theta_o, k.cos_theta_o, c.b.z, k.angles);
    return k;
}

K_INLINE float3 hair_chiang_F(Closure c, K_THREAD_REF(HairChiangCtx) k, float sin_theta_i, float cos_theta_i, float phi,
                              K_OUT(float) pdf)
{
    float3 F = zero3();
    float F_energy = 0.0f;
    for (int i = 0; i < 3; i++) {
        float Mp = hair_longitudinal(sin_theta_i, cos_theta_i, k.angles[2 * i], k.angles[2 * i + 1],
                                     i == 0 ? c.b.x : i == 1 ? 0.25f * c.alpha : 4.0f * c.alpha);
        float Np = hair_azimuthal(phi, i, c.alpha_y, k.gamma_o, k.gamma_t);
        F += k.Ap[i] * (Mp * Np);
        F_energy += k.Ap_energy[i] * Mp * Np;
    }
    float Mp = hair_longitudinal(sin_theta_i, cos_theta_i, k.sin_theta_o, k.cos_theta_o, 4.0f * c.alpha);
    F += k.Ap[3] * (Mp * K_HAIR_1_2PI);
    F_energy += k.Ap_energy[3] * Mp * K_HAIR_1_2PI;
    pdf = F_energy;
    return F;
}

K_INLINE float3 hair_chiang_eval(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    HairChiangCtx k = hair_chiang_ctx(lut, c, wi);
    float3 li = make_float3(dot(wo, k.X), dot(wo, k.Y), dot(wo, k.Z));
    float sin_theta_i = li.x;
    float cos_theta_i = hair_cos_from_sin(sin_theta_i);
    float phi = atan2(li.z, li.y) - k.phi_o;
    return hair_chiang_F(c, k, sin_theta_i, cos_theta_i, phi, pdf);
}

// `transmit`: Cycles' label (the R lobe reflects, the others transmit).
K_INLINE bool hair_chiang_sample(const K_GLOBAL float* lut, Closure c, float3 wi, float u1, float u2, float u3,
                                 K_OUT(float3) eval, K_OUT(float3) wo, K_OUT(float) pdf, K_OUT(bool) transmit)
{
    HairChiangCtx k = hair_chiang_ctx(lut, c, wi);
    float rz = u3;
    int p = 0;
    for (; p < 3; p++) {
        if (rz < k.Ap_energy[p])
            break;
        rz -= k.Ap_energy[p];
    }
    rz /= k.Ap_energy[p];
    float v = c.alpha;
    if (p == 1)
        v *= 0.25f;
    if (p >= 2)
        v *= 4.0f;
    float sin_o = k.sin_theta_o, cos_o = k.cos_theta_o;
    if (p < 3) {
        sin_o = k.angles[2 * p];
        cos_o = k.angles[2 * p + 1];
    }
    rz = max(rz, 1e-5f);
    float fac = 1.0f + v * log(rz + (1.0f - rz) * exp(-2.0f / v));
    float sin_theta_i = -fac * sin_o + hair_cos_from_sin(fac) * cos(2.0f * K_PI * u2) * cos_o;
    float cos_theta_i = hair_cos_from_sin(sin_theta_i);
    float phi = p < 3 ? hair_delta_phi(p, k.gamma_o, k.gamma_t) + hair_sample_trimmed_logistic(u1, c.alpha_y)
                      : 2.0f * K_PI * u1;
    float phi_i = k.phi_o + phi;
    eval = hair_chiang_F(c, k, sin_theta_i, cos_theta_i, phi, pdf);
    // spherical_cos_to_direction(sin_theta_i, phi_i) in the (Y, Z, X) frame.
    wo = k.Y * (cos_theta_i * cos(phi_i)) + k.Z * (cos_theta_i * sin(phi_i)) + k.X * sin_theta_i;
    transmit = p != 0;
    return true;
}

// Cycles' bsdf_hair_chiang_albedo, for the closure's sample weight.
K_INLINE float3 hair_chiang_albedo(Closure c, float3 wi)
{
    float cos_theta_o = hair_cos_from_sin(dot(wi, c.T));
    float cos_gamma_o = hair_cos_from_sin(c.b.y);
    float f = hair_fresnel_dielectric_cos(cos_theta_o * cos_gamma_o, c.ior);
    float x = c.alpha_y;
    float scale = (((((0.245f * x) + 5.574f) * x - 10.73f) * x + 2.532f) * x - 0.215f) * x + 5.969f;
    return make_float3(exp(-sqrt(c.f0.x) * scale), exp(-sqrt(c.f0.y) * scale), exp(-sqrt(c.f0.z) * scale)) +
           make_float3(f, f, f);
}

// ---------------------------------------------------------------- Huang hair
// Cycles' Principled Hair, Huang model (Huang, Hullin, Hanika 2022, "A
// Microfacet-based Hair Scattering Model"; bsdf_principled_hair_huang.h).
// Closure fields: N = the frame's X, T = Y (the curve tangent), Z = X x Y;
// f0 = sigma; b = (R, TT, TRT) lobe factors; trans_tint = wi in the local
// frame; alpha = alpha_y = roughness; ior = eta; energy_scale = aspect ratio
// (minor / major axis, <= 1); film_thickness = h; film_ior = the projected
// radius; refl_tint = the pixel coverage; dist = the tilt's bits; fresnel =
// the closure's LCG seed (Cycles' sd->lcg_state, which this model draws
// its extra numbers from, in sampling and in evaluation).

K_INLINE uint huang_hash(uint x) // PCG output hash, to seed the LCG streams
{
    uint s = x * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
K_INLINE float huang_lcg(K_OUT(uint) rng)
{
    rng = 1103515245u * rng + 12345u;
    return float(rng) * (1.0f / 4294967295.0f);
}
K_INLINE float huang_tilt(Closure c) { return K_INT_AS_FLOAT(int(c.dist)); }
K_INLINE float3 huang_Z(Closure c) { return cross(c.N, c.T); }
K_INLINE float3 huang_to_local(float3 v, float3 X, float3 Y, float3 Z) { return make_float3(dot(v, X), dot(v, Y), dot(v, Z)); }
K_INLINE float3 huang_to_global(float3 v, float3 X, float3 Y, float3 Z) { return X * v.x + Y * v.y + Z * v.z; }
K_INLINE float3 huang_exp3(float3 v) { return make_float3(exp(v.x), exp(v.y), exp(v.z)); }
K_INLINE bool huang_finite3(float3 v) { return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }
// Cycles' make_orthonormals (util/math_float3.h).
K_INLINE void huang_orthonormals(float3 N, K_OUT(float3) a, K_OUT(float3) b)
{
    if (N.x != N.y || N.x != N.z)
        a = make_float3(N.z - N.y, N.x - N.z, N.y - N.x);
    else
        a = make_float3(N.z - N.y, N.x + N.z, -N.y - N.x);
    a = normalize(a);
    b = cross(N, a);
}

K_INLINE float huang_sin_theta(float3 w) { return w.y; }
K_INLINE float huang_cos_theta(float3 w) { return sqrt(max(sqr(w.x) + sqr(w.z), 0.0f)); }
K_INLINE float huang_tan_theta(float3 w) { return huang_sin_theta(w) / huang_cos_theta(w); }
K_INLINE float2 huang_sincos_phi(float3 w)
{
    float c = huang_cos_theta(w);
    return make_float2(w.x / c, w.z / c);
}
K_INLINE float huang_dir_phi(float3 w) { return atan2(w.x, w.z); }
K_INLINE float huang_to_phi(float gamma, float b) { return b == 1.0f ? gamma : atan2(b * sin(gamma), cos(gamma)); }
K_INLINE float huang_to_gamma(float phi, float b) { return b == 1.0f ? phi : atan2(sin(phi), b * cos(phi)); }
K_INLINE float huang_phi_to_h(float phi, float b, float3 wi)
{
    if (b == 1.0f)
        return -sin(phi);
    float g = huang_to_gamma(phi, b);
    float2 sc = huang_sincos_phi(wi);
    return -sc.y * sin(g) + b * sc.x * cos(g);
}
K_INLINE float huang_h_to_gamma(float h_div_r, float b, float3 wi)
{
    return b == 1.0f ? -asin(h_div_r) : atan2(wi.z, -b * wi.x) - acos(-h_div_r);
}
K_INLINE float huang_safe_divide(float a, float b) { return b != 0.0f ? a / b : 0.0f; }
K_INLINE float huang_d_gamma_d_h(float2 sc_phi_i, float gamma, float b)
{
    if (b == 1.0f)
        return huang_safe_divide(1.0f, cos(gamma));
    return huang_safe_divide(1.0f, sc_phi_i.y * cos(gamma) + b * sc_phi_i.x * sin(gamma));
}
K_INLINE float2 huang_to_point(float gamma, float b) { return make_float2(sin(gamma), b * cos(gamma)); }
K_INLINE float3 huang_sphg_dir(float theta, float gamma, float b)
{
    float st = sin(theta), ct = cos(theta), sg = sin(gamma), cg = cos(gamma);
    float sp, cp;
    if (b == 1.0f || fabs(cg) < 1e-6f) {
        sp = sg;
        cp = cg;
    } else {
        float tan_phi = b * (sg / cg);
        cp = (cg > 0.0f ? 1.0f : cg < 0.0f ? -1.0f : 0.0f) / sqrt(sqr(tan_phi) + 1.0f);
        sp = cp * tan_phi;
    }
    return make_float3(sp * ct, st, cp * ct);
}
K_INLINE float huang_arc_length(float e2, float gamma) { return e2 == 0.0f ? 1.0f : sqrt(1.0f - e2 * sqr(sin(gamma))); }
K_INLINE float3 huang_refract(float3 incident, float3 normal, float cos_t, float inv_eta)
{
    return normal * (inv_eta * dot(normal, incident) + cos_t) - incident * inv_eta;
}
// Cycles' reflect(incident, normal) = incident - 2 dot(incident, normal) normal.
K_INLINE float3 huang_reflect_c(float3 i, float3 n) { return i - n * (2.0f * dot(i, n)); }

// The setup (bsdf_hair_huang_setup). ribbon_v: the ribbon's v; Nn: the
// surface's shading normal; curve_N: the curve normal for elliptical
// cross-sections (zero without one). Returns false where the hit lies
// outside the projected radius: Cycles makes that a transparent closure.
K_INLINE bool hair_huang_setup(K_OUT(Closure) c, float3 dPdu, float3 wi, float3 Nn, bool curve, bool ribbon,
                               float ribbon_v, float3 curve_N, float roughness, float tilt, float eta, float aspect,
                               float3 sigma, float3 lobes, float pixel_coverage, uint seed)
{
    c.alpha = c.alpha_y = kclamp(roughness, 0.001f, 1.0f);
    tilt = -tilt;
    float3 Y = hair_safe_normalize(dPdu);
    float3 X = hair_safe_normalize(cross(dPdu, wi));
    float h = ribbon ? -ribbon_v : -dot(X, Nn);
    float3 N = curve_N;
    if (aspect != 1.0f && curve) {
        N = hair_safe_normalize(cross(dPdu, hair_safe_normalize(cross(N, dPdu))));
        if (aspect > 1.0f) {
            aspect = 1.0f / aspect;
            float3 minor = hair_safe_normalize(cross(dPdu, N));
            N = hair_safe_normalize(cross(minor, dPdu));
        }
    } else
        N = X;
    float3 Z;
    if (is_zero3(N) || !huang_finite3(N))
        huang_orthonormals(Y, Z, N);
    else
        Z = hair_safe_normalize(cross(N, dPdu));
    float3 I = huang_to_local(wi, N, Y, Z);
    float e2 = 1.0f - sqr(aspect);
    float radius = e2 == 0.0f ? 1.0f : sqrt(1.0f - e2 * sqr(I.x) / (sqr(I.x) + sqr(I.z)));
    c.N = N;
    c.T = Y;
    c.trans_tint = I;
    c.f0 = sigma;
    c.b = make_float3(max(lobes.x, 0.0f), max(lobes.y, 0.0f), max(lobes.z, 0.0f));
    c.ior = eta;
    c.energy_scale = aspect;
    c.film_thickness = h;
    c.film_ior = radius;
    c.refl_tint = pixel_coverage;
    c.dist = uint(K_FLOAT_AS_INT(tilt));
    c.fresnel = seed;
    return fabs(h) < radius;
}

// Albedo correction, as glass (bsdf_hair_huang_energy_scale). `rough` is
// sqrt(roughness); this table's y is mu (Cycles 5.2's layout, lut.h).
K_INLINE float huang_energy_scale(const K_GLOBAL float* lut, float mu, float rough, float ior)
{
    int ofs = ior < 1.0f ? K_LUT_GLASS_INV_E : K_LUT_GLASS_E;
    float z = sqrt(fabs((ior - 1.0f) / (ior + 1.0f)));
    return 1.0f / lut_read_3d(lut, rough, mu, z, ofs, 16, 16, 16);
}

K_INLINE float3 huang_sample_wh(float roughness, float3 wi, float3 wm, float u1, float u2)
{
    float3 s, t;
    huang_orthonormals(wm, s, t);
    float3 wi_wm = huang_to_local(wi, s, t, wm);
    float3 wh_wm = ggx_sample_vndf(wi_wm, roughness, roughness, u1, u2);
    return huang_to_global(wh_wm, s, t, wm);
}
K_INLINE bool huang_visible(float3 v, float3 m, float3 h) { return dot(v, h) > 0.0f && dot(v, m) > 0.0f; }
K_INLINE bool huang_visible2(float3 wi, float3 wo, float3 m, float3 h) { return huang_visible(wi, m, h) && huang_visible(wo, m, h); }
K_INLINE float huang_G(float a2, float ci, float co) { return 1.0f / (1.0f + ggx_lambda(a2, ci) + ggx_lambda(a2, co)); }
K_INLINE float huang_Go(float a2, float ci, float co)
{
    float li = ggx_lambda(a2, ci), lo = ggx_lambda(a2, co);
    return (1.0f + li) / (1.0f + li + lo);
}

K_INLINE float3 huang_eval_r(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo, float hmin, float hmax)
{
    if (c.b.x <= 0.0f)
        return zero3();
    float b = c.energy_scale, e2 = 1.0f - sqr(b), tilt = huang_tilt(c);
    float3 wh = normalize(wi + wo);
    float roughness = c.alpha, r2 = sqr(roughness);
    float2 scp = huang_sincos_phi(wi);
    float res = roughness * 0.7f;
    float h_range = hmax - hmin;
    int intervals = 2 * int(ceil(h_range / res * 0.5f));
    res = h_range / float(intervals);
    float integral = 0.0f;
    for (int i = 0; i <= intervals; i++) {
        float h = hmin + float(i) * res;
        float gamma_m = huang_h_to_gamma(h, b, wi);
        float3 wm = huang_sphg_dir(tilt, gamma_m, b);
        if (huang_visible2(wi, wo, make_float3(wm.x, 0.0f, wm.z), wh)) {
            float jac = huang_d_gamma_d_h(scp, gamma_m, b);
            float weight = ((i == 0 || i == intervals) ? 0.5f : float(i % 2 + 1)) * jac;
            float cos_mi = dot(wm, wi);
            float G = huang_G(r2, cos_mi, dot(wm, wo));
            integral += weight * ggx_D(r2, dot(wm, wh)) * G * huang_arc_length(e2, gamma_m) *
                        huang_energy_scale(lut, cos_mi, sqrt(roughness), c.ior);
        }
    }
    integral *= 2.0f / 3.0f * res;
    float F = hair_fresnel_dielectric_cos(dot(wi, wh), c.ior);
    float v = c.b.x * 0.25f * F * integral;
    return make_float3(v, v, v);
}

K_INLINE float3 huang_eval_trrt(float T, float R, float3 A)
{
    float T_avg = max(1.0f - R, 1e-5f);
    float3 TRRT_avg = A * A * A * (T * sqr(R) * T_avg);
    return TRRT_avg / (one3() - A * (1.0f - T_avg));
}

K_INLINE float3 huang_eval_residual(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo, float hmin, float hmax,
                                    K_OUT(uint) rng)
{
    if (c.b.y <= 0.0f && c.b.z <= 0.0f)
        return zero3();
    float b = c.energy_scale, e2 = 1.0f - sqr(b), tilt = huang_tilt(c);
    float3 mu_a = c.f0;
    float eta = c.ior, inv_eta = 1.0f / eta;
    float roughness = c.alpha, r2 = sqr(roughness), sqrt_r = sqrt(roughness);
    float2 scp = huang_sincos_phi(wi);
    float res = roughness * 0.8f;
    float h_range = hmax - hmin;
    int intervals = 2 * int(ceil(h_range / res * 0.5f));
    res = h_range / float(intervals);
    float3 S_tt = zero3(), S_trt = zero3(), S_trrt = zero3();
    for (int i = 0; i <= intervals; i++) {
        float h = hmin + float(i) * res;
        float gamma_mi = huang_h_to_gamma(h, b, wi);
        float3 wmi = huang_sphg_dir(tilt, gamma_mi, b);
        float3 wmi_ = huang_sphg_dir(0.0f, gamma_mi, b);
        float s1x = huang_lcg(rng), s1y = huang_lcg(rng);
        float3 wh1 = huang_sample_wh(roughness, wi, wmi, s1x, s1y);
        float cos_hi1 = dot(wi, wh1);
        if (!(cos_hi1 > 0.0f))
            continue;
        float cos_mi1 = dot(wi, wmi);
        float cos_theta_t1 = 0.0f;
        float T1 = 1.0f - fresnel_dielectric(cos_hi1, eta, cos_theta_t1);
        float scale1 = huang_energy_scale(lut, cos_mi1, sqrt_r, eta);
        float3 wt = huang_refract(wi, wh1, cos_theta_t1, inv_eta);
        float phi_t = huang_dir_phi(wt);
        float gamma_mt = 2.0f * huang_to_phi(phi_t, b) - gamma_mi;
        float3 wmt = huang_sphg_dir(-tilt, gamma_mt, b);
        float3 wmt_ = huang_sphg_dir(0.0f, gamma_mt, b);
        float cos_mo1 = dot(-wt, wmi);
        float cos_mi2 = dot(-wt, wmt);
        float G1o = huang_Go(r2, cos_mi1, cos_mo1);
        if (!huang_visible2(wi, -wt, wmi, wh1) || !huang_visible2(wi, -wt, wmi_, wh1))
            continue;
        float jac = huang_d_gamma_d_h(scp, gamma_mi, b);
        float weight = ((i == 0 || i == intervals) ? 0.5f : float(i % 2 + 1)) * jac;
        float path_t = b == 1.0f ? 2.0f * cos(gamma_mi - phi_t)
                                 : -length(huang_to_point(gamma_mi, b) - huang_to_point(gamma_mt + K_PI, b));
        float3 A_t = huang_exp3(mu_a * (path_t / huang_cos_theta(wt)));
        float scale2 = huang_energy_scale(lut, cos_mi2, sqrt_r, inv_eta);
        // TT
        if (c.b.y > 0.0f && dot(wo, wt) >= inv_eta - 1e-5f) {
            float3 wh2 = -wt + wo * inv_eta;
            float rcp = 1.0f / length(wh2);
            wh2 = wh2 * rcp;
            float cos_mh2 = dot(wmt, wh2);
            if (cos_mh2 >= 0.0f) {
                float cos_hi2 = dot(-wt, wh2), cos_ho2 = dot(-wo, wh2), cos_mo2 = dot(-wo, wmt);
                float T2 = (1.0f - hair_fresnel_dielectric_cos(cos_hi2, inv_eta)) * scale2;
                float D2 = ggx_D(r2, cos_mh2);
                float G2 = huang_G(r2, cos_mi2, cos_mo2);
                float3 result = A_t * (weight * T1 * scale1 * T2 * D2 * G1o * G2 / cos_mo1 * cos_mi1 * cos_hi2 *
                                       cos_ho2 * sqr(rcp));
                if (huang_finite3(result))
                    S_tt += result * (c.b.y * huang_arc_length(e2, gamma_mt));
            }
        }
        // TRT and beyond
        if (c.b.z > 0.0f) {
            float s2x = huang_lcg(rng), s2y = huang_lcg(rng);
            float3 wh2 = huang_sample_wh(roughness, -wt, wmt, s2x, s2y);
            float cos_hi2 = dot(-wt, wh2);
            if (!(cos_hi2 > 0.0f))
                continue;
            float R2 = hair_fresnel_dielectric_cos(cos_hi2, inv_eta);
            float3 wtr = -huang_reflect_c(wt, wh2);
            if (dot(-wtr, wo) < inv_eta - 1e-5f) {
                S_trrt += huang_eval_trrt(T1, R2, A_t) * weight;
                continue;
            }
            if (!huang_visible2(-wt, -wtr, wmt, wh2) || !huang_visible2(-wt, -wtr, wmt_, wh2))
                continue;
            float phi_tr = huang_dir_phi(wtr);
            float gamma_mtr = gamma_mi - 2.0f * (huang_to_phi(phi_t, b) - huang_to_phi(phi_tr, b)) + K_PI;
            float3 wmtr = huang_sphg_dir(-tilt, gamma_mtr, b);
            float3 wmtr_ = huang_sphg_dir(0.0f, gamma_mtr, b);
            float3 wh3 = wtr + wo * inv_eta;
            float rcp3 = 1.0f / length(wh3);
            wh3 = wh3 * rcp3;
            float cos_mh3 = dot(wmtr, wh3);
            if (cos_mh3 < 0.0f || !huang_visible2(wtr, -wo, wmtr, wh3) || !huang_visible2(wtr, -wo, wmtr_, wh3)) {
                S_trrt += huang_eval_trrt(T1, R2, A_t) * weight;
                continue;
            }
            float cos_hi3 = dot(wh3, wtr), cos_ho3 = dot(wh3, -wo), cos_mi3 = dot(wmtr, wtr);
            float T3 = (1.0f - hair_fresnel_dielectric_cos(cos_hi3, inv_eta)) *
                       huang_energy_scale(lut, cos_mi3, sqrt_r, inv_eta);
            float D3 = ggx_D(r2, cos_mh3);
            float path_tr = b == 1.0f ? 2.0f * fabs(cos(phi_tr - gamma_mt))
                                      : length(huang_to_point(gamma_mtr, b) - huang_to_point(gamma_mt, b));
            float3 A_tr = huang_exp3(mu_a * (-path_tr / huang_cos_theta(wtr)));
            float cos_mo2 = dot(wmt, -wtr);
            float G2o = huang_Go(r2, cos_mi2, cos_mo2);
            float G3 = huang_G(r2, cos_mi3, dot(wmtr, -wo));
            float3 result = A_t * A_tr *
                            (weight * T1 * scale1 * R2 * scale2 * T3 * D3 * G1o * G2o * G3 / (cos_mo1 * cos_mo2) *
                             cos_mi1 * cos_mi2 * cos_hi3 * cos_ho3 * sqr(rcp3));
            if (huang_finite3(result))
                S_trt += result * (c.b.z * huang_arc_length(e2, gamma_mtr));
            S_trrt += huang_eval_trrt(T1, R2, A_t) * weight;
        }
    }
    float M = hair_longitudinal(huang_sin_theta(wi), huang_cos_theta(wi), huang_sin_theta(wo), huang_cos_theta(wo),
                                4.0f * roughness);
    float N = K_HAIR_1_2PI;
    float simpson = 2.0f / 3.0f * res;
    return ((S_tt + S_trt) * sqr(inv_eta) + S_trrt * (M * N * (2.0f / K_PI))) * simpson;
}

// The LCG for one evaluation: Cycles advances sd->lcg_state through every
// call; here each direction gets its own stream from the closure's seed.
K_INLINE uint huang_eval_rng(Closure c, float3 wo)
{
    return huang_hash(c.fresnel ^ huang_hash(uint(K_FLOAT_AS_INT(wo.x)) ^ huang_hash(uint(K_FLOAT_AS_INT(wo.y)) +
                                                                                 uint(K_FLOAT_AS_INT(wo.z)))));
}

K_INLINE float3 hair_huang_eval(const K_GLOBAL float* lut, Closure c, float3 wo_g, K_OUT(float) pdf)
{
    float3 Z = huang_Z(c);
    float3 I = c.trans_tint;
    float3 O = huang_to_local(wo_g, c.N, c.T, Z);
    pdf = 1.0f;
    float tilt = huang_tilt(c);
    float tan_tilt = tan(tilt);
    if (tan_tilt * huang_tan_theta(O) < -1.0f)
        return zero3();
    float half_span = acos(max(-tan_tilt * huang_tan_theta(I), 0.0f));
    if (isnan(half_span))
        return zero3();
    float r = c.film_ior, b = c.energy_scale;
    float phi_i = b == 1.0f ? 0.0f : huang_dir_phi(I);
    float hmin = huang_phi_to_h(phi_i + half_span, b, I), hmax = huang_phi_to_h(phi_i - half_span, b, I);
    float dh = 2.0f;
    if (r > c.refl_tint) { // near field
        float hp = c.refl_tint;
        float nmin = max(-r, c.film_thickness - hp), nmax = min(r, c.film_thickness + hp);
        dh = (nmax - nmin) / r;
        hmin = max(hmin, nmin);
        hmax = min(hmax, nmax);
    }
    hmin /= r;
    hmax /= r;
    hmin = max(hmin, -0.999f);
    hmax = min(hmax, 0.999f);
    if (!(hmin < hmax))
        return zero3();
    float projected_area = huang_cos_theta(I) * dh;
    uint rng = huang_eval_rng(c, wo_g);
    return (huang_eval_r(lut, c, I, O, hmin, hmax) + huang_eval_residual(lut, c, I, O, hmin, hmax, rng)) /
           projected_area;
}

// bsdf_hair_huang_sample: u0 picks the lobe, u1 the offset h (far field),
// u2 the first microfacet; the rest come from the closure's LCG.
K_INLINE bool hair_huang_sample(const K_GLOBAL float* lut, Closure c, float u0, float u1, float u2, uint stream,
                                K_OUT(float3) eval, K_OUT(float3) wo_g, K_OUT(float) pdf)
{
    uint rng = huang_hash(c.fresnel ^ huang_hash(stream ^ 0x9e3779b9u));
    float roughness = c.alpha;
    float sample_lobe = u0;
    float s1x = u2, s1y = huang_lcg(rng);
    float s2x = huang_lcg(rng), s2y = huang_lcg(rng);
    float s3x = huang_lcg(rng), s3y = huang_lcg(rng);
    float3 wi = c.trans_tint;
    float b = c.energy_scale, tilt = huang_tilt(c);
    float h_div_r = c.film_ior > c.refl_tint ? c.film_thickness / c.film_ior : (u1 * 2.0f - 1.0f);
    float gamma_mi = huang_h_to_gamma(h_div_r, b, wi);
    float3 wmi_ = huang_sphg_dir(0.0f, gamma_mi, b);
    float st = sin(tilt), ct = cos(tilt);
    float3 wmi = make_float3(wmi_.x * ct, st, wmi_.z * ct);
    float cos_mi1 = dot(wmi, wi);
    pdf = 0.0f;
    if (cos_mi1 < 0.0f || dot(wmi_, wi) < 0.0f)
        return false;
    float r2 = sqr(roughness), sqrt_r = sqrt(roughness);
    float3 wh1 = huang_sample_wh(roughness, wi, wmi, s1x, s1y);
    float3 wr = -huang_reflect_c(wi, wh1);
    if (!huang_visible(wi, wmi_, wh1))
        return false;
    float cos_theta_t1 = 0.0f;
    float R1 = fresnel_dielectric(dot(wi, wh1), c.ior, cos_theta_t1);
    float scale1 = huang_energy_scale(lut, cos_mi1, sqrt_r, c.ior);
    float R = c.b.x * R1 * scale1 * (huang_visible(wr, wmi_, wh1) ? 1.0f : 0.0f) * huang_Go(r2, cos_mi1, dot(wmi, wr));
    float inv_eta = 1.0f / c.ior;
    float3 wt = huang_refract(wi, wh1, cos_theta_t1, inv_eta);
    float phi_t = huang_dir_phi(wt);
    float gamma_mt = 2.0f * huang_to_phi(phi_t, b) - gamma_mi;
    float3 wmt = huang_sphg_dir(-tilt, gamma_mt, b);
    float3 wmt_ = huang_sphg_dir(0.0f, gamma_mt, b);
    float3 wh2 = huang_sample_wh(roughness, -wt, wmt, s2x, s2y);
    float3 wtr = -huang_reflect_c(wt, wh2);
    float3 wtt = zero3(), wtrt = zero3(), wtrrt = zero3();
    float3 TT = zero3(), TRT = zero3(), TRRT = zero3();
    float cos_mi2 = dot(-wt, wmt);
    if (cos_mi2 > 0.0f && huang_visible(-wt, wmi_, wh1) && huang_visible(-wt, wmt_, wh2)) {
        float3 mu_a = c.f0;
        float path_t = b == 1.0f ? 2.0f * cos(phi_t - gamma_mi)
                                 : -length(huang_to_point(gamma_mi, b) - huang_to_point(gamma_mt + K_PI, b));
        float3 A_t = huang_exp3(mu_a * (path_t / huang_cos_theta(wt)));
        float cos_theta_t2 = 0.0f;
        float R2 = fresnel_dielectric(dot(-wt, wh2), inv_eta, cos_theta_t2);
        float T1 = (1.0f - R1) * scale1 * huang_Go(r2, cos_mi1, dot(wmi, -wt));
        float T2 = 1.0f - R2;
        float scale2 = huang_energy_scale(lut, cos_mi2, sqrt_r, inv_eta);
        wtt = huang_refract(-wt, wh2, cos_theta_t2, c.ior);
        if (dot(wmt, -wtt) > 0.0f && T2 > 0.0f && huang_visible(-wtt, wmt_, wh2))
            TT = A_t * (c.b.y * T1 * T2 * scale2 * huang_Go(r2, cos_mi2, dot(wmt, -wtt)));
        float phi_tr = huang_dir_phi(wtr);
        float gamma_mtr = gamma_mi - 2.0f * (huang_to_phi(phi_t, b) - huang_to_phi(phi_tr, b)) + K_PI;
        float3 wmtr = huang_sphg_dir(-tilt, gamma_mtr, b);
        float3 wh3 = huang_sample_wh(roughness, wtr, wmtr, s3x, s3y);
        float cos_theta_t3 = 0.0f;
        float R3 = fresnel_dielectric(dot(wtr, wh3), inv_eta, cos_theta_t3);
        wtrt = huang_refract(wtr, wh3, cos_theta_t3, c.ior);
        float cos_mi3 = dot(wmtr, wtr);
        if (cos_mi3 > 0.0f) {
            float path_tr = b == 1.0f ? 2.0f * fabs(cos(phi_tr - gamma_mt))
                                      : length(huang_to_point(gamma_mt, b) - huang_to_point(gamma_mtr, b));
            float3 A_tr = huang_exp3(mu_a * (-path_tr / huang_cos_theta(wtr)));
            float3 TR = A_t * A_tr *
                        (T1 * R2 * scale2 * huang_energy_scale(lut, cos_mi3, sqrt_r, inv_eta) *
                         huang_Go(r2, cos_mi2, dot(wmt, -wtr)));
            float T3 = 1.0f - R3;
            if (T3 > 0.0f && huang_visible2(wtr, -wtrt, make_float3(wmtr.x, 0.0f, wmtr.z), wh3))
                TRT = TR * (c.b.z * T3 * huang_Go(r2, cos_mi3, dot(wmtr, -wtrt)));
            // TRRT+ (Chiang et al. 2015's sampling of the residual).
            float rand_theta = max(huang_lcg(rng), 1e-5f);
            float fac = 1.0f + 4.0f * roughness * log(rand_theta + (1.0f - rand_theta) * exp(-0.5f / roughness));
            float sin_theta_o = -fac * huang_sin_theta(wi) +
                                hair_cos_from_sin(fac) * cos(2.0f * K_PI * huang_lcg(rng)) * huang_cos_theta(wi);
            float cos_theta_o = hair_cos_from_sin(sin_theta_o);
            float phi_o = 2.0f * K_PI * huang_lcg(rng);
            wtrrt = make_float3(sin(phi_o) * cos_theta_o, sin_theta_o, cos(phi_o) * cos_theta_o);
            float3 A_avg = make_float3(sqrt(A_t.x * A_tr.x), sqrt(A_t.y * A_tr.y), sqrt(A_t.z * A_tr.z));
            float T_avg = max(0.5f * (T2 + T3), 1e-5f);
            float3 A_res = A_avg * T_avg / (one3() - A_avg * (1.0f - T_avg));
            TRRT = TR * A_res * (R3 * huang_Go(r2, cos_mi3, dot(wmtr, -huang_reflect_c(wtr, wh3))));
        }
    }
    float tt = avg3(TT), trt = avg3(TRT), trrt = avg3(TRRT);
    float total = R + tt + trt + trrt;
    if (total == 0.0f)
        return false;
    float3 O;
    sample_lobe *= total;
    if (sample_lobe < R) {
        O = wr;
        eval = make_float3(total, total, total);
    } else if (sample_lobe < R + tt) {
        O = wtt;
        eval = TT / tt * total;
    } else if (sample_lobe < R + tt + trt) {
        O = wtrt;
        eval = TRT / trt * total;
    } else {
        O = wtrrt;
        eval = TRRT / trrt * total;
    }
    wo_g = huang_to_global(O, c.N, c.T, huang_Z(c));
    pdf = 1.0f;
    return true;
}

// Filter Glossy (bsdf_hair_huang_blur).
K_INLINE void hair_huang_blur(K_OUT(Closure) c, float r) { c.alpha = c.alpha_y = max(r, c.alpha); }

// Old Hair BSDF (bsdf_hair.h): Cycles' fast_* math is approximate; these
// use the exact functions.
K_INLINE float3 hair_old_eval(Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    pdf = 0.0f;
    bool refl = c.type == K_CL_HAIR_REFLECTION;
    if (refl ? dot(c.N, wo) < 0.0f : dot(c.N, wo) >= 0.0f)
        return zero3();
    float offset = c.ior, r1 = c.alpha, r2 = c.alpha_y;
    float3 Tg = c.T;
    float Iz = dot(Tg, wi);
    float3 locy = normalize(wi - Tg * Iz);
    float theta_r = 0.5f * K_PI - hair_safe_acos(Iz);
    float wo_z = dot(Tg, wo);
    float3 wo_y = normalize(wo - Tg * wo_z);
    float theta_i = 0.5f * K_PI - hair_safe_acos(wo_z);
    float cosphi_i = dot(wo_y, locy);
    if (0.5f * K_PI - fabs(theta_i) < 0.001f || (refl && cosphi_i < 0.0f))
        return zero3();
    float costheta_i = cos(theta_i);
    float a = atan(((0.5f * K_PI + theta_r) * 0.5f - offset) / r1);
    float b = atan(((-0.5f * K_PI + theta_r) * 0.5f - offset) / r1);
    float t = (theta_i + theta_r) * 0.5f - offset;
    float theta_pdf = r1 / (2.0f * (t * t + r1 * r1) * (a - b) * costheta_i);
    float phi_pdf;
    if (refl) {
        float phi_i = hair_safe_acos(cosphi_i) / r2;
        phi_i = fabs(phi_i) < K_PI ? phi_i : K_PI;
        phi_pdf = cos(phi_i * 0.5f) * 0.25f / r2;
    } else {
        float c_TT = 2.0f * atan(0.5f * K_PI / r2);
        float q = K_PI - fabs(hair_safe_acos(cosphi_i));
        phi_pdf = r2 / (c_TT * (q * q + r2 * r2));
    }
    pdf = phi_pdf * theta_pdf;
    return make_float3(pdf, pdf, pdf);
}

K_INLINE bool hair_old_sample(Closure c, float3 wi, float u1, float u2, K_OUT(float3) eval, K_OUT(float3) wo,
                              K_OUT(float) pdf)
{
    bool refl = c.type == K_CL_HAIR_REFLECTION;
    float offset = c.ior, r1 = c.alpha, r2 = c.alpha_y;
    float3 Tg = c.T;
    float Iz = dot(Tg, wi);
    float3 locy = normalize(wi - Tg * Iz);
    float3 locx = cross(locy, Tg);
    float theta_r = 0.5f * K_PI - hair_safe_acos(Iz);
    float a = atan(((0.5f * K_PI + theta_r) * 0.5f - offset) / r1);
    float b = atan(((-0.5f * K_PI + theta_r) * 0.5f - offset) / r1);
    float t = r1 * tan(u1 * (a - b) + b);
    float theta_i = 2.0f * (t + offset) - theta_r;
    float costheta_i = cos(theta_i), sintheta_i = sin(theta_i);
    float phi, phi_pdf;
    if (refl) {
        phi = 2.0f * hair_safe_asin(1.0f - 2.0f * u2) * r2;
        phi_pdf = cos(phi * 0.5f) * 0.25f / r2;
    } else {
        float c_TT = 2.0f * atan(0.5f * K_PI / r2);
        float q = r2 * tan(c_TT * (u2 - 0.5f));
        phi = q + K_PI;
        phi_pdf = r2 / (c_TT * (q * q + r2 * r2));
    }
    float theta_pdf = r1 / (2.0f * (t * t + r1 * r1) * (a - b) * costheta_i);
    wo = locy * (cos(phi) * costheta_i) - locx * (sin(phi) * costheta_i) + Tg * sintheta_i;
    pdf = fabs(phi_pdf * theta_pdf);
    if (0.5f * K_PI - fabs(theta_i) < 0.001f)
        pdf = 0.0f;
    eval = make_float3(pdf, pdf, pdf);
    return true;
}

K_INLINE float3 closure_extra_eval(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    pdf = 0.0f;
    float v = 0.0f;
    if (K_HAS2(K_FEAT2_HAIR) && c.type >= K_CL_HAIR_CHIANG)
        return c.type == K_CL_HAIR_CHIANG  ? hair_chiang_eval(lut, c, wi, wo, pdf)
               : c.type == K_CL_HAIR_HUANG ? hair_huang_eval(lut, c, wo, pdf)
                                           : hair_old_eval(c, wi, wo, pdf);
    if (c.type == K_CL_TRANSPARENT_PASS)
        return zero3();
    if (c.type == K_CL_THIN_GLASS_T) {
        Closure g = c;
        g.type = K_CL_GGX;
        return microfacet_eval(lut, g, reflect3(wi, c.N), wo, pdf);
    }
    if (c.type == K_CL_TRANSLUCENT) {
        v = max(-dot(c.N, wo), 0.0f) * K_INV_PI;
        pdf = v;
    } else if (c.type == K_CL_OREN_NAYAR || c.type == K_CL_ROUGH_TRANSLUCENT) {
        float3 w = c.type == K_CL_ROUGH_TRANSLUCENT ? reflect3(wi, c.N) : wi;
        float cosNO = dot(c.N, wo);
        if (!(cosNO > 0.0f))
            return zero3();
        pdf = cosNO * K_INV_PI;
        return oren_nayar_intensity(c, w, wo);
    } else if (c.type == K_CL_DIFFUSE_TOON || c.type == K_CL_GLOSSY_TOON) {
        float cosNO = dot(c.N, wo), cosRO;
        if (c.type == K_CL_DIFFUSE_TOON) {
            if (!(cosNO >= 0.0f))
                return zero3();
            cosRO = cosNO;
        } else {
            float cosNI = dot(c.N, wi);
            if (!(cosNI > 0.0f && cosNO > 0.0f))
                return zero3();
            cosRO = dot(c.N * (2.0f * cosNI) - wi, wo);
        }
        float angle = acos(kclamp(max(cosRO, 0.0f), -1.0f, 1.0f));
        float sample_angle = min(c.alpha + c.alpha_y, 0.5f * K_PI);
        if (!(angle < sample_angle))
            return zero3();
        pdf = (0.5f * K_INV_PI) / one_minus_cos(sample_angle);
        v = pdf * toon_intensity(c.alpha, c.alpha_y, angle);
    } else if (c.type == K_CL_VELVET) {
        float cosNI = dot(c.N, wi), cosNO = dot(c.N, wo);
        if (!(cosNI > 0.0f && cosNO > 0.0f))
            return zero3();
        v = velvet_value(c.alpha, c.N, wi, wo, cosNI, cosNO);
        if (v < 0.0f)
            return zero3();
        pdf = 0.5f * K_INV_PI;
    } else if (c.type == K_CL_ASHIKHMIN_SHIRLEY) {
        v = ashikhmin_shirley_eval(c, wi, wo, pdf);
    }
    return make_float3(v, v, v);
}

// Samples the closures above; false when no valid direction.
K_INLINE bool closure_extra_sample(const K_GLOBAL float* lut, Closure c, float3 Ng, float3 wi, float u1, float u2,
                                   float u3, K_OUT(float3) eval, K_OUT(float3) wo, K_OUT(float) pdf,
                                   K_OUT(bool) singular)
{
    singular = false;
    float v = 0.0f;
    if (c.type == K_CL_TRANSPARENT_PASS) {
        wo = -wi;
        pdf = 1e6f;
        eval = make_float3(1e6f, 1e6f, 1e6f);
        singular = true;
        return true;
    }
    if (c.type == K_CL_THIN_GLASS_T) {
        if (roughness_is_almost_specular(c.alpha, c.alpha_y)) {
            wo = -wi;
            pdf = 1e6f;
            eval = make_float3(1e6f, 1e6f, 1e6f);
            singular = true;
            return true;
        }
        Closure g = c;
        g.type = K_CL_GGX;
        return microfacet_sample(lut, g, -Ng, reflect3(wi, c.N), u1, u2, u3, eval, wo, pdf, singular);
    }
    if (c.type == K_CL_TRANSLUCENT) {
        wo = sample_cos_hemisphere(-c.N, u1, u2, pdf);
        if (!(dot(Ng, wo) < 0.0f))
            return false;
        v = pdf;
    } else if (c.type == K_CL_OREN_NAYAR || c.type == K_CL_ROUGH_TRANSLUCENT) {
        bool rt = c.type == K_CL_ROUGH_TRANSLUCENT;
        wo = sample_cos_hemisphere(c.N, u1, u2, pdf);
        if (!(dot(rt ? -Ng : Ng, wo) > 0.0f))
            return false;
        eval = oren_nayar_intensity(c, rt ? reflect3(wi, c.N) : wi, wo);
        return true;
    } else if (c.type == K_CL_DIFFUSE_TOON || c.type == K_CL_GLOSSY_TOON) {
        float3 axis = c.N;
        if (c.type == K_CL_GLOSSY_TOON) {
            float cosNI = dot(c.N, wi);
            if (!(cosNI > 0.0f))
                return false;
            axis = c.N * (2.0f * cosNI) - wi;
        }
        float sample_angle = min(c.alpha + c.alpha_y, 0.5f * K_PI);
        float cos_t;
        wo = sample_uniform_cone(axis, one_minus_cos(sample_angle), u1, u2, cos_t, pdf);
        if (!(dot(Ng, wo) > 0.0f) || (c.type == K_CL_GLOSSY_TOON && !(dot(c.N, wo) > 0.0f)))
            return false;
        v = pdf * toon_intensity(c.alpha, c.alpha_y, acos(kclamp(cos_t, -1.0f, 1.0f)));
    } else if (c.type == K_CL_VELVET) {
        // Uniform hemisphere (Cycles' sample_uniform_hemisphere).
        float2 d = sample_disk(u1, u2);
        float z = 1.0f - dot(d, d);
        d = d * sqrt(max(z + 1.0f, 0.0f));
        float3 X, Y;
        make_basis(c.N, X, Y);
        wo = X * d.x + Y * d.y + c.N * z;
        pdf = 0.5f * K_INV_PI;
        if (!(dot(Ng, wo) > 0.0f))
            return false;
        float cosNI = dot(c.N, wi), cosNO = dot(c.N, wo);
        if (!(cosNI > 1e-5f))
            return false;
        v = velvet_value(c.alpha, c.N, wi, wo, cosNI, cosNO);
        if (v < 0.0f)
            return false;
    } else if (c.type == K_CL_ASHIKHMIN_SHIRLEY) {
        float3 N = c.N;
        if (!(dot(N, wi) > 0.0f))
            return false;
        float n_x = as_exponent(c.alpha), n_y = as_exponent(c.alpha_y);
        float3 X, Y;
        if (n_x == n_y)
            make_basis(N, X, Y);
        else
            make_basis_tangent(N, c.T, X, Y);
        float phi, cos_theta;
        if (n_x == n_y) {
            phi = 2.0f * K_PI * u1;
            cos_theta = pow(u2, 1.0f / (n_x + 1.0f));
        } else if (u1 < 0.25f) {
            as_first_quadrant(n_x, n_y, 4.0f * u1, u2, phi, cos_theta);
        } else if (u1 < 0.5f) {
            as_first_quadrant(n_x, n_y, 4.0f * (0.5f - u1), u2, phi, cos_theta);
            phi = K_PI - phi;
        } else if (u1 < 0.75f) {
            as_first_quadrant(n_x, n_y, 4.0f * (u1 - 0.5f), u2, phi, cos_theta);
            phi = K_PI + phi;
        } else {
            as_first_quadrant(n_x, n_y, 4.0f * (1.0f - u1), u2, phi, cos_theta);
            phi = 2.0f * K_PI - phi;
        }
        float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
        float3 H = X * (sin_theta * cos(phi)) + Y * (sin_theta * sin(phi)) + N * cos_theta;
        float HdotI = dot(H, wi);
        if (HdotI < 0.0f)
            H = -H;
        wo = H * (2.0f * HdotI) - wi;
        if (dot(Ng, wo) < 0.0f)
            return false;
        if (max(c.alpha, c.alpha_y) <= 1e-4f) {
            pdf = 1e6f;
            eval = make_float3(1e6f, 1e6f, 1e6f);
            singular = true;
            return true;
        }
        v = ashikhmin_shirley_eval(c, wi, wo, pdf);
    }
    eval = make_float3(v, v, v);
    return true;
}

// One closure's eval (without weight) and pdf.
// Cycles' shift_cos_in (from appleseed, MIT): the shading terminator offset.
K_INLINE float shift_cos_in(float cos_in, float frequency_multiplier)
{
    cos_in = min(cos_in, 1.0f);
    float angle = acos(cos_in);
    return max(cos(angle * frequency_multiplier), 0.0f) / cos_in;
}

K_INLINE float3 closure_eval(const K_GLOBAL float* lut, float3 N_smooth, bool curve, bool bump_corr, float term_freq,
                             Closure c, float3 wi, float3 wo, K_OUT(float) pdf)
{
    pdf = 0.0f;
    float bump = curve ? 1.0f : bump_shadowing_term(N_smooth, bump_corr, c, wo, true);
    if (bump == 0.0f)
        return zero3();
    float3 e;
    if (K_HAS(K_FEAT_SHEEN) && c.type == K_CL_SHEEN) {
        float v = sheen_eval(c.N, c.alpha, c.alpha_y, wi, wo, pdf);
        e = make_float3(v, v, v);
    } else if (K_HAS(K_FEAT_CL_EXTRA) && c.type >= K_CL_THIN_GLASS_T) {
        e = closure_extra_eval(lut, c, wi, wo, pdf);
    } else if (!K_HAS(K_FEAT_MICROFACET | K_FEAT_CL_EXTRA) || c.type == K_CL_LAMBERT) {
        float cos_NO = max(dot(c.N, wo), 0.0f);
        pdf = cos_NO * K_INV_PI;
        e = make_float3(pdf, pdf, pdf);
    } else {
        e = microfacet_eval(lut, c, wi, wo, pdf);
    }
    // Cycles' bsdf_eval: the shading terminator offset after the bump term.
    if (term_freq > 1.0f) {
        float cos_NO = dot(wo, c.N);
        if (cos_NO > 0.0f)
            bump *= shift_cos_in(cos_NO, term_freq);
    }
    return e * bump;
}

K_INLINE float bsdf_sum_sample_weight(Bsdf b, K_THREAD_REF(ClosureList) L)
{
    float sw = b.diffuse_sample_weight;
    if (K_HAS(K_FEAT_COAT))
        sw += b.coat.sample_weight;
    if (K_HAS(K_FEAT_METAL))
        sw += b.metal.sample_weight;
    if (K_HAS(K_FEAT_GLASS))
        sw += b.glass.sample_weight;
    if (K_HAS(K_FEAT_SPECULAR))
        sw += b.spec.sample_weight;
    if (K_HAS(K_FEAT_SHEEN))
        sw += b.sheen.sample_weight;
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++)
            sw += L.cl[k].sample_weight;
    if (K_HAS(K_FEAT_SSS))
        sw += b.sss_sample_weight;
    return sw;
}

// Cycles' _surface_shader_exclude: whether a light with ray visibility
// `excl` (K_EXCL_*) leaves out closure type t, by Cycles' closure classes
// (CLOSURE_IS_BSDF_DIFFUSE: sheen and translucent too; _GLOSSY: velvet and
// the hair models; _TRANSMISSION: refraction, thin glass, hair
// transmission). Glass only when both Glossy and Transmission are off.
K_INLINE bool closure_excluded(uint t, uint excl)
{
    if (excl == 0u)
        return false;
    if (t == K_CL_GGX_GLASS)
        return (excl & (K_EXCL_GLOSSY | K_EXCL_TRANSMIT)) == (K_EXCL_GLOSSY | K_EXCL_TRANSMIT);
    if (t == K_CL_LAMBERT || t == K_CL_OREN_NAYAR || t == K_CL_ROUGH_TRANSLUCENT || t == K_CL_SHEEN ||
        t == K_CL_DIFFUSE_TOON || t == K_CL_TRANSLUCENT)
        return (excl & K_EXCL_DIFFUSE) != 0u;
    if (t == K_CL_GGX_REFRACTION || t == K_CL_THIN_GLASS_T || t == K_CL_HAIR_TRANSMISSION)
        return (excl & K_EXCL_TRANSMIT) != 0u;
    if (t == K_CL_TRANSPARENT_PASS)
        return false;
    return (excl & K_EXCL_GLOSSY) != 0u; // GGX, Ashikhmin-Shirley, velvet, toon glossy, hair
}

// Baking's Contributions (Cycles' surface_shader_prepare_closures with FILTER_CLOSURE_DIFFUSE,
// _GLOSSY, _TRANSMISSION): the closures of the classes in `excl` (K_EXCL_*) removed.
K_INLINE void bsdf_bake_filter(K_OUT(Bsdf) b, K_OUT(ClosureList) L, uint excl)
{
    if (excl == 0u)
        return;
    if (closure_excluded(K_CL_GGX, excl)) {
        b.coat = lobe_none();
        b.metal = lobe_none();
        b.spec = lobe_none();
    }
    if (closure_excluded(K_CL_GGX_GLASS, excl))
        b.glass = lobe_none();
    if (closure_excluded(K_CL_SHEEN, excl))
        b.sheen = lobe_none();
    if (closure_excluded(K_CL_LAMBERT, excl)) {
        b.diffuse_weight = zero3();
        b.diffuse_sample_weight = 0.0f;
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST)) {
        uint n = 0u;
        for (uint k = 0u; k < L.n; k++)
            if (!closure_excluded(L.cl[k].type, excl))
                L.cl[n++] = L.cl[k];
        L.n = n;
    }
}

// Cycles' bsdf_get_roughness_pass_squared: < 0 for diffuse closures (no roughness), Oren-Nayar's
// roughness, 0 for straight-through ones, alpha_x alpha_y for microfacets, else 1.
K_INLINE float closure_roughness_pass_sq(Closure c)
{
    const uint t = c.type;
    if (t == K_CL_OREN_NAYAR || t == K_CL_ROUGH_TRANSLUCENT) {
        float sigma = c.alpha > 0.0f ? c.alpha_y / c.alpha : 0.0f; // b = sigma a (closure_oren_nayar)
        return sigma * sigma * sigma * sigma;
    }
    if (t == K_CL_LAMBERT || t == K_CL_SHEEN || t == K_CL_DIFFUSE_TOON || t == K_CL_TRANSLUCENT)
        return -1.0f;
    if (t == K_CL_TRANSPARENT_PASS)
        return 0.0f;
    if (t == K_CL_GGX || t == K_CL_GGX_GLASS || t == K_CL_GGX_REFRACTION || t == K_CL_THIN_GLASS_T ||
        t == K_CL_ASHIKHMIN_SHIRLEY)
        return c.alpha * c.alpha_y;
    return 1.0f;
}

// Cycles' surface_shader_average_roughness (the Roughness bake): over the closures with a
// roughness, weighted by |average weight|; 1 without any.
K_INLINE float bsdf_average_roughness(Bsdf b, K_THREAD_REF(ClosureList) L)
{
    float r = 0.0f, sum = 0.0f;
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        float v = c.sample_weight > 0.0f ? closure_roughness_pass_sq(c) : -1.0f;
        if (v >= 0.0f) {
            float w = fabs(avg3(c.weight));
            r += w * sqrt(sqrt(v));
            sum += w;
        }
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            float v = closure_roughness_pass_sq(L.cl[k]);
            if (v >= 0.0f) {
                float w = fabs(avg3(L.cl[k].weight));
                r += w * sqrt(sqrt(v));
                sum += w;
            }
        }
    return sum > 0.0f ? r / sum : 1.0f;
}

// Sum over lobes of weight * eval, and the combined pdf
// sum(sample_weight * pdf) / sum(sample_weight). `excl` (light samples):
// the light's K_EXCL_* bits; those closures add no value but keep their pdf
// (Cycles' _surface_shader_bsdf_eval_mis).
// Cycles' bsdf_microfacet_estimate_albedo with its reflection and transmission parts apart
// (microfacet_estimate_albedo is their sum), for the colour passes.
K_INLINE void microfacet_albedo_split(const K_GLOBAL float* lut, Closure c, float3 wi, K_OUT(float3) R, K_OUT(float3) T)
{
    float cos_NI = dot(wi, c.N);
    float rough = closure_lut_roughness(c);
    bool film = closure_has_film(c);
    bool has_t = c.type == K_CL_GGX_GLASS;
    if (c.fresnel == K_FR_SCHLICK_IOR && !film) {
        float z = sqrt(fabs((c.ior - 1.0f) / (c.ior + 1.0f)));
        float s = lut_read_3d(lut, rough, cos_NI, z, K_LUT_SCHLICK_IOR_S, 16, 16, 16);
        float3 F = mix3(c.f0, one3(), s);
        R = K_HAS(K_FEAT_CAUSTICS) ? F * c.refl_tint : F;
        T = has_t ? (one3() - F) * c.trans_tint : zero3();
        return;
    }
    if (c.fresnel == K_FR_F82 && !film) {
        float s = lut_read_3d(lut, rough, cos_NI, 0.5f, K_LUT_SCHLICK_S, 16, 16, 16);
        R = mix3(c.f0, one3(), s);
        T = zero3();
        return;
    }
    if (c.fresnel == K_FR_DIELECTRIC && c.ior > 1.0f) {
        float z = sqrt(fabs((c.ior - 1.0f) / (c.ior + 1.0f)));
        float s = lut_read_3d(lut, rough, cos_NI, z, K_LUT_SCHLICK_IOR_S, 16, 16, 16);
        float F = F0_from_ior(c.ior) + (1.0f - F0_from_ior(c.ior)) * s;
        R = make_float3(F, F, F);
        T = make_float3(1.0f - F, 1.0f - F, 1.0f - F);
        return;
    }
    float cos_HO = 0.0f;
    microfacet_fresnel(lut, c, cos_NI, cos_HO, R, T);
}

// One closure's share of Cycles' surface_shader_diffuse / _glossy / _transmission
// (closure_albedo, bsdf_albedo): diffuse closures their weight; glossy and glass ones their
// weight times the reflection albedo; transmission and glass ones times the transmission
// albedo. Principled Hair Huang's albedo is not estimated (its weight).
K_INLINE void bsdf_color_accum(const K_GLOBAL float* lut, Closure c, float3 wi, K_OUT(float3) d, K_OUT(float3) g,
                               K_OUT(float3) t)
{
    const uint k = c.type;
    if (k == K_CL_LAMBERT || k == K_CL_SHEEN || k == K_CL_TRANSLUCENT || k == K_CL_OREN_NAYAR ||
        k == K_CL_ROUGH_TRANSLUCENT || k == K_CL_DIFFUSE_TOON) {
        d += c.weight;
        return;
    }
    if (k == K_CL_TRANSPARENT_PASS)
        return;
    if (k == K_CL_GLOSSY_TOON || k == K_CL_VELVET || k == K_CL_HAIR_REFLECTION || k == K_CL_HAIR_HUANG) {
        g += c.weight;
        return;
    }
    if (k == K_CL_HAIR_TRANSMISSION) {
        t += c.weight;
        return;
    }
    if (K_HAS2(K_FEAT2_HAIR) && k == K_CL_HAIR_CHIANG) {
        g += c.weight * hair_chiang_albedo(c, wi);
        return;
    }
    float3 R, T;
    microfacet_albedo_split(lut, c, wi, R, T);
    if (k == K_CL_GGX || k == K_CL_ASHIKHMIN_SHIRLEY)
        g += c.weight * R;
    else if (k == K_CL_GGX_GLASS) {
        g += c.weight * R;
        t += c.weight * T;
    } else // refraction, thin glass transmission
        t += c.weight * T;
}

// The colour passes' values at a surface (K_FEAT2_PASSES): diffuse (subsurface included),
// glossy and transmission albedo.
K_INLINE void bsdf_pass_colors(Bsdf b, K_THREAD_REF(ClosureList) L, float3 wi, K_OUT(float3) d, K_OUT(float3) g,
                               K_OUT(float3) t)
{
    d = zero3();
    g = zero3();
    t = zero3();
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        if (c.sample_weight > 0.0f)
            bsdf_color_accum(b.lut, c, wi, d, g, t);
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++)
            bsdf_color_accum(b.lut, L.cl[k], wi, d, g, t);
    if (K_HAS(K_FEAT_SSS))
        d += b.sss_weight;
}

// Cycles' bsdf_eval_accum (kernel/film/light_passes.h), for the light passes (K_FEAT2_PASSES):
// value e of closure c toward wo adds to the diffuse share fd (CLOSURE_IS_BSDF_DIFFUSE) or the
// glossy share fg (CLOSURE_IS_BSDF_GLOSSY, and a glass's reflection side); the rest is
// transmission.
K_INLINE void bsdf_pass_accum(Closure c, float3 wo, float3 e, K_OUT(float3) fd, K_OUT(float3) fg)
{
    const uint t = c.type;
    if (t == K_CL_LAMBERT || t == K_CL_SHEEN || t == K_CL_TRANSLUCENT || t == K_CL_OREN_NAYAR ||
        t == K_CL_ROUGH_TRANSLUCENT || t == K_CL_DIFFUSE_TOON)
        fd += e;
    else if (t == K_CL_GGX || t == K_CL_GLOSSY_TOON || t == K_CL_VELVET || t == K_CL_ASHIKHMIN_SHIRLEY ||
             t == K_CL_HAIR_CHIANG || t == K_CL_HAIR_REFLECTION || t == K_CL_HAIR_HUANG)
        fg += e;
    else if (t == K_CL_GGX_GLASS && dot(c.N, wo) > 0.0f)
        fg += e;
}

// Cycles' bsdf_eval_pass_diffuse_weight / _glossy_weight: shares of the sum (safe_divide).
K_INLINE float3 bsdf_pass_share(float3 part, float3 sum)
{
    return make_float3(sum.x != 0.0f ? part.x / sum.x : 0.0f, sum.y != 0.0f ? part.y / sum.y : 0.0f,
                       sum.z != 0.0f ? part.z / sum.z : 0.0f);
}

// fd, fg: the value's diffuse and glossy shares (bsdf_pass_share), under K_FEAT2_PASSES.
K_INLINE float3 bsdf_eval(Bsdf b, K_THREAD_REF(ClosureList) L, float3 wi, float3 wo, K_OUT(float) pdf,
                          K_OUT(float3) fd, K_OUT(float3) fg, uint excl = 0u)
{
    fd = zero3();
    fg = zero3();
    float3 sum = zero3();
    float sum_pdf = 0.0f;
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        if (!(c.sample_weight > 0.0f))
            continue;
        float p = 0.0f;
        float3 e = closure_eval(b.lut, b.N_smooth, b.curve, b.bump_corr, b.term_freq, c, wi, wo, p);
        if (!closure_excluded(c.type, excl)) {
            sum += e * c.weight;
            if (K_HAS2(K_FEAT2_PASSES))
                bsdf_pass_accum(c, wo, e * c.weight, fd, fg);
        }
        sum_pdf += p * c.sample_weight;
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            float p = 0.0f;
            float3 e = closure_eval(b.lut, b.N_smooth, b.curve, b.bump_corr, b.term_freq, L.cl[k], wi, wo, p);
            if (!closure_excluded(L.cl[k].type, excl)) {
                sum += e * L.cl[k].weight;
                if (K_HAS2(K_FEAT2_PASSES))
                    bsdf_pass_accum(L.cl[k], wo, e * L.cl[k].weight, fd, fg);
            }
            sum_pdf += p * L.cl[k].sample_weight;
        }
    float sum_sw = bsdf_sum_sample_weight(b, L);
    pdf = sum_sw > 0.0f ? sum_pdf / sum_sw : 0.0f;
    if (K_HAS2(K_FEAT2_PASSES)) {
        fd = bsdf_pass_share(fd, sum);
        fg = bsdf_pass_share(fg, sum);
    }
    return sum;
}

// Samples a direction. `eval` is the weighted, MIS-combined value and `pdf`
// the combined pdf; for a delta lobe only that lobe counts and `singular`
// is set. Returns false if the sample is invalid. The subsurface lobe owns
// the top of u0's range (bsdf_picks_subsurface); the caller handles it.
// Cycles' Filter Glossy (bsdf_blur, bsdf_microfacet_blur): every microfacet
// lobe gets at least roughness r in alpha, after setup, without recomputing
// its sample weight or energy terms (Cycles does not either).
K_INLINE void bsdf_blur(K_OUT(Bsdf) b, K_OUT(ClosureList) L, float r)
{
    b.coat.alpha = max(b.coat.alpha, r);
    b.coat.alpha_y = max(b.coat.alpha_y, r);
    b.metal.alpha = max(b.metal.alpha, r);
    b.metal.alpha_y = max(b.metal.alpha_y, r);
    b.glass.alpha = max(b.glass.alpha, r);
    b.glass.alpha_y = max(b.glass.alpha_y, r);
    b.spec.alpha = max(b.spec.alpha, r);
    b.spec.alpha_y = max(b.spec.alpha_y, r);
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            if (L.cl[k].type == K_CL_GGX || L.cl[k].type == K_CL_GGX_GLASS || L.cl[k].type == K_CL_GGX_REFRACTION ||
                L.cl[k].type == K_CL_THIN_GLASS_T || L.cl[k].type == K_CL_ASHIKHMIN_SHIRLEY) {
                L.cl[k].alpha = max(L.cl[k].alpha, r);
                L.cl[k].alpha_y = max(L.cl[k].alpha_y, r);
            } else if (K_HAS2(K_FEAT2_HAIR) && L.cl[k].type == K_CL_HAIR_CHIANG) {
                L.cl[k].alpha = max(L.cl[k].alpha, r);
                L.cl[k].alpha_y = max(L.cl[k].alpha_y, r);
                L.cl[k].b.x = max(L.cl[k].b.x, r);
            } else if (K_HAS2(K_FEAT2_HAIR) && L.cl[k].type == K_CL_HAIR_HUANG) {
                hair_huang_blur(L.cl[k], r);
            }
        }
}

// `diffuse`: the sampled lobe is diffuse (Lambert or sheen; Cycles'
// LABEL_DIFFUSE), for the caustics toggles. `transparent`: the lobe is
// K_CL_TRANSPARENT_PASS (Cycles' LABEL_TRANSPARENT), also singular.
// `label`: 0 when reflection or transmission is the side of Ng wo is on,
// else 1 reflection, 2 transmission (the hair closures' labels).
// fd, fg: as bsdf_eval's (K_FEAT2_PASSES).
K_INLINE bool bsdf_sample(Bsdf b, K_THREAD_REF(ClosureList) L, float3 wi, float u0, float u1, float u2, K_OUT(float3) eval,
                          K_OUT(float3) wo, K_OUT(float) pdf, K_OUT(bool) singular, K_OUT(bool) diffuse,
                          K_OUT(bool) transparent, K_OUT(uint) label, K_OUT(float) rough_sq, K_OUT(float3) fd,
                          K_OUT(float3) fg)
{
    fd = zero3();
    fg = zero3();
    singular = false;
    diffuse = false;
    transparent = false;
    label = 0u;
    rough_sq = 1.0f;
    float sum_sw = bsdf_sum_sample_weight(b, L);
    if (!(sum_sw > 0.0f))
        return false;
    // Pick a lobe in proportion to sample weight (the last one if rounding
    // leaves r past the end); rescale u0 for the lobe's own choice.
    float r = u0 * sum_sw;
    uint pick = K_NUM_LOBES;
    float pick_start = 0.0f, pick_sw = 0.0f, acc = 0.0f;
    bool found = false;
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        float sw = bsdf_lobe(b, k).sample_weight;
        if (!(sw > 0.0f))
            continue;
        if (!found) {
            pick = k;
            pick_start = acc;
            pick_sw = sw;
            found = r <= acc + sw;
        }
        acc += sw;
    }
    // Then the closure list.
    bool in_list = false;
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            float sw = L.cl[k].sample_weight;
            if (!found) {
                pick = k;
                in_list = true;
                pick_start = acc;
                pick_sw = sw;
                found = r <= acc + sw;
            }
            acc += sw;
        }
    if (!in_list && pick == K_NUM_LOBES)
        return false;
    Closure c = in_list ? L.cl[pick] : bsdf_lobe(b, pick);
    rough_sq = c.alpha * c.alpha_y; // Cycles' bsdf_get_specular_roughness_squared
    float u_lobe = saturatef((r - pick_start) / pick_sw);
    diffuse = c.type == K_CL_LAMBERT || c.type == K_CL_SHEEN ||
              (K_HAS(K_FEAT_CL_EXTRA) && (c.type == K_CL_TRANSLUCENT || c.type == K_CL_OREN_NAYAR ||
                                          c.type == K_CL_ROUGH_TRANSLUCENT || c.type == K_CL_DIFFUSE_TOON ||
                                          c.type == K_CL_VELVET));

    float3 e;
    float p;
    // Cycles' bsdf_sample: on curves the closure's own normal stands in for
    // Ng, "particularly for ribbons the geometric normal gives too much
    // darkening otherwise" (a ribbon's Ng faces the ray, its N is rounded).
    const float3 Ng = b.curve ? c.N : b.Ng;
    if (K_HAS(K_FEAT_SHEEN) && c.type == K_CL_SHEEN) {
        if (!sheen_sample(c.N, Ng, c.alpha, c.alpha_y, wi, u1, u2, wo, p))
            return false;
        e = make_float3(p, p, p);
    } else if (K_HAS2(K_FEAT2_HAIR) && K_HAS(K_FEAT_CL_EXTRA) && c.type >= K_CL_HAIR_CHIANG) {
        bool tr = false;
        if (c.type == K_CL_HAIR_CHIANG)
            hair_chiang_sample(b.lut, c, wi, u1, u2, u_lobe, e, wo, p, tr);
        else if (c.type == K_CL_HAIR_HUANG) {
            if (!hair_huang_sample(b.lut, c, u_lobe, u1, u2, uint(K_FLOAT_AS_INT(u0)), e, wo, p))
                return false;
        } else {
            hair_old_sample(c, wi, u1, u2, e, wo, p);
            tr = c.type == K_CL_HAIR_TRANSMISSION;
        }
        label = tr ? 2u : 1u;
    } else if (K_HAS(K_FEAT_CL_EXTRA) && c.type >= K_CL_THIN_GLASS_T) {
        bool sing = false;
        if (!closure_extra_sample(b.lut, c, Ng, wi, u1, u2, u_lobe, e, wo, p, sing))
            return false;
        singular = sing;
        transparent = c.type == K_CL_TRANSPARENT_PASS;
    } else if (!K_HAS(K_FEAT_MICROFACET | K_FEAT_CL_EXTRA) || c.type == K_CL_LAMBERT) {
        float2 d = sample_disk(u1, u2);
        float3 X, Y;
        make_basis(c.N, X, Y);
        float z = sqrt(max(0.0f, 1.0f - dot(d, d)));
        wo = X * d.x + Y * d.y + c.N * z;
        if (!(dot(Ng, wo) > 0.0f))
            return false;
        p = max(dot(c.N, wo), 0.0f) * K_INV_PI;
        e = make_float3(p, p, p);
    } else {
        bool sing = false;
        if (!microfacet_sample(b.lut, c, Ng, wi, u1, u2, u_lobe, e, wo, p, sing))
            return false;
        singular = sing;
    }
    // Cycles skips the bump term for transmission samples.
    if (!b.curve && (!K_HAS(K_FEAT_CL_EXTRA) || dot(b.Ng, wo) >= 0.0f)) {
        // Cycles' bsdf_sample: for reflection, the shading terminator offset
        // then the bump term.
        if (b.term_freq > 1.0f) {
            float cos_NO = dot(wo, c.N);
            e = e * (cos_NO > 0.0f ? shift_cos_in(cos_NO, b.term_freq) : 0.0f);
        }
        e = e * bump_shadowing_term(b.N_smooth, b.bump_corr, c, wo, false);
    }
    if (!(p > 0.0f))
        return false;

    if (singular) {
        eval = e * c.weight;
        pdf = p * c.sample_weight / sum_sw;
        if (K_HAS2(K_FEAT2_PASSES)) {
            bsdf_pass_accum(c, wo, eval, fd, fg);
            fd = bsdf_pass_share(fd, eval);
            fg = bsdf_pass_share(fg, eval);
        }
        return true;
    }
    // Combine with the other lobes (one-sample MIS).
    float3 sum = e * c.weight;
    float sum_pdf = p * c.sample_weight;
    if (K_HAS2(K_FEAT2_PASSES))
        bsdf_pass_accum(c, wo, sum, fd, fg);
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        if (!in_list && k == pick)
            continue;
        Closure o = bsdf_lobe(b, k);
        if (!(o.sample_weight > 0.0f))
            continue;
        float po = 0.0f;
        float3 eo = closure_eval(b.lut, b.N_smooth, b.curve, b.bump_corr, b.term_freq, o, wi, wo, po);
        sum += eo * o.weight;
        if (K_HAS2(K_FEAT2_PASSES))
            bsdf_pass_accum(o, wo, eo * o.weight, fd, fg);
        sum_pdf += po * o.sample_weight;
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            if (in_list && k == pick)
                continue;
            float po = 0.0f;
            float3 eo = closure_eval(b.lut, b.N_smooth, b.curve, b.bump_corr, b.term_freq, L.cl[k], wi, wo, po);
            sum += eo * L.cl[k].weight;
            if (K_HAS2(K_FEAT2_PASSES))
                bsdf_pass_accum(L.cl[k], wo, eo * L.cl[k].weight, fd, fg);
            sum_pdf += po * L.cl[k].sample_weight;
        }
    eval = sum;
    pdf = sum_pdf / sum_sw;
    if (K_HAS2(K_FEAT2_PASSES)) {
        fd = bsdf_pass_share(fd, sum);
        fg = bsdf_pass_share(fg, sum);
    }
    return true;
}

// Whether u0 (bsdf_sample's lobe choice) selects the subsurface lobe.
K_INLINE bool bsdf_picks_subsurface(Bsdf b, K_THREAD_REF(ClosureList) L, float u0)
{
    if (!K_HAS(K_FEAT_SSS) || !(b.sss_sample_weight > 0.0f))
        return false;
    float sum_sw = bsdf_sum_sample_weight(b, L);
    return u0 * sum_sw >= sum_sw - b.sss_sample_weight;
}

K_NAMESPACE_END

#endif
