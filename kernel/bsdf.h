// BSDF closures, ported from Cycles 5.2 (closure/bsdf_microfacet.h,
// bsdf_diffuse.h, bsdf_util.h, bsdf.h) so that HELIOS converges to the same
// images. Conventions as in Cycles:
//   wi  points towards the viewer (previous vertex), wo towards the light;
//   eval returns f(wi, wo) * |cos(N, wo)| (the cosine is folded in);
//   a closure's weight multiplies its eval; lobes are picked in proportion
//   to sample_weight and combined by one-sample MIS.

#ifndef HELIOS_KERNEL_BSDF_H
#define HELIOS_KERNEL_BSDF_H

#include "lut.h"

K_NAMESPACE_BEGIN

#define K_CL_LAMBERT 0u
#define K_CL_GGX 1u       // GGX reflection
#define K_CL_GGX_GLASS 2u // GGX reflection + refraction
#define K_CL_SHEEN 3u     // microfiber sheen (Zeltner et al. 2022, LTC)

#define K_FR_NONE 0u
#define K_FR_DIELECTRIC 1u  // real Fresnel; Principled coat
#define K_FR_SCHLICK_IOR 2u // generalised Schlick, exponent < 0 (real-Fresnel remap)
#define K_FR_F82 3u         // F82-tint metal

// One closure, as the generic microfacet code sees it. Principled shading
// keeps its lobes in fixed fields (struct Bsdf below) and builds a Closure
// for one lobe at a time: each lobe's type is then known at compile time,
// so its evaluation is specialised and lobes a scene lacks compile out.
// Other closures (node graphs, M5) go into Bsdf's closure list, compiled in
// only with K_FEAT_CLOSURE_LIST. Moving all lobes to the list cost 11 to
// 43% on the reference scenes (docs/PLAN.md, M5 step 2), so the fixed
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
    bool has_r = true;
    bool has_t = K_HAS(K_FEAT_GLASS) && c.type == K_CL_GGX_GLASS;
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
    } else if (K_HAS(K_FEAT_GLASS | K_FEAT_SPECULAR) && c.fresnel == K_FR_SCHLICK_IOR) {
        float F_real = fresnel_dielectric(cos_HI, c.ior, cos_HO);
        float F0_real = F0_from_ior(c.ior);
        float s = saturatef((F_real - F0_real) / (1.0f - F0_real));
        float3 F = mix3(c.f0, one3(), s);
        R = F;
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
    bool has_t = K_HAS(K_FEAT_GLASS) && c.type == K_CL_GGX_GLASS;
    if (cos_NI <= 0.0f || roughness_is_almost_specular(c.alpha, c.alpha_y) || (is_t && !has_t))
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
        D = ggx_D(alpha2, dot(N, H));
        lI = ggx_lambda(alpha2, cos_NI);
        lO = ggx_lambda(alpha2, cos_NO);
    } else {
        float3 X, Y;
        make_basis_tangent(N, c.T, X, Y);
        D = ggx_aniso_D(c.alpha, c.alpha_y, make_float3(dot(X, H), dot(Y, H), dot(N, H)));
        lI = ggx_aniso_lambda(c.alpha, c.alpha_y, make_float3(dot(X, wi), dot(Y, wi), cos_NI));
        lO = ggx_aniso_lambda(c.alpha, c.alpha_y, make_float3(dot(X, wo), dot(Y, wo), cos_NO));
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
        lH = ggx_sample_vndf(lI, c.alpha, c.alpha_y, u1, u2);
        H = X * lH.x + Y * lH.y + N * lH.z;
    }
    float cos_HI = dot(H, wi);
    float cos_HO = 0.0f;
    float3 R, T;
    microfacet_fresnel(lut, c, cos_HI, cos_HO, R, T);
    if (is_zero3(R) && is_zero3(T))
        return false;
    float pdf_reflect = avg3(R) / avg3(R + T);
    bool refract = K_HAS(K_FEAT_GLASS) && u3 >= pdf_reflect;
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
            D = ggx_D(alpha2, lH.z);
            lO = ggx_lambda(alpha2, cos_NO);
            lI_ = ggx_lambda(alpha2, cos_NI);
        } else {
            D = ggx_aniso_D(c.alpha, c.alpha_y, lH);
            lO = ggx_aniso_lambda(c.alpha, c.alpha_y, make_float3(dot(X, wo), dot(Y, wo), cos_NO));
            lI_ = ggx_aniso_lambda(c.alpha, c.alpha_y, lI);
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
        return F + (has_t ? (one3() - F) * c.trans_tint : zero3());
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
    if (c.type == K_CL_GGX) {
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
    float3 Ng;       // facing wi
    // Random-walk subsurface (kernel/subsurface.h); entry normal Nv. Not
    // evaluated, only sampled: sss_sample_weight 0 means none.
    float3 sss_weight;
    float sss_sample_weight;
    float3 sss_albedo;
    float3 sss_radius; // mean free path per channel (0: channel is diffuse)
    float sss_aniso;
    float sss_ior;
    float sss_alpha;   // GGX alpha of the entry interface
    uint sss_skin;     // Random Walk (Skin)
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

// Cycles' bump_shadowing_term (Conty Estevez et al., bump terminator).
K_INLINE float bump_shadowing_term(float3 N_smooth, Closure c, float3 wo, bool is_eval)
{
    if (equal3(c.N, N_smooth))
        return 1.0f;
    float cosNsI = dot(N_smooth, wo);
    float cosNsN = dot(N_smooth, c.N);
    float cosNI = dot(c.N, wo);
    bool diffuse = c.type == K_CL_LAMBERT || c.type == K_CL_SHEEN;
    if (cosNsI * cosNsN * cosNI < 0.0f && (is_eval || diffuse))
        return 0.0f;
    if (!diffuse)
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

// One closure's eval (without weight) and pdf.
K_INLINE float3 closure_eval(const K_GLOBAL float* lut, float3 N_smooth, Closure c, float3 wi, float3 wo,
                             K_OUT(float) pdf)
{
    pdf = 0.0f;
    float bump = bump_shadowing_term(N_smooth, c, wo, true);
    if (bump == 0.0f)
        return zero3();
    float3 e;
    if (K_HAS(K_FEAT_SHEEN) && c.type == K_CL_SHEEN) {
        float v = sheen_eval(c.N, c.alpha, c.alpha_y, wi, wo, pdf);
        e = make_float3(v, v, v);
    } else if (!K_HAS(K_FEAT_MICROFACET) || c.type == K_CL_LAMBERT) {
        float cos_NO = max(dot(c.N, wo), 0.0f);
        pdf = cos_NO * K_INV_PI;
        e = make_float3(pdf, pdf, pdf);
    } else {
        e = microfacet_eval(lut, c, wi, wo, pdf);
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

// Sum over lobes of weight * eval, and the combined pdf
// sum(sample_weight * pdf) / sum(sample_weight).
K_INLINE float3 bsdf_eval(Bsdf b, K_THREAD_REF(ClosureList) L, float3 wi, float3 wo, K_OUT(float) pdf)
{
    float3 sum = zero3();
    float sum_pdf = 0.0f;
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        if (!(c.sample_weight > 0.0f))
            continue;
        float p = 0.0f;
        float3 e = closure_eval(b.lut, b.N_smooth, c, wi, wo, p);
        sum += e * c.weight;
        sum_pdf += p * c.sample_weight;
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            float p = 0.0f;
            float3 e = closure_eval(b.lut, b.N_smooth, L.cl[k], wi, wo, p);
            sum += e * L.cl[k].weight;
            sum_pdf += p * L.cl[k].sample_weight;
        }
    float sum_sw = bsdf_sum_sample_weight(b, L);
    pdf = sum_sw > 0.0f ? sum_pdf / sum_sw : 0.0f;
    return sum;
}

// Samples a direction. `eval` is the weighted, MIS-combined value and `pdf`
// the combined pdf; for a delta lobe only that lobe counts and `singular`
// is set. Returns false if the sample is invalid. The subsurface lobe owns
// the top of u0's range (bsdf_picks_subsurface); the caller handles it.
K_INLINE bool bsdf_sample(Bsdf b, K_THREAD_REF(ClosureList) L, float3 wi, float u0, float u1, float u2, K_OUT(float3) eval,
                          K_OUT(float3) wo, K_OUT(float) pdf, K_OUT(bool) singular)
{
    singular = false;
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
    float u_lobe = saturatef((r - pick_start) / pick_sw);

    float3 e;
    float p;
    if (K_HAS(K_FEAT_SHEEN) && c.type == K_CL_SHEEN) {
        if (!sheen_sample(c.N, b.Ng, c.alpha, c.alpha_y, wi, u1, u2, wo, p))
            return false;
        e = make_float3(p, p, p);
    } else if (!K_HAS(K_FEAT_MICROFACET) || c.type == K_CL_LAMBERT) {
        float2 d = sample_disk(u1, u2);
        float3 X, Y;
        make_basis(c.N, X, Y);
        float z = sqrt(max(0.0f, 1.0f - dot(d, d)));
        wo = X * d.x + Y * d.y + c.N * z;
        if (!(dot(b.Ng, wo) > 0.0f))
            return false;
        p = max(dot(c.N, wo), 0.0f) * K_INV_PI;
        e = make_float3(p, p, p);
    } else {
        bool sing = false;
        if (!microfacet_sample(b.lut, c, b.Ng, wi, u1, u2, u_lobe, e, wo, p, sing))
            return false;
        singular = sing;
    }
    e = e * bump_shadowing_term(b.N_smooth, c, wo, false);
    if (!(p > 0.0f))
        return false;

    if (singular) {
        eval = e * c.weight;
        pdf = p * c.sample_weight / sum_sw;
        return true;
    }
    // Combine with the other lobes (one-sample MIS).
    float3 sum = e * c.weight;
    float sum_pdf = p * c.sample_weight;
    K_UNROLL
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        if (!in_list && k == pick)
            continue;
        Closure o = bsdf_lobe(b, k);
        if (!(o.sample_weight > 0.0f))
            continue;
        float po = 0.0f;
        float3 eo = closure_eval(b.lut, b.N_smooth, o, wi, wo, po);
        sum += eo * o.weight;
        sum_pdf += po * o.sample_weight;
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++) {
            if (in_list && k == pick)
                continue;
            float po = 0.0f;
            float3 eo = closure_eval(b.lut, b.N_smooth, L.cl[k], wi, wo, po);
            sum += eo * L.cl[k].weight;
            sum_pdf += po * L.cl[k].sample_weight;
        }
    eval = sum;
    pdf = sum_pdf / sum_sw;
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
