// Volume phase functions of node-graph media (M5 step 7): Henyey-Greenstein,
// Rayleigh, Draine, Fournier-Forand and Mie (a fitted HG + Draine pair),
// and Cycles' rules for a medium with several phase closures.
//
// Ported from Cycles 5.2 (Apache-2.0): kernel/closure/volume_util.h,
// volume_henyey_greenstein.h, volume_rayleigh.h, volume_draine.h,
// volume_fournier_forand.h, kernel/svm/closure.h
// (svm_alloc_closure_volume_scatter), kernel/integrator/volume_shader.h
// (volume_shader_phase_pick, _volume_shader_phase_eval_mis) and
// util/math_fast.h (fast_inv_cbrtf).

#ifndef PARHELION_KERNEL_PHASE_H
#define PARHELION_KERNEL_PHASE_H

#include "compat.h"

K_NAMESPACE_BEGIN

#define K_PHASE_HG 0u
#define K_PHASE_FF 1u      // Fournier-Forand
#define K_PHASE_DRAINE 2u
#define K_PHASE_RAYLEIGH 3u
#define K_PHASE_MIE 4u     // node setting only: becomes an HG and a Draine closure
#define K_VOL_PHASES 4u    // phase closures kept per medium (Cycles keeps 8)

// What a medium's graph produced at a point (kernel/svm/volume.h).
// Phase closure i: type (K_PHASE_*) in bits 4i..4i+3 of `types`, ph[i].x
// its sample weight (Cycles: |average(weight)|), ph[i].yzw parameters.
struct VolClosure {
    float3 ss; // sigma_s: sum of the phase closures' weights
    float3 st; // sigma_t
    float3 se; // emission
    uint n;
    uint types;
    float4 ph[K_VOL_PHASES];
};

K_INLINE VolClosure vol_closure_none()
{
    VolClosure v;
    v.ss = make_float3(0.0f, 0.0f, 0.0f);
    v.st = v.ss;
    v.se = v.ss;
    v.n = 0u;
    v.types = 0u;
    for (uint i = 0u; i < K_VOL_PHASES; i++)
        v.ph[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return v;
}

K_INLINE float phase_sqr(float x) { return x * x; }

K_INLINE float phase_inv_cbrt(float x)
{
    float y = K_INT_AS_FLOAT(0x54a24242 - K_FLOAT_AS_INT(x) / 3);
    y = (2.0f / 3.0f) * y + 1.0f / (3.0f * y * y * x);
    y = (2.0f / 3.0f) * y + 1.0f / (3.0f * y * y * x);
    return y;
}

// Cycles' make_orthonormals.
K_INLINE void phase_orthonormals(float3 N, K_OUT(float3) a, K_OUT(float3) b)
{
    if (N.x != N.y || N.x != N.z)
        a = make_float3(N.z - N.y, N.x - N.z, N.y - N.x);
    else
        a = make_float3(N.z - N.y, N.x + N.z, -N.y - N.x);
    a = normalize(a);
    b = cross(N, a);
}

K_INLINE float3 phase_sample_direction(float3 D, float cos_theta, float u)
{
    float phi = 2.0f * K_PI * u;
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float3 T, B;
    phase_orthonormals(D, T, B);
    return T * (sin_theta * cos(phi)) + B * (sin_theta * sin(phi)) + D * cos_theta;
}

K_INLINE float phase_hg_cy(float cos_theta, float g)
{
    if (fabs(g) < 1e-3f)
        return 1.0f / (4.0f * K_PI);
    float fac = 1.0f + g * (g - 2.0f * cos_theta);
    return (1.0f - g * g) / (4.0f * K_PI * fac * sqrt(max(fac, 0.0f)));
}

K_INLINE float phase_hg_cy_cos(float g, float u)
{
    float c = 1.0f - 2.0f * u;
    if (fabs(g) >= 1e-3f) {
        float k = (1.0f - g * g) / (1.0f - g * c);
        c = (1.0f + g * g - k * k) / (2.0f * g);
    }
    return c;
}

K_INLINE float phase_rayleigh(float cos_theta) { return (0.1875f / K_PI) * (1.0f + cos_theta * cos_theta); }

K_INLINE float phase_rayleigh_cos(float u)
{
    float a = 2.0f - 4.0f * u;
    float inv_u = -phase_inv_cbrt(sqrt(1.0f + a * a) + a);
    return 1.0f / inv_u - inv_u;
}

K_INLINE float phase_draine(float cos_theta, float g, float alpha)
{
    if (fabs(g) < 1e-3f && alpha > 0.999f)
        return phase_rayleigh(cos_theta);
    if (fabs(alpha) < 1e-3f)
        return phase_hg_cy(cos_theta, g);
    float g2 = g * g;
    float fac = 1.0f + g2 - 2.0f * g * cos_theta;
    return ((1.0f - g2) * (1.0f + alpha * cos_theta * cos_theta)) /
           ((1.0f + (alpha * (1.0f + 2.0f * g2)) * (1.0f / 3.0f)) * 4.0f * K_PI * fac * sqrt(fac));
}

K_INLINE float phase_draine_cos(float g, float alpha, float u)
{
    if (fabs(g) < 1e-3f && alpha > 0.999f)
        return phase_rayleigh_cos(u);
    if (fabs(alpha) < 1e-3f)
        return phase_hg_cy_cos(g, u);
    if (fabs(g) < 1e-2f) {
        float inv_alpha = 1.0f / alpha;
        float b_2 = (3.0f + alpha) * inv_alpha * (0.5f - u);
        float inv_u = -phase_inv_cbrt(b_2 + sqrt(b_2 * b_2 + inv_alpha * inv_alpha * inv_alpha));
        return 1.0f / inv_u - inv_u / alpha;
    }
    const float cbrt2 = 1.25992104989f;
    float g2 = g * g;
    float g3 = g * g2;
    float g4 = g2 * g2;
    float g6 = g2 * g4;
    float pgp1_2 = phase_sqr(1.0f + g2);
    float T1a = alpha * (g4 - 1.0f);
    float T1a3 = T1a * T1a * T1a;
    float T2 = -1296.0f * (g2 - 1.0f) * (alpha - alpha * g2) * T1a * (4.0f * g2 + alpha * pgp1_2);
    float T9 = 2.0f + g2 + g3 * (1.0f + 2.0f * g2) * (2.0f * u - 1.0f);
    float T3 = 3.0f * g2 * (1.0f + g * (2.0f * u - 1.0f)) + alpha * T9;
    float T4a = 432.0f * T1a3 + T2 + 432.0f * (alpha * (1.0f - g2)) * T3 * T3;
    float T10 = alpha * (2.0f * g4 - g2 - g6);
    float T4b = 144.0f * T10;
    float T4b3 = T4b * T4b * T4b;
    float T4 = T4a + sqrt(-4.0f * T4b3 + T4a * T4a);
    float inv_T4p3 = phase_inv_cbrt(T4);
    float T8 = 48.0f * cbrt2 * T10;
    float T6 = (2.0f * T1a + T8 * inv_T4p3 + 1.0f / (3.0f * cbrt2 * inv_T4p3)) / (alpha * (1.0f - g2));
    float T5 = 6.0f * (1.0f + g2) + T6;
    float T7 = 6.0f * (1.0f + g2) - (8.0f * T3) / (alpha * (g2 - 1.0f) * sqrt(T5)) - T6;
    return (1.0f + g2 - 0.25f * phase_sqr(sqrt(T7) - sqrt(T5))) / (2.0f * g);
}

K_INLINE float phase_ff_delta(float n, float sin_htheta_sqr) { return 4.0f * sin_htheta_sqr / (3.0f * phase_sqr(n - 1.0f)); }

// Fournier-Forand coefficients (n, v, c3) from the backscatter fraction
// and IOR, clamped as volume_fournier_forand_setup.
K_INLINE float3 phase_ff_coeffs(float B, float ior)
{
    B = min(fabs(B), 0.5f - 1e-3f);
    ior = max(ior, 1.0f + 1e-3f);
    float d90 = phase_ff_delta(ior, 0.5f);
    float d180 = phase_ff_delta(ior, 1.0f);
    float v = -log(2.0f * B * (d90 - 1.0f) + 1.0f) / log(d90);
    return make_float3(ior, v, (pow(d180, -v) - 1.0f) / (d180 - 1.0f));
}

K_INLINE float phase_ff_impl(float cos_theta, float delta, float pow_delta_v, float v, float sin_htheta_sqr,
                             float pf_coeff)
{
    float m_delta = 1.0f - delta;
    float m_pow_delta_v = 1.0f - pow_delta_v;
    float pf;
    if (fabs(m_delta) < 1e-3f) {
        pf = v * ((v - 1.0f) - (v + 1.0f) / sin_htheta_sqr) * (1.0f / (8.0f * K_PI));
        pf += v * (v + 1.0f) * m_delta * (2.0f * (v - 1.0f) - (2.0f * v + 1.0f) / sin_htheta_sqr) *
              (1.0f / (24.0f * K_PI));
    } else {
        pf = (v * m_delta - m_pow_delta_v + (delta * m_pow_delta_v - v * m_delta) / sin_htheta_sqr) /
             (4.0f * K_PI * m_delta * m_delta * pow_delta_v);
    }
    return pf + pf_coeff * (3.0f * cos_theta * cos_theta - 1.0f);
}

K_INLINE float phase_ff(float cos_theta, float3 c)
{
    if (fabs(cos_theta) >= 1.0f)
        return 0.0f;
    float sin_htheta_sqr = 0.5f * (1.0f - cos_theta);
    float delta = phase_ff_delta(c.x, sin_htheta_sqr);
    return phase_ff_impl(cos_theta, delta, pow(delta, c.y), c.y, sin_htheta_sqr, c.z * (1.0f / (16.0f * K_PI)));
}

K_INLINE float phase_ff_cos(float3 c, float u)
{
    float n = c.x, v = c.y;
    float cdf_coeff = c.z * (1.0f / 8.0f);
    float pf_coeff = c.z * (1.0f / (16.0f * K_PI));
    float cos_theta = 0.64278760968f;
    for (int it = 0; it < 20; it++) {
        float sin_htheta_sqr = 0.5f * (1.0f - cos_theta);
        float delta = phase_ff_delta(n, sin_htheta_sqr);
        float pow_delta_v = pow(delta, v);
        float m_delta = 1.0f - delta;
        float m_pow_delta_v = 1.0f - pow_delta_v;
        float cdf;
        if (fabs(m_delta) < 1e-3f)
            cdf = 1.0f + v * (1.0f - sin_htheta_sqr) * (1.0f - 0.5f * (v + 1.0f) * m_delta);
        else
            cdf = (1.0f - pow_delta_v * delta - m_pow_delta_v * sin_htheta_sqr) / (m_delta * pow_delta_v);
        cdf += cdf_coeff * cos_theta * (1.0f - cos_theta * cos_theta);
        float pf = phase_ff_impl(cos_theta, delta, pow_delta_v, v, sin_htheta_sqr, pf_coeff);
        float next = cos_theta + (1.0f / (2.0f * K_PI)) * (cdf - u) / pf;
        if (next >= 1.0f)
            next = max(cos_theta + (1.0f - cos_theta) * 0.5f, 0.99f);
        if (fabs(cos_theta - next) < 1e-6f || next == 1.0f)
            return next;
        cos_theta = next;
    }
    return cos_theta;
}

// Cycles' phase_mie_fitted_parameters (Jendersie and d'Eon 2023), with
// exact functions where Cycles uses its fast_* approximations.
K_INLINE void phase_mie_fit(float d, K_OUT(float) g_hg, K_OUT(float) g_d, K_OUT(float) alpha, K_OUT(float) w)
{
    d = max(d, 0.0f);
    if (d <= 0.1f) {
        g_hg = 13.8f * d * d;
        g_d = 1.1456f * d * sin(9.29044f * d);
        alpha = 250.0f;
        w = 0.252977f - 312.983f * pow(d, 4.3f);
    } else if (d < 1.5f) {
        float l = log(d);
        g_hg = 0.862f - 0.143f * l * l;
        float a = (l - 0.238604f) * (l + 1.00667f);
        float b = 0.507522f - 0.15677f * l;
        float c = 1.19692f * cos(a / b) + 1.37932f * l + 0.0625835f;
        g_d = 0.379685f * cos(c) + 0.344213f;
        alpha = 250.0f;
        w = 0.146209f * cos(3.38707f * l + 2.11193f) + 0.316072f + 0.0778917f * l;
    } else if (d < 5.0f) {
        float l = log(d);
        g_hg = 0.0604931f * log(l) + 0.940256f;
        g_d = 0.500411f - (0.081287f / (-2.0f * l + tan(l) + 1.27551f));
        alpha = 7.30354f * l + 6.31675f;
        float t = cos(5.68947f * (log(l) - 0.0292149f));
        w = 0.026914f * (l - t) + 0.3764f;
    } else {
        g_hg = exp(-0.0990567f / (d - 1.67154f));
        g_d = exp(-2.20679f / (d + 3.91029f) - 0.428934f);
        alpha = exp(3.62489f - 8.29288f / (d + 5.52825f));
        w = exp(-0.599085f / (d - 0.641583f) - 0.665888f);
    }
}

K_INLINE float phase_clamp_g(float g) { return (g < 0.0f ? -1.0f : 1.0f) * min(fabs(g), 1.0f - 1e-3f); }

// Appends one phase closure of spectral weight `weight`; Cycles drops
// closures with |average(weight)| < 1e-5 (CLOSURE_WEIGHT_CUTOFF), and
// sigma_s only sums the ones it keeps.
K_INLINE void vol_push_phase(K_OUT(VolClosure) v, float3 weight, uint type, float4 params)
{
    float sw = fabs((weight.x + weight.y + weight.z) * (1.0f / 3.0f));
    if (!(sw >= 1e-5f) || v.n >= K_VOL_PHASES)
        return;
    v.ss += weight;
    v.types |= type << (4u * v.n);
    v.ph[v.n] = make_float4(sw, params.x, params.y, params.z);
    v.n++;
}

// svm_alloc_closure_volume_scatter: a phase node setting (K_PHASE_*) and
// its two parameters (HG, Draine: g; FF: IOR, backscatter; Draine: alpha;
// Mie: diameter in micrometres).
K_INLINE void vol_push_scatter(K_OUT(VolClosure) v, float3 weight, uint phase, float p1, float p_extra)
{
    switch (phase) {
    case K_PHASE_HG: vol_push_phase(v, weight, K_PHASE_HG, make_float4(phase_clamp_g(p1), 0.0f, 0.0f, 0.0f)); break;
    case K_PHASE_FF: {
        float3 c = phase_ff_coeffs(p_extra, p1);
        vol_push_phase(v, weight, K_PHASE_FF, make_float4(c.x, c.y, c.z, 0.0f));
        break;
    }
    case K_PHASE_RAYLEIGH: vol_push_phase(v, weight, K_PHASE_RAYLEIGH, make_float4(0.0f, 0.0f, 0.0f, 0.0f)); break;
    case K_PHASE_DRAINE:
        vol_push_phase(v, weight, K_PHASE_DRAINE, make_float4(phase_clamp_g(p1), p_extra, 0.0f, 0.0f));
        break;
    default: { // Mie
        float g_hg, g_d, alpha, mixture;
        phase_mie_fit(p1, g_hg, g_d, alpha, mixture);
        vol_push_phase(v, weight * (1.0f - mixture), K_PHASE_HG, make_float4(phase_clamp_g(g_hg), 0.0f, 0.0f, 0.0f));
        vol_push_phase(v, weight * mixture, K_PHASE_DRAINE, make_float4(phase_clamp_g(g_d), alpha, 0.0f, 0.0f));
        break;
    }
    }
}

K_INLINE uint vol_phase_type(VolClosure v, uint i) { return (v.types >> (4u * i)) & 0xFu; }

// One closure's value (= its pdf) at cos(angle between D and wo).
K_INLINE float vol_phase_eval1(VolClosure v, uint i, float cos_theta)
{
    float4 p = v.ph[i];
    switch (vol_phase_type(v, i)) {
    case K_PHASE_HG: return phase_hg_cy(cos_theta, p.y);
    case K_PHASE_FF: return phase_ff(cos_theta, make_float3(p.y, p.z, p.w));
    case K_PHASE_DRAINE: return phase_draine(cos_theta, p.y, p.z);
    default: return phase_rayleigh(cos_theta);
    }
}

// The mixture for light samples: sum of sw_i p_i / sum of sw_i
// (_volume_shader_phase_eval_mis). D: propagation direction.
K_INLINE float vol_phase_eval(VolClosure v, float3 D, float3 wo)
{
    float c = dot(D, wo);
    float sum = 0.0f, sw = 0.0f;
    for (uint i = 0u; i < K_VOL_PHASES; i++) {
        if (i >= v.n)
            break;
        sum += vol_phase_eval1(v, i, c) * v.ph[i].x;
        sw += v.ph[i].x;
    }
    return sw > 0.0f ? sum / sw : 0.0f;
}

// Picks a closure by sample weight (volume_shader_phase_pick, reusing u.x)
// and samples it; pdf is that closure's alone, as Cycles' forward MIS pdf.
// The weight eval / pdf is 1.
K_INLINE float3 vol_phase_sample(VolClosure v, float3 D, float2 u, K_OUT(float) pdf)
{
    uint pick = 0u;
    if (v.n > 1u) {
        float sum = v.ph[0].x;
        for (uint i = 1u; i < K_VOL_PHASES; i++) {
            if (i >= v.n)
                break;
            sum += v.ph[i].x;
            float thresh = v.ph[i].x / sum;
            if (u.x < thresh) {
                pick = i;
                u.x /= thresh;
            } else {
                u.x = (u.x - thresh) / (1.0f - thresh);
            }
        }
    }
    float4 p = v.ph[pick];
    float c;
    switch (vol_phase_type(v, pick)) {
    case K_PHASE_HG: c = phase_hg_cy_cos(p.y, u.x); break;
    case K_PHASE_FF: c = phase_ff_cos(make_float3(p.y, p.z, p.w), u.x); break;
    case K_PHASE_DRAINE: c = phase_draine_cos(p.y, p.z, u.x); break;
    default: c = phase_rayleigh_cos(u.x); break;
    }
    pdf = vol_phase_eval1(v, pick, c);
    return phase_sample_direction(D, c, u.y);
}

K_NAMESPACE_END

#endif
