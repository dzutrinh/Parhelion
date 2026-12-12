// Subsurface closure setup, ported from Cycles 5.2 (closure/bssrdf.h,
// integrator/subsurface.h; Apache-2.0): the skin radius adjustment, the
// Christensen-Burley profile and the refractive entry bounce. The random
// walk and the Burley disk probe are in kernel/subsurface.h.

#ifndef PARHELION_KERNEL_BSSRDF_H
#define PARHELION_KERNEL_BSSRDF_H

#include "bsdf.h"

K_NAMESPACE_BEGIN

#define K_SSS_MIN_RADIUS 1e-8f

// ---------------------------------------------------------------- setup

// Jensen's dipole: diffuse reflectance for reduced albedo alpha_prime.
K_INLINE float bssrdf_dipole_compute_Rd(float alpha_prime, float fourthirdA)
{
    float s = sqrt(3.0f * (1.0f - alpha_prime));
    return 0.5f * alpha_prime * (1.0f + exp(-fourthirdA * s)) * exp(-s);
}

// Inverse of bssrdf_dipole_compute_Rd by bisection.
K_INLINE float bssrdf_dipole_compute_alpha_prime(float rd, float fourthirdA)
{
    if (rd < 1e-4f)
        return 0.0f;
    if (rd >= 0.995f)
        return 0.999999f;
    float x0 = 0.0f, x1 = 1.0f, xmid = 0.5f;
    for (int i = 0; i < 12; i++) {
        xmid = 0.5f * (x0 + x1);
        if (bssrdf_dipole_compute_Rd(xmid, fourthirdA) < rd)
            x0 = xmid;
        else
            x1 = xmid;
    }
    return xmid;
}

// Skin mode scales the radius by the dipole's albedo inversion.
K_INLINE float3 bssrdf_skin_radius(float3 radius, float3 albedo, float ior)
{
    float inv_eta = 1.0f / ior;
    float F_dr = inv_eta * (-1.440f * inv_eta + 0.710f) + 0.668f + 0.0636f * ior;
    float fourthirdA = (4.0f / 3.0f) * (1.0f + F_dr) / (1.0f - F_dr);
    float3 r;
    r.x = radius.x * sqrt(3.0f * (1.0f - bssrdf_dipole_compute_alpha_prime(albedo.x, fourthirdA)));
    r.y = radius.y * sqrt(3.0f * (1.0f - bssrdf_dipole_compute_alpha_prime(albedo.y, fourthirdA)));
    r.z = radius.z * sqrt(3.0f * (1.0f - bssrdf_dipole_compute_alpha_prime(albedo.z, fourthirdA)));
    return r;
}

// ---------------------------------------------------------------- Christensen-Burley

// Approximate Reflectance Profiles (Christensen and Burley 2015), as
// Cycles samples it: per channel a normalised profile of scaled radius d,
// truncated at 16 d. The albedo is in the lobe weight, not here.
#define K_BURLEY_TRUNCATE 16.0f
#define K_BURLEY_TRUNCATE_CDF 0.9963790093708328f // cdf(K_BURLEY_TRUNCATE)

// Cycles' bssrdf_setup_radius: scaled so Burley looks like it did before.
K_INLINE float3 bssrdf_burley_radius(float3 radius) { return radius * (0.25f * K_INV_PI); }

K_INLINE float bssrdf_burley_eval(float d, float r)
{
    if (r >= K_BURLEY_TRUNCATE * d)
        return 0.0f;
    float exp_r_3_d = exp(-r / (3.0f * d));
    float exp_r_d = exp_r_3_d * exp_r_3_d * exp_r_3_d;
    return (exp_r_d + exp_r_3_d) / (4.0f * d);
}

K_INLINE float bssrdf_burley_pdf(float d, float r)
{
    if (r == 0.0f)
        return 0.0f;
    return bssrdf_burley_eval(d, r) * (1.0f / K_BURLEY_TRUNCATE_CDF);
}

// Radius (in units of d) at which the profile's CDF is xi: Newton-Raphson
// from a fitted first guess.
K_INLINE float bssrdf_burley_root_find(float xi)
{
    float r = xi <= 0.9f ? exp(xi * xi * 2.4f) - 1.0f : 15.0f;
    for (int i = 0; i < 10; i++) {
        float exp_r_3 = exp(-r / 3.0f);
        float exp_r = exp_r_3 * exp_r_3 * exp_r_3;
        float f = 1.0f - 0.25f * exp_r - 0.75f * exp_r_3 - xi;
        float f_ = 0.25f * exp_r + 0.25f * exp_r_3;
        if (fabs(f) < 1e-6f || f_ == 0.0f)
            break;
        r = max(r - f / f_, 0.0f);
    }
    return r;
}

K_INLINE float bssrdf_num_channels(float3 radius)
{
    return (radius.x > 0.0f ? 1.0f : 0.0f) + (radius.y > 0.0f ? 1.0f : 0.0f) + (radius.z > 0.0f ? 1.0f : 0.0f);
}

// Disk radius r and half chord h (h^2 + r^2 = (16 d)^2) for a channel
// picked uniformly among those with a radius.
K_INLINE void bssrdf_sample(float3 radius, float xi, K_OUT(float) r, K_OUT(float) h)
{
    xi *= bssrdf_num_channels(radius);
    float d = 0.0f, sum = 0.0f;
    for (int i = 0; i < 3; i++) {
        float ci = i == 0 ? radius.x : (i == 1 ? radius.y : radius.z);
        if (ci > 0.0f) {
            if (xi < sum + 1.0f) {
                xi -= sum;
                d = ci;
                break;
            }
            sum += 1.0f;
        }
    }
    float Rm = K_BURLEY_TRUNCATE * d;
    r = bssrdf_burley_root_find(xi * K_BURLEY_TRUNCATE_CDF) * d;
    h = sqrt(max(Rm * Rm - r * r, 0.0f));
}

K_INLINE float3 bssrdf_eval(float3 radius, float r)
{
    return make_float3(bssrdf_burley_pdf(radius.x, r), bssrdf_burley_pdf(radius.y, r), bssrdf_burley_pdf(radius.z, r));
}

K_INLINE float bssrdf_pdf(float3 radius, float r)
{
    float3 p = bssrdf_eval(radius, r);
    return (p.x + p.y + p.z) / bssrdf_num_channels(radius);
}

// ---------------------------------------------------------------- entry

// Direction into the surface: refraction through a GGX microfacet normal
// (no shadowing terms, as in Cycles). Skin: half the time a cosine
// direction instead, and a fixed roughness (alpha = 1, set up earlier).
K_INLINE bool subsurface_entry_bounce(Bsdf b, float3 wi, float u1, float u2, K_OUT(float3) wo)
{
    float3 N = b.Nv;
    if (b.sss_method == K_SSS_METHOD_SKIN) {
        if (u1 < 0.5f) {
            u1 *= 2.0f;
            float2 d = sample_disk(u1, u2);
            float3 X, Y;
            make_basis(-N, X, Y);
            float z = sqrt(max(0.0f, 1.0f - dot(d, d)));
            wo = X * d.x + Y * d.y - N * z;
            return true;
        }
        u1 = 2.0f * (u1 - 0.5f);
    }
    float cos_NI = dot(N, wi);
    if (cos_NI <= 0.0f)
        return false;
    float3 X, Y;
    make_basis(N, X, Y);
    float3 lI = make_float3(dot(X, wi), dot(Y, wi), cos_NI);
    float3 lH = ggx_sample_vndf(lI, b.sss_alpha, b.sss_alpha, u1, u2);
    float3 H = X * lH.x + Y * lH.y + N * lH.z;
    float cos_HI = dot(H, wi);
    float neta = 1.0f / b.sss_ior;
    float arg = 1.0f - sqr(neta) * (1.0f - sqr(cos_HI));
    float dnp = max(sqrt(max(arg, 0.0f)), 1e-7f);
    float nK = neta * cos_HI - dnp;
    wo = H * nK - wi * neta;
    return true;
}

K_NAMESPACE_END

#endif
