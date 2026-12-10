// Subsurface closure setup, ported from Cycles 5.2 (closure/bssrdf.h,
// integrator/subsurface.h): the skin radius adjustment and the refractive
// entry bounce. The random walk itself is in kernel/subsurface.h.

#ifndef HELIOS_KERNEL_BSSRDF_H
#define HELIOS_KERNEL_BSSRDF_H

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

// ---------------------------------------------------------------- entry

// Direction into the surface: refraction through a GGX microfacet normal
// (no shadowing terms, as in Cycles). Skin: half the time a cosine
// direction instead, and a fixed roughness (alpha = 1, set up earlier).
K_INLINE bool subsurface_entry_bounce(Bsdf b, float3 wi, float u1, float u2, K_OUT(float3) wo)
{
    float3 N = b.Nv;
    if (b.sss_skin != 0u) {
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
