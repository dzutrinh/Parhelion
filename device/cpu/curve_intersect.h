#pragma once

// Ray-curve intersection for the CPU build (M6 step 5): Cycles 5.3's own
// curve intersector (kernel/geom/curve_intersect.h, from Embree), which
// Cycles uses where the hardware has none. Metal intersects curves itself.
// Thick Catmull-Rom curves: recursive subdivision into bounding cylinders,
// then Newton iterations; ribbons: N flat quads facing the ray; linear
// thick curves: cone-sphere. All in ray-relative coordinates, as in Cycles.

#include "kernel/compat.h"
#include "kernel/gsplat.h"

#include <cfloat>
#include <cmath>

namespace parhelion::curve {

using kernel::float2;
using kernel::float3;
using kernel::float4;

struct CurveHit {
    float t, u, v;
};

inline float3 xyz(float4 p) { return float3{p.x, p.y, p.z}; }
inline float sq(float x) { return x * x; }
inline float len3(float3 v) { return std::sqrt(simd::dot(v, v)); }

inline float4 catmull_rom_eval(const float4 c[4], float u)
{
    const float t = u, s = 1.0f - u;
    const float n0 = -t * s * s;
    const float n1 = 2.0f + t * t * (3.0f * t - 5.0f);
    const float n2 = 2.0f + s * s * (3.0f * s - 5.0f);
    const float n3 = -s * t * t;
    return 0.5f * (c[0] * n0 + c[1] * n1 + c[2] * n2 + c[3] * n3);
}

inline float4 catmull_rom_derivative(const float4 c[4], float u)
{
    const float t = u, s = 1.0f - u;
    const float n0 = -s * s + 2.0f * s * t;
    const float n1 = 2.0f * t * (3.0f * t - 5.0f) + 3.0f * t * t;
    const float n2 = 2.0f * s * (3.0f * t + 2.0f) - 3.0f * s * s;
    const float n3 = -2.0f * s * t + t * t;
    return 0.5f * (c[0] * n0 + c[1] * n1 + c[2] * n2 + c[3] * n3);
}

inline float4 catmull_rom_derivative2(const float4 c[4], float u)
{
    const float t = u;
    return c[0] * (-3.0f * t + 2.0f) + c[1] * (9.0f * t - 5.0f) + c[2] * (-9.0f * t + 4.0f) + c[3] * (3.0f * t - 1.0f);
}

// ---------------------------------------------------------------- thick

inline float3 dnormalize(float3 p, float3 dp)
{
    const float pp = simd::dot(p, p), pdp = simd::dot(p, dp);
    return (pp * dp - pdp * p) / (pp * std::sqrt(pp));
}

inline float sqr_point_to_line_distance(float3 PmQ0, float3 Q1mQ0)
{
    const float3 N = simd::cross(PmQ0, Q1mQ0);
    return simd::dot(N, N) / simd::dot(Q1mQ0, Q1mQ0);
}

inline bool cylinder_intersect(float3 start, float3 end, float radius, float3 ray_D, float2* t_o, float* u0_o,
                               float* u1_o)
{
    const float rl = 1.0f / len3(end - start);
    const float3 P0 = start;
    const float3 dP = (end - start) * rl;
    const float3 O = -P0;
    const float3 dO = ray_D;
    const float dOdO = simd::dot(dO, dO), OdO = simd::dot(dO, O), OO = simd::dot(O, O);
    const float dOz = simd::dot(dP, dO), Oz = simd::dot(dP, O);
    const float A = dOdO - sq(dOz);
    const float B = 2.0f * (OdO - dOz * Oz);
    const float C = OO - sq(Oz) - sq(radius);
    const float D = B * B - 4.0f * A * C;
    if (!(D >= 0.0f)) {
        *t_o = float2{FLT_MAX, -FLT_MAX};
        return false;
    }
    const float eps = 16.0f * FLT_EPSILON * std::max(std::fabs(dOdO), std::fabs(sq(dOz)));
    if (std::fabs(A) < eps) {
        *t_o = float2{-FLT_MAX, FLT_MAX};
        return C <= 0.0f;
    }
    const float Q = std::sqrt(D);
    const float rcp_2A = 1.0f / (2.0f * A);
    const float t0 = (-B - Q) * rcp_2A, t1 = (-B + Q) * rcp_2A;
    *u0_o = (t0 * dOz + Oz) * rl;
    *u1_o = (t1 * dOz + Oz) * rl;
    *t_o = float2{t0, t1};
    return true;
}

inline float2 half_plane_intersect(float3 P, float3 N, float3 ray_D)
{
    const float ON = simd::dot(-P, N), DN = simd::dot(ray_D, N);
    const bool eps = std::fabs(DN) < 1e-18f;
    const float t = -ON / DN;
    return float2{(eps || DN < 0.0f) ? -FLT_MAX : t, (eps || DN > 0.0f) ? FLT_MAX : t};
}

constexpr int kBezierSubdivisions = 3;
constexpr int kBezierSubdivisionsUnstable = kBezierSubdivisions + 1;
constexpr int kBezierSteps = 2;
constexpr int kJacobianIterations = 5;

inline bool curve_intersect_iterative(float3 ray_D, float ray_tmin, float* ray_tmax, float dt, const float4 c[4],
                                      float u, float t, CurveHit* hit)
{
    const float length_ray_D = len3(ray_D);
    const float4 box_min = simd::min(simd::min(c[0], c[1]), simd::min(c[2], c[3]));
    // Cycles' expression (min of c[0], c[1] in the max), kept.
    const float4 box_max = simd::max(simd::min(c[0], c[1]), simd::max(c[2], c[3]));
    const float4 box_abs = simd::max(simd::abs(box_min), simd::abs(box_max));
    const float P_err = 16.0f * FLT_EPSILON * std::max(box_abs.x, std::max(box_abs.y, std::max(box_abs.z, box_abs.w)));
    const float radius_max = box_max.w;

    for (int i = 0; i < kJacobianIterations; i++) {
        const float3 Q = ray_D * t;
        const float3 dQdt = ray_D;
        const float Q_err = 16.0f * FLT_EPSILON * length_ray_D * t;
        const float4 P4 = catmull_rom_eval(c, u);
        const float4 dPdu4 = catmull_rom_derivative(c, u);
        const float3 P = xyz(P4), dPdu = xyz(dPdu4);
        const float radius = P4.w, dradiusdu = dPdu4.w;
        const float3 ddPdu = xyz(catmull_rom_derivative2(c, u));
        const float3 R = Q - P;
        const float len_R = len3(R);
        const float R_err = std::max(Q_err, P_err);
        const float3 dRdu = -dPdu, dRdt = dQdt;
        const float3 T = simd::normalize(dPdu);
        const float3 dTdu = dnormalize(dPdu, ddPdu);
        const float cos_err = P_err / len3(dPdu);
        const float f = simd::dot(R, T);
        const float f_err = len_R * P_err + R_err + cos_err * (1.0f + len_R);
        const float dfdu = simd::dot(dRdu, T) + simd::dot(R, dTdu);
        const float dfdt = simd::dot(dRdt, T);
        const float K = simd::dot(R, R) - sq(f);
        const float dKdu = simd::dot(R, dRdu) - f * dfdu;
        const float dKdt = simd::dot(R, dRdt) - f * dfdt;
        const float rsqrt_K = 1.0f / std::sqrt(K);
        const float g = std::sqrt(K) - radius;
        const float g_err = R_err + f_err + 16.0f * FLT_EPSILON * radius_max;
        const float dgdu = dKdu * rsqrt_K - dradiusdu;
        const float dgdt = dKdt * rsqrt_K;
        const float invdet = 1.0f / (dfdu * dgdt - dgdu * dfdt);
        u -= (dgdt * f - dfdt * g) * invdet;
        t -= (-dgdu * f + dfdu * g) * invdet;
        if (std::fabs(f) < f_err && std::fabs(g) < g_err) {
            t += dt;
            if (!(t >= ray_tmin && t <= *ray_tmax))
                return false;
            if (!(u >= 0.0f && u <= 1.0f))
                return false;
            // Back faces culled.
            const float3 Rn = simd::normalize(Q - P);
            const float3 U = dradiusdu * Rn + dPdu;
            const float3 V = simd::cross(dPdu, Rn);
            const float3 Ng = simd::cross(V, U);
            if (simd::dot(ray_D, Ng) > 0.0f)
                return false;
            *ray_tmax = t;
            hit->t = t;
            hit->u = u;
            hit->v = 0.0f;
            return true;
        }
    }
    return false;
}

inline bool curve_intersect_recursive(float3 ray_P, float3 ray_D, float ray_tmin, float ray_tmax, float4 c[4],
                                      CurveHit* hit)
{
    const float3 center = xyz(0.25f * (c[0] + c[1] + c[2] + c[3]));
    const float dt = simd::dot(center - ray_P, ray_D) / simd::dot(ray_D, ray_D);
    const float3 ref = ray_P + ray_D * dt;
    const float4 ref4{ref.x, ref.y, ref.z, 0.0f};
    for (int k = 0; k < 4; k++)
        c[k] -= ref4;
    const float step_size = 1.0f / float(kBezierSteps);
    int depth = 0;
    struct {
        float u0, u1;
        int i;
    } stack[kBezierSubdivisionsUnstable];
    bool found = false;
    float u0 = 0.0f, u1 = 1.0f;
    int i = 0;
    while (true) {
        for (; i < kBezierSteps; i++) {
            const float step = i * step_size;
            const float dscale = (u1 - u0) * (1.0f / 3.0f) * step_size;
            const float vu0 = u0 + (u1 - u0) * step;
            const float vu1 = u0 + (u1 - u0) * (step + step_size);
            const float4 P0 = catmull_rom_eval(c, vu0);
            const float4 dP0du = dscale * catmull_rom_derivative(c, vu0);
            const float4 P3 = catmull_rom_eval(c, vu1);
            const float4 dP3du = dscale * catmull_rom_derivative(c, vu1);
            const float4 P1 = P0 + dP0du;
            const float4 P2 = P3 - dP3du;
            const float rr1 = sqr_point_to_line_distance(xyz(dP0du), xyz(P3 - P0));
            const float rr2 = sqr_point_to_line_distance(xyz(dP3du), xyz(P3 - P0));
            const float maxr12 = std::sqrt(std::max(rr1, rr2));
            float r_outer = std::max(std::max(P0.w, P1.w), std::max(P2.w, P3.w)) + maxr12;
            float r_inner = std::min(std::min(P0.w, P1.w), std::min(P2.w, P3.w)) - maxr12;
            r_outer = (1.0f + 2.0f * FLT_EPSILON) * r_outer;
            r_inner = std::max(0.0f, (1.0f - 2.0f * FLT_EPSILON) * r_inner);

            float2 tc_outer;
            float u_outer0 = 0.0f, u_outer1 = 0.0f;
            if (!cylinder_intersect(xyz(P0), xyz(P3), r_outer, ray_D, &tc_outer, &u_outer0, &u_outer1))
                continue;
            float2 tp{std::max(ray_tmin - dt, tc_outer.x), std::min(ray_tmax - dt, tc_outer.y)};
            const float2 h0 = half_plane_intersect(xyz(P0), xyz(dP0du), ray_D);
            tp = float2{std::max(tp.x, h0.x), std::min(tp.y, h0.y)};
            const float2 h1 = half_plane_intersect(xyz(P3), -xyz(dP3du), ray_D);
            tp = float2{std::max(tp.x, h1.x), std::min(tp.y, h1.y)};
            if (!(tp.x <= tp.y))
                continue;
            u_outer0 = std::clamp(u_outer0, 0.0f, 1.0f);
            u_outer1 = std::clamp(u_outer1, 0.0f, 1.0f);
            u_outer0 = u0 + (u1 - u0) * ((step + u_outer0) * (1.0f / float(kBezierSteps + 1)));
            u_outer1 = u0 + (u1 - u0) * ((step + u_outer1) * (1.0f / float(kBezierSteps + 1)));

            float2 tc_inner;
            float u_inner0, u_inner1;
            cylinder_intersect(xyz(P0), xyz(P3), r_inner, ray_D, &tc_inner, &u_inner0, &u_inner1);
            const float eps = 0.001f;
            const float2 tp0{tp.x, std::min(tp.y, tc_inner.x)};
            const float2 tp1{std::max(tp.x, tc_inner.y), tp.y};
            const bool valid0 = (tp0.x - tp0.y) < eps;
            const bool valid1 = (tp1.x - tp1.y) < eps;
            if (!(valid0 || valid1))
                continue;
            bool recurse = false;
            if (valid0) {
                if (depth >= kBezierSubdivisionsUnstable)
                    found |= curve_intersect_iterative(ray_D, ray_tmin, &ray_tmax, dt, c, u_outer0, tp0.x, hit);
                else
                    recurse = true;
            }
            const float t1 = tp1.x + dt;
            if (valid1 && (t1 >= ray_tmin && t1 <= ray_tmax)) {
                if (depth >= kBezierSubdivisionsUnstable)
                    found |= curve_intersect_iterative(ray_D, ray_tmin, &ray_tmax, dt, c, u_outer1, tp1.y, hit);
                else
                    recurse = true;
            }
            if (recurse) {
                stack[depth].u0 = u0;
                stack[depth].u1 = u1;
                stack[depth].i = i + 1;
                depth++;
                u0 = vu0;
                u1 = vu1;
                i = -1;
            }
        }
        if (depth > 0) {
            depth--;
            u0 = stack[depth].u0;
            u1 = stack[depth].u1;
            i = stack[depth].i;
        } else
            break;
    }
    return found;
}

// ---------------------------------------------------------------- ribbons

inline bool cylinder_culling_test(float2 p1, float2 p2, float r)
{
    const float2 dp = p2 - p1;
    const float num = dp.x * p1.y - dp.y * p1.x;
    return num * num <= r * r * simd::dot(dp, dp);
}

inline bool ribbon_intersect_quad(float ray_tmin, float ray_tmax, float3 va, float3 vb, float3 vc, float3 vd, float* u_o,
                                  float* v_o, float* t_o)
{
    const float3 D{0.0f, 0.0f, 1.0f};
    const float3 edb = vb - vd;
    const float WW = simd::dot(simd::cross(vd, edb), D);
    const float3 v0 = (WW <= 0.0f) ? va : vc;
    const float3 v1 = (WW <= 0.0f) ? vb : vd;
    const float3 v2 = (WW <= 0.0f) ? vd : vb;
    const float3 e0 = v2 - v0, e1 = v0 - v1;
    const float U = simd::dot(simd::cross(v0, e0), D);
    const float V = simd::dot(simd::cross(v1, e1), D);
    if (!(std::max(U, V) <= 0.0f))
        return false;
    const float3 Ng = simd::cross(e1, e0);
    const float den = simd::dot(Ng, D);
    const float rcpDen = 1.0f / den;
    const float t = rcpDen * simd::dot(v0, Ng);
    if (!(t >= ray_tmin && t <= ray_tmax))
        return false;
    if (!(den != 0.0f))
        return false;
    *t_o = t;
    *u_o = U * rcpDen;
    *v_o = V * rcpDen;
    *u_o = (WW <= 0.0f) ? *u_o : 1.0f - *u_o;
    *v_o = (WW <= 0.0f) ? *v_o : 1.0f - *v_o;
    return true;
}

inline bool ribbon_intersect(float3 ray_org, float3 ray_D, float ray_tmin, float ray_tmax, int N, float4 c[4],
                             CurveHit* hit)
{
    const float ray_D_invlen = 1.0f / len3(ray_D);
    float3 rs[3];
    {
        const float3 D = ray_D * ray_D_invlen;
        const float3 dx0{0.0f, D.z, -D.y}, dx1{-D.z, 0.0f, D.x};
        rs[0] = simd::normalize(simd::dot(dx0, dx0) > simd::dot(dx1, dx1) ? dx0 : dx1);
        rs[1] = simd::normalize(simd::cross(D, rs[0]));
        rs[2] = D * ray_D_invlen;
    }
    for (int k = 0; k < 4; k++) {
        const float3 P = xyz(c[k]) - ray_org;
        c[k] = float4{simd::dot(rs[0], P), simd::dot(rs[1], P), simd::dot(rs[2], P), c[k].w};
    }
    const float4 mx = simd::max(simd::max(simd::abs(c[0]), simd::abs(c[1])), simd::max(simd::abs(c[2]), simd::abs(c[3])));
    const float eps = 4.0f * FLT_EPSILON * std::max(std::max(mx.x, mx.y), std::max(mx.z, mx.w));
    const float step_size = 1.0f / float(N);
    auto reduce_max_abs = [](float3 v) { return std::max(std::fabs(v.x), std::max(std::fabs(v.y), std::fabs(v.z))); };

    float4 p0 = catmull_rom_eval(c, 0.0f);
    float3 dp0dt = xyz(catmull_rom_derivative(c, 0.0f));
    if (reduce_max_abs(dp0dt) < eps)
        dp0dt = xyz(catmull_rom_eval(c, step_size) - p0);
    float3 wn0 = simd::normalize(float3{dp0dt.y, -dp0dt.x, 0.0f}) * p0.w;
    for (int i = 0; i < N; i++) {
        const float u = i * step_size;
        const float4 p1 = catmull_rom_eval(c, u + step_size);
        const bool valid = cylinder_culling_test(float2{p0.x, p0.y}, float2{p1.x, p1.y}, std::max(p0.w, p1.w));
        float3 dp1dt = xyz(catmull_rom_derivative(c, u + step_size));
        dp1dt = (reduce_max_abs(dp1dt) < eps) ? xyz(p1 - p0) : dp1dt;
        const float3 wn1 = simd::normalize(float3{dp1dt.y, -dp1dt.x, 0.0f}) * p1.w;
        if (valid) {
            const float3 lp0 = xyz(p0) + wn0, lp1 = xyz(p1) + wn1;
            const float3 up0 = xyz(p0) - wn0, up1 = xyz(p1) - wn1;
            float vu, vv, vt;
            bool valid0 = ribbon_intersect_quad(ray_tmin, ray_tmax, lp0, lp1, up1, up0, &vu, &vv, &vt);
            if (valid0) {
                // Self intersections ignored, as Cycles.
                const float r = p0.w + (p1.w - p0.w) * vu;
                valid0 = vt > 2.0f * r * ray_D_invlen;
                if (valid0) {
                    hit->t = vt;
                    hit->u = u + vu * step_size;
                    hit->v = 2.0f * vv - 1.0f;
                    return true;
                }
            }
        }
        p0 = p1;
        wn0 = wn1;
    }
    return false;
}

// ---------------------------------------------------------------- linear

inline bool cone_sphere_intersect(const float4 c[4], float3 ray_D, float* t_o, float* u_o)
{
    const float r0 = c[1].w, r1 = c[2].w;
    const float dr = r1 - r0, r0dr = r0 * dr;
    const float3 P0 = xyz(c[1]), P1 = xyz(c[2]);
    const float3 dP = P1 - P0;
    const float3 O = -P0;
    const float3 dO = ray_D;
    const float dOdO = simd::dot(dO, dO), OdO = simd::dot(dO, O), OO = simd::dot(O, O);
    const float dOz = simd::dot(dP, dO), Oz = simd::dot(dP, O);
    const float dPdP = simd::dot(dP, dP);
    const float yp = Oz + r0dr;
    const float g = dPdP - sq(dr);
    const float A = g * dOdO - sq(dOz);
    const float B = 2.0f * (g * OdO - dOz * yp);
    const float C = g * OO - sq(Oz) - sq(r0) * dPdP - 2.0f * r0dr * Oz;
    const float D = B * B - 4.0f * A * C;
    if (!(D >= 0.0f)) {
        *t_o = FLT_MAX;
        return false;
    }
    if (std::fabs(A) < 1e-18f) {
        *t_o = -FLT_MAX;
        return false;
    }
    const float Q = std::sqrt(D);
    const float rcp_2A = 1.0f / (2.0f * A);
    const float t0 = (-B - Q) * rcp_2A;
    const float y0 = yp + t0 * dOz;
    float t = FLT_MAX;
    if ((y0 > -FLT_EPSILON) && (y0 <= g) && (g > 0.0f)) {
        t = t0;
        *u_o = std::clamp(y0 / g, 0.0f, 1.0f);
    }
    {
        const float3 O1 = -P1;
        const float O1dO = simd::dot(O1, dO);
        const float h2 = sq(O1dO) - dOdO * (simd::dot(O1, O1) - sq(r1));
        if (h2 >= 0.0f) {
            const float rhs1 = std::sqrt(h2);
            const float t_sph1 = (-O1dO - rhs1) * (1.0f / dOdO);
            const float r2 = c[3].w;
            const float3 P2 = xyz(c[3]);
            const float y2 = simd::dot((t_sph1 * dO) - P1, (P2 - P1));
            const float cap2 = -(r1 * (r2 - r1));
            if ((t_sph1 <= t) && (yp + t_sph1 * dOz) > g && !(y2 > cap2)) {
                t = t_sph1;
                *u_o = 1.0f;
            }
        }
    }
    if (simd::all(c[0] == c[1])) {
        const float h2 = sq(OdO) - dOdO * (simd::dot(O, O) - sq(r0));
        if (h2 >= 0.0f) {
            const float rhs1 = std::sqrt(h2);
            const float t_sph0 = (-OdO - rhs1) * (1.0f / dOdO);
            if ((t_sph0 <= t) && (yp + t_sph0 * dOz) < 0) {
                t = t_sph0;
                *u_o = 0.0f;
            }
        }
    }
    *t_o = t;
    return t != FLT_MAX;
}

inline bool linear_curve_intersect(float3 ray_P, float3 ray_D, float ray_tmin, float ray_tmax, float4 c[4],
                                   CurveHit* hit)
{
    const float3 center = xyz(0.5f * (c[1] + c[2]));
    const float dt = simd::dot(center - ray_P, ray_D) / simd::dot(ray_D, ray_D);
    const float3 ref = ray_P + ray_D * dt;
    const float4 ref4{ref.x, ref.y, ref.z, 0.0f};
    for (int k = 0; k < 4; k++)
        c[k] -= ref4;
    float t, u = 0.0f;
    if (!cone_sphere_intersect(c, ray_D, &t, &u))
        return false;
    t += dt;
    if (!(t >= ray_tmin && t <= ray_tmax))
        return false;
    hit->t = t;
    hit->u = u;
    hit->v = 0.0f;
    return true;
}

// Cycles' point_intersect_test (geom/point_intersect.h): the sphere's front
// side only; c.xyz the centre, c.w the radius.
inline bool point_intersect(float3 ray_P, float3 ray_D, float ray_tmin, float ray_tmax, float4 c, CurveHit* hit)
{
    const float rd2 = 1.0f / simd::dot(ray_D, ray_D);
    const float3 c0 = xyz(c) - ray_P;
    const float projC0 = simd::dot(c0, ray_D) * rd2;
    const float3 perp = c0 - projC0 * ray_D;
    const float l2 = simd::dot(perp, perp);
    const float r2 = c.w * c.w;
    if (!(l2 <= r2))
        return false;
    const float td = std::sqrt((r2 - l2) * rd2);
    const float t_front = projC0 - td;
    if (!(ray_tmin <= t_front && t_front <= ray_tmax))
        return false;
    hit->t = t_front;
    hit->u = hit->v = 0.0f;
    return true;
}

// A Gaussian splat (kernel/gsplat.h) in world space: c[0] its centre and a
// bounding radius, c[1..3].xyz the rows of the map into its unit space, c[1].w
// its opacity (device/cpu/bvh.cpp). The opacity hash is taken at the world
// position (Cycles: object space), the same statistics with another pattern.
inline bool gsplat_world_intersect(float3 ro, float3 rd, float tmin, float tmax, const float4 c[4], CurveHit* hit)
{
    if (!kernel::gsplat_bound_hit(c[0], ro, rd, tmin, tmax))
        return false;
    float t;
    if (!kernel::gsplat_test(c[0].xyz, c[1].xyz, c[2].xyz, c[3].xyz, c[1].w, ro, rd, tmin, tmax, t))
        return false;
    hit->t = t;
    hit->u = hit->v = 0.0f;
    return true;
}

// A curve segment or point (flags: K_MESH_CURVE_RIBBON, K_MESH_CURVE_LINEAR,
// K_MESH_POINTS, K_MESH_GSPLAT) against a world-space ray.
inline bool segment_intersect(uint32_t flags, float3 ro, float3 rd, float tmin, float tmax, int ribbon_steps, float4 c[4],
                              CurveHit* ch)
{
    return (flags & K_MESH_GSPLAT)         ? gsplat_world_intersect(ro, rd, tmin, tmax, c, ch)
           : (flags & K_MESH_POINTS)       ? point_intersect(ro, rd, tmin, tmax, c[0], ch)
           : (flags & K_MESH_CURVE_RIBBON) ? ribbon_intersect(ro, rd, tmin, tmax, ribbon_steps, c, ch)
           : (flags & K_MESH_CURVE_LINEAR) ? linear_curve_intersect(ro, rd, tmin, tmax, c, ch)
                                           : curve_intersect_recursive(ro, rd, tmin, tmax, c, ch);
}

} // namespace parhelion::curve
