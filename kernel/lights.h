// Lights with a size (M5 step 8, K_FEAT2_LIGHTS): sphere and disk point and
// spot lights, suns with an angular diameter, and rectangle, square, disk
// and ellipse area lights with spread. Sampled by solid angle where Cycles
// does (spheres as cones, rectangles as spherical rectangles), by area
// otherwise (disks facing the point, ellipses), as in Cycles.
//
// Ported from Cycles 5.2 (Blender's bundled source, Apache-2.0):
// kernel/light/point.h, spot.h, sun.h, area.h, common.h and
// kernel/sample/mapping.h. Copyright 2011-2022 Blender Foundation.
//
// Units: KLight::emission.rgb is radiant intensity (W/sr) for point and spot
// lights, irradiance (W/m^2) for suns and radiance for area lights; the
// radiance on a point or spot light's surface is intensity / (pi r^2).
// Lights are not in the acceleration structure: rays that pass a light add
// its emission and go on (Cycles counts it as a transparent bounce), and
// shadow rays ignore lights.

#ifndef PARHELION_KERNEL_LIGHTS_H
#define PARHELION_KERNEL_LIGHTS_H

#include "types.h"
#include "bsdf.h"

K_NAMESPACE_BEGIN

// What a sample or a hit on a light gives: eval_fac times the light's
// emission (and node graph) is the radiance; pdf is per solid angle, without
// the light's selection probability.
struct LampSample {
    float3 wi;      // from the shading point towards the light
    float3 q;       // point on the light (distant: the direction towards it)
    float3 ng;      // the light's normal at q (Cycles' ls->Ng)
    float t;        // distance to q (K_RAY_INF for distant)
    float pdf;      // solid angle
    float eval_fac; // radiance per emission (normalisation, spot blend, spread)
};

K_INLINE uint lamp_frame(KLight l) { return uint(K_FLOAT_AS_INT(l.emission.w)); } // 1 + instance, 0: none

K_INLINE float lamp_smoothstep01(float x)
{
    if (x <= 0.0f)
        return 0.0f;
    if (x >= 1.0f)
        return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

// Cycles' make_orthonormals (the same frame, so samples land where Cycles'
// would for the same numbers).
K_INLINE void lamp_orthonormals(float3 n, K_OUT(float3) a, K_OUT(float3) b)
{
    if (n.x != n.y || n.x != n.z)
        a = make_float3(n.z - n.y, n.x - n.z, n.y - n.x);
    else
        a = make_float3(n.z - n.y, n.x + n.z, -n.y - n.x);
    a = normalize(a);
    b = cross(n, a);
}

K_INLINE float lamp_sin_sqr_to_one_minus_cos(float s_sq)
{
    return s_sq > 0.0004f ? 1.0f - sqrt(max(1.0f - s_sq, 0.0f)) : 0.5f * s_sq;
}

// Uniform direction in the cone of 1 - cos = omc around n (Cycles'
// sample_uniform_cone, concentric).
K_INLINE float3 lamp_sample_cone(float3 n, float omc, float2 u, K_OUT(float) cos_theta, K_OUT(float) pdf)
{
    if (!(omc > 0.0f)) {
        cos_theta = 1.0f;
        pdf = 1.0f;
        return n;
    }
    float2 xy = sample_disk(u.x, u.y);
    float r2 = dot(xy, xy);
    cos_theta = 1.0f - r2 * omc;
    xy *= sqrt(max(omc * (2.0f - omc * r2), 0.0f));
    pdf = 1.0f / (2.0f * K_PI * omc);
    float3 a, b;
    lamp_orthonormals(n, a, b);
    return a * xy.x + b * xy.y + n * cos_theta;
}

K_INLINE float3 lamp_sample_sphere_dir(float2 u)
{
    float z = 1.0f - 2.0f * u.x;
    float r = sqrt(max(1.0f - z * z, 0.0f));
    float phi = 2.0f * K_PI * u.y;
    return make_float3(r * cos(phi), r * sin(phi), z);
}

K_INLINE float3 lamp_sample_cos_hemisphere(float3 n, float2 u, K_OUT(float) pdf)
{
    float2 d = sample_disk(u.x, u.y);
    float c = sqrt(max(1.0f - dot(d, d), 0.0f));
    float3 a, b;
    lamp_orthonormals(n, a, b);
    pdf = c * (1.0f / K_PI);
    return a * d.x + b * d.y + n * c;
}

K_INLINE float lamp_pdf_cos_hemisphere(float3 n, float3 d)
{
    float c = dot(n, d);
    return c > 0.0f ? c * (1.0f / K_PI) : 0.0f;
}

K_INLINE float lamp_area_to_solid_angle(float3 ng, float3 i, float t)
{
    float c = dot(ng, i);
    return c > 0.0f ? t * t / c : 0.0f;
}

K_INLINE bool lamp_ray_sphere(float3 o, float3 d, float tmin, float tmax, float3 c, float r, K_OUT(float) t)
{
    float3 dv = c - o;
    float r_sq = r * r, d_sq = dot(dv, dv), d_cos = dot(dv, d);
    if (d_sq > r_sq && d_cos < 0.0f)
        return false;
    float3 perp = dv - d * d_cos;
    float s_sq = dot(perp, perp);
    if (s_sq > r_sq)
        return false;
    float tt = d_cos - (d_sq - r_sq >= 0.0f ? 1.0f : -1.0f) * sqrt(r_sq - s_sq);
    if (tt > tmin && tt < tmax) {
        t = tt;
        return true;
    }
    return false;
}

K_INLINE bool lamp_ray_disk(float3 o, float3 d, float tmin, float tmax, float3 c, float3 n, float r, K_OUT(float) t)
{
    float dp = dot(o - c, n), ca = dot(n, -d);
    if (dp * ca > 0.0f) {
        float tt = dp / ca;
        if (tt < 0.0f)
            return false;
        float3 q = o + d * tt - c;
        if (dot(q, q) < r * r && tt > tmin && tt < tmax) {
            t = tt;
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------ point, spot

K_INLINE float lamp_spot_atten(KLight l, float3 from_light)
{
    // Cycles' spot_light_to_local and spot_light_attenuation: the cosine in
    // the light's scaled frame (e2.z = (|Z| / |X|)^2; e3.w = (|Z| / |Y|)^2 when it differs).
    float3 r = normalize(from_light);
    float c = dot(r, l.e1.xyz);
    if (l.e3.w > 0.0f) {
        float x = dot(r, l.e3.xyz);
        float y2 = max(1.0f - c * c - x * x, 0.0f);
        c /= sqrt(max(c * c + x * x * l.e2.z + y2 * l.e3.w, 1e-30f));
    } else if (l.e2.z != 1.0f)
        c /= sqrt(max(c * c + (1.0f - c * c) * l.e2.z, 1e-30f));
    c -= l.e2.w;
    return l.e2.x > 0.0f ? lamp_smoothstep01(c / l.e2.x) : (c > 0.0f ? 1.0f : 0.0f);
}

K_INLINE float lamp_point_invarea(float r) { return r > 0.0f ? 1.0f / (r * r * K_PI) : 1.0f; }

// pdf of sampling a sphere light from distance^2 d_sq (outside), or of the
// directions used inside it.
K_INLINE float lamp_sphere_pdf(KLight l, bool spot, float d_sq, float r_sq, float3 n, float3 d, bool transmits)
{
    if (d_sq > r_sq) {
        float omc = lamp_sin_sqr_to_one_minus_cos(r_sq / d_sq);
        if (spot)
            omc = min(omc, 1.0f - l.e1.w);
        return 1.0f / (2.0f * K_PI * omc);
    }
    return transmits ? 1.0f / (4.0f * K_PI) : lamp_pdf_cos_hemisphere(n, d);
}

K_INLINE bool lamp_point_sample(KLight l, uint lflags, bool spot, float3 p, float3 n, bool transmits, float2 u,
                                K_OUT(LampSample) ls)
{
    float3 co = l.p0.xyz;
    float r = l.e2.y, r_sq = r * r;
    float3 light_n = p - co;
    float d_sq = dot(light_n, light_n);
    float d = sqrt(d_sq);
    if (!(d > 0.0f))
        return false;
    light_n *= 1.0f / d;
    ls.eval_fac = lamp_point_invarea(r);
    if ((lflags & K_LF_SPHERE) != 0u) {
        float cos_theta;
        bool have_t = false;
        if (d_sq > r_sq) {
            float omc = lamp_sin_sqr_to_one_minus_cos(r_sq / d_sq);
            float omc_spread = 1.0f - l.e1.w;
            if (!spot || omc < omc_spread) {
                ls.wi = lamp_sample_cone(-light_n, omc, u, cos_theta, ls.pdf);
            } else {
                // The spot's cone is narrower than the sphere seen from p.
                ls.wi = lamp_sample_cone(-l.e1.xyz, omc_spread, u, cos_theta, ls.pdf);
                if (!lamp_ray_sphere(p, ls.wi, 0.0f, 3.4e38f, co, r, ls.t))
                    return false;
                have_t = true;
            }
        } else if (transmits) {
            ls.wi = lamp_sample_sphere_dir(u);
            ls.pdf = 1.0f / (4.0f * K_PI);
            cos_theta = -dot(ls.wi, light_n);
        } else {
            ls.wi = lamp_sample_cos_hemisphere(n, u, ls.pdf);
            cos_theta = -dot(ls.wi, light_n);
        }
        if (spot && d_sq > r_sq) {
            ls.eval_fac *= lamp_spot_atten(l, -ls.wi);
            if (ls.eval_fac == 0.0f)
                return false;
        }
        if (!have_t)
            ls.t = d * cos_theta - (d_sq - r_sq >= 0.0f ? 1.0f : -1.0f) *
                                       sqrt(max(r_sq - d_sq + d_sq * cos_theta * cos_theta, 0.0f));
        // Remapped onto the sphere (precision with small radii).
        ls.ng = normalize(p + ls.wi * ls.t - co);
        ls.q = co + ls.ng * r;
    } else {
        // Disk facing the shading point (Soft Falloff).
        float3 q = co;
        if (r_sq > 0.0f) {
            float3 a, b;
            lamp_orthonormals(light_n, a, b);
            float2 xy = sample_disk(u.x, u.y);
            q += (a * xy.x + b * xy.y) * r;
        }
        float3 dq = q - p;
        ls.t = length(dq);
        if (!(ls.t > 0.0f))
            return false;
        ls.wi = dq * (1.0f / ls.t);
        ls.q = q;
        ls.ng = -ls.wi;
        if (spot) {
            ls.eval_fac *= lamp_spot_atten(l, -ls.wi);
            if (ls.eval_fac == 0.0f)
                return false;
        }
        ls.pdf = lamp_point_invarea(r) * lamp_area_to_solid_angle(light_n, -ls.wi, ls.t);
    }
    return ls.pdf > 0.0f;
}

// A ray from p along d hit the light at t (lamp_intersect): eval_fac and pdf.
K_INLINE void lamp_point_eval(KLight l, uint lflags, bool spot, float3 p, float3 d, float t, float3 n, bool transmits,
                              K_OUT(float) eval_fac, K_OUT(float) pdf)
{
    float3 co = l.p0.xyz;
    float r = l.e2.y, r_sq = r * r;
    eval_fac = lamp_point_invarea(r);
    float3 pc = p - co;
    float d_sq = dot(pc, pc);
    if ((lflags & K_LF_SPHERE) != 0u) {
        pdf = lamp_sphere_pdf(l, spot, d_sq, r_sq, n, d, transmits);
        if (spot && d_sq > r_sq)
            eval_fac *= lamp_spot_atten(l, -d);
    } else {
        float3 light_n = normalize(pc);
        pdf = lamp_point_invarea(r) * lamp_area_to_solid_angle(light_n, -d, t);
        if (spot)
            eval_fac *= lamp_spot_atten(l, -d);
    }
}

K_INLINE bool lamp_point_intersect(KLight l, uint lflags, float3 o, float3 d, float tmin, float tmax, K_OUT(float) t)
{
    float r = l.e2.y;
    if (r == 0.0f)
        return false;
    if ((lflags & K_LF_SPHERE) != 0u)
        return lamp_ray_sphere(o, d, tmin, tmax, l.p0.xyz, r, t);
    return lamp_ray_disk(o, d, tmin, tmax, l.p0.xyz, normalize(o - l.p0.xyz), r, t);
}

// ------------------------------------------------------------------ sun

K_INLINE bool lamp_sun_sample(KLight l, float2 u, K_OUT(LampSample) ls)
{
    float cos_theta;
    ls.wi = lamp_sample_cone(l.e1.xyz, l.e2.x, u, cos_theta, ls.pdf);
    ls.q = ls.wi;
    ls.ng = -ls.wi;
    ls.t = K_RAY_INF;
    ls.eval_fac = l.e2.y;
    return true;
}

// A ray leaving the scene along d sees the sun's disk.
K_INLINE bool lamp_sun_hit(KLight l, float3 d, K_OUT(float) eval_fac, K_OUT(float) pdf)
{
    float h = l.e1.w;
    if (h == 0.0f)
        return false;
    // Cycles' precise vector_angle.
    float3 a = l.e1.xyz;
    float ang = 2.0f * atan2(length(a - d), length(a + d));
    if (ang > h)
        return false;
    eval_fac = l.e2.y;
    pdf = l.e2.z;
    return true;
}

// ------------------------------------------------------------------ area

// Cycles' area_light_rect_sample (Urena et al., "An Area-Preserving
// Parametrization for Spherical Rectangles"): solid-angle pdf, and with
// sample_coord a point on the rectangle (light_p, its centre on entry).
K_INLINE float lamp_rect_sample(float3 p, K_OUT(float3) light_p, float3 axis_u, float len_u, float3 axis_v,
                                float len_v, float2 u, bool sample_coord)
{
    float3 x = axis_u, y = axis_v;
    float3 z = cross(x, y);
    float3 dir = light_p - p;
    float z0 = dot(dir, z);
    if (z0 > 0.0f) {
        z = -z;
        z0 = -z0;
    }
    float xc = dot(dir, x), yc = dot(dir, y);
    float x0 = xc - 0.5f * len_u, x1 = xc + 0.5f * len_u;
    float y0 = yc - 0.5f * len_v, y1 = yc + 0.5f * len_v;
    float z2 = z0 * z0;
    float4 nz = make_float4(-y0 / sqrt(y0 * y0 + z2), x1 / sqrt(x1 * x1 + z2), y1 / sqrt(y1 * y1 + z2),
                            -x0 / sqrt(x0 * x0 + z2));
    float g0 = asin(kclamp(-nz.x * nz.y, -1.0f, 1.0f));
    float g1 = asin(kclamp(-nz.y * nz.z, -1.0f, 1.0f));
    float g2 = asin(kclamp(-nz.z * nz.w, -1.0f, 1.0f));
    float g3 = asin(kclamp(-nz.w * nz.x, -1.0f, 1.0f));
    float S = -(g0 + g1 + g2 + g3);
    if (sample_coord) {
        float b0 = nz.x, b1 = nz.z, b0sq = b0 * b0;
        float au = u.x * S + g2 + g3;
        float sau = sin(au);
        float fu = sau != 0.0f ? (cos(au) * b0 + b1) / sau : 0.0f;
        float cu = (fu >= 0.0f ? 1.0f : -1.0f) / sqrt(fu * fu + b0sq);
        cu = kclamp(cu, -1.0f, 1.0f);
        float xu = -(cu * z0) / max(sqrt(1.0f - cu * cu), 1e-7f);
        xu = kclamp(xu, x0, x1);
        float d2 = xu * xu + z0 * z0;
        float h0 = y0 / sqrt(d2 + y0 * y0);
        float h1 = y1 / sqrt(d2 + y1 * y1);
        float hv = h0 + u.y * (h1 - h0);
        float hv2 = hv * hv;
        float yv = hv2 < 1.0f - 1e-6f ? hv * sqrt(d2 / (1.0f - hv2)) : y1;
        light_p = p + x * xu + y * yv + z * z0;
    }
    float4 nz2 = nz * nz;
    if (S < 1e-5f || min(min(nz2.x, nz2.y), min(nz2.z, nz2.w)) > 0.99999f) {
        // Too small for single precision: the planar pdf.
        float t = length(dir);
        float den = z0 * len_u * len_v;
        return den != 0.0f ? -t * t * t / den : 0.0f;
    }
    return 1.0f / S;
}

// Cycles' soft-box grid model of spread.
K_INLINE float lamp_spread_atten(float3 d, float3 ng, float tan_half_spread, float normalize_spread)
{
    float3 a = -d;
    float tan_a = length(cross(a, ng)) / dot(a, ng);
    if (tan_half_spread == 0.0f)
        return tan_a > 1e-5f ? 0.0f : K_PI;
    return max((tan_half_spread - tan_a) * normalize_spread, 0.0f);
}

// Cycles' area_light_spread_clamp_light: the smallest rectangle, circle or
// ellipse covering the part of the light that reaches p.
K_INLINE bool lamp_spread_clamp(float3 p, float3 ng, K_OUT(float3) light_p, K_OUT(float3) axis_u, K_OUT(float) len_u,
                                K_OUT(float3) axis_v, K_OUT(float) len_v, float tan_half_spread,
                                K_OUT(bool) sample_rectangle)
{
    float t = dot(ng, p - light_p);
    float3 closest = p - ng * t;
    float r_spread = t * tan_half_spread;
    float spread_u = dot(axis_u, closest - light_p);
    float spread_v = dot(axis_v, closest - light_p);
    bool is_round = !sample_rectangle && len_u == len_v;
    bool sample_spread = r_spread == 0.0f;
    if (is_round && !sample_spread) {
        float dist = length(make_float2(spread_u, spread_v));
        float r = len_u * 0.5f;
        if (dist >= r + r_spread)
            return false;
        sample_spread = dist <= fabs(r - r_spread) && r_spread < r;
        if (dist > fabs(r - r_spread)) {
            float lu = r + r_spread - dist;
            float lv = fabs(r * r - r_spread * r_spread) >= dist * dist
                           ? 2.0f * min(r, r_spread)
                           : sqrt(sqr(2.0f * r_spread) - sqr(dist + (r_spread * r_spread - r * r) / dist));
            float rect_area = lu * lv;
            float circle_area = K_PI * r * r;
            float spread_area = K_PI * r_spread * r_spread;
            if (rect_area < min(circle_area, spread_area)) {
                sample_rectangle = true;
                axis_u = normalize(light_p - closest);
                axis_v = rotate_around_axis(axis_u, ng, 0.5f * K_PI);
                len_u = lu;
                len_v = lv;
                light_p = (light_p + closest + axis_u * (r_spread - r)) * 0.5f;
                return true;
            }
            sample_spread = spread_area < circle_area;
        }
    } else if (!is_round && !sample_spread) {
        float min_u = max(spread_u - r_spread, -len_u * 0.5f);
        float max_u = min(spread_u + r_spread, len_u * 0.5f);
        float min_v = max(spread_v - r_spread, -len_v * 0.5f);
        float max_v = min(spread_v + r_spread, len_v * 0.5f);
        if (min_u >= max_u || min_v >= max_v)
            return false;
        float rlu = max_u - min_u, rlv = max_v - min_v;
        float rect_area = rlu * rlv;
        float ellipse_area = sample_rectangle ? 3.4e38f : 0.25f * K_PI * len_u * len_v;
        float spread_area = K_PI * r_spread * r_spread;
        if (sample_rectangle || rect_area < min(ellipse_area, spread_area)) {
            sample_rectangle = true;
            float cu = 0.5f * (min_u + max_u), cv = 0.5f * (min_v + max_v);
            len_u = rlu;
            len_v = rlv;
            light_p = light_p + axis_u * cu + axis_v * cv;
            return true;
        }
        sample_rectangle = false;
        sample_spread = spread_area < ellipse_area;
    }
    if (sample_spread) {
        sample_rectangle = false;
        light_p = light_p + axis_u * spread_u + axis_v * spread_v;
        len_u = r_spread * 2.0f;
        len_v = r_spread * 2.0f;
    }
    return true;
}

K_INLINE float3 lamp_area_ng(KLight l) { return normalize(cross(l.e1.xyz, l.e2.xyz)); }

// Cycles' area_light_eval: eval_fac and pdf, and with sample_coord a new
// point on the light (light_p, the centre on entry) and ls.wi, ls.t.
K_INLINE bool lamp_area_eval(KLight l, uint lflags, float3 p, K_OUT(float3) light_p, K_OUT(LampSample) ls, float2 u,
                             bool sample_coord)
{
    float len_u = length(l.e1.xyz), len_v = length(l.e2.xyz);
    float3 axis_u = l.e1.xyz * (1.0f / len_u), axis_v = l.e2.xyz * (1.0f / len_v);
    float3 ng = lamp_area_ng(l);
    bool ellipse = (lflags & K_LF_ELLIPSE) != 0u;
    bool sample_rectangle = !ellipse;
    bool spread = l.e1.w != K_AREA_NO_SPREAD;
    float tan_half = l.e1.w;
    float3 lp = light_p;
    if (spread && !lamp_spread_clamp(p, ng, lp, axis_u, len_u, axis_v, len_v, tan_half, sample_rectangle))
        return false;
    if (sample_rectangle) {
        ls.pdf = lamp_rect_sample(p, lp, axis_u, len_u, axis_v, len_v, u, sample_coord);
    } else if (spread && tan_half == 0.0f) {
        ls.pdf = 1.0f;
    } else {
        if (sample_coord) {
            float2 xy = sample_disk(u.x, u.y);
            lp += axis_u * (len_u * 0.5f * xy.x) + axis_v * (len_v * 0.5f * xy.y);
        }
        ls.pdf = 4.0f / (K_PI * len_u * len_v);
    }
    if (sample_coord) {
        light_p = lp;
        float3 dq = lp - p;
        ls.t = length(dq);
        ls.wi = ls.t > 0.0f ? dq * (1.0f / ls.t) : make_float3(0.0f, 0.0f, 1.0f);
    }
    ls.eval_fac = 1.0f;
    if (spread)
        ls.eval_fac *= lamp_spread_atten(ls.wi, ng, tan_half, l.e2.w);
    if (!sample_rectangle && !(spread && tan_half == 0.0f))
        ls.pdf *= lamp_area_to_solid_angle(ng, -ls.wi, ls.t);
    return ls.eval_fac > 0.0f;
}

K_INLINE bool lamp_area_sample(KLight l, uint lflags, float3 p, float2 u, K_OUT(LampSample) ls)
{
    float3 ng = lamp_area_ng(l);
    float3 c = l.p0.xyz;
    if (dot(c - p, ng) > 0.0f)
        return false; // behind the light (one-sided)
    float3 q = c;
    if (!lamp_area_eval(l, lflags, p, q, ls, u, true))
        return false;
    ls.q = q;
    ls.ng = ng;
    if (l.e1.w != K_AREA_NO_SPREAD) {
        // The sampled point may lie outside the light (clamped regions).
        float len_u = length(l.e1.xyz), len_v = length(l.e2.xyz);
        float3 inplane = q - c;
        float lu = dot(inplane, l.e1.xyz) / len_u, lv = dot(inplane, l.e2.xyz) / len_v;
        float eu = (0.5f + 1e-7f) * len_u + 1e-6f, ev = (0.5f + 1e-7f) * len_v + 1e-6f;
        if ((lflags & K_LF_ELLIPSE) != 0u) {
            if (sqr(lu / eu) + sqr(lv / ev) > 1.0f)
                return false;
        } else if (fabs(lu) > eu || fabs(lv) > ev) {
            return false;
        }
    }
    return ls.pdf > 0.0f;
}

K_INLINE bool lamp_area_intersect(KLight l, uint lflags, float3 o, float3 d, float tmin, float tmax, K_OUT(float) t)
{
    float3 ng = lamp_area_ng(l);
    if (dot(d, ng) >= 0.0f)
        return false;
    float tt = -(dot(o, ng) - dot(l.p0.xyz, ng)) / dot(d, ng);
    if (!(tt > tmin && tt < tmax))
        return false;
    float3 inplane = o + d * tt - l.p0.xyz;
    float u = dot(inplane, l.e1.xyz) / dot(l.e1.xyz, l.e1.xyz);
    float v = dot(inplane, l.e2.xyz) / dot(l.e2.xyz, l.e2.xyz);
    if (u < -0.5f || u > 0.5f || v < -0.5f || v > 0.5f)
        return false;
    if ((lflags & K_LF_ELLIPSE) != 0u && u * u + v * v > 0.25f)
        return false;
    t = tt;
    return true;
}

// ------------------------------------------------------------------ any light

K_INLINE bool lamp_sample(KLight l, uint lflags, float3 p, float3 n, bool transmits, float2 u, K_OUT(LampSample) ls)
{
    int type = K_FLOAT_AS_INT(l.p0.w);
    if (type == K_LIGHT_SUN)
        return lamp_sun_sample(l, u, ls);
    if (type == K_LIGHT_AREA)
        return lamp_area_sample(l, lflags, p, u, ls);
    return lamp_point_sample(l, lflags, type == K_LIGHT_SPOT, p, n, transmits, u, ls);
}

// Nearest hit with tmin < t < tmax on a point, spot or area light.
K_INLINE bool lamp_intersect(KLight l, uint lflags, float3 o, float3 d, float tmin, float tmax, K_OUT(float) t)
{
    int type = K_FLOAT_AS_INT(l.p0.w);
    if (type == K_LIGHT_AREA)
        return lamp_area_intersect(l, lflags, o, d, tmin, tmax, t);
    if (type == K_LIGHT_POINT || type == K_LIGHT_SPOT)
        return lamp_point_intersect(l, lflags, o, d, tmin, tmax, t);
    return false;
}

// The light hit by the ray from o along d at t: eval_fac, pdf (solid angle)
// and the light's normal there. n, transmits: the last scattering vertex.
K_INLINE void lamp_eval_hit(KLight l, uint lflags, float3 o, float3 d, float t, float3 n, bool transmits,
                            K_OUT(float) eval_fac, K_OUT(float) pdf, K_OUT(float3) ng)
{
    int type = K_FLOAT_AS_INT(l.p0.w);
    float3 q = o + d * t;
    if (type == K_LIGHT_AREA) {
        LampSample ls;
        ls.t = t;
        ls.wi = d;
        float3 c = l.p0.xyz;
        ls.pdf = 0.0f;
        ls.eval_fac = 0.0f;
        if (!lamp_area_eval(l, lflags, o, c, ls, make_float2(0.0f, 0.0f), false)) {
            eval_fac = 0.0f;
            pdf = 0.0f;
        } else {
            eval_fac = ls.eval_fac;
            pdf = ls.pdf;
        }
        ng = lamp_area_ng(l);
        return;
    }
    bool spot = type == K_LIGHT_SPOT;
    lamp_point_eval(l, lflags, spot, o, d, t, n, transmits, eval_fac, pdf);
    ng = (lflags & K_LF_SPHERE) != 0u ? normalize(q - l.p0.xyz) : -d;
}

K_NAMESPACE_END

#endif
