// Gaussian splats (Cycles 5.3 PointCloudType::GSplat; kernel/geom/gsplat.h and
// gsplat_intersect.h). A K_MESH_GSPLAT point cloud's points are splats: each
// point's sphere bounds its ellipsoid, and the ray meets the splat at the
// Gaussian's maximum along the ray when a hash of that point is under the
// particle response (stochastic opacity). The splat's own data are the mesh's
// first attributes (scene/pack.cpp pack_attributes): K_ATTR_GSPLAT_SO (scale,
// opacity), K_ATTR_GSPLAT_ROT (quaternion x y z w), K_ATTR_GSPLAT_RAD
// (radiance base, w the number of spherical-harmonics coefficients), then the
// coefficients, all in Blender's object axes as Cycles keeps them.

#ifndef PARHELION_KERNEL_GSPLAT_H
#define PARHELION_KERNEL_GSPLAT_H

#include "scene_data.h"
#include "svm/hash.h"

K_NAMESPACE_BEGIN

#define K_GSPLAT_SO 0u
#define K_GSPLAT_ROT 1u
#define K_GSPLAT_RAD 2u
#define K_GSPLAT_SH 3u
#define K_GSPLAT_MAX_SH 15u

K_INLINE float3 gs_to_blender(float3 v) { return make_float3(v.x, -v.z, v.y); }
K_INLINE float3 gs_from_blender(float3 v) { return make_float3(v.x, v.z, -v.y); }

// Attribute `slot` (K_GSPLAT_*) of point i (mesh-relative) of mesh `mesh`.
K_INLINE float4 gsplat_attr(KernelScene sc, uint mesh, uint slot, uint i)
{
    KMeshAttr ma = sc.mesh_attrs[mesh];
    return sc.attr_data[sc.attr_descs[ma.attr_first + slot].offset + i];
}

// Cycles' quaternion_to_rotation (util/math_float3x3.h): the rotation's columns, q = (x, y, z, w).
K_INLINE void gsplat_rotation(float4 q, K_OUT(float3) c0, K_OUT(float3) c1, K_OUT(float3) c2)
{
    const float a = q.w, b = q.x, c = q.y, d = q.z;
    const float n = 1.0f / (a * a + b * b + c * c + d * d);
    c0 = make_float3(a * a + b * b - c * c - d * d, 2.0f * (a * d + b * c), 2.0f * (b * d - a * c)) * n;
    c1 = make_float3(2.0f * (b * c - a * d), a * a - b * b + c * c - d * d, 2.0f * (a * b + c * d)) * n;
    c2 = make_float3(2.0f * (a * c + b * d), 2.0f * (c * d - a * b), a * a - b * b - c * c + d * d) * n;
}

// The rows of S^-1 R^T: a vector into the splat's unit space ([3dgrt2024] Eq. 8).
K_INLINE void gsplat_unit_rows(float4 so, float4 q, K_OUT(float3) r0, K_OUT(float3) r1, K_OUT(float3) r2)
{
    float3 c0, c1, c2;
    gsplat_rotation(q, c0, c1, c2);
    r0 = c0 / so.x; // a zero scale gives inf/NaN, rejected by the distance test as in Cycles
    r1 = c1 / so.y;
    r2 = c2 / so.z;
}

// Cycles' point_intersect_test<false>: the bounding sphere, either side (the
// ray may start inside it).
K_INLINE bool gsplat_bound_hit(float4 c, float3 ro, float3 rd, float tmin, float tmax)
{
    const float rd2 = 1.0f / dot(rd, rd);
    const float3 c0 = c.xyz - ro;
    const float projC0 = dot(c0, rd) * rd2;
    const float3 perp = c0 - projC0 * rd;
    const float l2 = dot(perp, perp);
    const float r2 = c.w * c.w;
    if (!(l2 <= r2))
        return false;
    const float td = sqrt((r2 - l2) * rd2);
    const float tf = projC0 - td, tb = projC0 + td;
    return (tmin <= tf && tf <= tmax) || (tmin <= tb && tb <= tmax);
}

// Cycles' gsplat_intersect_test past the bounding sphere: everything in the
// splat's object space, Blender axes (o, d the ray; mu the centre; rows from
// gsplat_unit_rows). t is the ray's parameter, the same in any affine space.
K_INLINE bool gsplat_test(float3 mu, float3 r0, float3 r1, float3 r2, float opacity, float3 o, float3 d, float tmin,
                          float tmax, K_OUT(float) t)
{
    const float3 om = o - mu;
    const float3 og = make_float3(dot(r0, om), dot(r1, om), dot(r2, om));
    const float3 dg = make_float3(dot(r0, d), dot(r1, d), dot(r2, d));
    const float tt = -dot(og, dg) / dot(dg, dg);
    if (!(tt >= tmin && tt <= tmax))
        return false;
    const float3 x = o + tt * d;
    const float3 xm = x - mu;
    const float3 e3 = make_float3(dot(r0, xm), dot(r1, xm), dot(r2, xm));
    const float response = opacity * exp(-0.5f * dot(e3, e3));
    if (hash_float3_to_float(x) > response)
        return false;
    t = tt;
    return true;
}

// Point i of splat mesh `mesh` (centre and bounding radius c, object space,
// glTF axes) against an object-space ray.
K_INLINE bool gsplat_hit(KernelScene sc, uint mesh, uint i, float4 c, float3 ro, float3 rd, float tmin, float tmax,
                         K_OUT(float) t)
{
    if (!gsplat_bound_hit(c, ro, rd, tmin, tmax))
        return false;
    const float4 so = gsplat_attr(sc, mesh, K_GSPLAT_SO, i);
    float3 r0, r1, r2;
    gsplat_unit_rows(so, gsplat_attr(sc, mesh, K_GSPLAT_ROT, i), r0, r1, r2);
    return gsplat_test(gs_to_blender(c.xyz), r0, r1, r2, so.w, gs_to_blender(ro), gs_to_blender(rd), tmin, tmax, t);
}

// Cycles' gsplat_normal: the column of the rotation along the smallest scale
// (the splat as a pancake, [chen2024pgsr]); object space, Blender axes.
K_INLINE float3 gsplat_normal(KernelScene sc, uint mesh, uint i)
{
    const float4 so = gsplat_attr(sc, mesh, K_GSPLAT_SO, i);
    float3 c0, c1, c2;
    gsplat_rotation(gsplat_attr(sc, mesh, K_GSPLAT_ROT, i), c0, c1, c2);
    if (so.x <= so.y && so.x <= so.z)
        return c0;
    if (so.y < so.x && so.y <= so.z)
        return c1;
    return c2;
}

// Cycles' spherical_harmonics_polynomial_form, bands 1 to 3 in the order of
// Blender's radiance:sh_<k> attributes.
K_INLINE float gsplat_sh_basis(uint k, float3 v)
{
    switch (k) {
    case 0u: return -0.488602512f * v.y;
    case 1u: return 0.488602512f * v.z;
    case 2u: return -0.488602512f * v.x;
    case 3u: return 1.092548431f * (v.x * v.y);
    case 4u: return -1.092548431f * (v.y * v.z);
    case 5u: return 0.315391565f * (3.0f * v.z * v.z - 1.0f);
    case 6u: return -1.092548431f * (v.x * v.z);
    case 7u: return 0.546274215f * (v.x * v.x - v.y * v.y);
    case 8u: return -0.590043589f * v.y * (3.0f * v.x * v.x - v.y * v.y);
    case 9u: return 2.890611442f * (v.y * v.x * v.z);
    case 10u: return -0.457045799f * v.y * (-1.0f + 5.0f * v.z * v.z);
    case 11u: return 0.373176332f * v.z * (5.0f * v.z * v.z - 3.0f);
    case 12u: return -0.457045799f * v.x * (-1.0f + 5.0f * v.z * v.z);
    case 13u: return 1.445305721f * v.z * (v.x * v.x - v.y * v.y);
    default: return -0.5900435899f * v.x * (v.x * v.x - 3.0f * v.y * v.y);
    }
}

// Cycles' gsplat_radiance before its sRGB decoding: the spherical harmonics
// towards `dir` (object space, Blender axes, unit), plus the 1/2 offset of
// [3dgs2023]; display-referred sRGB.
K_INLINE float3 gsplat_radiance_srgb(KernelScene sc, uint mesh, uint i, float3 dir)
{
    const float4 base = gsplat_attr(sc, mesh, K_GSPLAT_RAD, i);
    float3 c = 0.282094792f * base.xyz;
    const uint n = min(uint(base.w), K_GSPLAT_MAX_SH);
    for (uint k = 0u; k < n; k++)
        c += gsplat_sh_basis(k, dir) * gsplat_attr(sc, mesh, K_GSPLAT_SH + k, i).xyz;
    return c + 0.5f;
}

K_NAMESPACE_END

#endif
