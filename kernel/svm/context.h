// Nodes that read the path or the geometry around the shading point (M5
// step 6): Light Path, Wireframe, Bump, Ambient Occlusion, Bevel and
// Raycast. Ported from Cycles 5.2 kernel/svm/light_path.h, wireframe.h,
// bump.h, displace.h (svm_node_set_bump), ao.h, bevel.h, raycast.h,
// util/differential.h and util/math_float3.h (make_orthonormals)
// (Blender Foundation, Apache-2.0; D17).
//
// Vectors in and out are Blender world space, as on the interpreter's
// stack; geometry (Surface, intersections) is glTF space. Frames built
// from a normal use Cycles' make_orthonormals on the Blender-space normal,
// so offsets and sample directions match Cycles'.
//
// Included by svm.h inside its namespace, after SvmPath; needs KG_PARAMS
// and the intersect_* functions (kernel/intersect_metal.h,
// device/cpu/cpu_intersect.h).

#ifndef PARHELION_KERNEL_SVM_CONTEXT_H
#define PARHELION_KERNEL_SVM_CONTEXT_H

// Per-vertex dimension sets (kernel/integrator.h, K_DIM_*): 5 and 6 of
// the 16, as Cycles' PRNG_SURFACE_AO and PRNG_SURFACE_BEVEL.
#define K_DIM_AO 5u
#define K_DIM_BEVEL 6u

// Light Path outputs, in the node's socket order.
#define K_LPO_CAMERA 0u
#define K_LPO_SHADOW 1u
#define K_LPO_DIFFUSE 2u
#define K_LPO_GLOSSY 3u
#define K_LPO_SINGULAR 4u
#define K_LPO_REFLECTION 5u
#define K_LPO_TRANSMISSION 6u
#define K_LPO_VOLUME 7u
#define K_LPO_RAY_LENGTH 8u
#define K_LPO_RAY_DEPTH 9u
#define K_LPO_DIFFUSE_DEPTH 10u
#define K_LPO_GLOSSY_DEPTH 11u
#define K_LPO_TRANSPARENT_DEPTH 12u
#define K_LPO_TRANSMISSION_DEPTH 13u
#define K_LPO_PORTAL_DEPTH 14u

K_INLINE float svm_light_path(uint out, SvmPath sp)
{
    uint bit = 0u;
    switch (out) {
    case K_LPO_CAMERA: bit = K_LP_CAMERA; break;
    case K_LPO_SHADOW: bit = K_LP_SHADOW; break;
    case K_LPO_DIFFUSE: bit = K_LP_DIFFUSE; break;
    case K_LPO_GLOSSY: bit = K_LP_GLOSSY; break;
    case K_LPO_SINGULAR: bit = K_LP_SINGULAR; break;
    case K_LPO_REFLECTION: bit = K_LP_REFLECT; break;
    case K_LPO_TRANSMISSION: bit = K_LP_TRANSMIT; break;
    case K_LPO_VOLUME: bit = K_LP_VOLUME; break;
    case K_LPO_RAY_LENGTH: return sp.ray_length;
    case K_LPO_RAY_DEPTH:
        // Shadow rays and emission sampled from a vertex are one bounce further.
        return float(sp.bounce + ((sp.vis & (K_LP_SHADOW | K_LP_EMISSION)) != 0u ? 1u : 0u));
    case K_LPO_DIFFUSE_DEPTH: return float(sp.depths & 0xFFu);
    case K_LPO_GLOSSY_DEPTH: return float((sp.depths >> 8u) & 0xFFu);
    case K_LPO_TRANSPARENT_DEPTH: return float(sp.transparent);
    case K_LPO_TRANSMISSION_DEPTH: return float((sp.depths >> 16u) & 0xFFu);
    case K_LPO_PORTAL_DEPTH: return float(sp.depths >> 24u);
    default: return 0.0f;
    }
    return (sp.vis & bit) != 0u ? 1.0f : 0.0f;
}

// Cycles' make_orthonormals.
K_INLINE void svm_make_orthonormals(float3 N, K_OUT(float3) a, K_OUT(float3) b)
{
    if (N.x != N.y || N.x != N.z)
        a = make_float3(N.z - N.y, N.x - N.z, N.y - N.x);
    else
        a = make_float3(N.z - N.y, N.x + N.z, -N.y - N.x);
    a = normalize(a);
    b = cross(N, a);
}

// Cycles' differential_from_compact(sd->Ng, sd->dP) in Blender space.
K_INLINE void svm_dP_frame(Surface s, float dP, K_OUT(float3) dx, K_OUT(float3) dy)
{
    float3 a, b;
    svm_make_orthonormals(to_blender(s.ng), a, b);
    dx = a * dP;
    dy = b * dP;
}

K_INLINE void svm_triangle_world(KernelScene sc, Surface s, K_OUT(float3) p0, K_OUT(float3) p1, K_OUT(float3) p2,
                                 K_OUT(uint) i0, K_OUT(uint) i1, K_OUT(uint) i2)
{
    KInstance in = instance_at(sc, s.instance, s.time);
    KMesh mesh = sc.meshes[in.mesh];
    if ((K_HAS2(K_FEAT2_HAIR) && (mesh.flags & K_MESH_CURVES) != 0u) ||
        (K_HAS2(K_FEAT2_POINTS) && (mesh.flags & K_MESH_POINTS) != 0u)) { // no triangle: a point
        i0 = i1 = i2 = mesh.first_vertex;
        p0 = p1 = p2 = s.p;
        return;
    }
    uint tri = mesh.first_triangle + s.prim;
    i0 = sc.indices[tri * 3u + 0u] + mesh.first_vertex;
    i1 = sc.indices[tri * 3u + 1u] + mesh.first_vertex;
    i2 = sc.indices[tri * 3u + 2u] + mesh.first_vertex;
    const MeshTime mt = mesh_time(sc, mesh, in.mesh, s.time);
    p0 = xform_point(in, vertex_at(sc, mt, i0));
    p1 = xform_point(in, vertex_at(sc, mt, i1));
    p2 = xform_point(in, vertex_at(sc, mt, i2));
}

// ---------------------------------------------------------------- Wireframe

K_INLINE float svm_wireframe(KernelScene sc, Surface s, float3 wi, float dP, float size, bool pixel_size)
{
    float3 co[3];
    uint i0, i1, i2;
    svm_triangle_world(sc, s, co[0], co[1], co[2], i0, i1, i2);
    float pixelwidth = 1.0f;
    if (pixel_size) {
        // The pixel's footprint projected onto the plane facing the viewer.
        float3 dx, dy, w = to_blender(wi);
        svm_dP_frame(s, dP, dx, dy);
        float pwx = length(dx - dot(dx, w) * w);
        float pwy = length(dy - dot(dy, w) * w);
        pixelwidth = (pwx + pwy) * 0.5f;
    }
    // Half the width (the neighbouring face draws the other half), squared.
    pixelwidth *= 0.5f * size;
    pixelwidth *= pixelwidth;
    for (int i = 0; i < 3; i++) {
        int i2b = i != 0 ? i - 1 : 2;
        float3 dir = s.p - co[i];
        float3 edge = co[i] - co[i2b];
        float3 crs = cross(edge, dir);
        if (dot(crs, crs) < dot(edge, edge) * pixelwidth)
            return 1.0f;
    }
    return 0.0f;
}

// ---------------------------------------------------------------- Bump

// Moves the shading point by `d` along the first (dy: second) axis of
// the dP frame, as Cycles' bump copies of position-reading nodes do
// (NODE_BUMP_OFFSET_DX/DY): position, barycentrics (attributes) and UV.
K_INLINE void svm_bump_shift(KernelScene sc, K_OUT(Surface) s, float d, bool dy)
{
    float3 a, b;
    svm_make_orthonormals(to_blender(s.ng), a, b);
    float3 t = from_blender(dy ? b : a) * d;
    float3 p0, p1, p2;
    uint i0, i1, i2;
    svm_triangle_world(sc, s, p0, p1, p2, i0, i1, i2);
    // t = e1 du + e2 dv (t lies in the triangle's plane).
    float3 e1 = p1 - p0, e2 = p2 - p0;
    float d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2);
    float r1 = dot(t, e1), r2 = dot(t, e2);
    float det = d11 * d22 - d12 * d12;
    float inv = det != 0.0f ? 1.0f / det : 0.0f;
    float du = (r1 * d22 - r2 * d12) * inv, dv = (r2 * d11 - r1 * d12) * inv;
    s.p += t;
    s.bu += du;
    s.bv += dv;
    KMesh mesh = sc.meshes[sc.instances[s.instance].mesh];
    if ((mesh.flags & K_MESH_HAS_UVS) != 0u)
        s.uv += (sc.uvs[i1] - sc.uvs[i0]) * du + (sc.uvs[i2] - sc.uvs[i0]) * dv;
}

// Cycles' svm_node_set_bump: the normal from the heights at the shading
// point and one filter width along each dP axis. N: the input normal.
K_INLINE float3 svm_bump(Surface s, float dP, float3 N, float h_c, float h_x, float h_y, float strength,
                         float distance, float filter_width, bool invert)
{
    float3 dx, dy;
    svm_dP_frame(s, dP, dx, dy);
    float3 Rx = cross(dy, N);
    float3 Ry = cross(N, dx);
    float det = dot(dx, Rx);
    float3 surfgrad = (h_x - h_c) * Rx + (h_y - h_c) * Ry;
    float scale = invert ? -distance : distance;
    strength = max(strength, 0.0f);
    float3 out = svm_safe_normalize(filter_width * fabs(det) * N - scale * (det < 0.0f ? -1.0f : 1.0f) * surfgrad);
    if (out.x == 0.0f && out.y == 0.0f && out.z == 0.0f)
        return N;
    return normalize(strength * out + (1.0f - strength) * N);
}

// ---------------------------------------------------------------- Ambient Occlusion

// Fraction of `samples` cosine-distributed rays around N (Blender space)
// that travel `dist` unoccluded.
K_INLINE float svm_ao(KG_PARAMS, Surface s, SvmPath sp, float3 N, float dist, uint samples, bool inside, bool local)
{
    if (!(dist > 0.0f) || samples < 1u || (sp.vis & K_LP_TRACE) == 0u)
        return 1.0f;
    N = svm_safe_normalize(N);
    if (inside)
        N = -N;
    float3 T, B;
    svm_make_orthonormals(N, T, B);
    uint unoccluded = 0u;
    for (uint i = 0u; i < samples; i++) {
        float2 r = svm_path_rng_2d(sp, sp.dim + K_DIM_AO, i, samples);
        float2 d = sample_disk(r.x, r.y);
        float3 D = from_blender(T * d.x + B * d.y + N * sqrt(max(1.0f - dot(d, d), 0.0f)));
        float3 o = offset_surface(s, dot(D, s.ng) >= 0.0f ? s.ng : -s.ng);
        Hit h;
        bool hit = local ? intersect_local(KG_ARGS, o, D, dist, s.instance, s.time, h)
                         : intersect_any(KG_ARGS, o, D, dist, K_MASK_SURFACES, ray_self_of(s));
        if (!hit)
            unoccluded++;
    }
    return float(unoccluded) / float(samples);
}

// ---------------------------------------------------------------- Bevel

K_INLINE float svm_bevel_cubic_pdf(float radius, float r)
{
    if (r >= radius)
        return 0.0f;
    float Rm5 = (radius * radius) * (radius * radius) * radius;
    float f = radius - r;
    return (10.0f * f * f * f) / (Rm5 * K_PI);
}

K_INLINE float svm_bevel_quintic_root(float xi)
{
    float x = 0.25f;
    for (int i = 0; i < 10; i++) {
        float x2 = x * x, x3 = x2 * x, nx = 1.0f - x;
        float f = 10.0f * x2 - 20.0f * x3 + 15.0f * x2 * x2 - 4.0f * x2 * x3 - xi;
        float f_ = 20.0f * (x * nx) * (nx * nx);
        if (fabs(f) < 1e-6f || f_ == 0.0f)
            break;
        x = saturatef(x - f / f_);
    }
    return x;
}

#define K_BEVEL_MAX_HITS 4u // Cycles' LOCAL_MAX_HITS

// The normal averaged over the object's surface within `radius` (Blender
// space; Cycles' svm_bevel). Hits along each probe ray are taken in order
// rather than by Cycles' reservoir, which differs only past 4 hits.
K_INLINE float3 svm_bevel(KG_PARAMS, Surface s, SvmPath sp, float radius, uint samples)
{
    float3 Nsd = to_blender(s.ns);
    if (!(radius > 0.0f) || samples < 1u || (sp.vis & K_LP_TRACE) == 0u || sp.min_ray_pdf < 8.0f)
        return Nsd;
    float3 P = to_blender(s.p);
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < samples; i++) {
        float2 r = svm_path_rng_2d(sp, sp.dim + K_DIM_BEVEL, i, samples);
        float3 dN = to_blender(s.ng), dT, dB;
        svm_make_orthonormals(dN, dT, dB);
        float pN, pT, pB;
        if (r.x < 0.5f) {
            pN = 0.5f; pT = 0.25f; pB = 0.25f;
            r.x *= 2.0f;
        } else if (r.x < 0.75f) {
            float3 t = dN; dN = dT; dT = t;
            pN = 0.25f; pT = 0.5f; pB = 0.25f;
            r.x = (r.x - 0.5f) * 4.0f;
        } else {
            float3 t = dN; dN = dB; dB = t;
            pN = 0.25f; pT = 0.25f; pB = 0.5f;
            r.x = (r.x - 0.75f) * 4.0f;
        }
        float phi = 2.0f * K_PI * r.x;
        float disk_r = svm_bevel_quintic_root(r.y) * radius;
        float height = sqrt(max(radius * radius - disk_r * disk_r, 0.0f));
        float3 dP = dT * (disk_r * cos(phi)) + dB * (disk_r * sin(phi));
        float3 o = from_blender(P + dN * height + dP);
        float3 D = from_blender(-dN);
        float tmax = 2.0f * height;
        float disk_pdf = svm_bevel_cubic_pdf(radius, disk_r);
        // Every hit along the probe (Cycles' scene_intersect_local with
        // LOCAL_MAX_HITS), nearest first.
        uint n = 0u;
        float3 hits_N[K_BEVEL_MAX_HITS];
        float hits_w[K_BEVEL_MAX_HITS];
        for (uint k = 0u; k < 2u * K_BEVEL_MAX_HITS && tmax > 0.0f; k++) {
            Hit h;
            if (!intersect_local(KG_ARGS, o, D, tmax, s.instance, s.time, h))
                break;
            Surface hs = surface_from_hit(sc, h, o, D);
            if (n < K_BEVEL_MAX_HITS) {
                float3 Ng = to_blender(hs.ng);
                float a = pN * fabs(dot(dN, Ng)), b = pT * fabs(dot(dT, Ng)), c = pB * fabs(dot(dB, Ng));
                float w = a / (a * a + b * b + c * c);
                float rr = length(hs.p - s.p);
                hits_w[n] = disk_pdf > 0.0f ? w * svm_bevel_cubic_pdf(radius, rr) / disk_pdf : 0.0f;
                hits_N[n] = to_blender(hs.backfacing ? -hs.ns : hs.ns); // authored side
            }
            n++;
            o = offset_surface(hs, -hs.ng);
            tmax -= h.t;
        }
        float scale = n > K_BEVEL_MAX_HITS ? float(n) / float(K_BEVEL_MAX_HITS) : 1.0f;
        for (uint k = 0u; k < min(n, K_BEVEL_MAX_HITS); k++)
            sum += hits_N[k] * (hits_w[k] * scale);
    }
    float3 N = svm_safe_normalize(sum);
    if (N.x == 0.0f && N.y == 0.0f && N.z == 0.0f)
        return Nsd;
    return s.backfacing ? -N : N;
}

// ---------------------------------------------------------------- Raycast

struct SvmRaycast {
    float is_hit;
    float self_hit;
    float distance;
    float3 position; // Blender space
    float3 normal;
};

// P, D: Blender space. D need not be unit; distances are in its units.
K_INLINE SvmRaycast svm_raycast(KG_PARAMS, Surface s, SvmPath sp, float3 P, float3 D, float length, bool local)
{
    SvmRaycast r;
    r.is_hit = 0.0f;
    r.self_hit = 0.0f;
    r.distance = length;
    r.position = make_float3(0.0f, 0.0f, 0.0f);
    r.normal = r.position;
    if (!(length > 0.0f) || (sp.vis & K_LP_TRACE) == 0u)
        return r;
    float3 o = from_blender(P), d = from_blender(D);
    // From the shading point itself: leave its surface (Cycles excludes
    // the primitive instead).
    if (o.x == s.p.x && o.y == s.p.y && o.z == s.p.z)
        o = offset_surface(s, dot(d, s.ng) >= 0.0f ? s.ng : -s.ng);
    Hit h;
    bool hit = local ? intersect_local(KG_ARGS, o, d, length, s.instance, s.time, h)
                     : intersect_closest(KG_ARGS, o, d, length, K_MASK_SURFACES, h, ray_self_of(s));
    if (!hit)
        return r;
    Surface hs = surface_from_hit(sc, h, o, d);
    r.is_hit = 1.0f;
    r.self_hit = hs.instance == s.instance ? 1.0f : 0.0f;
    r.distance = h.t;
    r.position = P + D * h.t;
    r.normal = to_blender(hs.ns);
    return r;
}

#endif
