// Shader graph interpreter (M5, D16): runs a material's bytecode
// (kernel/svm/types.h) at a surface point and returns the Principled inputs
// it produces. Node code follows Cycles 5.2 (kernel/svm/svm.h, tex_coord.h,
// geometry.h, attribute.h, vertex_color.h, image.h, normal.h, mapping.h,
// closure.h; camera/projection.h; device/gpu/image.h; Apache-2.0).
//
// Graph values live in Blender's world space (Z up). The kernel works in
// glTF space (Y up): blender = (x, -z, y), glTF = (x, z, -y), in world and
// object space alike (the glTF exporter converts both).

#ifndef HELIOS_KERNEL_SVM_SVM_H
#define HELIOS_KERNEL_SVM_SVM_H

#include "../geometry.h"
#include "../texture.h"
#include "math.h"
#include "types.h"

K_NAMESPACE_BEGIN

#define K_SVMR_N 1u      // SvmResult::N is set (Principled Normal linked)
#define K_SVMR_COAT_N 2u // coat_N is set
#define K_SVMR_T 4u      // T is set (Principled Tangent)

// Normals a shader linked into the Principled BSDF, glTF world space.
struct SvmNormals {
    float3 N;
    float3 coat_N;
    float3 T;
    uint flags; // K_SVMR_*
};

K_INLINE SvmNormals svm_normals_none()
{
    SvmNormals n;
    n.N = svm_f3(0.0f);
    n.coat_N = svm_f3(0.0f);
    n.T = svm_f3(0.0f);
    n.flags = 0u;
    return n;
}

// What a shader produced: Principled inputs in a KMaterial (textures
// unset) plus linked normals.
struct SvmResult {
    KMaterial m;
    SvmNormals n;
};

K_INLINE float3 to_blender(float3 v) { return make_float3(v.x, -v.z, v.y); }
K_INLINE float3 from_blender(float3 v) { return make_float3(v.x, v.z, -v.y); }

// ------------------------------------------------------------ operands

struct SvmProg {
    const K_GLOBAL uint* p;
    uint cbase; // first constant
};

K_INLINE uint svm_lo(uint w) { return w & 0xFFFFu; }
K_INLINE uint svm_hi(uint w) { return w >> 16u; }

K_INLINE float svm_load(SvmProg pr, K_THREAD float* stack, uint ref)
{
    return ref >= K_SVM_CONST ? K_INT_AS_FLOAT(int(pr.p[pr.cbase + (ref - K_SVM_CONST)])) : stack[ref];
}

K_INLINE float3 svm_load3(SvmProg pr, K_THREAD float* stack, uint ref)
{
    if (ref >= K_SVM_CONST) {
        uint i = pr.cbase + (ref - K_SVM_CONST);
        return make_float3(K_INT_AS_FLOAT(int(pr.p[i])), K_INT_AS_FLOAT(int(pr.p[i + 1u])),
                           K_INT_AS_FLOAT(int(pr.p[i + 2u])));
    }
    return make_float3(stack[ref], stack[ref + 1u], stack[ref + 2u]);
}

K_INLINE void svm_store(K_THREAD float* stack, uint ref, float v)
{
    if (ref != K_SVM_NONE)
        stack[ref] = v;
}

K_INLINE void svm_store3(K_THREAD float* stack, uint ref, float3 v)
{
    if (ref != K_SVM_NONE) {
        stack[ref] = v.x;
        stack[ref + 1u] = v.y;
        stack[ref + 2u] = v.z;
    }
}

K_INLINE float svm_word_float(SvmProg pr, uint i) { return K_INT_AS_FLOAT(int(pr.p[i])); }

// ------------------------------------------------------------ geometry

K_INLINE void svm_tri_vertices(KernelScene sc, Surface s, K_OUT(uint) i0, K_OUT(uint) i1, K_OUT(uint) i2)
{
    KMesh mesh = sc.meshes[sc.instances[s.instance].mesh];
    uint tri = mesh.first_triangle + s.prim;
    i0 = sc.indices[tri * 3u + 0u];
    i1 = sc.indices[tri * 3u + 1u];
    i2 = sc.indices[tri * 3u + 2u];
}

// Index of the attribute `id` of the surface's mesh, or K_ATTR_NONE.
K_INLINE uint svm_find_attr(KernelScene sc, Surface s, uint id)
{
    KMeshAttr ma = sc.mesh_attrs[sc.instances[s.instance].mesh];
    for (uint k = 0u; k < ma.attr_count; k++)
        if (sc.attr_descs[ma.attr_first + k].id == id)
            return ma.attr_first + k;
    return K_ATTR_NONE;
}

K_INLINE float4 svm_attr_value(KernelScene sc, Surface s, uint d)
{
    KAttrDesc a = sc.attr_descs[d];
    uint i0, i1, i2;
    svm_tri_vertices(sc, s, i0, i1, i2);
    float w = 1.0f - s.bu - s.bv;
    return sc.attr_data[a.offset + i0] * w + sc.attr_data[a.offset + i1] * s.bu + sc.attr_data[a.offset + i2] * s.bv;
}

// The default UV map, Blender convention (v up).
K_INLINE float3 svm_default_uv(KernelScene sc, Surface s)
{
    uint d = svm_find_attr(sc, s, K_ATTR_UV);
    if (d != K_ATTR_NONE) {
        float4 a = svm_attr_value(sc, s, d);
        return make_float3(a.x, a.y, 0.0f);
    }
    return make_float3(s.uv.x, 1.0f - s.uv.y, 0.0f);
}

// Object space of the surface's instance, Blender axes.
K_INLINE float3 svm_object_position(KernelScene sc, Surface s)
{
    KInstance in = sc.instances[s.instance];
    float3 d = s.p - make_float3(in.xform[0].w, in.xform[1].w, in.xform[2].w);
    return to_blender(in.nxform[0].xyz * d.x + in.nxform[1].xyz * d.y + in.nxform[2].xyz * d.z);
}

// Cycles' object_inverse_normal_transform (transpose of object -> world).
K_INLINE float3 svm_object_inverse_normal(KernelScene sc, Surface s, float3 n_world_gltf)
{
    KInstance in = sc.instances[s.instance];
    return to_blender(svm_safe_normalize(in.xform[0].xyz * n_world_gltf.x + in.xform[1].xyz * n_world_gltf.y +
                                         in.xform[2].xyz * n_world_gltf.z));
}

// Cycles' object_normal_transform: Blender object-space vector -> glTF world.
K_INLINE float3 svm_object_normal_to_world(KernelScene sc, Surface s, float3 v_obj_blender)
{
    return normalize(xform_normal(sc.instances[s.instance], from_blender(v_obj_blender)));
}

K_INLINE float3 svm_generated(KernelScene sc, Surface s)
{
    KMeshAttr ma = sc.mesh_attrs[sc.instances[s.instance].mesh];
    return svm_object_position(sc, s) * ma.texspace_scale.xyz - ma.texspace_offset.xyz;
}

// Cycles' radial tangent around an object axis, then made orthogonal to N
// (primitive_tangent, svm_node_tangent). Result in glTF world space.
K_INLINE float3 svm_radial_tangent(KernelScene sc, Surface s, uint axis)
{
    float3 g = svm_generated(sc, s);
    float3 t = axis == 0u ? make_float3(0.0f, -(g.z - 0.5f), g.y - 0.5f)
             : axis == 1u ? make_float3(-(g.z - 0.5f), 0.0f, g.x - 0.5f)
                          : make_float3(-(g.y - 0.5f), g.x - 0.5f, 0.0f);
    t = svm_object_normal_to_world(sc, s, t);
    return cross(s.ns, normalize(cross(t, s.ns)));
}

// ------------------------------------------------------------ images

K_INLINE int svm_wrap_index(int i, int n, uint ext)
{
    if (uint(i) < uint(n)) // most taps: inside the image, no integer division
        return i;
    if (ext == K_EXT_EXTEND)
        return kclampi(i, 0, n - 1);
    if (ext == K_EXT_MIRROR) {
        int period = 2 * n;
        int m = i % period;
        if (m < 0)
            m += period;
        return m < n ? m : period - 1 - m;
    }
    int m = i % n;
    return m < 0 ? m + n : m;
}

// Texel (x, y), row 0 = top, after the extension mode; zero outside for Clip.
K_INLINE float4 svm_texel(KernelScene sc, KTexture t, int x, int y, uint ext, bool associate)
{
    int w = int(t.width), h = int(t.height);
    if (ext == K_EXT_CLIP) {
        if (x < 0 || y < 0 || x >= w || y >= h)
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        x = svm_wrap_index(x, w, ext);
        y = svm_wrap_index(y, h, ext);
    }
    uint i = uint(y * w + x);
    if ((t.flags & K_TEX_FLOAT) != 0u)
        return sc.texels_f[t.offset + i];
    uint px = sc.texels[t.offset + i];
    return associate ? texel_rgba8_premul(px) : texel_rgba8(px);
}

// Reduces a coordinate to its texel and fraction without int overflow.
K_INLINE int svm_tex_floor(float x, int n, uint ext, K_OUT(float) frac)
{
    float f = floor(x);
    frac = x - f;
    if (ext == K_EXT_REPEAT)
        return int(f - floor(f / float(n)) * float(n));
    if (ext == K_EXT_MIRROR) // period 2n; svm_wrap_index folds it
        return int(f - floor(f / float(2 * n)) * float(2 * n));
    return int(kclamp(f, -4.0f, float(n) + 4.0f)); // Extend, Clip: constant beyond the edge
}

K_INLINE float svm_cubic_w0(float a) { return (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f); }
K_INLINE float svm_cubic_w1(float a) { return (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f); }
K_INLINE float svm_cubic_w2(float a) { return (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f); }
K_INLINE float svm_cubic_w3(float a) { return (1.0f / 6.0f) * (a * a * a); }

// Filtered image value at Blender uv (v up), colour as Cycles returns it
// (svm_image_texture): associated or not per flags, sRGB decoded.
K_INLINE float4 svm_image_lookup(KernelScene sc, uint index, float2 uv, uint flags)
{
    KTexture t = sc.textures[index];
    int w = int(t.width), h = int(t.height);
    uint interp = (flags >> K_IMGF_INTERP_SHIFT) & 3u;
    uint ext = (flags >> K_IMGF_EXT_SHIFT) & 3u;
    bool assoc = (flags & K_IMGF_ASSOCIATE) != 0u;
    float x = uv.x * float(w);
    float y = (1.0f - uv.y) * float(h); // rows from the top
    float4 r;
    if (K_HAS(K_FEAT_SVM_IMAGE_X) && interp == K_INTERP_CLOSEST) {
        float fx, fy;
        int ix = svm_tex_floor(x, w, ext, fx);
        // Cycles floors the row counted from the bottom; flip that row.
        int iy = h - 1 - svm_tex_floor(uv.y * float(h), h, ext, fy);
        r = svm_texel(sc, t, ix, iy, ext, assoc);
    } else if (K_HAS(K_FEAT_SVM_IMAGE_X) && interp == K_INTERP_CUBIC) {
        float fx, fy;
        int ix = svm_tex_floor(x - 0.5f, w, ext, fx);
        int iy = svm_tex_floor(y - 0.5f, h, ext, fy);
        float wx[4] = {svm_cubic_w0(fx), svm_cubic_w1(fx), svm_cubic_w2(fx), svm_cubic_w3(fx)};
        float wy[4] = {svm_cubic_w0(fy), svm_cubic_w1(fy), svm_cubic_w2(fy), svm_cubic_w3(fy)};
        r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 4; i++)
                r += svm_texel(sc, t, ix + i - 1, iy + j - 1, ext, assoc) * (wx[i] * wy[j]);
    } else if (ext == K_EXT_CLIP) {
        float fx, fy;
        int ix = svm_tex_floor(x - 0.5f, w, ext, fx);
        int iy = svm_tex_floor(y - 0.5f, h, ext, fy);
        float4 a = svm_texel(sc, t, ix, iy, ext, assoc);
        float4 b = svm_texel(sc, t, ix + 1, iy, ext, assoc);
        float4 c = svm_texel(sc, t, ix, iy + 1, ext, assoc);
        float4 d = svm_texel(sc, t, ix + 1, iy + 1, ext, assoc);
        r = (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
    } else {
        // Bilinear: each axis wrapped once, one format test for all taps.
        float fx, fy;
        int ix = svm_tex_floor(x - 0.5f, w, ext, fx);
        int iy = svm_tex_floor(y - 0.5f, h, ext, fy);
        uint x0 = uint(svm_wrap_index(ix, w, ext)), x1 = uint(svm_wrap_index(ix + 1, w, ext));
        uint r0 = t.offset + uint(svm_wrap_index(iy, h, ext)) * uint(w);
        uint r1 = t.offset + uint(svm_wrap_index(iy + 1, h, ext)) * uint(w);
        float4 a, b, c, d;
        if ((t.flags & K_TEX_FLOAT) != 0u) {
            a = sc.texels_f[r0 + x0];
            b = sc.texels_f[r0 + x1];
            c = sc.texels_f[r1 + x0];
            d = sc.texels_f[r1 + x1];
        } else if (assoc) {
            a = texel_rgba8_premul(sc.texels[r0 + x0]);
            b = texel_rgba8_premul(sc.texels[r0 + x1]);
            c = texel_rgba8_premul(sc.texels[r1 + x0]);
            d = texel_rgba8_premul(sc.texels[r1 + x1]);
        } else {
            a = texel_rgba8(sc.texels[r0 + x0]);
            b = texel_rgba8(sc.texels[r0 + x1]);
            c = texel_rgba8(sc.texels[r1 + x0]);
            d = texel_rgba8(sc.texels[r1 + x1]);
        }
        r = (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
    }
    if ((flags & K_IMGF_UNASSOCIATE) != 0u && r.w != 1.0f && r.w != 0.0f) {
        float a = r.w;
        r = r / a;
        r.w = a;
    }
    if ((flags & K_IMGF_SRGB) != 0u)
        r = make_float4(srgb_to_linear(r.x), srgb_to_linear(r.y), srgb_to_linear(r.z), r.w);
    return r;
}

K_INLINE float2 svm_map_to_tube(float3 co)
{
    float len = sqrt(co.x * co.x + co.y * co.y);
    if (len > 0.0f)
        return make_float2((1.0f - atan2(co.x / len, co.y / len) / K_PI) * 0.5f, (co.z + 1.0f) * 0.5f);
    return make_float2(0.0f, 0.0f);
}

K_INLINE float2 svm_map_to_sphere(float3 co)
{
    float l = dot(co, co);
    if (!(l > 0.0f))
        return make_float2(0.0f, 0.0f);
    float u = (co.x == 0.0f && co.y == 0.0f) ? 0.0f : 0.5f - atan2(co.x, co.y) * (0.5f / K_PI);
    float v = 1.0f - svm_safe_acosf(co.z / sqrt(l)) * K_INV_PI;
    return make_float2(u, v);
}

K_INLINE float2 svm_direction_to_equirect(float3 d)
{
    if (svm_is_zero3(d))
        return make_float2(0.0f, 0.0f);
    float u = (atan2(d.y, d.x) - K_PI) / -K_2PI;
    float v = (acos(d.z / length(d)) - K_PI) / -K_PI;
    return make_float2(u, v);
}

K_INLINE float2 svm_direction_to_mirrorball(float3 d)
{
    d.y -= 1.0f;
    float div = 2.0f * sqrt(max(-0.5f * d.y, 0.0f));
    if (div > 0.0f)
        d = d / div;
    return make_float2(0.5f * (d.x + 1.0f), 0.5f * (d.z + 1.0f));
}

// Cycles' Box projection weights (svm_node_tex_image_box).
K_INLINE float4 svm_image_box(KernelScene sc, Surface s, uint tex, float3 co, uint flags, float blend)
{
    float3 signed_N = svm_object_inverse_normal(sc, s, s.ns);
    float3 N = svm_abs3(signed_N);
    N = N / (N.x + N.y + N.z);
    float3 weight = svm_f3(0.0f);
    float limit = 0.5f * (1.0f + blend);
    if (N.x > limit * (N.x + N.y) && N.x > limit * (N.x + N.z))
        weight.x = 1.0f;
    else if (N.y > limit * (N.x + N.y) && N.y > limit * (N.y + N.z))
        weight.y = 1.0f;
    else if (N.z > limit * (N.x + N.z) && N.z > limit * (N.y + N.z))
        weight.z = 1.0f;
    else if (blend > 0.0f) {
        if (N.z < (1.0f - limit) * (N.y + N.x)) {
            weight.x = svm_saturate((N.x / (N.x + N.y) - 0.5f * (1.0f - blend)) / blend);
            weight.y = 1.0f - weight.x;
        } else if (N.x < (1.0f - limit) * (N.y + N.z)) {
            weight.y = svm_saturate((N.y / (N.y + N.z) - 0.5f * (1.0f - blend)) / blend);
            weight.z = 1.0f - weight.y;
        } else if (N.y < (1.0f - limit) * (N.x + N.z)) {
            weight.x = svm_saturate((N.x / (N.x + N.z) - 0.5f * (1.0f - blend)) / blend);
            weight.z = 1.0f - weight.x;
        } else {
            weight.x = ((2.0f - limit) * N.x + (limit - 1.0f)) / (2.0f * limit - 1.0f);
            weight.y = ((2.0f - limit) * N.y + (limit - 1.0f)) / (2.0f * limit - 1.0f);
            weight.z = ((2.0f - limit) * N.z + (limit - 1.0f)) / (2.0f * limit - 1.0f);
        }
    } else
        weight.x = 1.0f;
    float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (weight.x > 0.0f)
        f += svm_image_lookup(sc, tex, make_float2(signed_N.x < 0.0f ? 1.0f - co.y : co.y, co.z), flags) * weight.x;
    if (weight.y > 0.0f)
        f += svm_image_lookup(sc, tex, make_float2(signed_N.y > 0.0f ? 1.0f - co.x : co.x, co.z), flags) * weight.y;
    if (weight.z > 0.0f)
        f += svm_image_lookup(sc, tex, make_float2(signed_N.z > 0.0f ? 1.0f - co.y : co.y, co.x), flags) * weight.z;
    return f;
}

// ------------------------------------------------------------ input nodes

K_INLINE float3 svm_tex_coord(KernelScene sc, Camera cam, Surface s, float3 wi, uint kind, SvmProg pr, uint pc)
{
    switch (kind) {
    case K_TEXCO_GENERATED: return svm_generated(sc, s);
    case K_TEXCO_NORMAL: return svm_object_inverse_normal(sc, s, s.ns);
    case K_TEXCO_OBJECT: return svm_object_position(sc, s);
    case K_TEXCO_OBJECT_WITH_TRANSFORM: {
        float3 p = to_blender(s.p);
        float3 r;
        r.x = svm_word_float(pr, pc) * p.x + svm_word_float(pr, pc + 1u) * p.y + svm_word_float(pr, pc + 2u) * p.z +
              svm_word_float(pr, pc + 3u);
        r.y = svm_word_float(pr, pc + 4u) * p.x + svm_word_float(pr, pc + 5u) * p.y +
              svm_word_float(pr, pc + 6u) * p.z + svm_word_float(pr, pc + 7u);
        r.z = svm_word_float(pr, pc + 8u) * p.x + svm_word_float(pr, pc + 9u) * p.y +
              svm_word_float(pr, pc + 10u) * p.z + svm_word_float(pr, pc + 11u);
        return r;
    }
    case K_TEXCO_CAMERA: {
        float3 d = s.p - cam.origin.xyz;
        return make_float3(dot(d, normalize(cam.right.xyz)), dot(d, normalize(cam.up.xyz)), dot(d, cam.forward.xyz));
    }
    case K_TEXCO_WINDOW: {
        float3 d = s.p - cam.origin.xyz;
        float z = dot(d, cam.forward.xyz);
        if (z == 0.0f)
            return svm_f3(0.0f);
        float rx = dot(d, cam.right.xyz) / dot(cam.right.xyz, cam.right.xyz);
        float ry = dot(d, cam.up.xyz) / dot(cam.up.xyz, cam.up.xyz);
        return make_float3(0.5f + 0.5f * rx / z, 0.5f + 0.5f * ry / z, 0.0f);
    }
    case K_TEXCO_REFLECTION: return to_blender(s.ns * (2.0f * dot(s.ns, wi)) - wi);
    default: return svm_f3(0.0f);
    }
}

K_INLINE float3 svm_geometry(KernelScene sc, Surface s, float3 wi, uint kind)
{
    switch (kind) {
    case K_GEOM_POSITION: return to_blender(s.p);
    case K_GEOM_NORMAL: return to_blender(s.ns);
    case K_GEOM_TANGENT: return to_blender(svm_radial_tangent(sc, s, 2u));
    case K_GEOM_TRUE_NORMAL: return to_blender(s.ng);
    case K_GEOM_INCOMING: return to_blender(wi);
    case K_GEOM_PARAMETRIC: return make_float3(1.0f - s.bu - s.bv, s.bu, 0.0f);
    case K_GEOM_BACKFACING: return svm_f3(s.backfacing ? 1.0f : 0.0f);
    default: return svm_f3(0.0f);
    }
}

// Attribute node output (svm_node_attr_surface_eval); float outputs are
// returned in .x.
K_INLINE float3 svm_attr(KernelScene sc, Surface s, uint id, uint out)
{
    uint d = svm_find_attr(sc, s, id);
    if (d == K_ATTR_NONE) {
        if (id == K_ATTR_UV) {
            float3 uv = svm_default_uv(sc, s);
            return out == K_ATTR_OUT_FLOAT ? svm_f3(svm_avg(uv)) : out == K_ATTR_OUT_ALPHA ? svm_f3(1.0f) : uv;
        }
        return svm_f3(0.0f);
    }
    uint type = sc.attr_descs[d].type;
    float4 f = svm_attr_value(sc, s, d);
    if (type == K_ATTR_FLOAT)
        return out == K_ATTR_OUT_ALPHA ? svm_f3(1.0f) : svm_f3(f.x);
    if (type == K_ATTR_FLOAT2)
        return out == K_ATTR_OUT_FLOAT ? svm_f3(f.x) : out == K_ATTR_OUT_ALPHA ? svm_f3(1.0f) : make_float3(f.x, f.y, 0.0f);
    if (type == K_ATTR_FLOAT4 || type == K_ATTR_RGBA)
        return out == K_ATTR_OUT_FLOAT ? svm_f3(svm_avg(f.xyz)) : out == K_ATTR_OUT_ALPHA ? svm_f3(f.w) : f.xyz;
    return out == K_ATTR_OUT_FLOAT ? svm_f3(svm_avg(f.xyz)) : out == K_ATTR_OUT_ALPHA ? svm_f3(1.0f) : f.xyz;
}

// Cycles' svm_node_normal_map. Returns Blender world space.
K_INLINE float3 svm_normal_map(KernelScene sc, Surface s, uint space, bool directx, uint tangent_id, float3 color,
                               float strength)
{
    color = (color - svm_f3(0.5f)) * 2.0f;
    if (directx)
        color.y = -color.y;
    float3 N;
    bool linear_strength = false;
    if (space == K_NMAP_TANGENT) {
        float3 tangent;
        float sign;
        // A UV map's own tangents, else the glTF ones (the default UV
        // map's, and any map a mesh did not export).
        uint d = tangent_id == K_ATTR_UV ? K_ATTR_NONE : svm_find_attr(sc, s, tangent_id);
        if (d == K_ATTR_NONE) {
            tangent = s.t_obj;
            sign = s.t_sign;
        } else {
            float4 t = svm_attr_value(sc, s, d);
            tangent = t.xyz;
            sign = t.w;
        }
        if (svm_is_zero3(tangent))
            return to_blender(s.ns);
        float3 normal = s.n_obj; // authored side, object space (glTF axes)
        color.x *= strength;
        color.y *= strength;
        color.z = 1.0f + (color.z - 1.0f) * svm_saturate(strength);
        float3 B = cross(normal, tangent) * sign;
        N = svm_safe_normalize(tangent * color.x + B * color.y + normal * color.z);
        N = svm_safe_normalize(xform_normal(sc.instances[s.instance], N)); // object_normal_transform
        if (s.backfacing)
            N = -N;
    } else {
        linear_strength = true;
        if (space == K_NMAP_BLENDER_OBJECT || space == K_NMAP_BLENDER_WORLD) {
            color.y = -color.y;
            color.z = -color.z;
        }
        if (space == K_NMAP_OBJECT || space == K_NMAP_BLENDER_OBJECT)
            N = svm_object_normal_to_world(sc, s, color);
        else
            N = from_blender(svm_safe_normalize(color));
        if (s.backfacing)
            N = -N;
    }
    if (linear_strength && strength != 1.0f) {
        strength = max(strength, 0.0f);
        N = svm_safe_normalize(s.ns + (N - s.ns) * strength);
    }
    float l = length(N);
    if (!(l > 0.0f) || !isfinite(l))
        N = s.ns;
    return to_blender(N);
}

// ------------------------------------------------------------ interpreter

// Principled BSDF node: writes the inputs the program sets into r.m, which
// holds the packed material (constant inputs); Cycles' closure.h principled
// setup reads the same values, kernel/shading.h builds the lobes. Returns
// the number of words after the op word.
K_INLINE uint svm_principled(SvmProg pr, uint pc, K_THREAD float* stack, Surface s, K_OUT(SvmResult) r)
{
    uint mask = pr.p[pc];
    uint n = 0u;
#define HAS(k) ((mask & (1u << (k))) != 0u)
#define NEXT() (((n++) & 1u) != 0u ? svm_hi(pr.p[pc + 1u + (n - 1u) / 2u]) : svm_lo(pr.p[pc + 1u + (n - 1u) / 2u]))
#define F() svm_load(pr, stack, NEXT())
#define V() svm_load3(pr, stack, NEXT())
    if (HAS(K_PRIN_BASE_COLOR)) {
        float3 c = V();
        r.m.base_color = make_float4(c.x, c.y, c.z, r.m.base_color.w);
    }
    if (HAS(K_PRIN_METALLIC))
        r.m.metallic = F();
    if (HAS(K_PRIN_ROUGHNESS))
        r.m.roughness = F();
    if (HAS(K_PRIN_IOR))
        r.m.ior = F();
    if (HAS(K_PRIN_ALPHA))
        r.m.base_color.w = F();
    if (HAS(K_PRIN_NORMAL)) {
        r.n.N = svm_safe_normalize_fallback(from_blender(V()), s.ns);
        r.n.flags |= K_SVMR_N;
    }
    if (HAS(K_PRIN_SSS_WEIGHT))
        r.m.subsurface.w = F();
    if (HAS(K_PRIN_SSS_RADIUS)) { // with K_PRIN_SSS_SCALE
        float3 radius = V();
        radius *= F();
        r.m.subsurface = make_float4(radius.x, radius.y, radius.z, r.m.subsurface.w);
    }
    if (HAS(K_PRIN_SSS_IOR))
        r.m.subsurface_ior = F();
    if (HAS(K_PRIN_SSS_ANISO))
        r.m.subsurface_anisotropy = F();
    if (HAS(K_PRIN_SPEC_LEVEL))
        r.m.specular_tint.w = F();
    if (HAS(K_PRIN_SPEC_TINT)) {
        float3 t = V();
        r.m.specular_tint = make_float4(t.x, t.y, t.z, r.m.specular_tint.w);
    }
    if (HAS(K_PRIN_ANISO))
        r.m.anisotropic = F();
    if (HAS(K_PRIN_ANISO_ROT))
        r.m.anisotropic_rotation = F();
    if (HAS(K_PRIN_TANGENT)) {
        r.n.T = from_blender(V());
        r.n.flags |= K_SVMR_T;
    }
    if (HAS(K_PRIN_TRANSMISSION))
        r.m.transmission = F();
    if (HAS(K_PRIN_COAT_WEIGHT))
        r.m.coat_tint.w = F();
    if (HAS(K_PRIN_COAT_ROUGHNESS))
        r.m.coat_roughness = F();
    if (HAS(K_PRIN_COAT_IOR))
        r.m.coat_ior = F();
    if (HAS(K_PRIN_COAT_TINT)) {
        float3 t = V();
        r.m.coat_tint = make_float4(t.x, t.y, t.z, r.m.coat_tint.w);
    }
    if (HAS(K_PRIN_COAT_NORMAL)) {
        r.n.coat_N = svm_safe_normalize_fallback(from_blender(V()), s.ns);
        r.n.flags |= K_SVMR_COAT_N;
    }
    if (HAS(K_PRIN_SHEEN_WEIGHT))
        r.m.sheen_tint.w = F();
    if (HAS(K_PRIN_SHEEN_ROUGHNESS))
        r.m.sheen_roughness = F();
    if (HAS(K_PRIN_SHEEN_TINT)) {
        float3 t = V();
        r.m.sheen_tint = make_float4(t.x, t.y, t.z, r.m.sheen_tint.w);
    }
    if (HAS(K_PRIN_EMISSION_COLOR)) { // with K_PRIN_EMISSION_STRENGTH
        float3 e = V();
        e *= F();
        r.m.emission = make_float4(e.x, e.y, e.z, 0.0f);
    }
    if (HAS(K_PRIN_FILM_THICKNESS))
        r.m.thin_film_thickness = F();
    if (HAS(K_PRIN_FILM_IOR))
        r.m.thin_film_ior = F();
#undef HAS
#undef NEXT
#undef F
#undef V
    return 1u + (n + 1u) / 2u;
}

// Runs the program at sc.svm[r.m.svm_offset] on `stack`. The graph
// compiler also runs it on the host, on nodes that read no scene data, to
// fold constants.
K_INLINE void svm_run(KernelScene sc, Camera cam, Surface s, float3 wi, K_THREAD float* stack, K_OUT(SvmResult) r)
{
    SvmProg pr;
    pr.p = sc.svm;
    uint start = r.m.svm_offset;
    pr.cbase = start + 1u;
    uint pc = pr.cbase + sc.svm[start];
    for (uint guard = 0u; guard < 4096u; guard++) {
        uint op = sc.svm[pc];
        uint kind = (op >> 8u) & 0xFFu;
        uint w1 = sc.svm[pc + 1u];
        uint w2 = sc.svm[pc + 2u];
        switch (op & 0xFFu) {
        case K_SVM_END:
            return;
        case K_SVM_MATH: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float v = svm_math(kind, svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                               svm_load(pr, stack, svm_lo(w2)));
            if (((op >> 16u) & 1u) != 0u)
                v = svm_saturate(v);
            svm_store(stack, svm_hi(w2), v);
            pc += 3u;
            break;
        }
        case K_SVM_VECTOR_MATH: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            uint w3 = sc.svm[pc + 3u];
            float value;
            float3 vec;
            svm_vector_math(kind, svm_load3(pr, stack, svm_lo(w1)), svm_load3(pr, stack, svm_hi(w1)),
                            svm_load3(pr, stack, svm_lo(w2)), svm_load(pr, stack, svm_hi(w2)), value, vec);
            svm_store(stack, svm_lo(w3), value);
            svm_store3(stack, svm_hi(w3), vec);
            pc += 4u;
            break;
        }
        case K_SVM_MIX_FLOAT: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float t = svm_load(pr, stack, svm_lo(w1));
            if ((kind & 1u) != 0u)
                t = svm_saturate(t);
            float a = svm_load(pr, stack, svm_hi(w1)), b = svm_load(pr, stack, svm_lo(w2));
            svm_store(stack, svm_hi(w2), a * (1.0f - t) + b * t);
            pc += 3u;
            break;
        }
        case K_SVM_MIX_VECTOR: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float3 t = (kind & 2u) != 0u ? svm_load3(pr, stack, svm_lo(w1)) : svm_f3(svm_load(pr, stack, svm_lo(w1)));
            if ((kind & 1u) != 0u)
                t = svm_saturate3(t);
            float3 a = svm_load3(pr, stack, svm_hi(w1)), b = svm_load3(pr, stack, svm_lo(w2));
            svm_store3(stack, svm_hi(w2), a * (svm_f3(1.0f) - t) + b * t);
            pc += 3u;
            break;
        }
        case K_SVM_MIX_COLOR: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float t = svm_load(pr, stack, svm_lo(w1));
            if (((op >> 16u) & 1u) != 0u)
                t = svm_saturate(t);
            float3 c = svm_mix(kind, t, svm_load3(pr, stack, svm_hi(w1)), svm_load3(pr, stack, svm_lo(w2)));
            if (((op >> 17u) & 1u) != 0u)
                c = svm_saturate3(c);
            svm_store3(stack, svm_hi(w2), c);
            pc += 3u;
            break;
        }
        case K_SVM_CLAMP: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float v = svm_load(pr, stack, svm_lo(w1));
            float lo = svm_load(pr, stack, svm_hi(w1)), hi = svm_load(pr, stack, svm_lo(w2));
            float c = (kind == 1u && lo > hi) ? min(max(v, hi), lo) : min(max(v, lo), hi);
            svm_store(stack, svm_hi(w2), c);
            pc += 3u;
            break;
        }
        case K_SVM_MAP_RANGE: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            uint w3 = sc.svm[pc + 3u], w4 = sc.svm[pc + 4u];
            bool clamp_r = ((op >> 16u) & 1u) != 0u;
            float v = svm_map_range(kind, clamp_r, svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                                    svm_load(pr, stack, svm_lo(w2)), svm_load(pr, stack, svm_hi(w2)),
                                    svm_load(pr, stack, svm_lo(w3)), svm_load(pr, stack, svm_hi(w3)));
            svm_store(stack, svm_lo(w4), v);
            pc += 5u;
            break;
        }
        case K_SVM_MAP_RANGE_V: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            uint w3 = sc.svm[pc + 3u], w4 = sc.svm[pc + 4u];
            bool clamp_r = ((op >> 16u) & 1u) != 0u;
            float3 v = svm_map_range_vector(kind, clamp_r, svm_load3(pr, stack, svm_lo(w1)),
                                            svm_load3(pr, stack, svm_hi(w1)), svm_load3(pr, stack, svm_lo(w2)),
                                            svm_load3(pr, stack, svm_hi(w2)), svm_load3(pr, stack, svm_lo(w3)),
                                            svm_load3(pr, stack, svm_hi(w3)));
            svm_store3(stack, svm_lo(w4), v);
            pc += 5u;
            break;
        }
        case K_SVM_SEPARATE: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float3 c = svm_separate_color(kind, svm_load3(pr, stack, svm_lo(w1)));
            svm_store(stack, svm_hi(w1), c.x);
            svm_store(stack, svm_lo(w2), c.y);
            svm_store(stack, svm_hi(w2), c.z);
            pc += 3u;
            break;
        }
        case K_SVM_COMBINE: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float3 c = make_float3(svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                                   svm_load(pr, stack, svm_lo(w2)));
            svm_store3(stack, svm_hi(w2), svm_combine_color(kind, c));
            pc += 3u;
            break;
        }
        case K_SVM_CONVERT: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            if (kind == K_CONVERT_FLOAT_TO_VECTOR)
                svm_store3(stack, svm_hi(w1), svm_f3(svm_load(pr, stack, svm_lo(w1))));
            else {
                float3 v = svm_load3(pr, stack, svm_lo(w1));
                svm_store(stack, svm_hi(w1), kind == K_CONVERT_COLOR_TO_FLOAT ? svm_gray(v) : svm_avg(v));
            }
            pc += 2u;
            break;
        }
        case K_SVM_TEX_COORD:
            if (!K_HAS(K_FEAT_SVM_COORD))
                return;
            svm_store3(stack, svm_lo(w1), svm_tex_coord(sc, cam, s, wi, kind, pr, pc + 2u));
            pc += kind == K_TEXCO_OBJECT_WITH_TRANSFORM ? 14u : 2u;
            break;
        case K_SVM_GEOMETRY: {
            if (!K_HAS(K_FEAT_SVM_COORD))
                return;
            float3 g = svm_geometry(sc, s, wi, kind);
            if (kind == K_GEOM_BACKFACING)
                svm_store(stack, svm_lo(w1), g.x);
            else
                svm_store3(stack, svm_lo(w1), g);
            pc += 2u;
            break;
        }
        case K_SVM_ATTR: {
            if (!K_HAS(K_FEAT_SVM_COORD))
                return;
            // Bit 16: a UV map, the default one when the mesh lacks it.
            uint id = w1;
            if (((op >> 16u) & 1u) != 0u && svm_find_attr(sc, s, id) == K_ATTR_NONE)
                id = K_ATTR_UV;
            float3 a = svm_attr(sc, s, id, kind);
            if (kind == K_ATTR_OUT_FLOAT3)
                svm_store3(stack, svm_lo(w2), a);
            else
                svm_store(stack, svm_lo(w2), a.x);
            pc += 3u;
            break;
        }
        case K_SVM_VERTEX_COLOR: {
            if (!K_HAS(K_FEAT_SVM_COORD))
                return;
            uint d = svm_find_attr(sc, s, w1);
            float3 c = svm_f3(0.0f);
            float alpha = 0.0f;
            if (d != K_ATTR_NONE) {
                float4 v = svm_attr_value(sc, s, d);
                uint type = sc.attr_descs[d].type;
                c = v.xyz;
                alpha = (type == K_ATTR_FLOAT4 || type == K_ATTR_RGBA) ? v.w : 1.0f;
            }
            svm_store3(stack, svm_lo(w2), c);
            svm_store(stack, svm_hi(w2), alpha);
            pc += 3u;
            break;
        }
        case K_SVM_OBJECT_INFO: {
            if (!K_HAS(K_FEAT_SVM_COORD))
                return;
            KObjectInfo oi = sc.object_info[s.instance];
            KInstance in = sc.instances[s.instance];
            if (kind == K_INFO_LOCATION)
                svm_store3(stack, svm_lo(w1), to_blender(make_float3(in.xform[0].w, in.xform[1].w, in.xform[2].w)));
            else if (kind == K_INFO_COLOR)
                svm_store3(stack, svm_lo(w1), oi.color.xyz);
            else {
                float v = kind == K_INFO_ALPHA          ? oi.color.w
                        : kind == K_INFO_OBJECT_INDEX   ? oi.pass_index
                        : kind == K_INFO_MATERIAL_INDEX ? svm_word_float(pr, pc + 2u)
                                                        : oi.random;
                svm_store(stack, svm_lo(w1), v);
            }
            pc += 3u;
            break;
        }
        case K_SVM_TANGENT: {
            if (!K_HAS(K_FEAT_SVM_NMAP))
                return;
            float3 T;
            if (kind != 0u)
                T = svm_radial_tangent(sc, s, (op >> 16u) & 3u);
            else {
                uint d = w1 == K_ATTR_UV ? K_ATTR_NONE : svm_find_attr(sc, s, w1);
                float3 t = d == K_ATTR_NONE ? s.t_obj : svm_attr_value(sc, s, d).xyz;
                if (svm_is_zero3(t))
                    T = svm_f3(0.0f);
                else {
                    t = xform_normal(sc.instances[s.instance], t);
                    T = cross(s.ns, normalize(cross(t, s.ns)));
                }
            }
            svm_store3(stack, svm_lo(w2), to_blender(T));
            pc += 3u;
            break;
        }
        case K_SVM_NORMAL_MAP: {
            if (!K_HAS(K_FEAT_SVM_NMAP))
                return;
            uint w3 = sc.svm[pc + 3u];
            float3 n = svm_normal_map(sc, s, kind, ((op >> 16u) & 1u) != 0u, w3, svm_load3(pr, stack, svm_lo(w1)),
                                      svm_load(pr, stack, svm_hi(w1)));
            svm_store3(stack, svm_lo(w2), n);
            pc += 4u;
            break;
        }
        case K_SVM_IMAGE: {
            if (!K_HAS(K_FEAT_SVM_IMAGE))
                return;
            uint w3 = sc.svm[pc + 3u];
            uint flags = op >> 16u;
            float3 co = svm_load3(pr, stack, svm_lo(w2));
            float4 f;
            if (K_HAS(K_FEAT_SVM_IMAGE_X) && kind == K_IMG_PROJ_BOX)
                f = svm_image_box(sc, s, w1, co, flags, svm_word_float(pr, pc + 4u));
            else {
                float2 uv = !K_HAS(K_FEAT_SVM_IMAGE_X)    ? make_float2(co.x, co.y)
                          : kind == K_IMG_PROJ_SPHERE ? svm_map_to_sphere((co - svm_f3(0.5f)) * 2.0f)
                          : kind == K_IMG_PROJ_TUBE   ? svm_map_to_tube((co - svm_f3(0.5f)) * 2.0f)
                                                      : make_float2(co.x, co.y);
                f = svm_image_lookup(sc, w1, uv, flags);
            }
            svm_store3(stack, svm_hi(w2), f.xyz);
            svm_store(stack, svm_lo(w3), f.w);
            pc += 5u;
            break;
        }
        case K_SVM_ENVIRONMENT: {
            if (!K_HAS(K_FEAT_SVM_IMAGE))
                return;
            uint w3 = sc.svm[pc + 3u];
            float3 co = svm_safe_normalize(svm_load3(pr, stack, svm_lo(w2)));
            float2 uv = kind == K_ENV_MIRROR_BALL ? svm_direction_to_mirrorball(co) : svm_direction_to_equirect(co);
            float4 f = svm_image_lookup(sc, w1, uv, op >> 16u);
            svm_store3(stack, svm_hi(w2), f.xyz);
            svm_store(stack, svm_lo(w3), f.w);
            pc += 4u;
            break;
        }
        case K_SVM_MAPPING: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            uint w3 = sc.svm[pc + 3u];
            float3 v = svm_mapping(kind, svm_load3(pr, stack, svm_lo(w1)), svm_load3(pr, stack, svm_hi(w1)),
                                   svm_load3(pr, stack, svm_lo(w2)), svm_load3(pr, stack, svm_hi(w2)));
            svm_store3(stack, svm_lo(w3), v);
            pc += 4u;
            break;
        }
        case K_SVM_NORMAL: {
            if (!K_HAS(K_FEAT_SVM_UTIL))
                return;
            float3 dir = normalize(make_float3(svm_word_float(pr, pc + 3u), svm_word_float(pr, pc + 4u),
                                               svm_word_float(pr, pc + 5u)));
            svm_store3(stack, svm_hi(w1), dir);
            svm_store(stack, svm_lo(w2), dot(dir, normalize(svm_load3(pr, stack, svm_lo(w1)))));
            pc += 6u;
            break;
        }
        case K_SVM_PRINCIPLED:
            pc += 1u + svm_principled(pr, pc + 1u, stack, s, r);
            break;
        case K_SVM_EMISSION: {
            float3 e = svm_load3(pr, stack, svm_lo(w1)) * svm_load(pr, stack, svm_hi(w1));
            r.m.emission = make_float4(e.x, e.y, e.z, 0.0f);
            pc += 2u;
            break;
        }
        default:
            return;
        }
    }
}

// Runs the shader of material r.m (svm_offset) at s, seen from direction
// wi (glTF world, towards the viewer). r.m must hold the packed material;
// closure nodes overwrite its Principled inputs.
K_INLINE void svm_eval(KernelScene sc, Camera cam, Surface s, float3 wi, K_OUT(SvmResult) r)
{
    float stack[K_SVM_STACK_SIZE];
    r.n = svm_normals_none();
    svm_run(sc, cam, s, wi, stack, r);
}

K_NAMESPACE_END

#endif
