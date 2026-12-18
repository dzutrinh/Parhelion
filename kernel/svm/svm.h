// Shader graph interpreter (M5): runs a material's bytecode
// (kernel/svm/types.h) at a surface point and returns the Principled inputs
// it produces. Node code follows Cycles 5.2 (kernel/svm/svm.h, tex_coord.h,
// geometry.h, attribute.h, vertex_color.h, image.h, normal.h, mapping.h,
// closure.h; camera/projection.h; device/gpu/image.h; Apache-2.0).
//
// Graph values live in Blender's world space (Z up). The kernel works in
// glTF space (Y up): blender = (x, -z, y), glTF = (x, z, -y), in world and
// object space alike (the glTF exporter converts both).

#ifndef PARHELION_KERNEL_SVM_SVM_H
#define PARHELION_KERNEL_SVM_SVM_H

#ifndef K_MSL
#ifndef KG_PARAMS
#include "device/cpu/cpu_intersect.h" // KG_PARAMS, intersect_* (tracing nodes)
#endif
#endif
#include "../bsdf.h"
#include "../camera.h"
#include "../geometry.h"
#include "../grid.h"
#include "../phase.h"
#include "../rng.h"
#include "../sample_pattern.h"
#include "../texture.h"
#include "gabor.h"
#include "math.h"
#include "noise.h"
#include "radial_tiling.h"
#include "sky.h"
#include "textures.h"
#include "types.h"
#include "voronoi.h"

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

// What a closure tree produced besides its BSDF closures
// (K_MATF_SVM_CLOSURE; kernel/svm/closure.h). All in glTF world space.
struct SvmClosureOut {
    float pw;           // Principled BSDF weight (0: no Principled lobes)
    float3 emission;    // Emission and Background closures
    float3 transparent; // Transparent BSDFs (Principled alpha not included)
    float3 portal;      // Ray Portal BSDFs
    float3 holdout;     // Holdout closures (Cycles' surface_shader_apply_holdout)
    float3 portal_P;
    float3 portal_D;
    // Subsurface Scattering node (one per shader): sss_weight 0 means none.
    float3 sss_weight;
    float3 sss_albedo;
    float3 sss_radius;
    float3 sss_N;
    float sss_ior;
    float sss_alpha;
    float sss_aniso;
    uint sss_method; // K_SSS_METHOD_*
    bool dispersion; // a further Principled set up a dispersive glass (Bsdf::dispersion)
};

K_INLINE SvmClosureOut svm_closure_out_none()
{
    SvmClosureOut c;
    c.pw = 0.0f;
    c.dispersion = false;
    c.emission = make_float3(0.0f, 0.0f, 0.0f);
    c.transparent = c.emission;
    c.portal = c.emission;
    c.holdout = c.emission;
    c.portal_P = c.emission;
    c.portal_D = c.emission;
    c.sss_weight = c.emission;
    c.sss_albedo = c.emission;
    c.sss_radius = c.emission;
    c.sss_N = c.emission;
    c.sss_ior = 1.0f;
    c.sss_alpha = 1.0f;
    c.sss_aniso = 0.0f;
    c.sss_method = 0u;
    return c;
}

// What a shader produced: Principled inputs in a KMaterial (textures
// unset), linked normals and, for closure trees, the rest.
struct SvmResult {
    KMaterial m;
    SvmNormals n;
    SvmClosureOut c;
    VolClosure v; // volume programs only (svm_eval_volume)
};

// Ray type bits of SvmPath::vis (Cycles' PATH_RAY_VISIBILITY_* and the
// path flags the Light Path node reads).
#define K_LP_CAMERA 1u
#define K_LP_TRANSMIT 2u
#define K_LP_DIFFUSE 4u
#define K_LP_GLOSSY 8u
#define K_LP_VOLUME 16u
#define K_LP_SHADOW 32u
#define K_LP_SINGULAR 64u
#define K_LP_REFLECT 128u
#define K_LP_EMISSION 256u // emission evaluated for light sampling (one bounce further)
#define K_LP_TRACE 512u    // the nodes may trace rays (path vertices only, as in Cycles)

// The path at the shading point, for the nodes that read it or trace rays
// (M5 step 6; Cycles' path state, sd->ray_length and sd->dP).
struct SvmPath {
    uint sobol;      // Sobol index of the path's sample
    uint sobol_len;  // 0: PCG sampler (numbers by hashing rng)
    uint sobol_first; // Blue-Noise First: 0 off, 1 a later sample, 2 sample 0 (sobol = rng_pixel);
                      // 3: Tabulated Sobol (sobol: sample | pixel hash, integrator.h path_sobol_index)
    float scrambling_distance; // Tabulated Sobol's
    uint seed;                 // the render's seed (KernelParams::seed)
    uint rng;        // PCG state at this vertex
    uint dim;        // the vertex's dimension set (path_dim_base)
    uint bounce;     // Ray Depth before Cycles' +1 for shadow and emission
    uint transparent; // Transparent Depth
    uint depths;     // diffuse | glossy << 8 | transmission << 16 | portal << 24
    uint vis;        // K_LP_*
    float ray_length;
    float dP;        // compact differential of the shading point (Cycles' sd->dP)
    float min_ray_pdf; // smallest BSDF pdf so far on the path (Bevel)
    uint aov;          // film float4 of the pixel's first AOV pass, K_SVM_NO_AOV: AOV nodes write nothing
};
#define K_SVM_NO_AOV 0xFFFFFFFFu

K_INLINE SvmPath svm_path_none()
{
    SvmPath p;
    p.sobol = 0u;
    p.sobol_len = 0u;
    p.sobol_first = 0u;
    p.scrambling_distance = 1.0f;
    p.seed = 0u;
    p.rng = 0u;
    p.dim = 0u;
    p.bounce = 0u;
    p.transparent = 0u;
    p.depths = 0u;
    p.vis = K_LP_CAMERA;
    p.ray_length = 0.0f;
    p.dP = 0.0f;
    p.min_ray_pdf = 3.4e38f;
    p.aov = K_SVM_NO_AOV;
    return p;
}

// A shadow ray crossing a surface (`t`: the segment's length).
K_INLINE SvmPath svm_path_shadow(float t)
{
    SvmPath p = svm_path_none();
    p.vis = K_LP_SHADOW;
    p.ray_length = t;
    return p;
}

// Whether AO, Bevel and Raycast nodes trace (Cycles' RAYTRACE node group):
// not in node mask NM, and never for shadow rays
// (KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW, kernel/svm/types.h).
template <uint NM>
K_INLINE bool svm_traces(SvmPath sp)
{
    return (NM & K_NODE_RAYTRACE) != 0u && (sp.vis & K_LP_SHADOW) == 0u;
}

// Sample `branch` of `branches` drawn at one vertex (AO, Bevel): Cycles'
// path_branched_rng_2D, which takes sample index sample * branches + branch
// of the pixel's sequence, so the branches of a vertex are stratified
// together (this changes the mean of Bevel's normalised sum, not only its
// noise). sp.sobol is sample + rng_pixel * sobol_len (blue-noise indexing,
// sobol_len a power of two).
K_INLINE float2 svm_path_rng_2d(SvmPath sp, uint dim, uint branch, uint branches)
{
    if (sp.sobol_len != 0u && sp.sobol_first == 3u) { // Tabulated Sobol (integrator.h tab_sobol_*)
        const uint s = (sp.sobol & (sp.sobol_len - 1u)) * branches + branch, h = sp.sobol & ~(sp.sobol_len - 1u);
        float2 v = sobol_burley_2d(s, dim, sp.scrambling_distance < 1.0f ? sp.seed : h);
        if (sp.scrambling_distance < 1.0f) {
            uint i = (dim ^ 61u) ^ h, j = (dim ^ 61u) ^ (h ^ 0xca0e1151u);
            i += i << 3u;
            i ^= i >> 4u;
            i *= 0x27d4eb2du;
            j += j << 3u;
            j ^= j >> 4u;
            j *= 0x27d4eb2du;
            v.x += sp_uint_to_float_excl(i) * sp.scrambling_distance;
            v.y += sp_uint_to_float_excl(j) * sp.scrambling_distance;
            v = make_float2(v.x - floor(v.x), v.y - floor(v.y));
        }
        return v;
    }
    if (sp.sobol_len != 0u && sp.sobol_first != 0u) {
        // Blue-Noise First (path_sobol_index): sample s = sample * branches + branch,
        // sample 0 in its own sequence.
        uint sample = sp.sobol_first == 2u ? 0u : (sp.sobol & (sp.sobol_len - 1u)) + 1u;
        uint rng_pixel = sp.sobol_first == 2u ? sp.sobol : (sp.sobol - (sample - 1u)) / sp.sobol_len;
        uint s = sample * branches + branch;
        return s == 0u ? sobol_burley_2d(rng_pixel, dim, 0x0cd0519fu)
                       : sobol_burley_2d((s - 1u) + rng_pixel * sp.sobol_len, dim, 0u);
    }
    if (sp.sobol_len != 0u) {
        uint sample = sp.sobol & (sp.sobol_len - 1u);
        return sobol_burley_2d(sp.sobol - sample + sample * branches + branch, dim, 0u);
    }
    uint h = hash_u32(sp.rng ^ hash_u32(dim * 0x9E3779B9u + branch));
    uint h2 = hash_u32(h + 0x632BE5ABu);
    return make_float2(float(h >> 8u) * (1.0f / 16777216.0f), float(h2 >> 8u) * (1.0f / 16777216.0f));
}

K_INLINE float3 to_blender(float3 v) { return make_float3(v.x, -v.z, v.y); }
K_INLINE float3 from_blender(float3 v) { return make_float3(v.x, v.z, -v.y); }

#include "context.h"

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
    if (K_HAS2(K_FEAT2_HAIR) && (mesh.flags & K_MESH_CURVES) != 0u) {
        i0 = i1 = i2 = 0u;
        return;
    }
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
    if (K_HAS2(K_FEAT2_HAIR) && s.curve) {
        // Cycles' curve_attribute_*: the segment's two keys, linear in u (curve-domain values
        // are repeated on their keys); laid out as the control points (pack_curves).
        KMesh mesh = sc.meshes[sc.instances[s.instance].mesh];
        if ((mesh.flags & K_MESH_CURVES) != 0u) {
            uint k = sc.indices[(mesh.first_triangle + s.prim) * 3u] - mesh.first_vertex;
            return sc.attr_data[a.offset + k] * (1.0f - s.bu) + sc.attr_data[a.offset + k + 1u] * s.bu;
        }
    }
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
    KInstance in = instance_at(sc, s.instance, s.time);
    float3 d = s.p - make_float3(in.xform[0].w, in.xform[1].w, in.xform[2].w);
    return to_blender(in.nxform[0].xyz * d.x + in.nxform[1].xyz * d.y + in.nxform[2].xyz * d.z);
}

// Cycles' object_inverse_normal_transform (transpose of object -> world).
K_INLINE float3 svm_object_inverse_normal(KernelScene sc, Surface s, float3 n_world_gltf)
{
    KInstance in = instance_at(sc, s.instance, s.time);
    return to_blender(svm_safe_normalize(in.xform[0].xyz * n_world_gltf.x + in.xform[1].xyz * n_world_gltf.y +
                                         in.xform[2].xyz * n_world_gltf.z));
}

// Cycles' object_normal_transform: Blender object-space vector -> glTF world.
K_INLINE float3 svm_object_normal_to_world(KernelScene sc, Surface s, float3 v_obj_blender)
{
    return normalize(xform_normal(instance_at(sc, s.instance, s.time), from_blender(v_obj_blender)));
}

// Cycles' ATTR_STD_GENERATED: the undeformed position (Blender's ORCO, from
// before shape keys and modifiers) when the mesh has it, else the position,
// in the mesh's texture space.
K_INLINE float3 svm_generated(KernelScene sc, Surface s)
{
    KMeshAttr ma = sc.mesh_attrs[sc.instances[s.instance].mesh];
    uint d = svm_find_attr(sc, s, K_ATTR_ORCO);
    float3 P = d != K_ATTR_NONE ? svm_attr_value(sc, s, d).xyz : svm_object_position(sc, s);
    return P * ma.texspace_scale.xyz - ma.texspace_offset.xyz;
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
    if ((flags & K_IMGF_TO_WS) != 0u) {
        float3 c = lut_mat3(sc.lut, K_LUT_COLOR + 9, make_float3(r.x, r.y, r.z));
        r = make_float4(c.x, c.y, c.z, r.w);
    }
    return r;
}

// Cycles' kernel_image_udim_map: the tile under the UV (truncated, as Cycles' (int) casts),
// its texture from the op's table at word t, and the UV within it; magenta, Cycles'
// IMAGE_MISSING_RGBA, where there is no tile.
K_INLINE float4 svm_image_udim(KernelScene sc, SvmProg pr, uint t, float2 uv, uint flags)
{
    int tx = int(uv.x), ty = int(uv.y);
    if (tx < 0 || ty < 0 || tx >= 10)
        return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
    uint tile = uint(1001 + 10 * ty + tx), n = pr.p[t];
    for (uint i = 0u; i < n; i++)
        if (pr.p[t + 1u + 2u * i] == tile)
            return svm_image_lookup(sc, pr.p[t + 2u + 2u * i], make_float2(uv.x - float(tx), uv.y - float(ty)), flags);
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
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
    // The world (K_TEXCO_BACKGROUND): s.p is the ray direction and Cycles
    // takes the point camera + direction, so the offset from the camera is s.p.
    bool bg = (kind & K_TEXCO_BACKGROUND) != 0u;
    switch (kind & ~K_TEXCO_BACKGROUND) {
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
        float3 d = bg ? s.p : s.p - cam.origin.xyz;
        return camera_world_to_pano(cam, d); // Cycles' camera space (kernel/camera.h)
    }
    case K_TEXCO_WINDOW: {
        float3 d = bg ? s.p : s.p - cam.origin.xyz;
        if (camera_pano_type(cam) != K_PANO_NONE) {
            // Cycles' camera_world_to_ndc for a panorama: where the
            // direction lands in the image.
            float2 uv = direction_to_panorama(cam, normalize(camera_world_to_pano(cam, d)));
            return make_float3(uv.x, uv.y, 0.0f);
        }
        if (camera_is_ortho(cam)) {
            // Cycles' camera_world_to_ndc for an orthographic camera: linear
            // in the image plane, of the point itself. The world takes the
            // direction as the point, except that a camera ray takes its
            // origin (Cycles' ray_P), which world_eval leaves in t_obj.
            float3 q = (bg && s.t_sign == 0.0f ? s.t_obj : s.p) - cam.origin.xyz;
            float rx = dot(q, cam.right.xyz) / dot(cam.right.xyz, cam.right.xyz);
            float ry = dot(q, cam.up.xyz) / dot(cam.up.xyz, cam.up.xyz);
            return make_float3((rx - cam.window.x) / (cam.window.y - cam.window.x),
                               (ry - cam.window.z) / (cam.window.w - cam.window.z), 0.0f);
        }
        float z = dot(d, cam.forward.xyz);
        if (z == 0.0f)
            return svm_f3(0.0f);
        // Where the point lands in the image window (a shifted lens moves it).
        float rx = dot(d, cam.right.xyz) / dot(cam.right.xyz, cam.right.xyz) / z;
        float ry = dot(d, cam.up.xyz) / dot(cam.up.xyz, cam.up.xyz) / z;
        return make_float3((rx - cam.window.x) / (cam.window.y - cam.window.x),
                           (ry - cam.window.z) / (cam.window.w - cam.window.z), 0.0f);
    }
    case K_TEXCO_REFLECTION: return to_blender(s.ns * (2.0f * dot(s.ns, wi)) - wi);
    default: return svm_f3(0.0f);
    }
}

// Curves Info on a curve hit (Cycles' svm_node_hair_info, geom/curve.h);
// 0 elsewhere. Intercept is per key in uvs.x (scene/pack.cpp pack_curves).
K_INLINE float3 svm_curve_info(KernelScene sc, Surface s, float3 wi, uint kind)
{
    KInstance in = instance_at(sc, s.instance, s.time);
    KMesh mesh = sc.meshes[in.mesh];
    bool curve = K_HAS2(K_FEAT2_HAIR) && (mesh.flags & K_MESH_CURVES) != 0u;
    if (kind == K_GEOM_CURVE_IS_STRAND)
        return svm_f3(curve ? 1.0f : 0.0f);
    if (!curve)
        return svm_f3(0.0f);
    uint seg = mesh.first_triangle + s.prim;
    uint k0 = sc.indices[seg * 3u];
    KCurve kc = sc.curves[sc.indices[seg * 3u + 1u]];
    switch (kind) {
    case K_GEOM_CURVE_INTERCEPT: return svm_f3(sc.uvs[k0].x + (sc.uvs[k0 + 1u].x - sc.uvs[k0].x) * s.bu);
    case K_GEOM_CURVE_LENGTH: return svm_f3(kc.length);
    case K_GEOM_CURVE_RANDOM: return svm_f3(kc.random);
    case K_GEOM_CURVE_THICKNESS: {
        const MeshTime mt = mesh_time(sc, mesh, in.mesh, s.time); // Cycles' curve_thickness: at the ray's time
        float r0 = curve_key_at(sc, mt, k0).w, r1 = curve_key_at(sc, mt, k0 + 1u).w;
        float d = 2.0f * (r0 + (r1 - r0) * s.bu) * (1.0f / 1.7320508f);
        return svm_f3(length(xform_vector(in, make_float3(d, d, d))));
    }
    case K_GEOM_CURVE_TANGENT_NORMAL: {
        float3 dPdu = s.t_obj;
        float3 tgN = -(-wi - dPdu * (dot(dPdu, -wi) / dot(dPdu, dPdu)));
        return to_blender(normalize(tgN));
    }
    default: return svm_f3(0.0f);
    }
}

// Point Info on a point cloud (Cycles' geom/point.h point_position,
// point_radius, point_random); 0 elsewhere.
K_INLINE float3 svm_point_info(KernelScene sc, Surface s, uint kind)
{
    KInstance in = instance_at(sc, s.instance, s.time);
    KMesh mesh = sc.meshes[in.mesh];
    if (!K_HAS2(K_FEAT2_POINTS) || (mesh.flags & K_MESH_POINTS) == 0u)
        return svm_f3(0.0f);
    uint i = sc.indices[(mesh.first_triangle + s.prim) * 3u];
    float4 c = sc.positions[mesh.first_vertex + i];
    switch (kind) {
    case K_GEOM_POINT_POSITION: return to_blender(xform_point(in, c.xyz));
    case K_GEOM_POINT_RADIUS: {
        float r = c.w * (1.0f / 1.7320508f);
        return svm_f3(length(xform_vector(in, make_float3(r, r, r))));
    }
    case K_GEOM_POINT_RANDOM: return svm_f3(hash_uint2_to_float(i, 0u)); // blender/pointcloud.cpp
    default: return svm_f3(0.0f);
    }
}

K_INLINE float3 svm_geometry(KernelScene sc, Surface s, float3 wi, uint kind)
{
    if (kind >= K_GEOM_POINT_POSITION)
        return svm_point_info(sc, s, kind);
    if (kind >= K_GEOM_CURVE_IS_STRAND)
        return svm_curve_info(sc, s, wi, kind);
    if (K_HAS2(K_FEAT2_HAIR) && kind == K_GEOM_TANGENT &&
        (sc.meshes[sc.instances[s.instance].mesh].flags & K_MESH_CURVES) != 0u)
        return to_blender(normalize(s.t_obj)); // Cycles: the curve's dPdu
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
        N = svm_safe_normalize(xform_normal(instance_at(sc, s.instance, s.time), N)); // object_normal_transform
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

// Cycles' svm_node_vector_displacement: (vector - midlevel) * scale, in
// tangent space (tangent, normal, bitangent of the shading normal in object
// space; without tangents the triangle's dPdu, which Cycles takes in world
// space), object space or world space; out in world space.
K_INLINE float3 svm_vector_displacement(KernelScene sc, Surface s, uint space, uint tangent_id, float3 v, float mid,
                                        float scale)
{
    float3 dP = (v - svm_f3(mid)) * scale;
    if (space == K_NMAP_WORLD)
        return dP;
    KInstance in = instance_at(sc, s.instance, s.time);
    float3 d;
    if (space == K_NMAP_TANGENT) {
        // object_inverse_normal_transform: the transposed transform, normalised.
        float3 ns = s.ns;
        float3 normal = svm_safe_normalize(make_float3(in.xform[0].x * ns.x + in.xform[1].x * ns.y + in.xform[2].x * ns.z,
                                                       in.xform[0].y * ns.x + in.xform[1].y * ns.y + in.xform[2].y * ns.z,
                                                       in.xform[0].z * ns.x + in.xform[1].z * ns.y + in.xform[2].z * ns.z));
        float3 tangent;
        float sign = 1.0f;
        bool found = false;
        uint dt = tangent_id == K_ATTR_UV ? K_ATTR_NONE : svm_find_attr(sc, s, tangent_id);
        if (dt != K_ATTR_NONE) {
            float4 t = svm_attr_value(sc, s, dt);
            tangent = t.xyz;
            sign = t.w;
            found = true;
        } else if (!svm_is_zero3(s.t_obj)) {
            tangent = s.t_obj;
            sign = s.t_sign;
            found = true;
        }
        if (!found) {
            uint i0, i1, i2;
            svm_tri_vertices(sc, s, i0, i1, i2);
            KMesh mesh = sc.meshes[in.mesh];
            float3 p0 = sc.positions[mesh.first_vertex + i0].xyz, p1 = sc.positions[mesh.first_vertex + i1].xyz;
            tangent = svm_safe_normalize(xform_vector(in, p1 - p0)); // Cycles' normalize(sd->dPdu)
        }
        float3 bitangent = svm_safe_normalize(cross(normal, tangent));
        if (found)
            bitangent = bitangent * sign;
        d = tangent * dP.x + normal * dP.y + bitangent * dP.z; // components along glTF object axes
    } else {
        d = from_blender(dP);
    }
    return to_blender(xform_vector(in, d)); // object_dir_transform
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
    if (HAS(K_PRIN_DIFFUSE_ROUGHNESS))
        r.m.diffuse_roughness = F();
    if (HAS(K_PRIN_THIN_WALL))
        r.m.thin_wall = F();
    if (HAS(K_PRIN_DISPERSION))
        r.m.inv_abbe = F();
#undef HAS
#undef NEXT
#undef F
#undef V
    return 1u + (n + 1u) / 2u;
}

#include "closure.h"
#include "volume.h"

// Principled Hair and Hair BSDF ops (Cycles' svm_node_closure_bsdf).
K_INLINE uint svm_hair_closure(KernelScene sc, SvmProg pr, uint pc, K_THREAD float* stack, Surface s, float3 wi,
                               SvmPath sp, bool build, K_OUT(SvmResult) r, K_OUT(ClosureList) L)
{
    uint op = pr.p[pc];
    uint kind = (op >> 8u) & 0xFFu;
    uint opt = op >> 16u;
    bool huang = kind == K_CLN_HAIR && (opt & K_HAIR_HUANG) != 0u;
    uint len = kind == K_CLN_HAIR ? (huang ? 10u : 8u) : 5u;
    // Without closures (shadow rays) Cycles sets no hair closure up, so the
    // Huang model's transparency outside the ellipse doesn't reach shadows:
    // shade_shadow evaluates with max_closures 0 and bsdf_alloc fails.
    if (!K_HAS2(K_FEAT2_HAIR) || !K_HAS(K_FEAT_CL_EXTRA) || !build)
        return len;
    uint w1 = pr.p[pc + 1u];
    float mix_w = svm_lo(w1) == K_SVM_NONE ? 1.0f : svm_load(pr, stack, svm_lo(w1));
    if (mix_w == 0.0f)
        return len;
    KInstance in = instance_at(sc, s.instance, s.time);
    uint mflags = sc.meshes[in.mesh].flags;
    bool curve = (mflags & K_MESH_CURVES) != 0u;
    uint w2 = pr.p[pc + 2u], w3 = pr.p[pc + 3u], w4 = pr.p[pc + 4u];
    if (kind == K_CLN_HAIR_OLD) {
        float3 col = svm_load3(pr, stack, svm_lo(w2));
        Closure c = svm_closure_begin(col * mix_w, (opt & 1u) != 0u ? K_CL_HAIR_TRANSMISSION : K_CL_HAIR_REFLECTION,
                                      K_FR_NONE, maybe_valid_specular_N(s.mflags, s.ng, wi, s.ns));
        c.alpha = kclamp(svm_load(pr, stack, svm_lo(w3)), 0.001f, 1.0f);
        c.alpha_y = kclamp(svm_load(pr, stack, svm_hi(w3)), 0.001f, 1.0f);
        c.ior = -svm_load(pr, stack, svm_hi(w2));
        if ((opt & 2u) != 0u)
            c.T = normalize(from_blender(svm_load3(pr, stack, svm_lo(w4))));
        else if (!curve) {
            // Cycles: the triangle's dPdv, offset 0. Here the tangent's
            // bitangent stands in (zero without tangents).
            c.T = normalize(cross(s.ns, normalize(xform_vector(in, s.t_obj))));
            c.ior = 0.0f;
        } else
            c.T = normalize(s.t_obj);
        if (c.sample_weight > 0.0f)
            bsdf_push(L, c);
        return len;
    }
    uint w5 = pr.p[pc + 5u], w6 = pr.p[pc + 6u], w7 = pr.p[pc + 7u];
    float tilt = svm_load(pr, stack, svm_hi(w4));
    float ior = svm_load(pr, stack, svm_lo(w4));
    // Random: the curve's Random unless the socket is linked.
    float random = svm_load(pr, stack, svm_hi(w5));
    if ((opt & K_HAIR_RANDOM_LINKED) == 0u && curve)
        random = sc.curves[sc.indices[(sc.meshes[in.mesh].first_triangle + s.prim) * 3u + 1u]].random;
    float f_rough = 1.0f + 2.0f * (random - 0.5f) * svm_load(pr, stack, svm_lo(w5));
    float roughness = svm_load(pr, stack, svm_hi(w2)) * f_rough;
    float radial = huang ? roughness : svm_load(pr, stack, svm_lo(w3)) * f_rough;
    uint param = opt & 3u;
    float3 sigma;
    if (param == K_HAIR_PARAM_ABSORPTION) {
        sigma = svm_load3(pr, stack, svm_lo(w2));
    } else if (param == K_HAIR_PARAM_MELANIN) {
        float melanin = svm_load(pr, stack, svm_lo(w6));
        float redness = svm_load(pr, stack, svm_hi(w6));
        float rc = saturatef(svm_load(pr, stack, svm_hi(w7)));
        melanin *= 1.0f + 2.0f * (random - 0.5f) * rc;
        melanin = -log(max(1.0f - melanin, 0.0001f));
        float eu = melanin * (1.0f - redness), pheo = melanin * redness;
        sigma = make_float3(0.506f, 0.841f, 1.653f) * eu + make_float3(0.343f, 0.733f, 1.924f) * pheo;
        float3 tint = svm_load3(pr, stack, svm_lo(w7));
        float x = radial;
        float sc_r = (((((0.245f * x) + 5.574f) * x - 10.73f) * x + 2.532f) * x - 0.215f) * x + 5.969f;
        float3 lt = make_float3(log(max(tint.x, 0.0f)), log(max(tint.y, 0.0f)), log(max(tint.z, 0.0f))) / sc_r;
        sigma += lt * lt;
    } else {
        float3 col = svm_load3(pr, stack, svm_lo(w2));
        float x = radial;
        float sc_r = (((((0.245f * x) + 5.574f) * x - 10.73f) * x + 2.532f) * x - 0.215f) * x + 5.969f;
        float3 lc = make_float3(log(max(col.x, 0.0f)), log(max(col.y, 0.0f)), log(max(col.z, 0.0f))) / sc_r;
        sigma = lc * lc;
    }
    if (huang) {
        // Cycles' Huang branch of svm_node_closure_bsdf: radial roughness is
        // the roughness (above, for sigma), the closure is set up only with
        // some lobe, and a hit outside the projected radius is transparent.
        uint w8 = pr.p[pc + 8u], w9 = pr.p[pc + 9u];
        float3 lobes = make_float3(svm_load(pr, stack, svm_hi(w8)), svm_load(pr, stack, svm_lo(w9)),
                                   svm_load(pr, stack, svm_hi(w9)));
        if (lobes.x <= 0.0f && lobes.y <= 0.0f && lobes.z <= 0.0f)
            return len;
        float aspect = svm_load(pr, stack, svm_lo(w8));
        uint seg = sc.meshes[in.mesh].first_triangle + s.prim;
        float3 curve_N = zero3();
        float coverage = 1.0f;
        if (curve) {
            uint k0 = sc.indices[seg * 3u];
            if (aspect != 1.0f) {
                float3 n0 = sc.normals[k0].xyz, n1 = sc.normals[k0 + 1u].xyz;
                curve_N = xform_vector(in, n0 + (n1 - n0) * s.bu);
            }
            if ((sp.vis & K_LP_CAMERA) != 0u) {
                const MeshTime mt = mesh_time(sc, sc.meshes[in.mesh], in.mesh, s.time);
                float r0 = curve_key_at(sc, mt, k0).w, r1 = curve_key_at(sc, mt, k0 + 1u).w;
                coverage = 0.5f * sp.dP / ((r0 + (r1 - r0) * s.bu) * instance_scale(in));
            }
        }
        Closure c = svm_closure_begin(make_float3(mix_w, mix_w, mix_w), K_CL_HAIR_HUANG, K_FR_NONE, s.ns);
        bool ribbon = curve && (mflags & K_MESH_CURVE_RIBBON) != 0u;
        uint seed = huang_hash(sp.rng ^ huang_hash(sp.dim ^ 0xb4bc3953u));
        if (!hair_huang_setup(c, s.t_obj, wi, s.ns, curve, ribbon, s.bv, curve_N, roughness, tilt, ior, aspect, sigma,
                              lobes, coverage, seed)) {
            r.c.transparent += make_float3(mix_w, mix_w, mix_w);
            return len;
        }
        if (c.sample_weight > 0.0f)
            bsdf_push(L, c);
        return len;
    }
    float m0 = 1.0f - saturatef(svm_load(pr, stack, svm_hi(w3)));
    Closure c = svm_closure_begin(make_float3(mix_w, mix_w, mix_w), K_CL_HAIR_CHIANG, K_FR_NONE, s.ns);
    bool ribbon = curve && (mflags & K_MESH_CURVE_RIBBON) != 0u;
    c = hair_chiang_setup(c, s.t_obj, wi, s.ng, ribbon, s.bv, roughness, radial, m0, tilt, ior, sigma);
    if (c.sample_weight > 0.0f)
        bsdf_push(L, c);
    return len;
}


// A Principled BSDF after the first in a closure tree (K_FEAT2_PRINCIPLED_N):
// the first keeps the fixed lobes (kernel/shading.h); this one is set up at
// its closure op from its own inputs (all inline, after the op's weight
// word) and its lobes go into the closure list, as Cycles' closures do.
// Its alpha adds to the tree's transparency, its emission to the tree's.
K_INLINE float3 principled_setup(KernelScene sc, KMaterial m, Surface s, float3 wi, SvmNormals ov, K_OUT(Bsdf) b,
                                 K_OUT(ClosureList) L, uint caustics_off, float w0, bool pass);

K_NOINLINE uint svm_principled_extra(KernelScene sc, SvmProg pr, uint pc, K_THREAD float* stack, Surface s,
                                     float3 wi, bool build, uint caustics_off, bool pass, K_OUT(SvmResult) r,
                                     K_OUT(ClosureList) L)
{
    uint opt = pr.p[pc] >> 16u;
    uint w1 = pr.p[pc + 1u];
    float mix_w = svm_lo(w1) == K_SVM_NONE ? 1.0f : svm_load(pr, stack, svm_lo(w1));
    SvmResult q;
    q.m = r.m; // every Principled field is overwritten below; textures are unset in graphs
    q.m.flags = (r.m.flags & ~(K_MATF_MULTISCATTER | K_MATF_CLOSURE_LIST | K_MATF_ALPHA_BLEND | K_MATF_ALPHA_MASK)) |
                ((opt & K_CLN_PRIN_MULTI) != 0u ? K_MATF_MULTISCATTER : 0u);
    q.m.flake_scale = 0.0f;
    q.n = svm_normals_none();
    uint len = 2u + svm_principled(pr, pc + 2u, stack, s, q);
    if (!(mix_w > 0.0f))
        return len;
    float a = saturatef(q.m.base_color.w);
    if (a < 1.0f)
        r.c.transparent += svm_f3(mix_w * (1.0f - a));
    float w0 = mix_w * a;
    if (!(w0 > 0.0f))
        return len;
    Bsdf b;
    ClosureList none;
    none.n = 0u;
    if (build) {
        r.c.emission += principled_setup(sc, q.m, s, wi, q.n, b, L, caustics_off, w0, pass);
        r.c.dispersion = r.c.dispersion || b.dispersion;
        bsdf_move_lobes_to_list(b, L);
    } else {
        r.c.emission += principled_setup(sc, q.m, s, wi, q.n, b, none, caustics_off, w0, pass);
    }
    return len;
}

// ------------------------------------------------------------ textures, colour and vector nodes (step 5)

// Cycles' rgb_ramp_lookup / float_ramp_lookup on a table of n entries of
// `stride` floats at word `base`; channel `ch` of each entry.
// IES Texture (M5 step 8): ported from Cycles 5.2 kernel/util/ies.h
// (kernel_ies_interp, interpolate_ies_vertical; Apache-2.0). The table
// follows the op's words at base: h_num angles, v_num angles, then the
// values h-major.
K_INLINE float svm_cubic_interp(float a, float b, float c, float d, float x)
{
    return 0.5f * (((d + 3.0f * (b - c) - a) * x + (2.0f * a - 5.0f * b + 4.0f * c - d)) * x + (c - a)) * x + b;
}

K_INLINE float svm_ies_vertical(SvmProg pr, uint ofs, bool wrap_vlow, bool wrap_vhigh, int v, int v_num, float v_frac,
                                int h)
{
    uint row = ofs + uint(h * v_num);
    float c = svm_word_float(pr, row + uint(v + 1));
    float b = svm_word_float(pr, row + uint(v));
    float a = b;
    if (v > 0)
        a = svm_word_float(pr, row + uint(v - 1));
    else if (wrap_vlow)
        a = svm_word_float(pr, row + 1u);
    float d = c;
    if (v + 2 < v_num)
        d = svm_word_float(pr, row + uint(v + 2));
    else if (wrap_vhigh)
        d = svm_word_float(pr, row + uint(v_num - 2));
    return svm_cubic_interp(a, b, c, d, v_frac);
}

K_INLINE float svm_ies(SvmProg pr, uint base, int h_num, int v_num, float h_angle, float v_angle)
{
    uint ha = base, va = base + uint(h_num);
    float v_low = svm_word_float(pr, va), v_high = svm_word_float(pr, va + uint(v_num - 1));
    float h_low = svm_word_float(pr, ha), h_high = svm_word_float(pr, ha + uint(h_num - 1));
    if (v_angle < v_low || v_angle >= v_high || h_angle < h_low || h_angle >= h_high)
        return 0.0f;
    bool wrap_h = h_low < 1e-7f && h_high > 2.0f * K_PI - 1e-7f;
    bool wrap_vlow = v_low < 1e-7f;
    bool wrap_vhigh = v_high > K_PI - 1e-7f;
    int h_i = 0, v_i = 0;
    while (svm_word_float(pr, ha + uint(h_i + 1)) < h_angle)
        h_i++;
    while (svm_word_float(pr, va + uint(v_i + 1)) < v_angle)
        v_i++;
    float h0 = svm_word_float(pr, ha + uint(h_i)), v0 = svm_word_float(pr, va + uint(v_i));
    float h_frac = (h_angle - h0) / (svm_word_float(pr, ha + uint(h_i + 1)) - h0);
    float v_frac = (v_angle - v0) / (svm_word_float(pr, va + uint(v_i + 1)) - v0);
    uint ofs = base + uint(h_num + v_num);
    float b = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, h_i);
    float c = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, h_i + 1);
    float a = b;
    if (h_i > 0)
        a = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, h_i - 1);
    else if (wrap_h)
        a = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, h_num - 2);
    float d = b;
    if (h_i + 2 < h_num)
        d = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, h_i + 2);
    else if (wrap_h)
        d = svm_ies_vertical(pr, ofs, wrap_vlow, wrap_vhigh, v_i, v_num, v_frac, 1);
    return max(svm_cubic_interp(a, b, c, d, h_frac), 0.0f);
}

K_INLINE float svm_table_lookup(SvmProg pr, uint base, uint n, uint stride, uint ch, float f, bool interpolate,
                                bool extrapolate)
{
    if ((f < 0.0f || f > 1.0f) && extrapolate) {
        float t0, dy;
        if (f < 0.0f) {
            t0 = svm_word_float(pr, base + ch);
            dy = t0 - svm_word_float(pr, base + stride + ch);
            f = -f;
        } else {
            t0 = svm_word_float(pr, base + (n - 1u) * stride + ch);
            dy = t0 - svm_word_float(pr, base + (n - 2u) * stride + ch);
            f = f - 1.0f;
        }
        return t0 + dy * f * float(n - 1u);
    }
    f = svm_saturate(f) * float(n - 1u);
    int i = kclampi(int(f), 0, int(n) - 1); // clamped also for NaN
    float t = f - float(i);
    float a = svm_word_float(pr, base + uint(i) * stride + ch);
    if (interpolate && t > 0.0f)
        a = (1.0f - t) * a + t * svm_word_float(pr, base + uint(i + 1) * stride + ch);
    return a;
}

// Cycles' svm_node_vector_transform, Blender world axes in and out.
K_INLINE float3 svm_vector_transform(KernelScene sc, Camera cam, Surface s, uint type, uint from, uint to, float3 in)
{
    bool is_normal = type == K_VXF_NORMAL, is_direction = type == K_VXF_VECTOR;
    KInstance inst = instance_at(sc, s.instance, s.time);
    float3 R, U, F;
    camera_space_axes(cam, R, U, F);
    // world (Blender) <-> Cycles' camera space (x right, y up, z forward; a
    // panorama's own axes, kernel/camera.h)
    float3 v;
#define K_TO_CAMERA()                                                                                          \
    v = from_blender(in) - (is_normal || is_direction ? svm_f3(0.0f) : cam.origin.xyz);                     \
    in = make_float3(dot(v, R), dot(v, U), dot(v, F));                                                       \
    if (is_normal)                                                                                           \
        in = normalize(in);
#define K_FROM_CAMERA()                                                                                        \
    v = R * in.x + U * in.y + F * in.z + (is_normal || is_direction ? svm_f3(0.0f) : cam.origin.xyz);        \
    in = to_blender(is_normal ? normalize(v) : v);
#define K_TO_OBJECT()                                                                                          \
    if (is_normal)                                                                                           \
        in = svm_object_inverse_normal(sc, s, from_blender(in));                                             \
    else {                                                                                                   \
        v = from_blender(in) -                                                                               \
            (is_direction ? svm_f3(0.0f) : make_float3(inst.xform[0].w, inst.xform[1].w, inst.xform[2].w));  \
        in = to_blender(inst.nxform[0].xyz * v.x + inst.nxform[1].xyz * v.y + inst.nxform[2].xyz * v.z);     \
    }
    if (from == K_VXF_WORLD) {
        if (to == K_VXF_CAMERA) {
            K_TO_CAMERA()
        } else if (to == K_VXF_OBJECT) {
            K_TO_OBJECT()
        }
    } else if (from == K_VXF_CAMERA) {
        if (to == K_VXF_WORLD || to == K_VXF_OBJECT) {
            K_FROM_CAMERA()
        }
        if (to == K_VXF_OBJECT) {
            K_TO_OBJECT()
        }
    } else {
        if (to == K_VXF_WORLD || to == K_VXF_CAMERA) {
            if (is_normal)
                in = to_blender(svm_object_normal_to_world(sc, s, in));
            else if (is_direction)
                in = to_blender(xform_vector(inst, from_blender(in)));
            else
                in = to_blender(xform_point(inst, from_blender(in)));
        }
        if (to == K_VXF_CAMERA) {
            K_TO_CAMERA()
        }
    }
#undef K_TO_CAMERA
#undef K_FROM_CAMERA
#undef K_TO_OBJECT
    return in;
}

// Runs one node of step 5 at pc; returns its length in words, or 0 if the
// node's group is not compiled in. OPC as in svm_step.
template <uint OPC, uint NM = K_NODE_MASK_ALL>
K_INLINE uint svm_node_ext(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, SvmProg pr, uint pc, uint op,
                           uint w1, uint w2, uint w3, uint w4, K_THREAD float* stack)
{
#define LF(w) svm_load(pr, stack, w)
#define LV(w) svm_load3(pr, stack, w)
#define W(k) ((k) == 2 ? w2 : (k) == 3 ? w3 : (k) == 4 ? w4 : pr.p[pc + (k)])
    switch (OPC == K_SVM_DISPATCH ? (op & 0xFFu) : OPC) {
    case K_SVM_TEX_NOISE: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float fac;
        float3 color;
        svm_noise_texture((op >> 8u) & 0xFu, (op >> 12u) & 0xFu, ((op >> 16u) & 1u) != 0u, ((op >> 17u) & 1u) != 0u,
                          LV(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2)), LF(svm_hi(w2)), LF(svm_lo(W(3))),
                          LF(svm_hi(W(3))), LF(svm_lo(W(4))), LF(svm_hi(W(4))), LF(svm_lo(W(5))), fac, color);
        svm_store(stack, svm_hi(W(5)), fac);
        svm_store3(stack, svm_lo(W(6)), color);
        return 7u;
    }
    case K_SVM_TEX_WHITE_NOISE: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float value;
        float3 color;
        svm_white_noise((op >> 8u) & 0xFu, LV(svm_lo(w1)), LF(svm_hi(w1)), value, color);
        svm_store(stack, svm_lo(w2), value);
        svm_store3(stack, svm_hi(w2), color);
        return 3u;
    }
    case K_SVM_TEX_VORONOI: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float distance, w_out, radius;
        float3 color, position;
        svm_voronoi_texture((op >> 8u) & 0xFu, (op >> 12u) & 0xFu, (op >> 16u) & 0xFu, ((op >> 20u) & 1u) != 0u,
                            LV(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2)), LF(svm_hi(w2)), LF(svm_lo(W(3))),
                            LF(svm_hi(W(3))), LF(svm_lo(W(4))), LF(svm_hi(W(4))), LF(svm_lo(W(5))), distance, color,
                            position, w_out, radius);
        svm_store(stack, svm_hi(W(5)), distance);
        svm_store3(stack, svm_lo(W(6)), color);
        svm_store3(stack, svm_hi(W(6)), position);
        svm_store(stack, svm_lo(W(7)), w_out);
        svm_store(stack, svm_hi(W(7)), radius);
        return 8u;
    }
    case K_SVM_TEX_GABOR: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float value, phase, intensity;
        svm_gabor_texture((op >> 8u) & 0xFu, LV(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2)), LF(svm_hi(w2)),
                          LF(svm_lo(W(3))), LV(svm_hi(W(3))), value, phase, intensity);
        svm_store(stack, svm_lo(W(4)), value);
        svm_store(stack, svm_hi(W(4)), phase);
        svm_store(stack, svm_lo(W(5)), intensity);
        return 6u;
    }
    case K_SVM_TEX_WAVE: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float f = svm_wave((op >> 8u) & 0xFu, (op >> 12u) & 0xFu, (op >> 16u) & 0xFu, (op >> 20u) & 0xFu,
                           LV(svm_lo(w1)) * LF(svm_hi(w1)), LF(svm_lo(w2)), LF(svm_hi(w2)), LF(svm_lo(W(3))),
                           LF(svm_hi(W(3))), LF(svm_lo(W(4))));
        svm_store(stack, svm_hi(W(4)), f);
        svm_store3(stack, svm_lo(W(5)), svm_f3(f));
        return 6u;
    }
    case K_SVM_TEX_MAGIC: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float3 c = svm_magic(LV(svm_lo(w1)), LF(svm_hi(w1)), int((op >> 8u) & 0xFFu), LF(svm_lo(w2)));
        svm_store(stack, svm_hi(w2), svm_avg(c));
        svm_store3(stack, svm_lo(W(3)), c);
        return 4u;
    }
    case K_SVM_TEX_BRICK: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float3 color1 = LV(svm_hi(w1)), color2 = LV(svm_lo(w2)), mortar = LV(svm_hi(w2));
        float2 f2 = svm_brick(LV(svm_lo(w1)) * LF(svm_lo(W(3))), LF(svm_hi(W(3))), LF(svm_lo(W(4))),
                              LF(svm_hi(W(4))), LF(svm_lo(W(5))), LF(svm_hi(W(5))), svm_word_float(pr, pc + 7u),
                              int((op >> 8u) & 0xFFu), svm_word_float(pr, pc + 8u), int((op >> 16u) & 0xFFu));
        float tint = f2.x, f = f2.y;
        if (f != 1.0f) {
            float facm = 1.0f - tint;
            color1 = facm * color1 + tint * color2;
        }
        svm_store(stack, svm_lo(W(6)), f);
        svm_store3(stack, svm_hi(W(6)), color1 * (1.0f - f) + mortar * f);
        return 9u;
    }
    case K_SVM_TEX_CHECKER: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float f = svm_checker(LV(svm_lo(w1)) * LF(svm_hi(w2)));
        svm_store(stack, svm_lo(W(3)), f);
        svm_store3(stack, svm_hi(W(3)), f == 1.0f ? LV(svm_hi(w1)) : LV(svm_lo(w2)));
        return 4u;
    }
    case K_SVM_TEX_GRADIENT: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float f = svm_saturate(svm_gradient(LV(svm_lo(w1)), (op >> 8u) & 0xFu));
        svm_store(stack, svm_hi(w1), f);
        svm_store3(stack, svm_lo(w2), svm_f3(f));
        return 3u;
    }
    case K_SVM_RADIAL_TILING: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float3 coords;
        float id, width, rotation;
        uint o_coords = svm_hi(w2), o_id = svm_lo(W(3)), o_width = svm_hi(W(3)), o_rot = svm_lo(W(4));
        svm_radial_tiling(LV(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2)), ((op >> 8u) & 1u) != 0u,
                          o_coords != K_SVM_NONE, o_id != K_SVM_NONE, o_width != K_SVM_NONE, o_rot != K_SVM_NONE,
                          coords, id, width, rotation);
        svm_store3(stack, o_coords, coords);
        svm_store(stack, o_id, id);
        svm_store(stack, o_width, width);
        svm_store(stack, o_rot, rotation);
        return 5u;
    }
    case K_SVM_RAMP: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        uint n = op >> 16u, base = pc + 3u;
        bool interp = ((op >> 8u) & 1u) != 0u;
        float f = LF(svm_lo(w1));
        float3 c = make_float3(svm_table_lookup(pr, base, n, 4u, 0u, f, interp, false),
                               svm_table_lookup(pr, base, n, 4u, 1u, f, interp, false),
                               svm_table_lookup(pr, base, n, 4u, 2u, f, interp, false));
        svm_store3(stack, svm_hi(w1), c);
        if (svm_lo(w2) != K_SVM_NONE)
            svm_store(stack, svm_lo(w2), svm_table_lookup(pr, base, n, 4u, 3u, f, interp, false));
        return 3u + 4u * n;
    }
    case K_SVM_CURVES: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        uint n = op >> 16u, base = pc + 5u;
        bool extrap = ((op >> 8u) & 1u) != 0u;
        float fac = LF(svm_lo(w1));
        float3 color = LV(svm_hi(w1));
        float min_x = svm_word_float(pr, pc + 3u), range_x = svm_word_float(pr, pc + 4u) - min_x;
        float3 relpos = (color - svm_f3(min_x)) / range_x;
        float3 c = make_float3(svm_table_lookup(pr, base, n, 3u, 0u, relpos.x, true, extrap),
                               svm_table_lookup(pr, base, n, 3u, 1u, relpos.y, true, extrap),
                               svm_table_lookup(pr, base, n, 3u, 2u, relpos.z, true, extrap));
        svm_store3(stack, svm_lo(w2), (1.0f - fac) * color + fac * c);
        return 5u + 3u * n;
    }
    case K_SVM_FLOAT_CURVE: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        uint n = op >> 16u;
        float fac = LF(svm_lo(w1)), in = LF(svm_hi(w1));
        float min_x = svm_word_float(pr, pc + 3u), range = svm_word_float(pr, pc + 4u) - min_x;
        float v = svm_table_lookup(pr, pc + 5u, n, 1u, 0u, (in - min_x) / range, true, ((op >> 8u) & 1u) != 0u);
        svm_store(stack, svm_lo(w2), (1.0f - fac) * in + fac * v);
        return 5u + n;
    }
    case K_SVM_HSV:
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        svm_store3(stack, svm_hi(W(3)),
                   svm_hsv_node(LV(svm_lo(W(3))), LF(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2)), LF(svm_hi(w2))));
        return 4u;
    case K_SVM_GAMMA:
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        svm_store3(stack, svm_lo(w2), svm_gamma_color(LV(svm_lo(w1)), LF(svm_hi(w1))));
        return 3u;
    case K_SVM_BRIGHT_CONTRAST:
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        svm_store3(stack, svm_hi(w2), svm_brightness_contrast(LV(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_lo(w2))));
        return 3u;
    case K_SVM_INVERT: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float fac = LF(svm_lo(w1));
        float3 c = LV(svm_hi(w1));
        svm_store3(stack, svm_lo(w2), make_float3(svm_invert1(c.x, fac), svm_invert1(c.y, fac), svm_invert1(c.z, fac)));
        return 3u;
    }
    case K_SVM_BLACKBODY:
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        svm_store3(stack, svm_hi(w1), svm_blackbody(sc.lut, LF(svm_lo(w1))));
        return 2u;
    case K_SVM_IES: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        uint dims = W(3);
        int h_num = int(dims & 0xFFFFu), v_num = int(dims >> 16u);
        float3 vec = LV(svm_lo(w1));
        float strength = LF(svm_hi(w1));
        float fac;
        if (uint(h_num) == K_IES_MISSING) {
            fac = 100.0f * strength;
            h_num = 0;
            v_num = 0;
        } else if (h_num < 2 || v_num < 2) {
            fac = 0.0f;
        } else {
            float l = length(vec);
            vec = l > 0.0f ? vec / l : vec;
            float v_angle = acos(kclamp(-vec.z, -1.0f, 1.0f));
            float h_angle = atan2(vec.x, vec.y) + K_PI;
            fac = strength * svm_ies(pr, pc + 4u, h_num, v_num, h_angle, v_angle);
        }
        if (svm_lo(w2) != K_SVM_NONE)
            svm_store(stack, svm_lo(w2), fac);
        return 4u + uint(h_num + v_num + h_num * v_num);
    }
    case K_SVM_SKY: {
        if (!K_HAS(K_FEAT_SVM_TEX))
            return 0u;
        float3 dir = LV(svm_lo(w1));
        float w[K_SKY_HOSEK_WORDS];
        uint sky = (op >> 8u) & 0xFu;
        if (sky == K_SKY_PREETHAM || sky == K_SKY_HOSEK) {
            uint nw = sky == K_SKY_HOSEK ? K_SKY_HOSEK_WORDS : K_SKY_PREETHAM_WORDS;
            for (uint i = 0u; i < nw; i++)
                w[i] = svm_word_float(pr, pc + 2u + i);
            svm_store3(stack, svm_hi(w1),
                       ws_xyz_to_rgb_clamped(sc.lut, sky == K_SKY_HOSEK ? svm_sky_hosek(dir, w) : svm_sky_preetham(dir, w)));
            return 2u + nw;
        }
        if (!K_HAS(K_FEAT_SVM_IMAGE))
            return 0u;
        for (uint i = 0u; i < K_SKY_NISHITA_WORDS; i++)
            w[i] = svm_word_float(pr, pc + 3u + i);
        float2 uv;
        float3 xyz = svm_sky_nishita_disc(dir, w, uv);
        float4 f = svm_image_lookup(sc, W(2), uv, (K_INTERP_LINEAR << K_IMGF_INTERP_SHIFT) | (K_EXT_EXTEND << K_IMGF_EXT_SHIFT));
        svm_store3(stack, svm_hi(w1), ws_xyz_to_rgb_clamped(sc.lut, xyz + f.xyz));
        return 3u + K_SKY_NISHITA_WORDS;
    }
    case K_SVM_LIGHT_FALLOFF: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        float strength = LF(svm_lo(w1));
        float rl = sp.ray_length;
        if (rl < K_RAY_INF) { // distant lights: Cycles ignores the node
            uint kind = (op >> 8u) & 0xFFu;
            if (kind == K_FALLOFF_LINEAR)
                strength *= rl;
            else if (kind == K_FALLOFF_CONSTANT)
                strength *= rl * rl;
            float smooth = LF(svm_hi(w1));
            if (smooth > 0.0f) {
                float sq = rl * rl;
                strength *= sq / (smooth + sq);
            }
        }
        svm_store(stack, svm_lo(w2), strength);
        return 3u;
    }
    case K_SVM_WAVELENGTH: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float t;
        int i = svm_wavelength_index(LF(svm_lo(w1)), t);
        float3 xyz = svm_f3(0.0f);
        if (i >= 0 && i < 80) {
            uint b = pc + 2u + uint(i) * 3u;
            float3 c0 = make_float3(svm_word_float(pr, b), svm_word_float(pr, b + 1u), svm_word_float(pr, b + 2u));
            float3 c1 =
                make_float3(svm_word_float(pr, b + 3u), svm_word_float(pr, b + 4u), svm_word_float(pr, b + 5u));
            xyz = c0 + t * (c1 - c0);
        }
        svm_store3(stack, svm_hi(w1), svm_wavelength_rgb(sc.lut, xyz));
        return 2u + 243u;
    }
    case K_SVM_VECTOR_ROTATE:
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        svm_store3(stack, svm_hi(W(3)),
                   svm_vector_rotate((op >> 8u) & 0xFu, ((op >> 12u) & 1u) != 0u, LV(svm_lo(w1)), LV(svm_hi(w1)),
                                     LV(svm_lo(w2)), LF(svm_hi(w2)), LV(svm_lo(W(3)))));
        return 4u;
    case K_SVM_FRESNEL:
    case K_SVM_LAYER_WEIGHT: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint nref = svm_hi(w1);
        float3 N = nref == K_SVM_NONE ? s.ns : from_blender(LV(nref));
        float cos_wn = dot(wi, N);
        float f = (op & 0xFFu) == K_SVM_FRESNEL
                      ? svm_fresnel_node(LF(svm_lo(w1)), cos_wn, s.backfacing)
                      : svm_layer_weight(((op >> 8u) & 1u) != 0u, LF(svm_lo(w1)), cos_wn, s.backfacing);
        svm_store(stack, svm_lo(w2), f);
        return 3u;
    }
    case K_SVM_LIGHT_PATH:
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        svm_store(stack, svm_lo(w1), svm_light_path((op >> 8u) & 0xFFu, sp));
        return 2u;
    case K_SVM_WIREFRAME:
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        svm_store(stack, svm_hi(w1), svm_wireframe(sc, s, wi, sp.dP, LF(svm_lo(w1)), ((op >> 8u) & 1u) != 0u));
        return 2u;
    case K_SVM_BUMP: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint nref = svm_hi(W(3));
        float3 N = nref == K_SVM_NONE ? to_blender(s.ns) : LV(nref);
        float3 out = K_HAS2(K_FEAT2_DIFF) ? svm_bump(s, sp.dP, N, LF(svm_lo(w2)), LF(svm_hi(w2)), LF(svm_lo(W(3))),
                                                     LF(svm_lo(w1)), LF(svm_hi(w1)), LF(svm_hi(W(4))),
                                                     ((op >> 8u) & 1u) != 0u)
                                          : N;
        svm_store3(stack, svm_lo(W(4)), out);
        return 5u;
    }
    case K_SVM_AO: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint nref = svm_lo(w2);
        float3 N = nref == K_SVM_NONE ? to_blender(s.ns) : LV(nref);
        float ao = 1.0f;
        if (K_HAS2(K_FEAT2_TRACE) && svm_traces<NM>(sp))
            ao = svm_ao(KG_ARGS, s, sp, N, LF(svm_hi(w1)), (op >> 8u) & 0xFFu, ((op >> 16u) & 1u) != 0u,
                        ((op >> 17u) & 1u) != 0u);
        svm_store(stack, svm_hi(w2), ao);
        if (svm_lo(W(3)) != K_SVM_NONE)
            svm_store3(stack, svm_lo(W(3)), LV(svm_lo(w1)) * ao);
        return 4u;
    }
    case K_SVM_BEVEL: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        float3 N = to_blender(s.ns);
        if (K_HAS2(K_FEAT2_TRACE) && svm_traces<NM>(sp)) {
            float3 bn = svm_bevel(KG_ARGS, s, sp, LF(svm_lo(w1)), (op >> 8u) & 0xFFu);
            uint nref = svm_hi(w1);
            N = nref == K_SVM_NONE ? bn : normalize(LV(nref) + (bn - N));
        }
        svm_store3(stack, svm_lo(w2), N);
        return 3u;
    }
    case K_SVM_RAYCAST: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        float len = LF(svm_lo(w2));
        SvmRaycast rc;
        rc.is_hit = 0.0f;
        rc.self_hit = 0.0f;
        rc.distance = len;
        rc.position = make_float3(0.0f, 0.0f, 0.0f);
        rc.normal = rc.position;
        if (K_HAS2(K_FEAT2_TRACE) && svm_traces<NM>(sp))
            rc = svm_raycast(KG_ARGS, s, sp, LV(svm_lo(w1)), LV(svm_hi(w1)), len, ((op >> 8u) & 1u) != 0u);
        svm_store(stack, svm_hi(w2), rc.is_hit);
        svm_store(stack, svm_lo(W(3)), rc.self_hit);
        svm_store(stack, svm_hi(W(3)), rc.distance);
        svm_store3(stack, svm_lo(W(4)), rc.position);
        svm_store3(stack, svm_hi(W(4)), rc.normal);
        return 5u;
    }
    case K_SVM_CAMERA_DATA: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        // Cycles' world-to-camera: x right, y up, z forward (a panorama's
        // own axes, kernel/camera.h).
        float3 v = camera_world_to_pano(cam, s.p - cam.origin.xyz);
        svm_store3(stack, svm_lo(w1), normalize(v));
        svm_store(stack, svm_hi(w1), v.z);
        svm_store(stack, svm_lo(w2), length(v));
        return 3u;
    }
    case K_SVM_DISPLACEMENT: {
        // Cycles' svm_node_displacement: (height - midlevel) * scale along
        // the normal, in object space (the normal taken there and the
        // offset brought back) or world space.
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint nref = svm_hi(w2);
        float3 N = nref == K_SVM_NONE ? to_blender(s.ns) : LV(nref);
        float h = (LF(svm_lo(w1)) - LF(svm_hi(w1))) * LF(svm_lo(w2));
        float3 dP = N * h;
        if (((op >> 8u) & 1u) != 0u)
            dP = to_blender(xform_vector(instance_at(sc, s.instance, s.time),
                                         from_blender(svm_object_inverse_normal(sc, s, from_blender(N)) * h)));
        svm_store3(stack, svm_lo(W(3)), dP);
        return 4u;
    }
    case K_SVM_VECTOR_TRANSFORM:
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        svm_store3(stack, svm_hi(w1),
                   svm_vector_transform(sc, cam, s, (op >> 8u) & 0xFu, (op >> 12u) & 0xFu, (op >> 16u) & 0xFu,
                                        LV(svm_lo(w1))));
        return 2u;
    default:
        return 0u;
    }
#undef LF
#undef LV
#undef W
}

// One op of a shader program, at program index pc (the body of Cycles'
// svm_eval_nodes loop). `op` and the operand words w1..w4 after it are
// parameters: svm_run reads them from the program, and generated code
// (scene/svm_msl.cpp, M5 step 9) passes them as literals, so both run this
// one definition of every op. Words after w4 (matrices, tables, constants)
// are read from the program at pc. Returns the op's length in words, or 0 to
// stop (K_SVM_END, or a node group this kernel was specialised without).
//
// OPC is the opcode when the caller knows it (generated code), else
// K_SVM_DISPATCH. A constant switch makes clang emit only the matching case,
// before inlining, so a generated call carries one op's code, not all of
// them (which made Metal's compile of generated code run out of hand).
template <uint OPC, uint NM = K_NODE_MASK_ALL>
K_INLINE uint svm_step(KG_PARAMS, Camera cam, K_OUT(Surface) s, float3 wi, SvmPath sp, SvmProg pr, uint pc, uint op,
                       uint w1, uint w2, uint w3, uint w4, K_THREAD float* stack, K_OUT(SvmResult) r,
                       K_OUT(ClosureList) L, bool build, uint caustics_off)
{
    uint kind = (op >> 8u) & 0xFFu;
    switch (OPC == K_SVM_DISPATCH ? (op & 0xFFu) : OPC) {
    case K_SVM_END:
        return 0u;
    case K_SVM_MATH: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float v = svm_math(kind, svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                           svm_load(pr, stack, svm_lo(w2)));
        if (((op >> 16u) & 1u) != 0u)
            v = svm_saturate(v);
        svm_store(stack, svm_hi(w2), v);
        return 3u;
    }
    case K_SVM_VECTOR_MATH: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float value;
        float3 vec;
        svm_vector_math(kind, svm_load3(pr, stack, svm_lo(w1)), svm_load3(pr, stack, svm_hi(w1)),
                        svm_load3(pr, stack, svm_lo(w2)), svm_load(pr, stack, svm_hi(w2)), value, vec);
        svm_store(stack, svm_lo(w3), value);
        svm_store3(stack, svm_hi(w3), vec);
        return 4u;
    }
    case K_SVM_MIX_FLOAT: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float t = svm_load(pr, stack, svm_lo(w1));
        if ((kind & 1u) != 0u)
            t = svm_saturate(t);
        float a = svm_load(pr, stack, svm_hi(w1)), b = svm_load(pr, stack, svm_lo(w2));
        svm_store(stack, svm_hi(w2), a * (1.0f - t) + b * t);
        return 3u;
    }
    case K_SVM_MIX_VECTOR: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 t = (kind & 2u) != 0u ? svm_load3(pr, stack, svm_lo(w1)) : svm_f3(svm_load(pr, stack, svm_lo(w1)));
        if ((kind & 1u) != 0u)
            t = svm_saturate3(t);
        float3 a = svm_load3(pr, stack, svm_hi(w1)), b = svm_load3(pr, stack, svm_lo(w2));
        svm_store3(stack, svm_hi(w2), a * (svm_f3(1.0f) - t) + b * t);
        return 3u;
    }
    case K_SVM_MIX_COLOR: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float t = svm_load(pr, stack, svm_lo(w1));
        if (((op >> 16u) & 1u) != 0u)
            t = svm_saturate(t);
        float3 c = svm_mix(kind, t, svm_load3(pr, stack, svm_hi(w1)), svm_load3(pr, stack, svm_lo(w2)));
        if (((op >> 17u) & 1u) != 0u)
            c = svm_saturate3(c);
        svm_store3(stack, svm_hi(w2), c);
        return 3u;
    }
    case K_SVM_CLAMP: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float v = svm_load(pr, stack, svm_lo(w1));
        float lo = svm_load(pr, stack, svm_hi(w1)), hi = svm_load(pr, stack, svm_lo(w2));
        float c = (kind == 1u && lo > hi) ? min(max(v, hi), lo) : min(max(v, lo), hi);
        svm_store(stack, svm_hi(w2), c);
        return 3u;
    }
    case K_SVM_MAP_RANGE: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        bool clamp_r = ((op >> 16u) & 1u) != 0u;
        float v = svm_map_range(kind, clamp_r, svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                                svm_load(pr, stack, svm_lo(w2)), svm_load(pr, stack, svm_hi(w2)),
                                svm_load(pr, stack, svm_lo(w3)), svm_load(pr, stack, svm_hi(w3)));
        svm_store(stack, svm_lo(w4), v);
        return 5u;
    }
    case K_SVM_MAP_RANGE_V: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        bool clamp_r = ((op >> 16u) & 1u) != 0u;
        float3 v = svm_map_range_vector(kind, clamp_r, svm_load3(pr, stack, svm_lo(w1)),
                                        svm_load3(pr, stack, svm_hi(w1)), svm_load3(pr, stack, svm_lo(w2)),
                                        svm_load3(pr, stack, svm_hi(w2)), svm_load3(pr, stack, svm_lo(w3)),
                                        svm_load3(pr, stack, svm_hi(w3)));
        svm_store3(stack, svm_lo(w4), v);
        return 5u;
    }
    case K_SVM_SEPARATE: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 c = svm_separate_color(kind, svm_load3(pr, stack, svm_lo(w1)));
        svm_store(stack, svm_hi(w1), c.x);
        svm_store(stack, svm_lo(w2), c.y);
        svm_store(stack, svm_hi(w2), c.z);
        return 3u;
    }
    case K_SVM_COMBINE: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 c = make_float3(svm_load(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)),
                               svm_load(pr, stack, svm_lo(w2)));
        svm_store3(stack, svm_hi(w2), svm_combine_color(kind, c));
        return 3u;
    }
    case K_SVM_CONVERT: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        if (kind == K_CONVERT_FLOAT_TO_VECTOR)
            svm_store3(stack, svm_hi(w1), svm_f3(svm_load(pr, stack, svm_lo(w1))));
        else if (kind == K_CONVERT_FLOAT_TO_INT)
            svm_store(stack, svm_hi(w1), K_INT_AS_FLOAT(int(svm_load(pr, stack, svm_lo(w1)))));
        else if (kind == K_CONVERT_INT_TO_FLOAT)
            svm_store(stack, svm_hi(w1), float(K_FLOAT_AS_INT(svm_load(pr, stack, svm_lo(w1)))));
        else if (kind == K_CONVERT_INT_TO_VECTOR)
            svm_store3(stack, svm_hi(w1), svm_f3(float(K_FLOAT_AS_INT(svm_load(pr, stack, svm_lo(w1))))));
        else {
            float3 v = svm_load3(pr, stack, svm_lo(w1));
            float f = (kind == K_CONVERT_COLOR_TO_FLOAT || kind == K_CONVERT_COLOR_TO_INT) ? ws_gray(sc.lut, v) : svm_avg(v);
            svm_store(stack, svm_hi(w1),
                      (kind == K_CONVERT_COLOR_TO_INT || kind == K_CONVERT_VECTOR_TO_INT) ? K_INT_AS_FLOAT(int(f)) : f);
        }
        return 2u;
    }
    case K_SVM_INTEGER_MATH: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        int a = K_FLOAT_AS_INT(svm_load(pr, stack, svm_lo(w1)));
        int b = K_FLOAT_AS_INT(svm_load(pr, stack, svm_hi(w1)));
        int c = K_FLOAT_AS_INT(svm_load(pr, stack, svm_lo(w2)));
        svm_store(stack, svm_hi(w2), K_INT_AS_FLOAT(svm_integer_math(kind, a, b, c)));
        return 3u;
    }
    case K_SVM_BOOLEAN_MATH: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        int a = K_FLOAT_AS_INT(svm_load(pr, stack, svm_lo(w1)));
        int b = K_FLOAT_AS_INT(svm_load(pr, stack, svm_hi(w1)));
        svm_store(stack, svm_lo(w2), K_INT_AS_FLOAT(svm_boolean_math(kind, a, b)));
        return 3u;
    }
    case K_SVM_GET_VECTOR_COMPONENT: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 v = svm_load3(pr, stack, svm_lo(w1));
        int i = K_FLOAT_AS_INT(svm_load(pr, stack, svm_hi(w1)));
        svm_store(stack, svm_lo(w2), i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : 0.0f);
        return 3u;
    }
    case K_SVM_TEX_COORD:
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        svm_store3(stack, svm_lo(w1), svm_tex_coord(sc, cam, s, wi, kind, pr, pc + 2u));
        return kind == K_TEXCO_OBJECT_WITH_TRANSFORM ? 14u : 2u;
    case K_SVM_GEOMETRY: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        float3 g = svm_geometry(sc, s, wi, kind);
        if (kind == K_GEOM_BACKFACING || (kind >= K_GEOM_CURVE_IS_STRAND && kind != K_GEOM_CURVE_TANGENT_NORMAL))
            svm_store(stack, svm_lo(w1), g.x);
        else
            svm_store3(stack, svm_lo(w1), g);
        return 2u;
    }
    case K_SVM_ATTR: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        // Bit 16: a UV map, the default one when the mesh lacks it.
        uint id = w1;
        if (((op >> 16u) & 1u) != 0u && svm_find_attr(sc, s, id) == K_ATTR_NONE)
            id = K_ATTR_UV;
        float3 a;
        // Bit 17: "radiance", a splat's view-dependent colour on splat clouds without that
        // attribute (Cycles' svm_node_attr_surface_eval, ATTR_STD_GSPLAT_RADIANCE).
        const uint gmesh = sc.instances[s.instance].mesh;
        if (((op >> 16u) & 2u) != 0u && !s.curve && (sc.meshes[gmesh].flags & K_MESH_GSPLAT) != 0u &&
            svm_find_attr(sc, s, id) == K_ATTR_NONE) {
            if (kind == K_ATTR_OUT_ALPHA) {
                a = svm_f3(1.0f);
            } else {
                // The incoming direction in object space (Cycles' object_inverse_dir_transform).
                KInstance in = instance_at(sc, s.instance, s.time);
                float3 d = -wi;
                d = in.nxform[0].xyz * d.x + in.nxform[1].xyz * d.y + in.nxform[2].xyz * d.z;
                d = to_blender(d);
                d = dot(d, d) > 0.0f ? normalize(d) : d;
                const uint pi = sc.indices[(sc.meshes[gmesh].first_triangle + s.prim) * 3u];
                a = ws_rec709_to_rgb(sc.lut, srgb_to_linear3(gsplat_radiance_srgb(sc, gmesh, pi, d)));
                if (kind == K_ATTR_OUT_FLOAT)
                    a = svm_f3(svm_avg(a));
            }
        } else {
            a = svm_attr(sc, s, id, kind);
        }
        if (kind == K_ATTR_OUT_FLOAT3)
            svm_store3(stack, svm_lo(w2), a);
        else
            svm_store(stack, svm_lo(w2), a.x);
        return 3u;
    }
    case K_SVM_VERTEX_COLOR: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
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
        return 3u;
    }
    case K_SVM_OBJECT_INFO: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        KObjectInfo oi = sc.object_info[s.instance];
        KInstance in = instance_at(sc, s.instance, s.time);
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
        return 3u;
    }
    case K_SVM_AOV: {
        // Cycles' svm_node_aov_color / svm_node_aov_value (film_write_aov_pass_*): colour
        // (rgb, 1), value in x; summed over samples like every pass.
        if (sp.aov == K_SVM_NO_AOV || (NM & K_NODE_AOV) == 0u)
            return 2u;
        const uint params = (op >> 8u) & 0xFFFFu;
        K_GLOBAL float4* f = sc.film + sp.aov + (params & 0x7FFFu);
        if ((params & K_SVM_AOV_COLOR) != 0u) {
            float3 c = svm_load3(pr, stack, svm_lo(w1));
            *f += make_float4(c.x, c.y, c.z, 1.0f);
        } else {
            (*f).x += svm_load(pr, stack, svm_lo(w1));
        }
        return 2u;
    }
    case K_SVM_OBJECT_ATTR: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        // Cycles' svm_node_attr on a float4 object attribute: Color and
        // Vector rgb, Fac their average, Alpha w; none found reads 0.
        uint row = sc.object_info[s.instance].attr_row;
        float4 v = row == 0u ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : sc.attr_data[row - 1u + w1];
        if (kind == K_ATTR_OUT_FLOAT3)
            svm_store3(stack, svm_lo(w2), v.xyz);
        else
            svm_store(stack, svm_lo(w2), kind == K_ATTR_OUT_ALPHA ? v.w : svm_avg(v.xyz));
        return 3u;
    }
    case K_SVM_TANGENT: {
        if (!K_HAS(K_FEAT_SVM_NMAP))
            return 0u;
        float3 T;
        if (kind != 0u)
            T = svm_radial_tangent(sc, s, (op >> 16u) & 3u);
        else {
            uint d = w1 == K_ATTR_UV ? K_ATTR_NONE : svm_find_attr(sc, s, w1);
            float3 t = d == K_ATTR_NONE ? s.t_obj : svm_attr_value(sc, s, d).xyz;
            if (svm_is_zero3(t))
                T = svm_f3(0.0f);
            else {
                t = xform_normal(instance_at(sc, s.instance, s.time), t);
                T = cross(s.ns, normalize(cross(t, s.ns)));
            }
        }
        svm_store3(stack, svm_lo(w2), to_blender(T));
        return 3u;
    }
    case K_SVM_NORMAL_MAP: {
        if (!K_HAS(K_FEAT_SVM_NMAP))
            return 0u;
        float3 n = svm_normal_map(sc, s, kind, ((op >> 16u) & 1u) != 0u, w3, svm_load3(pr, stack, svm_lo(w1)),
                                  svm_load(pr, stack, svm_hi(w1)));
        svm_store3(stack, svm_lo(w2), n);
        return 4u;
    }
    case K_SVM_IMAGE: {
        if (!K_HAS(K_FEAT_SVM_IMAGE))
            return 0u;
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
            f = (flags & K_IMGF_UDIM) != 0u ? svm_image_udim(sc, pr, pc + 5u, uv, flags)
                                            : svm_image_lookup(sc, w1, uv, flags);
        }
        svm_store3(stack, svm_hi(w2), f.xyz);
        svm_store(stack, svm_lo(w3), f.w);
        return (flags & K_IMGF_UDIM) != 0u ? 6u + 2u * pr.p[pc + 5u] : 5u;
    }
    case K_SVM_ENVIRONMENT: {
        if (!K_HAS(K_FEAT_SVM_IMAGE))
            return 0u;
        float3 co = svm_safe_normalize(svm_load3(pr, stack, svm_lo(w2)));
        float2 uv = kind == K_ENV_MIRROR_BALL ? svm_direction_to_mirrorball(co) : svm_direction_to_equirect(co);
        float4 f = svm_image_lookup(sc, w1, uv, op >> 16u);
        svm_store3(stack, svm_hi(w2), f.xyz);
        svm_store(stack, svm_lo(w3), f.w);
        return 4u;
    }
    case K_SVM_MAPPING: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 v = svm_mapping(kind, svm_load3(pr, stack, svm_lo(w1)), svm_load3(pr, stack, svm_hi(w1)),
                               svm_load3(pr, stack, svm_lo(w2)), svm_load3(pr, stack, svm_hi(w2)));
        svm_store3(stack, svm_lo(w3), v);
        return 4u;
    }
    case K_SVM_NORMAL: {
        if (!K_HAS(K_FEAT_SVM_UTIL))
            return 0u;
        float3 dir = normalize(make_float3(svm_word_float(pr, pc + 3u), svm_word_float(pr, pc + 4u),
                                           svm_word_float(pr, pc + 5u)));
        svm_store3(stack, svm_hi(w1), dir);
        svm_store(stack, svm_lo(w2), dot(dir, normalize(svm_load3(pr, stack, svm_lo(w1)))));
        return 6u;
    }
    case K_SVM_PRINCIPLED:
        return 1u + svm_principled(pr, pc + 1u, stack, s, r);
    case K_SVM_EMISSION: {
        float3 e = svm_load3(pr, stack, svm_lo(w1)) * svm_load(pr, stack, svm_hi(w1));
        r.m.emission = make_float4(e.x, e.y, e.z, 0.0f);
        return 2u;
    }
    case K_SVM_SET_NORMAL: {
        // Cycles' svm_node_set_normal for bump from displacement: sd->N for
        // the rest of the shader, so unlinked normals (Principled's and its
        // coat's included) take the bumped one.
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        s.ns = svm_safe_normalize_fallback(from_blender(svm_load3(pr, stack, svm_lo(w1))), s.ns);
        r.n.N = s.ns;
        r.n.coat_N = s.ns;
        r.n.flags |= K_SVMR_N | K_SVMR_COAT_N;
        return 2u;
    }
    case K_SVM_ENTER_BUMP_EVAL: {
        // Cycles' svm_node_enter_bump_eval (Displacement and Bump): save
        // the point, then evaluate the bump on the undisplaced surface, from
        // the mesh's undisplaced position and normal (scene/displace.cpp,
        // object space, glTF axes). Without them (not displaced) nothing
        // changes. The filter width stays the ray's (Cycles takes the
        // undisplaced position's differentials).
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint st = svm_lo(w1);
        stack[st] = s.p.x;
        stack[st + 1u] = s.p.y;
        stack[st + 2u] = s.p.z;
        uint dp = svm_find_attr(sc, s, svm_hi(w1));
        uint dn = svm_find_attr(sc, s, svm_lo(w2));
        if (dp != K_ATTR_NONE) {
            KInstance in = instance_at(sc, s.instance, s.time);
            s.p = xform_point(in, svm_attr_value(sc, s, dp).xyz);
            if (dn != K_ATTR_NONE) {
                float3 n = svm_attr_value(sc, s, dn).xyz;
                if (dot(n, n) > 0.0f) {
                    n = normalize(xform_normal(in, n));
                    s.ns = s.backfacing ? -n : n; // as surface_from_hit orients ns
                }
            }
        }
        return 3u;
    }
    case K_SVM_VECTOR_DISPLACEMENT: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        float3 d = svm_vector_displacement(sc, s, kind, w3, svm_load3(pr, stack, svm_lo(w1)), svm_load(pr, stack, svm_hi(w1)), svm_load(pr, stack, svm_lo(w2)));
        svm_store3(stack, svm_hi(w2), d);
        return 4u;
    }
    case K_SVM_LEAVE_BUMP_EVAL: {
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint st = svm_lo(w1);
        s.p = make_float3(stack[st], stack[st + 1u], stack[st + 2u]);
        return 2u;
    }
    case K_SVM_BUMP_OFFSET: {
        // Bump height copies (Cycles' NODE_BUMP_OFFSET_DX/DY): save the
        // point, move it one filter width along a dP axis; 0 restores.
        if (!K_HAS(K_FEAT_SVM_COORD))
            return 0u;
        uint st = svm_hi(w1);
        if (kind == 1u) {
            stack[st] = s.p.x;
            stack[st + 1u] = s.p.y;
            stack[st + 2u] = s.p.z;
            stack[st + 3u] = s.uv.x;
            stack[st + 4u] = s.uv.y;
            stack[st + 5u] = s.bu;
            stack[st + 6u] = s.bv;
        } else {
            s.p = make_float3(stack[st], stack[st + 1u], stack[st + 2u]);
            s.uv = make_float2(stack[st + 3u], stack[st + 4u]);
            s.bu = stack[st + 5u];
            s.bv = stack[st + 6u];
        }
        if (kind != 0u && K_HAS2(K_FEAT2_DIFF))
            svm_bump_shift(sc, s, sp.dP * svm_load(pr, stack, svm_lo(w1)), kind == 2u);
        return 2u;
    }
    case K_SVM_CLOSURE:
        if (!K_HAS(K_FEAT_SVM_CLOSURE))
            return 0u;
        if (K_HAS2(K_FEAT2_PRINCIPLED_N) && kind == K_CLN_PRINCIPLED && ((op >> 16u) & K_CLN_PRIN_EXTRA) != 0u)
            return svm_principled_extra(sc, pr, pc, stack, s, wi, build, caustics_off,
                                        sp.bounce > 0u || (sp.vis & K_LP_SHADOW) != 0u, r, L);
        if (kind == K_CLN_HAIR || kind == K_CLN_HAIR_OLD)
            return svm_hair_closure(sc, pr, pc, stack, s, wi, sp, build, r, L);
        return svm_closure(pr, pc, stack, s, wi, sc.lut, build, caustics_off, r, L);
    case K_SVM_VOLUME:
        if (!K_HAS2(K_FEAT2_VOLUME))
            return 0u;
        return svm_volume(sc, pr, pc, stack, s, r);
    default: {
        if (!K_HAS(K_FEAT_SVM_TEX | K_FEAT_SVM_UTIL | K_FEAT_SVM_COORD))
            return 0u;
        uint len = svm_node_ext<OPC, NM>(KG_ARGS, cam, s, wi, sp, pr, pc, op, w1, w2, w3, w4, stack);
        if (len == 0u)
            return 0u;
        return len;
    }
    }
}

// svm_step as a real call, one per opcode: generated code runs the large
// ops (Principled, closures, volumes) through it, so each is compiled once
// rather than at every use.
template <uint OPC>
K_NOINLINE uint svm_step_call(KG_PARAMS, Camera cam, K_OUT(Surface) s, float3 wi, SvmPath sp, SvmProg pr, uint pc,
                              uint op, uint w1, uint w2, uint w3, uint w4, K_THREAD float* stack, K_OUT(SvmResult) r,
                              K_OUT(ClosureList) L, bool build, uint caustics_off)
{
    return svm_step<OPC>(KG_ARGS, cam, s, wi, sp, pr, pc, op, w1, w2, w3, w4, stack, r, L, build, caustics_off);
}

// Generated code for the scene's programs (M5 step 9, scene/svm_msl.cpp):
// one straight-line run of svm_step per program, appended to the kernel
// source of a per-scene Metal library and enabled by function constant 3.
// Returns false for a program it does not cover, which the interpreter then
// runs. Metal's base library defines it as `return false`
// (kSvmGenStub); the CPU build has no generated code.
#ifdef K_MSL
constant bool k_svm_gen [[function_constant(3)]];
#define K_SVM_GEN k_svm_gen
K_NOINLINE bool svm_gen_run(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_OUT(SvmResult) r,
                            K_OUT(ClosureList) L, bool build, uint caustics_off);
#else
#define K_SVM_GEN false
K_INLINE bool svm_gen_run(KG_PARAMS, Camera, Surface, float3, SvmPath, K_OUT(SvmResult), K_OUT(ClosureList), bool,
                          uint)
{
    (void)sc;
    return false;
}
#endif

// Runs the program at sc.svm[r.m.svm_offset] on `stack`. The graph
// compiler also runs it on the host, on nodes that read no scene data, to
// fold constants. Closure nodes append to L when `build` (closure trees).
// Every program ends in K_SVM_END and four zero words, so w1..w4 can be read
// for any op.
template <uint NM = K_NODE_MASK_ALL>
K_INLINE void svm_run(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_THREAD float* stack,
                      K_OUT(SvmResult) r, K_OUT(ClosureList) L, bool build, uint caustics_off)
{
    if (K_SVM_GEN && svm_gen_run(KG_ARGS, cam, s, wi, sp, r, L, build, caustics_off))
        return;
    SvmProg pr;
    pr.p = sc.svm;
    uint start = r.m.svm_offset;
    pr.cbase = start + 1u;
    uint pc = pr.cbase + sc.svm[start];
    for (uint guard = 0u; guard < 4096u; guard++) {
        uint len = svm_step<K_SVM_DISPATCH, NM>(KG_ARGS, cam, s, wi, sp, pr, pc, sc.svm[pc], sc.svm[pc + 1u], sc.svm[pc + 2u],
                            sc.svm[pc + 3u], sc.svm[pc + 4u], stack, r, L, build, caustics_off);
        if (len == 0u)
            return;
        pc += len;
    }
}

// Runs the shader of material r.m (svm_offset) at s, seen from direction
// wi (glTF world, towards the viewer). r.m must hold the packed material;
// closure nodes overwrite its Principled inputs.
template <uint NM = K_NODE_MASK_ALL>
K_INLINE void svm_eval(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_OUT(SvmResult) r,
                      K_OUT(ClosureList) L, bool build, uint caustics_off)
{
    float stack[K_SVM_STACK_SIZE];
    r.n = svm_normals_none();
    r.c = svm_closure_out_none();
    svm_run<NM>(KG_ARGS, cam, s, wi, sp, stack, r, L, build, caustics_off);
}

// Runs a medium's volume program (KMaterial::vol_svm) at point p (glTF
// world) on a ray travelling along d: Cycles' shader_setup_from_volume,
// N = Ng = I = -d, no surface parametrisation, the object the medium
// belongs to (KMaterial::vol_instance) for object coordinates.
// The camera and the path (Light Path, Camera Data, Fresnel and Layer Weight read them; Cycles'
// shader_setup_from_volume: the normal is -d).
K_INLINE VolClosure svm_eval_volume(KG_PARAMS, KMaterial m, uint id, float3 p, float3 d, Camera cam, SvmPath sp)
{
    Surface s;
    s.curve = false;
    s.time = 0.5f;
    s.p = p;
    s.ng = -d;
    s.ns = -d;
    s.n_obj = -d;
    s.t_obj = make_float3(0.0f, 0.0f, 0.0f);
    s.t_sign = 1.0f;
    s.instance = m.vol_instance;
    s.uv = make_float2(0.0f, 0.0f);
    s.backfacing = false;
    s.material = id;
    s.mflags = m.flags;
    s.prim = 0u;
    s.bu = 0.0f;
    s.bv = 0.0f;
    s.p_err = 0.0f;
    SvmResult r;
    r.m = m;
    r.m.svm_offset = m.vol_svm;
    r.n = svm_normals_none();
    r.c = svm_closure_out_none();
    r.v = vol_closure_none();
    ClosureList L;
    L.n = 0u;
    float stack[K_SVM_STACK_SIZE];
    svm_run(KG_ARGS, cam, s, -d, sp, stack, r, L, false, 0u);
    return r.v;
}

K_NAMESPACE_END

#endif
