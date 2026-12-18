// What the kernel sees of the scene: pointers into the packed arrays built by
// scene/pack.cpp. Each backend also defines, before including integrator.h:
//
//   KG_PARAMS / KG_ARGS   parameter list and argument list carrying the scene
//                         (plus the acceleration structure on Metal)
//   bool intersect_closest(KG_PARAMS, float3 ro, float3 rd, float tmax, K_OUT(Hit) hit)
//   bool intersect_any(KG_PARAMS, float3 ro, float3 rd, float tmax)
//   bool intersect_local(KG_PARAMS, float3 ro, float3 rd, float tmax, uint instance, K_OUT(Hit) hit)
//                         closest hit on one instance only (subsurface walks;
//                         Cycles' local BVH query)
//
// Metal: kernel/intersect_metal.h. CPU: device/cpu/cpu_intersect.h.

#ifndef PARHELION_KERNEL_SCENE_DATA_H
#define PARHELION_KERNEL_SCENE_DATA_H

#include "types.h"

K_NAMESPACE_BEGIN

#define K_RAY_INF 1.0e30f

// Every array the kernel reads, as X(type, name). KernelScene, the host's
// PackedScene and both devices expand this one list, so adding an array is
// one line here plus filling it in scene/pack.cpp.
#define K_SCENE_ARRAYS(X)                                                                 \
    X(float4, positions)       /* object space, per vertex */                             \
    X(float4, normals)         /* object space, per vertex (K_MESH_HAS_NORMALS) */        \
    X(float2, uvs)             /* per vertex (K_MESH_HAS_UVS), glTF convention */         \
    X(float4, tangents)        /* object space xyz, w = bitangent sign */                 \
    X(uint, indices)           /* 3 per triangle, relative to KMesh::first_vertex */      \
    X(uint, tri_material)                                                                 \
    X(KMesh, meshes)                                                                      \
    X(KInstance, instances)                                                               \
    X(KMaterial, materials)                                                               \
    X(KTexture, textures)                                                                 \
    X(uint, texels)            /* RGBA8, r in the low byte */                             \
    X(KLight, lights)                                                                     \
    X(float, light_cdf)        /* num_lights + 1, by power (light tree off) */           \
    X(KLightTreeNode, light_nodes)     /* kernel/light_tree.h */                            \
    X(KLightTreeEmitter, light_emitters) /* num_lights, parallel to lights */                \
    X(uint, tri_lights)        /* per emissive instance triangle: light index or K_NO_LIGHT */ \
    X(KGrid, grids)            /* kernel/volume.h */                                      \
    X(float, grid_data)                                                                    \
    X(KVolMajorant, vol_majorants) /* per material (volume stage B) */                     \
    X(float2, vol_cells)       /* x: majorant, y: minorant per cell */                    \
    X(float4, env_pixels)      /* row 0 = top */                                          \
    X(float, env_marginal)     /* env_height + 1 */                                       \
    X(float, env_conditional)  /* env_height * (env_width + 1) */                       \
    X(float, lut)              /* BSDF tables, K_LUT_SIZE (kernel/lut.h) */              \
    X(uint, svm)               /* shader bytecode (kernel/svm/types.h) */                 \
    X(KMeshAttr, mesh_attrs)   /* per mesh (node graphs only) */                          \
    X(KAttrDesc, attr_descs)                                                              \
    X(float4, attr_data)       /* per vertex of the meshes with attributes */             \
    X(KObjectInfo, object_info) /* per instance (node graphs only) */                     \
    X(float4, texels_f)        /* float images (K_TEX_FLOAT), row 0 = top */            \
    X(uint, lamps)             /* lights rays can hit (K_FEAT2_LIGHTS), indices into lights */ \
    X(KCurve, curves)          /* curves of K_MESH_CURVES meshes */                       \
    X(uint, inst_motion)       /* 2 per instance (K_FEAT2_MOTION): first key in motion, keys */ \
    X(float4, motion)          /* Cycles' DecomposedTransform, 4 per key (kernel instance_at) */ \
    X(uint, mesh_motion)       /* 4 per mesh (K_MESH_MOTION): positions, steps, vertices, normals */ \
    X(float4, motion_verts)    /* deforming meshes: steps x vertices positions, then normals */ \
    X(KLink, inst_link)        /* per instance with kp.linking != 0: light and shadow linking */ \
    X(uint, light_set_roots)   /* 64 with K_LINK_LIGHT and a light tree: each light set's tree root */ \
    X(float4, portals)         /* light portals, 4 each: centre (w 1: ellipse), u and v extents, the \
                                  direction into the scene (Cycles' area.dir) */          \
    X(float4, cam_motion)      /* the camera's motion steps past three: rotation, translation | scale */ \
    X(float4, inst_pass)       /* per instance (K_FEAT2_PASSES): pass index, Cryptomatte object and asset \
                                  ids, light group (uint bits, ~0: none) */                \
    X(float2, mat_pass)        /* per material (K_FEAT2_PASSES): pass index, Cryptomatte id */ \
    X(float4, motion_pass)     /* Vector pass: per instance Cycles' object_motion_pass, the frame \
                                  before then after as 3 rows each (6 float4) */          \
    X(float4, bake_px)         /* baking (K_FEAT2_BAKE): 2 per film pixel, Blender's BakePixel: \
                                  u, v, triangle (int bits, -1: none), seed (uint bits); \
                                  du/dx, du/dy, dv/dx, dv/dy */

#ifdef K_MSL
// A mesh's own primitive acceleration structure (its MTLResourceID).
struct KMeshAS {
#ifdef K_MOTION
    acceleration_structure<primitive_motion> as; // motion triangles for deforming meshes
#else
    primitive_acceleration_structure as;
#endif
};
#endif

struct KernelScene {
#define K_DECLARE_ARRAY(T, name) const K_GLOBAL T* name;
    K_SCENE_ARRAYS(K_DECLARE_ARRAY)
#undef K_DECLARE_ARRAY
#ifndef K_MSL
    const void* bvh; // device/cpu/bvh.h
#else
    const device KMeshAS* mesh_as; // per mesh, for intersect_local
#endif
    // The film's passes (K_PASS_SLOTS fixed slots, then KernelParams::fpass), written per
    // pixel by the thread that owns it (the single render kernel); null without passes.
    K_GLOBAL float4* film;
};

// Barycentrics follow Metal: p = (1 - u - v) * p0 + u * p1 + v * p2.
// `prim` is the triangle index within the instance's mesh.
struct Hit {
    float t;
    uint instance;
    uint prim;
    float u;
    float v;
    float time; // the ray's shutter time (0 to 1; K_FEAT2_MOTION), from RaySelf
};

// The surface a ray leaves (Cycles' ray->self): the instance and primitive
// it starts on; prim K_NO_SELF for none (the camera, a volume scatter). Only
// curves use it: such a ray ignores every segment of the curve it leaves, as
// Cycles skips its own primitive, which for curves is the whole curve
// (device/metal/kernel.metal, segment.prim). Triangles keep their offsets.
#define K_NO_SELF 0xFFFFFFFFu
// The ray's shutter time, 0 to 1 (Cycles' ray->time), travels with it:
// moving instances are intersected and shaded at that time (K_FEAT2_MOTION).
struct RaySelf {
    uint inst;
    uint prim;
    float time;
};

K_NAMESPACE_END

#endif
