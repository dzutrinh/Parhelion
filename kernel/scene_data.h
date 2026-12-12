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
    X(KCurve, curves)          /* curves of K_MESH_CURVES meshes */

#ifdef K_MSL
// A mesh's own primitive acceleration structure (its MTLResourceID).
struct KMeshAS {
    primitive_acceleration_structure as;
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
};

// Barycentrics follow Metal: p = (1 - u - v) * p0 + u * p1 + v * p2.
// `prim` is the triangle index within the instance's mesh.
struct Hit {
    float t;
    uint instance;
    uint prim;
    float u;
    float v;
};

K_NAMESPACE_END

#endif
