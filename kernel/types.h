// Data shared between host and kernel. Layout is identical in C++ and MSL;
// device/device.h asserts the sizes. Use float4 and uint only, and keep each
// struct a multiple of 16 bytes.

#ifndef PARHELION_KERNEL_TYPES_H
#define PARHELION_KERNEL_TYPES_H

#include "compat.h"
#include "features.h"

K_NAMESPACE_BEGIN

// KMesh::flags
#define K_MESH_HAS_NORMALS 1u
#define K_MESH_HAS_UVS 2u
#define K_MESH_HAS_TANGENTS 4u
#define K_MESH_HAS_ALPHA 8u // some triangle's material can be transparent
#define K_MESH_HAS_VOLUME_BOUND 16u // some triangle's material is volume-only (no surface)
// Curves (M6 step 5, K_FEAT2_HAIR). The mesh's "vertices" are control points
// (xyz, w = radius; each curve's first and last repeated, as Metal's
// Catmull-Rom basis wants) and its "triangles" are curve segments, whose
// three indices are the segment's first key (absolute), its curve (index
// into KernelScene::curves) and the segment's number in the curve.
#define K_MESH_CURVES 32u
#define K_MESH_CURVE_RIBBON 64u // Cycles' Rounded Ribbons (else 3D curves)
#define K_MESH_CURVE_LINEAR 128u // linear segments (Cycles' poly curves)

// KMaterial::flags
#define K_MATF_ALPHA_BLEND 1u // alpha is fractional coverage (glTF BLEND)
#define K_MATF_ALPHA_MASK 2u  // alpha >= alpha_cutoff is opaque (glTF MASK)
#define K_MATF_MULTISCATTER 4u // Cycles "Multiscatter GGX": energy compensation
#define K_MATF_VOLUME 8u      // has a volume (kernel/volume.h) inside its closed mesh
#define K_MATF_NO_SURFACE 16u // no surface shader: rays pass through, only the volume
#define K_MATF_SVM 64u   // shaded by its node graph (svm_offset; kernel/svm/svm.h)
#define K_MATF_CLOSURE_LIST 32u // Principled lobes go into the closure list (--closure-list)
#define K_MATF_SVM_LIGHT 128u // graph emission or alpha varies: light samples run the graph
#define K_MATF_SVM_ALPHA 256u // graph alpha varies: shadow rays run the graph
#define K_MATF_SVM_CLOSURE 512u
#define K_MATF_THIN_GLASS 2048u // thin walls with transmission: shadow rays cross smooth ones (Cycles 5.3)
#define K_MATF_VOL_CONST 1024u // volume graph with no spatial variation: homogeneous (Cycles: no SD_HETEROGENEOUS_VOLUME) // graph is a closure tree (K_FEAT_SVM_CLOSURE): see svm/closure.h

// KTexture::flags (wrap modes per axis, glTF sampler)
#define K_TEX_WRAP_S_CLAMP 1u
#define K_TEX_WRAP_S_MIRROR 2u
#define K_TEX_WRAP_T_CLAMP 4u
#define K_TEX_WRAP_T_MIRROR 8u
#define K_TEX_FLOAT 16u // texels are float4 in KernelScene::texels_f (node images, linear)

// KLight type, stored as bits in p0.w
#define K_LIGHT_TRIANGLE 0
#define K_LIGHT_POINT 1
#define K_LIGHT_SPOT 2
#define K_LIGHT_SUN 3
#define K_LIGHT_AREA 4 // M5 step 8 (K_FEAT2_LIGHTS)

// Ray masks: instances of meshes with transparent materials get their own
// bit so shadow rays can test opaque geometry with one any-hit query.
#define K_MASK_OPAQUE 1u
#define K_MASK_ALPHA 2u
#define K_MASK_VOLUME 4u // meshes with volume-only (boundary) triangles
#define K_MASK_ALL 255u

#define K_NO_TEXTURE 0xFFFFFFFFu

#define K_RR_START_BOUNCE 3u
#define K_VOL_MAX_BOUNDS 16u // volume-only boundaries one path may cross (kernel/volume.h)

// One mesh: a range of vertices and triangles in the global arrays.
// Triangle indices are relative to first_vertex.
struct KMesh {
    uint first_vertex;
    uint first_triangle;
    uint num_triangles;
    uint flags; // K_MESH_*
};

// Per-mesh data for node graphs (kernel/svm/geometry.h).
struct KMeshAttr {
    float4 texspace_scale;  // Blender generated coords = P_obj * scale - offset (Blender axes)
    float4 texspace_offset;
    uint attr_first;        // first KAttrDesc of this mesh
    uint attr_count;
    uint pad0, pad1;
};

// A mesh attribute: one float4 per vertex in KernelScene::attr_data,
// starting at `offset` (vertex i of the mesh at offset + i).
struct KAttrDesc {
    uint id;     // K_ATTR_UV or a name id from the graph compiler
    uint type;   // K_ATTR_FLOAT ... K_ATTR_RGBA
    uint offset;
    uint pad;
};

// Per-instance data for the Object Info node.
struct KObjectInfo {
    float4 color;      // object colour, w = alpha
    float random;      // Cycles' object random number
    float pass_index;
    float pad0, pad1;
};

// One curve (hair strand) of a K_MESH_CURVES mesh.
struct KCurve {
    uint first_key; // absolute index of its first key in KernelScene::positions
    uint num_keys;
    float length;   // object space (Curves Info Length)
    float random;   // Curves Info Random
};

// One placed copy of a mesh. Rows of a 3x4 affine matrix.
struct KInstance {
    float4 xform[3];   // object -> world
    float4 nxform[3];  // inverse transpose of the 3x3 part (w unused)
    uint mesh;
    uint light_offset; // first entry in KernelScene::tri_lights; K_NO_LIGHT if no emissive triangle
    uint pad1, pad2;
};

#define K_NO_LIGHT 0xFFFFFFFFu

// Principled BSDF inputs (Blender names), already resolved from glTF.
// Texture slots hold an index into KernelScene::textures or K_NO_TEXTURE.
struct KMaterial {
    float4 base_color;    // rgb, w = alpha
    float4 emission;      // rgb radiance = colour * strength
    float4 specular_tint; // rgb, w = specular IOR level
    float4 coat_tint;     // rgb, w = coat weight
    float4 sheen_tint;    // rgb, w = sheen weight
    float metallic;
    float roughness;
    float ior;
    float transmission;
    float coat_roughness;
    float coat_ior;
    float sheen_roughness;
    float alpha_cutoff;
    float normal_scale; // glTF normalTexture.scale
    uint flags;         // K_MATF_*
    uint shade_class;   // index of this material's K_FEAT_* set among the scene's (wavefront sort key)
    uint features;      // K_FEAT_* this material alone can reach
    uint tex_base_color;    // sRGB rgb, linear alpha
    uint tex_metal_rough;   // linear: g = roughness, b = metallic
    uint tex_normal;        // linear, tangent space, +Y up
    uint tex_emission;      // sRGB
    float thin_film_thickness; // nm; <= 0.1: none
    float thin_film_ior;
    float anisotropic;          // [0, 1]
    float anisotropic_rotation; // turns, around the shading normal
    // Car-paint flakes (PARHELION extension, kernel/shading.h): Voronoi cells
    // of size 1 / flake_scale in object space; a cell whose random value is
    // below the density is a metal flake with its own normal.
    float4 flake_color;    // rgb = flake F0, w = density (fraction of cells)
    float flake_scale;     // 0: no flakes
    float flake_spread;    // normal randomisation
    float flake_roughness;
    float diffuse_roughness; // Principled Diffuse Roughness (Oren-Nayar; K_FEAT_CL_EXTRA)
    // Random-walk subsurface (kernel/subsurface.h).
    float4 subsurface;           // rgb = radius * scale (scene units), w = subsurface weight
    float subsurface_anisotropy;
    float subsurface_ior;        // Random Walk (Skin) only
    uint subsurface_method;      // K_SSS_METHOD_*
    float thin_wall;             // Principled Thin Walled: 0 or 1 (K_FEAT_CL_EXTRA)
    // Volume (Cycles' Principled Volume, kernel/volume.h). Per unit
    // density: sigma_s = vol_scatter.rgb, sigma_t = vol_extinction.rgb.
    float4 vol_scatter;    // rgb per density, w = density
    float4 vol_extinction; // rgb per density, w = anisotropy (Henyey-Greenstein g)
    float4 vol_emission;   // rgb emission (not scaled by density), w = majorant (max sigma_t)
    int vol_grid;          // KGrid index scaling the density, or -1
    uint svm_offset; // shader bytecode in KernelScene::svm (K_MATF_SVM), else K_NO_SVM
    uint vol_svm;      // the medium's node graph (K_FEAT2_VOLUME), else K_NO_SVM: then the constants above
    uint vol_instance; // the object a vol_svm medium belongs to (object coordinates)
};

// A dense density grid (heterogeneous volumes): values at integer index
// coordinates, trilinear between them, zero outside (OpenVDB's convention).
struct KGrid {
    float4 to_index[3]; // rows of the world -> index affine map
    uint4 dims;         // x, y, z sizes; w = first value in KernelScene::grid_data
};

// Majorant grid of a medium (volume stage B, kernel/volume.h): cells over
// the world bounds of its objects, each with the max and min of the
// max-channel extinction (and emission) inside. Indexed by material.
struct KVolMajorant {
    float4 lo;    // xyz: world min corner; w: majorant outside the grid (or everywhere if res is 0)
    float4 scale; // xyz: cells per unit length; w: minorant outside the grid
    uint4 res;    // xyz: cells per axis (0: no grid); w: first cell in KernelScene::vol_cells
};

#define K_SSS_METHOD_RANDOM_WALK 0u
#define K_SSS_METHOD_SKIN 1u
#define K_SSS_METHOD_BURLEY 2u // Christensen-Burley (SSS node; K_FEAT_BURLEY)
#define K_SSS_METHOD_LEGACY 3u // Random Walk (Legacy): radius / 4pi, Christensen remap

// One glTF texture: an image in KernelScene::texels plus wrap modes.
// Texels are RGBA8, row 0 = top (glTF v = 0).
struct KTexture {
    uint offset; // first texel
    uint width;
    uint height;
    uint flags; // K_TEX_*
};

// One light. The type is in p0.w (bits). Emitting triangles are two-sided,
// as in Cycles.
//   TRIANGLE: p0, e1 = p1 - p0, e2 = p2 - p0 (world); emission.rgb =
//             material emission factor (textures are applied when shaded),
//             emission.w = area; e1.w / e2.w = instance / primitive (bits).
//   POINT:    p0 = position; emission.rgb = radiant intensity (W/sr).
//   SPOT:     as POINT; e1.xyz = unit axis (direction of the beam),
//             e1.w = cos(half angle), e2.x = smoothstep width in cos units.
//   SUN:      e1.xyz = unit direction towards the sun; emission.rgb =
//             irradiance on a surface facing it (W/m^2).
// Lights from the manifest (M5 step 8, K_FEAT2_LIGHTS) also have a frame:
// emission.w = 1 + the index of a KInstance holding the light object's
// transform (object coordinates of its node graph), with pad1 = the graph's
// material (K_NO_SVM: none) and pad2 = K_LF_* flags; emission.w = 0: none
// (glTF lights). Then:
//   POINT, SPOT: e2.y = radius (0: a point); K_LF_SPHERE (Cycles'
//             is_sphere, i.e. Soft Falloff off) or a disk facing the point.
//   SUN:      e1.w = half the angular diameter (0: delta); e2.x = 1 - cos,
//             e2.y = 1 / (pi sin^2) (radiance per irradiance), e2.z = cone pdf.
//   AREA:     p0 = centre; e1.xyz = axis u * length u, e2.xyz = axis v *
//             length v, oriented so cross(u, v) is the emitting side;
//             e1.w = tan(spread / 2) (or K_AREA_NO_SPREAD), e2.w = the spread
//             normalisation; emission.rgb = radiance (W / (pi * area) with
//             Normalize); K_LF_ELLIPSE for disk and ellipse shapes.
struct KLight {
    float4 p0;
    float4 e1;
    float4 e2;
    float4 emission;
};

#define K_LF_SPHERE 1u    // point/spot: sphere (else a disk facing the shading point)
#define K_LF_ELLIPSE 2u   // area: disk or ellipse (else rectangle or square)
#define K_LF_NO_CAMERA 4u // not seen by camera rays (Cycles' SHADER_EXCLUDE_CAMERA)
#define K_LF_NO_MIS 8u    // not hit by other rays (use_multiple_importance_sampling off)
#define K_AREA_NO_SPREAD 3.0e38f

// Light tree (kernel/light_tree.h). Node 0 is the root. Emitter i is
// KernelScene::lights[i]; a leaf's emitters are consecutive.
#define K_LTREE_LEAF 1u    // type bit: leaf (else inner)
#define K_LTREE_DISTANT 2u // type bit: only sun lights below (direction bounds, no position)
#define K_LTREE_WIDE 4u    // type bit: theta_o + theta_e > pi
#define K_LTREE_E_BELOW_O 8u // type bit: theta_e < theta_o
#define K_LTREE_MAX_LEAF 32u

struct KLightTreeNode {
    float4 bbox_min; // w = energy (irradiance at unit distance, summed)
    float4 bbox_max; // w = theta_o, normal spread of the bounding cone
    float4 axis;     // bounding cone axis, w = theta_e (emission spread)
    float4 trig;     // cos theta_o, sin theta_o, cos(theta_o + theta_e), cos(theta_e - theta_o)
    uint type;       // K_LTREE_*
    uint first;      // leaf: first emitter; inner: left child
    uint right;      // inner: right child
    uint num_emitters;
};

// Everything the importance needs, so selection never reads KLight:
// triangles are bounded by a sphere (looser than Cycles' vertex test, but
// one normalize instead of four).
struct KLightTreeEmitter {
    float4 centroid;   // position (triangle: centroid, w = bounding-sphere radius)
    float4 axis;       // bounding cone axis (triangles: in the plane), w = theta_o
    float4 trig;       // as KLightTreeNode::trig (point lights: for theta_o = 0, a disk facing P)
    float energy;      // irradiance at unit distance (W/m^2 for suns)
    float spot_cos;    // spot: cosine of the outer cone half-angle
    float spot_smooth; // spot: blend width in cosine
    uint bit_trail;    // path from the root: bit d set = right child at depth d
    uint flags;        // K_LTREE_WIDE, K_LTREE_E_BELOW_O | light type << 8
    uint pad[3];
};

// Thin lens (Cycles' depth of field) in the w components, filled by the
// device from RenderSettings (fill_lens_params); camera code leaves them 0.
struct Camera {
    float4 origin;  // w: aperture radius (Cycles' aperturesize); 0 = pinhole
    float4 forward; // unit; w: focus distance along forward
    float4 right;   // scaled by tan(fov/2) * aspect; w: aperture blades (0 = round)
    float4 up;      // scaled by tan(fov/2); w: blade rotation (radians)
};

struct KernelParams {
    Camera cam;
    uint width;
    uint height;
    uint sample_offset; // samples already accumulated
    uint num_samples;   // samples to add in this dispatch
    uint max_bounces;   // Cycles semantics: 0 = direct light only
    uint seed;
    uint num_lights;    // emissive triangles
    uint num_instances;
    uint env_width;     // 0 = no environment
    uint env_height;
    uint max_transparent_bounces;
    uint has_alpha;     // some instance's mesh has K_MESH_HAS_ALPHA
    uint num_light_nodes;    // light tree (kernel/light_tree.h); 0 when num_lights is 0
    float env_select_prob;   // probability NEE samples the environment
    uint passes;             // K_PASS_* (kernel/passes.h)
    uint adaptive;           // 1: adaptive sampling; pixels come from the active list
    uint has_volumes;        // some material has K_MATF_VOLUME
    uint max_volume_bounces; // Cycles semantics (kernel/volume.h)
    // Cycles' caustics controls (docs/PLAN.md 3.11), read under K_FEAT_CAUSTICS.
    uint caustics;           // K_CAUSTICS_NO_* bits; 0 = both kinds on (Cycles' default)
    float filter_glossy;     // 1 / Filter Glossy; 0 = off
    float clamp_direct;      // Clamp Direct; 0 = off
    float clamp_indirect;    // Clamp Indirect; 0 = off
    uint sobol_length;       // Sobol sampler: samples per pixel's run (power of two); 0 = PCG sampler
    float lens_inv_ratio;    // 1 / aperture ratio (anamorphic bokeh)
    uint world_material;     // the world's node graph (K_FEAT2_WORLD), else K_NO_WORLD: the map is the radiance
    uint num_lamps;          // lights rays can hit (KernelScene::lamps; K_FEAT2_LIGHTS)
    uint light_tree_nee;     // 1: surface NEE picks lights with the tree too (--light-tree); else only media
                             // segments do (num_light_nodes > 0 with volumes) and surfaces use light_cdf
    uint filter;             // 1: pixel offsets from the filter table (K_LUT_FILTER); 0: 1 px box
    uint bounce_limits;      // K_FEAT2_BOUNCES: Cycles' diffuse | glossy << 10 | transmission << 20 bounce limits
};

#define K_NO_WORLD 0xFFFFFFFFu

#define K_CAUSTICS_NO_REFLECTIVE 1u // Reflective Caustics off
#define K_CAUSTICS_NO_REFRACTIVE 2u // Refractive Caustics off

#define K_VIEW_STANDARD 0u
#define K_VIEW_AGX 1u
#define K_VIEW_LUT 2u // a LUT Blender baked for the scene's view settings (lut_lo, lut_hi)
#define K_VIEW_FILMIC 3u // Hejl and Burgess-Dawson's filmic curve (Tungsten's "filmic" tonemap; not in Blender)

struct DisplayParams {
    uint width; // render size, not drawable size
    uint height;
    float exposure; // linear multiplier, applied before the view transform
    uint view;      // K_VIEW_*
    float4 agx_in[3]; // rows: linear Rec.709 -> linear FilmLight E-Gamut
    uint lut_size;    // AgX 3D LUT edge length
    uint edr;         // 1: Standard view is not clipped at 1 (extended range)
    float lut_lo;     // K_VIEW_LUT: input log2(c + 2^lut_lo), mapped from [lut_lo, lut_hi] to [0, 1]
    float lut_hi;
};

K_NAMESPACE_END

#endif
