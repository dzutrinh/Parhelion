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
#define K_MESH_MOTION 256u // deforming: positions and normals per motion step (KernelScene::mesh_motion)
// Point clouds (K_FEAT2_POINTS; Cycles' PointCloud, rendered as spheres). The
// mesh's "vertices" are the points (xyz, w = radius; uvs.x = Point Info
// Random) and each "triangle" is one point, its three indices the point's
// (mesh-relative) index. Rays meet them through bounding boxes and a sphere
// test (kernel/geometry.h point_sphere_hit).
#define K_MESH_POINTS 512u
// Vector pass (Cycles' MOTION_PASS): positions at the frame before and after, as steps 0 and 2
// of mesh_motion (no motion blur; the BVH has the frame's positions).
#define K_MESH_MOTION_PASS 1024u
// Gaussian splats (Cycles' PointCloudType::GSplat; kernel/gsplat.h): a K_MESH_POINTS mesh whose
// points' spheres bound splats, their data the mesh's first attributes (scene/pack.cpp).
#define K_MESH_GSPLAT 2048u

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
// Cycles' material settings (Shader::use_transparent_shadow, use_bump_map_correction,
// volume_interpolation_method, volume_sampling_method), as its SD_* shader flags.
#define K_MATF_OPAQUE_SHADOW 4096u    // Transparent Shadows off: shadow rays stop at the surface
#define K_MATF_NO_BUMP_CORR 8192u     // Bump Map Correction off (no SD_USE_BUMP_MAP_CORRECTION)
#define K_MATF_VOL_CUBIC 16384u       // volume grids read with tricubic B-splines (SD_VOLUME_CUBIC)
#define K_MATF_VOL_DISTANCE 32768u    // volume direct light: distance sampling only
#define K_MATF_VOL_EQUIANGULAR 65536u // volume direct light: equiangular only (neither: MIS)
#define K_MATF_DISPERSION 131072u     // Principled dispersion may be on (Cycles' SD_REQUIRES_WAVELENGTH)
#define K_MATF_HAS_BUMP 262144u       // Cycles' SD_HAS_BUMP: a BSDF's Normal linked, or bump displacement (bake: Normal)

// KTexture::flags (wrap modes per axis, glTF sampler)
#define K_TEX_WRAP_S_CLAMP 1u
#define K_TEX_WRAP_S_MIRROR 2u
#define K_TEX_WRAP_T_CLAMP 4u
#define K_TEX_WRAP_T_MIRROR 8u
#define K_TEX_FLOAT 16u // texels are float4 in KernelScene::texels_f (node images, linear)

// KLight type, stored as bits in p0.w
#define K_LIGHT_TRIANGLE 0
// An emissive triangle's e2.w: its primitive in the low bits; one-sided emission (Cycles'
// emission_sampling FRONT or BACK) emits towards cross(e1, e2), or away from it with FLIP.
#define K_TRI_LIGHT_PRIM 0x3FFFFFFFu
#define K_TRI_LIGHT_ONE_SIDED 0x80000000u
#define K_TRI_LIGHT_FLIP 0x40000000u
#define K_LIGHT_POINT 1
#define K_LIGHT_SPOT 2
#define K_LIGHT_SUN 3
#define K_LIGHT_AREA 4 // M5 step 8 (K_FEAT2_LIGHTS)

// Ray masks (Metal honours 8 bits): as in Cycles, an instance's bits are the ray types that
// see it, so traversal culls an object hidden from a ray type. Shadow rays see opaque and
// transparent meshes apart, to test opaque geometry with one any-hit query. Volume-only
// boundaries have a bit of their own, which every ray but MNEE's sees.
#define K_MASK_VIS_CAMERA 1u
#define K_MASK_SHADOW_OPAQUE 2u
#define K_MASK_SHADOW_ALPHA 4u
#define K_MASK_VOLUME 8u // meshes with volume-only (boundary) triangles
#define K_MASK_DIFFUSE 16u // K_EXCL_DIFFUSE >> 4, and so on
#define K_MASK_GLOSSY 32u
#define K_MASK_TRANSMIT 64u
#define K_MASK_SCATTER 128u
#define K_MASK_ALL 255u
#define K_MASK_CAMERA (K_MASK_VIS_CAMERA | K_MASK_VOLUME)
#define K_MASK_BOUNCE (K_MASK_VOLUME | K_MASK_DIFFUSE | K_MASK_GLOSSY | K_MASK_TRANSMIT | K_MASK_SCATTER)
#define K_MASK_SHADOW_ALL (K_MASK_SHADOW_OPAQUE | K_MASK_SHADOW_ALPHA | K_MASK_VOLUME)
#define K_MASK_SURFACES (K_MASK_ALL & ~K_MASK_VOLUME) // AO and Raycast nodes: any surface any ray type sees
#define K_MASK_EXCL_SHIFT 4u

// Object ray visibility (KInstance::pad2 of a geometry instance), 1 = seen.
#define K_VIS_CAMERA 1u
#define K_VIS_SHADOW 2u
#define K_VIS_ALL (K_VIS_CAMERA | K_VIS_SHADOW)
#define K_VIS_HOLDOUT 4u // Cycles' object holdout (SD_OBJECT_HOLDOUT_MASK)
// Ray visibility off for one ray type (Cycles' PATH_RAY_VISIBILITY_* cleared
// on an object; SHADER_EXCLUDE_* on a light or the world). The same bits in
// KInstance.pad2 (objects, light frames) and KernelParams.world_lamp:
// such rays pass through the object / do not see the light, and light
// samples leave out the closures of that kind (kernel/bsdf.h bsdf_eval).
#define K_EXCL_DIFFUSE 256u
#define K_EXCL_GLOSSY 512u
#define K_EXCL_TRANSMIT 1024u
#define K_EXCL_SCATTER 2048u
#define K_EXCL_ALL (K_EXCL_DIFFUSE | K_EXCL_GLOSSY | K_EXCL_TRANSMIT | K_EXCL_SCATTER)
// In a ray's mask only: point clouds are not reported to it. MNEE's projection rays look for
// one mesh and step past anything else, so on Metal they drop points in traversal instead of
// one intersection-function hit and one more trace per point.
#define K_RAY_SKIP_POINTS 65536u
#define K_VIS_SHADING_OFFSET_SHIFT 16u
// Cycles' SD_OBJECT_MOTION: the instance moves during the shutter; its
// transform at a ray's time comes from KernelScene::motion (kernel
// instance_at; K_FEAT2_MOTION).
#define K_VIS_MOTION 4096u
// Cycles' SD_OBJECT_SHADOW_CATCHER (Object > Visibility > Shadow Catcher, or its instancer's):
// camera paths split at it (kernel/integrator.h render_sample; K_FEAT2_CATCHER).
#define K_VIS_CATCHER 8192u
// Cycles' SD_OBJECT_CAUSTICS_CASTER / _RECEIVER (Object > Visibility > Shadow Caustics:
// Cast, Receive; K_FEAT2_MNEE, kernel/mnee.h).
#define K_VIS_CAUSTIC_CASTER 16384u
#define K_VIS_CAUSTIC_RECEIVER 32768u

// Cycles' frequency multiplier for the shading terminator offset
// (scene/object.cpp: 1 / (1 - offset / 2)) from an instance's pad2.
K_INLINE float terminator_frequency(uint pad2)
{
    float off = float(pad2 >> K_VIS_SHADING_OFFSET_SHIFT) * (1.0f / 65535.0f);
    return 1.0f / (1.0f - 0.5f * off);
}

// The instance mask (K_MASK_*) of a mesh with flags K_MESH_* seen by the rays
// in `vis` (K_VIS_*). Volume boundaries keep theirs.
static_assert((K_EXCL_DIFFUSE >> K_MASK_EXCL_SHIFT) == K_MASK_DIFFUSE &&
                  (K_EXCL_GLOSSY >> K_MASK_EXCL_SHIFT) == K_MASK_GLOSSY &&
                  (K_EXCL_TRANSMIT >> K_MASK_EXCL_SHIFT) == K_MASK_TRANSMIT &&
                  (K_EXCL_SCATTER >> K_MASK_EXCL_SHIFT) == K_MASK_SCATTER,
              "ray-type mask bits");

// Cycles' Object::visibility_for_tracing as an instance mask. An object no ray type sees
// gets none (never reported).
K_INLINE uint instance_mask(uint mesh_flags, uint vis)
{
    bool alpha = (mesh_flags & K_MESH_HAS_ALPHA) != 0u;
    if ((mesh_flags & K_MESH_HAS_VOLUME_BOUND) != 0u) // shadow rays find these with the closest-hit loop
        return K_MASK_VOLUME | (alpha ? K_MASK_SHADOW_ALPHA : 0u);
    uint m = (~vis & K_EXCL_ALL) >> K_MASK_EXCL_SHIFT;
    if ((vis & K_VIS_CAMERA) != 0u)
        m |= K_MASK_VIS_CAMERA;
    if ((vis & K_VIS_SHADOW) != 0u)
        m |= alpha ? K_MASK_SHADOW_ALPHA : K_MASK_SHADOW_OPAQUE;
    return m;
}

// A bounce ray's mask from its K_EXCL_* type (integrator.h ray_excl; 0: every type).
K_INLINE uint bounce_mask(uint excl)
{
    return excl == 0u ? K_MASK_BOUNCE : K_MASK_VOLUME | (excl >> K_MASK_EXCL_SHIFT);
}

#define K_NO_TEXTURE 0xFFFFFFFFu

#define K_VOL_MAX_BOUNDS 1024u // volume-only boundaries one path may cross (Cycles' VOLUME_BOUNDS_MAX)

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
// Light and shadow linking per instance, light frames included (Cycles' Object
// receiver_light_set, blocker_shadow_set, light_set_membership, shadow_set_membership;
// blender/parhelion/light_linking.py). Lights and emitters are linked by their object.
struct KLink {
    uint sets;      // receiver light set | blocker shadow set << 8 (0 to 63; 0: the default set)
    uint light_lo;  // as an emitter: the light sets it lights (bit = set), all ones if not linked
    uint light_hi;
    uint shadow_lo; // as an emitter: the shadow sets whose objects block its light
    uint shadow_hi;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct KObjectInfo {
    float4 color;      // object colour, w = alpha
    float random;      // Cycles' object random number
    float pass_index;
    uint attr_row;     // 1 + offset in attr_data of its Object/Instancer attribute values (0: none)
    float pad1;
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
    // Instances: Cycles' Shadow Terminator Geometry Offset (default 0.1; 0:
    // off), as float bits. Light frames: the material (K_NO_SVM if none).
    uint pad1;
    // Instances: K_VIS_* in the low bits, and Shadow Terminator Shading
    // Offset (0 to 1) * 65535 in bits 16-31. Light frames: K_LF_*.
    uint pad2;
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
    uint vol_instance; // the object a medium belongs to (a graph's object coordinates; light linking)
    float inv_abbe;    // Principled dispersion: saturate(scale) / max(Abbe number, 0), 0 none (K_MATF_DISPERSION)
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
//             e1.w = cos of the cone's half angle in world space (bounds
//             sampling), e2.x = smoothstep width in cos units, e2.z = k and
//             e2.w = cos(half angle) of the cone in the light's scaled local
//             frame, where a direction at world cosine c has cosine
//             c / sqrt(c^2 + (1 - c^2) k) (k = 1: unscaled).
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
//   SPOT with different X and Y scale (Cycles' elliptical cone): e3.xyz = the light's X axis
//             (unit), e3.w = (|Z| / |Y|)^2 beside e2.z = (|Z| / |X|)^2; else e3 = 0.
struct KLight {
    float4 p0;
    float4 e1;
    float4 e2;
    float4 emission;
    float4 e3;
};

#define K_LF_SPHERE 1u    // point/spot: sphere (else a disk facing the shading point)
#define K_LF_ELLIPSE 2u   // area: disk or ellipse (else rectangle or square)
#define K_LF_NO_CAMERA 4u // not seen by camera rays (Cycles' SHADER_EXCLUDE_CAMERA)
#define K_LF_NO_MIS 8u    // not hit by other rays (use_multiple_importance_sampling off)
#define K_LF_NO_SHADOW 16u // Cast Shadow off: its shadow rays test nothing (Cycles: tmin = tmax)
#define K_LF_CAUSTICS 32u  // Shadow Caustics (Cycles' use_caustics): MNEE reaches receivers from it (world_lamp too)
#define K_LF_MAX_BOUNCES_SHIFT 16u // bits 16-31: Max Bounces; light samples at deeper bounces get nothing
#define K_AREA_NO_SPREAD 3.0e38f

// Light tree (kernel/light_tree.h). Node 0 is the root. Emitter i is
// KernelScene::lights[i]; a leaf's emitters are consecutive.
#define K_LTREE_LEAF 1u    // type bit: leaf (else inner)
#define K_LTREE_DISTANT 2u // type bit: only sun lights below (direction bounds, no position)
#define K_LTREE_WIDE 4u    // type bit: theta_o + theta_e > pi
#define K_LTREE_E_BELOW_O 8u // type bit: theta_e < theta_o
#define K_LTREE_MAX_LEAF 32u
// Light linking (Cycles' specialized light trees, scene/light.cpp): a node of
// a light set's tree whose parent was dropped (it had one child with lights
// of the set) skips that parent's bit of the emitters' bit trails, as
// Cycles' bit_skip. Bits 16 to 23 of KLightTreeNode::type.
#define K_LTREE_SKIP_SHIFT 16u
#define K_LTREE_ALL 0xFFFFFFFFu // no light set: the whole tree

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
    uint sets_lo;      // light linking: the receiver light sets it lights (bit = set; all ones if not linked)
    uint sets_hi;
    uint pad;
};

// Thin lens (Cycles' depth of field) in the w components, filled by the
// device from RenderSettings (fill_lens_params); camera code leaves them 0.
// Panoramic cameras (Cycles' PanoramaType; kernel/camera.h). 0: perspective.
#define K_PANO_NONE 0u
#define K_PANO_EQUIRECTANGULAR 1u
#define K_PANO_FISHEYE_EQUIDISTANT 2u
#define K_PANO_FISHEYE_EQUISOLID 3u
#define K_PANO_MIRRORBALL 4u
#define K_PANO_FISHEYE_LENS_POLYNOMIAL 5u
#define K_PANO_EQUIANGULAR_CUBEMAP_FACE 6u
#define K_PANO_CENTRAL_CYLINDRICAL 7u
// In pano.x instead of a K_PANO_*: an orthographic camera (Cycles'
// camera_sample_orthographic), parallel rays along forward.
#define K_CAM_ORTHO 8u

struct Camera {
    float4 origin;  // w: aperture radius (Cycles' aperturesize); 0 = pinhole
    float4 forward; // unit; w: focus distance (along forward; along the ray for a panorama)
    // right, up: scaled by tan(fov/2) (* aspect for right); for an orthographic camera by half the
    // view's height and width in scene units; unit for a panorama. w: aperture blades (0 = round)
    // and blade rotation (radians).
    float4 right;
    float4 up;
    float4 pano;        // x: K_PANO_* or K_CAM_ORTHO (uint bits), y: fisheye FOV, z: fisheye lens (mm), w: polynomial k0
    float4 pano_range;  // equirectangular or central cylindrical range (Cycles'), or polynomial k1..k4
    // x, y: a panorama's sensor width and height (mm) after Cycles' sensor fit; z, w: clip start and end
    // (Cycles' nearclip and farclip; end 0: none). An orthographic view's start may be negative.
    float4 pano_sensor;
    // The image's extent x0, x1, y0, y1 (Cycles' viewplane): in units of right and up for a perspective
    // or orthographic camera (-1, 1, -1, 1 unless shifted: lens shift, a viewport's zoom and offset),
    // in u, v from the bottom left for a panorama (0, 1, 0, 1 unless a viewport shows more than the
    // camera's frame).
    float4 window;
    // Spherical stereo (Cycles' spherical_stereo_transform): x: interocular offset (0: none), y:
    // convergence distance (0: parallel), z, w: pole merge from and to (radians; to 0: none).
    float4 stereo;
    // Camera motion blur (Cycles' camera motion, sync_camera_motion): the camera at shutter open and
    // close relative to the frame's, in its own axes (x right, y up, z back): rotations as
    // quaternions (x, y, z, w), translations in xyz with, in w, the field of view's scale
    // (tan(fov / 2) over the frame's; animated focal length, perspective only).
    float4 motion_q_pre;
    float4 motion_q_post;
    float4 motion_t_pre;
    float4 motion_t_post;
    // x: 1 = motion blur (a shutter time per path, K_LUT_SHUTTER), y: 1 = rolling shutter (rows from
    // the top), z: rolling shutter duration; w: motion steps when more than three (KernelScene::cam_motion),
    // else 0.
    float4 shutter;
};

// Extended passes (kernel/passes.h): slot indices into KernelParams::fpass.
#define K_FP_EMISSION 0u
#define K_FP_BACKGROUND 1u // Environment
#define K_FP_AO 2u
#define K_FP_DIFF_DIR 3u
#define K_FP_DIFF_IND 4u
#define K_FP_DIFF_COL 5u
#define K_FP_GLOSS_DIR 6u
#define K_FP_GLOSS_IND 7u
#define K_FP_GLOSS_COL 8u
#define K_FP_TRANS_DIR 9u
#define K_FP_TRANS_IND 10u
#define K_FP_TRANS_COL 11u
#define K_FP_VOL_DIR 12u
#define K_FP_VOL_IND 13u
#define K_FP_MIST 14u
#define K_FP_OBJECT_ID 15u   // sample 0, overwritten (x)
#define K_FP_MATERIAL_ID 16u // sample 0, overwritten (x)
#define K_FP_UV 17u
#define K_FP_MOTION 18u      // Vector: xyzw summed, weight in K_FP_MOTION_WEIGHT's x
#define K_FP_MOTION_WEIGHT 19u
#define K_FP_BAKE 20u // baking (kp.bake): Position summed (as Cycles' bake writes it), Normal and Roughness
// Cycles' Denoising Data passes beyond Albedo and Normal (kernel/film/denoising_passes.h), sums:
#define K_FP_DN_SPEC 21u  // rgb: Denoising Specular Albedo
#define K_FP_DN_RD 22u    // x: Denoising Roughness, y: Denoising Depth
#define K_FP_COUNT 23u
#define K_FP_UNUSED 0xFFFFFFFFu

// Baking (Cycles' bake, kernel/integrator/init_from_bake.h; kp.bake): the type in the low byte
// (Blender's bake types), K_BAKE_USE_CAMERA (View From Active Camera), K_BAKE_SEED (vertex colour
// targets: the random numbers from each texel's seed). Paths start on the bake target's triangle.
#define K_BAKE_COMBINED 1u
#define K_BAKE_AO 2u
#define K_BAKE_SHADOW 3u
#define K_BAKE_POSITION 4u
#define K_BAKE_NORMAL 5u
#define K_BAKE_UV 6u
#define K_BAKE_ROUGHNESS 7u
#define K_BAKE_EMIT 8u
#define K_BAKE_ENVIRONMENT 9u
#define K_BAKE_DIFFUSE 10u
#define K_BAKE_GLOSSY 11u
#define K_BAKE_TRANSMISSION 12u
#define K_BAKE_TYPE_MASK 255u
#define K_BAKE_USE_CAMERA 256u
#define K_BAKE_SEED 512u
// kp.bake_filter (Cycles' FILTER_CLOSURE_*): K_EXCL_DIFFUSE, _GLOSSY and _TRANSMIT drop those
// closures where the path starts; K_BAKE_NO_DIRECT drops its light samples (and lights its
// first bounce reaches); K_BAKE_NO_EMISSION every surface's emission.
#define K_BAKE_NO_DIRECT 1u
#define K_BAKE_NO_EMISSION 2u

#define K_CRYPTO_OBJECT 1u
#define K_CRYPTO_MATERIAL 2u
#define K_CRYPTO_ASSET 4u

// KernelParams::has_volumes: the camera's view meets an instance with a volume (Cycles'
// is_inside_volume); camera paths find the media around them (path_volume_stack_init).
#define K_VOL_CAMERA_INSIDE 2u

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
    uint has_volumes;        // some material has K_MATF_VOLUME; | K_VOL_CAMERA_INSIDE
    uint max_volume_bounces; // Cycles semantics (kernel/volume.h)
    // Cycles' caustics controls, read under K_FEAT_CAUSTICS.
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
    uint world_lamp;         // the world's K_LF_NO_SHADOW, K_LF_NO_CAMERA and Max Bounces << K_LF_MAX_BOUNCES_SHIFT, as a lamp's
    uint dispatch_offset;    // k_render: first row of this band; k_render_active: first active-list entry
    uint sobol_first;        // 1: Cycles' Blue-Noise First (the viewport): sample 0 its own sequence
    // Render region (Cycles' BufferParams full_x, full_y, full_width,
    // full_height): the width x height image is this part of a full_width x
    // full_height frame; rays and random numbers use frame pixels, so a
    // region equals the same pixels of the whole frame. 0: the whole frame.
    uint full_width;
    uint full_height;
    uint full_x; // the region's left column
    uint full_y; // the region's top row (rows from the top)
    float film_exposure; // Cycles' Film > Exposure: the image's scale at readout (here: adaptive sampling's error)
    uint min_bounce; // Cycles' Min Light Bounces + 1: no Russian roulette for rays up to this bounce
    uint film_transparent; // Film > Transparent: the world seen through transparency only is alpha 0
    float transparent_roughness_sq; // Transparent Glass: Cycles' transparent_roughness_squared_threshold (< 0: off)
    uint world_volume; // the world's medium (a material id), K_VOL_EMPTY (0xFFFF) without one: every camera
                       // path starts inside it (Cycles' path_state_init, kernel_data.background.volume_shader)
    uint linking;      // K_LINK_LIGHT | K_LINK_SHADOW: light or shadow linking in use (KernelScene::inst_link)
    // Fast GI (Cycles' integrator ao_bounces, ao_bounces_distance, ao_bounces_factor and
    // ao_additive_factor; K_FEAT2_FAST_GI): ao_bounces 0 is off.
    uint ao_bounces;
    float ao_distance;  // the world's AO Distance
    float ao_factor;    // the world's AO Factor
    uint ao_additive;   // 1: Fast GI method Add (KERNEL_FEATURE_AO_ADDITIVE), else Replace
    // Extended passes (K_FEAT2_PASSES; Cycles' kernel_data.film pass offsets): float4 slots after
    // the K_PASS_SLOTS fixed ones, K_FP_UNUSED when off. pass_stride: float4 per pixel.
    uint fpass[K_FP_COUNT];
    uint pass_stride;
    uint aov_first;      // AOV outputs: aov_count slots from here (value AOVs in x)
    uint aov_count;
    uint crypto_first;   // Cryptomatte: crypto_depth slots per type in K_CRYPTO_* order, (id, weight) x 2
    uint crypto_depth;
    uint crypto_types;   // K_CRYPTO_* bits
    uint lgroup_first;   // light groups: one slot each (rgb)
    uint lgroup_count;
    float mist_start;    // Cycles' film mist_start, 1 / mist_depth, mist_falloff
    float mist_inv_depth;
    float mist_falloff;
    float pass_alpha_threshold; // Cycles' film pass_alpha_threshold
    uint world_lgroup;   // the world's light group (Cycles' background lightgroup), ~0: none
    uint use_caustics; // Cycles' integrator.use_caustics: casters, receivers and a caustic light (K_FEAT2_MNEE)
    uint bake;          // K_BAKE_* (K_FEAT2_BAKE); 0: a render
    uint bake_instance; // the bake target (KernelScene::bake_px: its texels)
    uint bake_filter;   // K_BAKE_NO_* and K_EXCL_DIFFUSE, _GLOSSY, _TRANSMIT
    uint pad_bake0;
    uint pad_bake1;
    // The world as a light (Cycles' KernelBackground): a mixture of map, Sun and portal sampling
    // with these weights (world_light_sample). world_sun: a Sky Texture's sun direction (unit)
    // and half its angular diameter.
    float4 world_sun;
    float world_sun_weight; // Cycles' sun_weight (4) with one sky sun disc, else 0
    float world_map_weight; // 1: the importance map (World > Sampling not None), else 0
    uint num_portals;       // KernelScene::portals, 4 float4 each
    uint sobol_pixel_seed;  // 1: Cycles' Tabulated Sobol: one sequence per pixel, seeded by its hash
    float scrambling_distance; // Tabulated Sobol's Scrambling Distance (< 1: shared seed, jittered)
    float light_inv_rr_threshold; // Cycles' Light Threshold without the light tree: exposure / it; 0 off
    uint min_transparent_bounce; // Cycles' Min Transparent Bounces: no Russian roulette up to it
    uint pad_sobol2;
};

#define K_LINK_LIGHT 1u
#define K_LINK_SHADOW 2u
#define K_LINK_AO_DISTANCE 4u // KLink::pad0: the object's AO Distance (float bits; 0: the world's)

#define K_NO_WORLD 0xFFFFFFFFu

#define K_CAUSTICS_NO_REFLECTIVE 1u // Reflective Caustics off
#define K_CAUSTICS_NO_REFRACTIVE 2u // Refractive Caustics off

#define K_VIEW_STANDARD 0u
#define K_VIEW_AGX 1u
#define K_VIEW_LUT 2u // a LUT Blender baked for the scene's view settings (lut_lo, lut_hi)
#define K_VIEW_FILMIC 3u // Hejl and Burgess-Dawson's filmic curve (Tungsten's "filmic" tonemap; not in Blender)

#define K_DISPLAY_IN_MATRIX 2u // DisplayParams::edr: views other than AgX take agx_in (working space -> Rec.709) first
struct DisplayParams {
    uint width; // render size, not drawable size
    uint height;
    float exposure; // linear multiplier, applied before the view transform
    uint view;      // K_VIEW_*
    float4 agx_in[3]; // rows: linear Rec.709 -> linear FilmLight E-Gamut
    uint lut_size;    // AgX 3D LUT edge length
    uint edr;         // bit 0: Standard view is not clipped at 1 (extended range); K_DISPLAY_IN_MATRIX
    float lut_lo;     // K_VIEW_LUT: input log2(c + 2^lut_lo), mapped from [lut_lo, lut_hi] to [0, 1]
    float lut_hi;
};

K_NAMESPACE_END

#endif
