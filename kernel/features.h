// Scene features (K_FEAT_*). The Metal device compiles k_render once per
// feature set it meets, with the set as function constant 0, so code for
// features the scene does not use is removed (Cycles' "full"
// specialisation does the same for unused SVM nodes). Pipelines built
// without specialisation, and the CPU device, pass K_FEAT_ALL.
//
// Each flag must be set whenever the scene could reach the code it guards;
// scene/pack.cpp (scene_features) decides this from the packed materials
// and lights.

#ifndef PARHELION_KERNEL_FEATURES_H
#define PARHELION_KERNEL_FEATURES_H

#define K_FEAT_COAT 1u          // coat weight > 0
#define K_FEAT_METAL 2u         // metallic > 0
#define K_FEAT_GLASS 4u         // transmission > 0
#define K_FEAT_SPECULAR 8u      // dielectric specular layer (eta != 1)
#define K_FEAT_TEX_BASE 16u     // base colour texture
#define K_FEAT_TEX_MR 32u       // metal/roughness texture
#define K_FEAT_TEX_NORMAL 64u   // normal map
#define K_FEAT_TEX_EMISSION 128u
#define K_FEAT_ALPHA 256u       // alpha BLEND or MASK materials
#define K_FEAT_MULTISCATTER 512u
#define K_FEAT_PUNCTUAL 1024u   // point, spot or sun lights
#define K_FEAT_ENV 2048u        // environment map
#define K_FEAT_PASSES 4096u     // render passes besides Combined (kernel/passes.h);
                                // set by the device, not by the scene
#define K_FEAT_SHEEN 8192u     // sheen weight > 0
#define K_FEAT_THIN_FILM 16384u // thin film on metal, glass or specular
#define K_FEAT_ANISO 32768u     // anisotropic metal or specular
#define K_FEAT_FLAKES 65536u   // car-paint flakes (flake scale > 0)
#define K_FEAT_SSS 131072u     // random-walk subsurface (subsurface weight > 0)
#define K_FEAT_LIGHT_TREE 262144u // NEE chooses lights with the light tree (else by power)
#define K_FEAT_VOLUME 524288u  // participating media (kernel/volume.h)
#define K_FEAT_SVM 2097152u // node graphs (kernel/svm/svm.h)
#define K_FEAT_CLOSURE_LIST 1048576u // closures beyond the fixed Principled lobes (kernel/bsdf.h)
// Node groups of the interpreter (kernel/svm/svm.h), on top of K_FEAT_SVM,
// which alone covers Principled BSDF and Emission.
#define K_FEAT_SVM_UTIL 4194304u   // Math, Vector Math, Mix, Clamp, Map Range, Separate/Combine, Convert, Mapping, Normal
#define K_FEAT_SVM_COORD 8388608u  // Texture Coordinate, Geometry, Attribute, Color Attribute, Object Info
#define K_FEAT_SVM_IMAGE 16777216u // Image and Environment Texture
#define K_FEAT_SVM_NMAP 33554432u  // Normal Map, Tangent
#define K_FEAT_SVM_IMAGE_X 67108864u // images with Closest or Cubic filtering, or Box, Sphere, Tube projection
#define K_FEAT_CAUSTICS 134217728u // Filter Glossy, sample clamping or a caustics toggle is in use
                                   // (set by the device, not by the scene)
// M5 step 4: node closures.
#define K_FEAT_CL_EXTRA 268435456u     // closure-list types beyond Lambert, GGX and sheen (kernel/bsdf.h)
#define K_FEAT_SVM_CLOSURE 536870912u  // closure nodes, Mix and Add Shader in the interpreter (kernel/svm/closure.h)
#define K_FEAT_BURLEY 1073741824u      // Christensen-Burley subsurface (disk sampling)
// M5 step 5. The last free bit: later steps need a wider feature set.
#define K_FEAT_SVM_TEX 2147483648u     // procedural textures in the interpreter (Noise, Voronoi, Gabor, ...)
#define K_FEAT_SVM_ANY \
    (K_FEAT_SVM | K_FEAT_SVM_UTIL | K_FEAT_SVM_COORD | K_FEAT_SVM_IMAGE | K_FEAT_SVM_NMAP | K_FEAT_SVM_IMAGE_X | \
     K_FEAT_SVM_CLOSURE | K_FEAT_SVM_TEX)
#define K_FEAT_ALL 0xffffffffu

// Second feature word (function constant 2; M5 step 6). One set per scene.
#define K_FEAT2_LIGHT_PATH 1u // Light Path node: ray type and per-type depths in the path state
#define K_FEAT2_DIFF 2u       // ray differentials in the path state (Bump, Wireframe pixel size)
#define K_FEAT2_TRACE 4u      // Ambient Occlusion, Bevel, Raycast: the interpreter traces rays
#define K_FEAT2_WORLD 8u      // the world is a node graph, evaluated per ray (M5 step 7)
#define K_FEAT2_VOLUME 16u    // media with node graphs (kernel/svm/volume.h, M5 step 7)
#define K_FEAT2_LIGHTS 32u    // lights with size, spread or node graphs (kernel/lights.h, M5 step 8)
#define K_FEAT2_PRINCIPLED_N 64u // closure trees with more than one Principled BSDF (kernel/svm/svm.h)
#define K_FEAT2_BOUNCES 128u  // per-type bounce limits (diffuse, glossy, transmission): depths in the path state
#define K_FEAT2_HAIR 256u     // curve geometry (K_MESH_CURVES) and the hair BSDFs
#define K_FEAT2_MOTION 512u   // object motion blur: moving instances (K_VIS_MOTION), a time per path
// The three below only compile code out where a scene does not use it (no
// change in what is rendered).
#define K_FEAT2_TERMINATOR 1024u // a shadow terminator offset (geometry or shading) on some instance
#define K_FEAT2_HOLDOUT 2048u    // object holdouts, Holdout closures or Film > Transparent: K_PATH_TRANSPARENT_BG
#define K_FEAT2_POINTS 8192u     // point clouds (K_MESH_POINTS): bounding-box geometry, intersection queries
// RaySelf kept in the wavefront state; with MNEE also the path's MNEE flags (a manifold walk's
// shadow ray leaves a caster's surface).
#define K_FEAT2_SELF (K_FEAT2_HAIR | K_FEAT2_MOTION | K_FEAT2_POINTS | K_FEAT2_MNEE)
#define K_FEAT2_CATCHER 16384u   // shadow catcher objects (K_VIS_CATCHER): the path split and its passes
#define K_FEAT2_LIGHT_OPTS 4096u // lights or world with Cast Shadow or MIS off, Max Bounces, ray visibility
#define K_FEAT2_DISPERSION 32768u // Principled dispersion (kernel/spectral.h): the path's spectral flag in ctx
#define K_FEAT2_LINKING 65536u   // light or shadow linking (kp.linking): the single render kernel only
#define K_FEAT2_FAST_GI 131072u  // Fast GI (kp.ao_bounces): the single render kernel only
#define K_FEAT2_PASSES 262144u   // extended passes (kp.fpass, AOVs, Cryptomatte, light groups): the single render kernel only
#define K_FEAT2_MNEE 524288u     // shadow caustics (kernel/mnee.h, kp.use_caustics)
// Point clouds through the pipeline's intersection function table (kernel.metal k_isect_point,
// as Cycles): set with K_FEAT2_POINTS, never in the generic kernels (device/metal kFeatAll),
// whose pipelines stay archivable; those test points in an intersection query.
#define K_FEAT2_PTABLE 2097152u
#define K_FEAT2_BAKE 1048576u    // baking (kp.bake): paths start on the bake target; the single render kernel only
#define K_FEAT2_CTX (K_FEAT2_LIGHT_PATH | K_FEAT2_DIFF | K_FEAT2_BOUNCES | K_FEAT2_DISPERSION) // path state kept in the wavefront ctx array
#define K_FEAT2_ALL 0xffffffffu

#define K_FEAT_MICROFACET (K_FEAT_COAT | K_FEAT_METAL | K_FEAT_GLASS | K_FEAT_SPECULAR)

#ifdef K_MSL
constant uint k_features [[function_constant(0)]];
#define K_HAS(f) ((k_features & (f)) != 0u)
constant uint k_features2 [[function_constant(2)]];
#define K_HAS2(f) ((k_features2 & (f)) != 0u)
#else
#define K_HAS(f) true
#define K_HAS2(f) true
#endif

#endif
