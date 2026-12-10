// Scene features (K_FEAT_*). The Metal device compiles k_render once per
// feature set it meets, with the set as function constant 0, so code for
// features the scene does not use is removed (Cycles' "full"
// specialisation does the same for unused SVM nodes). Pipelines built
// without specialisation, and the CPU device, pass K_FEAT_ALL.
//
// Each flag must be set whenever the scene could reach the code it guards;
// scene/pack.cpp (scene_features) decides this from the packed materials
// and lights.

#ifndef HELIOS_KERNEL_FEATURES_H
#define HELIOS_KERNEL_FEATURES_H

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
#define K_FEAT_SVM_ANY \
    (K_FEAT_SVM | K_FEAT_SVM_UTIL | K_FEAT_SVM_COORD | K_FEAT_SVM_IMAGE | K_FEAT_SVM_NMAP | K_FEAT_SVM_IMAGE_X)
#define K_FEAT_ALL 0xffffffffu

#define K_FEAT_MICROFACET (K_FEAT_COAT | K_FEAT_METAL | K_FEAT_GLASS | K_FEAT_SPECULAR)

#ifdef K_MSL
constant uint k_features [[function_constant(0)]];
#define K_HAS(f) ((k_features & (f)) != 0u)
#else
#define K_HAS(f) true
#endif

#endif
