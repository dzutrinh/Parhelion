// Shader bytecode (M5, docs/PLAN.md 3.10): the layout the graph compiler
// (scene/svm_compiler.cpp) writes and the interpreter (kernel/svm/svm.h)
// reads. Node semantics follow Cycles 5.2's SVM (kernel/svm/*.h, Apache-2.0);
// the encoding is HELIOS's own.
//
// A shader is a run of uints in KernelScene::svm starting at
// KMaterial::svm_offset:
//   [C] [C constant floats] [node] [node] ... [K_SVM_END]
// A node is an opcode word (opcode in bits 0-7, node options above) and a
// fixed number of operand words per opcode. Operands are 16-bit references,
// two per word (low half first): below K_SVM_CONST a stack slot (a float3
// takes three), else constant (ref - K_SVM_CONST) of the shader. Outputs
// are stack slots or K_SVM_NONE. Values are in Blender's world space (Z up);
// the interpreter converts geometry from and closure normals to the
// kernel's glTF space (Y up).

#ifndef HELIOS_KERNEL_SVM_TYPES_H
#define HELIOS_KERNEL_SVM_TYPES_H

#define K_SVM_STACK_SIZE 255u
#define K_SVM_CONST 0x8000u
#define K_SVM_NONE 0xFFFFu
#define K_NO_SVM 0xFFFFFFFFu

// Opcodes. Operand words after the opcode word (a|b = refs a, b in one word).
#define K_SVM_END 0u
#define K_SVM_MATH 1u          // op: type<<8, clamp<<16 | a|b, c|out
#define K_SVM_VECTOR_MATH 2u   // op: type<<8 | a|b, c|scale, value_out|vector_out
#define K_SVM_MIX_FLOAT 3u     // op: clamp<<8 | fac|a, b|out
#define K_SVM_MIX_VECTOR 4u    // op: clamp<<8, non_uniform<<9 | fac|a, b|out
#define K_SVM_MIX_COLOR 5u     // op: blend<<8, clamp_fac<<16, clamp_result<<17 | fac|a, b|out
#define K_SVM_CLAMP 6u         // op: range<<8 | value|min, max|out
#define K_SVM_MAP_RANGE 7u     // op: type<<8, clamp<<16 | value|from_min, from_max|to_min, to_max|steps, out
#define K_SVM_MAP_RANGE_V 8u   // as MAP_RANGE with vector operands
#define K_SVM_SEPARATE 9u      // op: mode<<8 | in|out_x, out_y|out_z   (mode: K_COLOR_*)
#define K_SVM_COMBINE 10u      // op: mode<<8 | x|y, z|out
#define K_SVM_CONVERT 11u      // op: kind<<8 | from|to
#define K_SVM_TEX_COORD 12u    // op: kind<<8 | out, [12 floats: object transform]
#define K_SVM_GEOMETRY 13u     // op: kind<<8 | out
#define K_SVM_ATTR 14u         // op: output<<8, uv_map<<16 | attribute id, out
#define K_SVM_VERTEX_COLOR 15u // | attribute id, color_out|alpha_out
#define K_SVM_OBJECT_INFO 16u  // op: kind<<8 | out, [material pass index as float]
#define K_SVM_TANGENT 17u      // op: radial<<8, axis<<16 | attribute id, out
#define K_SVM_NORMAL_MAP 18u   // op: space<<8, directx<<16 | color|strength, out, tangent attribute id
#define K_SVM_IMAGE 19u        // op: projection<<8, flags<<16 | texture, co|color_out, alpha_out|0, box blend (float)
#define K_SVM_ENVIRONMENT 20u  // op: projection<<8, flags<<16 | texture, co|color_out, alpha_out|0
#define K_SVM_MAPPING 21u      // op: type<<8 | vector|location, rotation|scale, out
#define K_SVM_NORMAL 22u       // | in|normal_out, dot_out, [3 floats: direction]
#define K_SVM_PRINCIPLED 23u   // | mask of inputs set (bit K_PRIN_*), their refs
                               // in K_PRIN_* order, two per word. Inputs not set keep the packed material's
                               // value; Subsurface Radius and Scale, Emission Color and Strength come in pairs.
#define K_SVM_EMISSION 24u     // | color|strength
#define K_SVM_WORDS_MAX 18u

// Principled BSDF operand order (two per word).
#define K_PRIN_BASE_COLOR 0u
#define K_PRIN_METALLIC 1u
#define K_PRIN_ROUGHNESS 2u
#define K_PRIN_IOR 3u
#define K_PRIN_ALPHA 4u
#define K_PRIN_NORMAL 5u
#define K_PRIN_SSS_WEIGHT 6u
#define K_PRIN_SSS_RADIUS 7u
#define K_PRIN_SSS_SCALE 8u
#define K_PRIN_SSS_IOR 9u
#define K_PRIN_SSS_ANISO 10u
#define K_PRIN_SPEC_LEVEL 11u
#define K_PRIN_SPEC_TINT 12u
#define K_PRIN_ANISO 13u
#define K_PRIN_ANISO_ROT 14u
#define K_PRIN_TANGENT 15u
#define K_PRIN_TRANSMISSION 16u
#define K_PRIN_COAT_WEIGHT 17u
#define K_PRIN_COAT_ROUGHNESS 18u
#define K_PRIN_COAT_IOR 19u
#define K_PRIN_COAT_TINT 20u
#define K_PRIN_COAT_NORMAL 21u
#define K_PRIN_SHEEN_WEIGHT 22u
#define K_PRIN_SHEEN_ROUGHNESS 23u
#define K_PRIN_SHEEN_TINT 24u
#define K_PRIN_EMISSION_COLOR 25u
#define K_PRIN_EMISSION_STRENGTH 26u
#define K_PRIN_FILM_THICKNESS 27u
#define K_PRIN_FILM_IOR 28u
#define K_PRIN_COUNT 29u

// Math (Cycles' NodeMathType order).
#define K_MATH_ADD 0u
#define K_MATH_SUBTRACT 1u
#define K_MATH_MULTIPLY 2u
#define K_MATH_DIVIDE 3u
#define K_MATH_SINE 4u
#define K_MATH_COSINE 5u
#define K_MATH_TANGENT 6u
#define K_MATH_ARCSINE 7u
#define K_MATH_ARCCOSINE 8u
#define K_MATH_ARCTANGENT 9u
#define K_MATH_POWER 10u
#define K_MATH_LOGARITHM 11u
#define K_MATH_MINIMUM 12u
#define K_MATH_MAXIMUM 13u
#define K_MATH_ROUND 14u
#define K_MATH_LESS_THAN 15u
#define K_MATH_GREATER_THAN 16u
#define K_MATH_MODULO 17u
#define K_MATH_ABSOLUTE 18u
#define K_MATH_ARCTAN2 19u
#define K_MATH_FLOOR 20u
#define K_MATH_CEIL 21u
#define K_MATH_FRACTION 22u
#define K_MATH_SQRT 23u
#define K_MATH_INV_SQRT 24u
#define K_MATH_SIGN 25u
#define K_MATH_EXPONENT 26u
#define K_MATH_RADIANS 27u
#define K_MATH_DEGREES 28u
#define K_MATH_SINH 29u
#define K_MATH_COSH 30u
#define K_MATH_TANH 31u
#define K_MATH_TRUNC 32u
#define K_MATH_SNAP 33u
#define K_MATH_WRAP 34u
#define K_MATH_COMPARE 35u
#define K_MATH_MULTIPLY_ADD 36u
#define K_MATH_PINGPONG 37u
#define K_MATH_SMOOTH_MIN 38u
#define K_MATH_SMOOTH_MAX 39u
#define K_MATH_FLOORED_MODULO 40u

// Vector math (Cycles' NodeVectorMathType order).
#define K_VMATH_ADD 0u
#define K_VMATH_SUBTRACT 1u
#define K_VMATH_MULTIPLY 2u
#define K_VMATH_DIVIDE 3u
#define K_VMATH_CROSS_PRODUCT 4u
#define K_VMATH_PROJECT 5u
#define K_VMATH_REFLECT 6u
#define K_VMATH_DOT_PRODUCT 7u
#define K_VMATH_DISTANCE 8u
#define K_VMATH_LENGTH 9u
#define K_VMATH_SCALE 10u
#define K_VMATH_NORMALIZE 11u
#define K_VMATH_SNAP 12u
#define K_VMATH_FLOOR 13u
#define K_VMATH_CEIL 14u
#define K_VMATH_MODULO 15u
#define K_VMATH_FRACTION 16u
#define K_VMATH_ABSOLUTE 17u
#define K_VMATH_MINIMUM 18u
#define K_VMATH_MAXIMUM 19u
#define K_VMATH_WRAP 20u
#define K_VMATH_SINE 21u
#define K_VMATH_COSINE 22u
#define K_VMATH_TANGENT 23u
#define K_VMATH_REFRACT 24u
#define K_VMATH_FACEFORWARD 25u
#define K_VMATH_MULTIPLY_ADD 26u
#define K_VMATH_POWER 27u
#define K_VMATH_SIGN 28u
#define K_VMATH_ROUND 29u

// Mix blend types (Cycles' NodeMix order).
#define K_MIX_BLEND 0u
#define K_MIX_ADD 1u
#define K_MIX_MUL 2u
#define K_MIX_SUB 3u
#define K_MIX_SCREEN 4u
#define K_MIX_DIV 5u
#define K_MIX_DIFF 6u
#define K_MIX_DARK 7u
#define K_MIX_LIGHT 8u
#define K_MIX_OVERLAY 9u
#define K_MIX_DODGE 10u
#define K_MIX_BURN 11u
#define K_MIX_HUE 12u
#define K_MIX_SAT 13u
#define K_MIX_VAL 14u
#define K_MIX_COL 15u
#define K_MIX_SOFT 16u
#define K_MIX_LINEAR 17u
#define K_MIX_EXCLUSION 18u

#define K_MAP_RANGE_LINEAR 0u
#define K_MAP_RANGE_STEPPED 1u
#define K_MAP_RANGE_SMOOTHSTEP 2u
#define K_MAP_RANGE_SMOOTHERSTEP 3u

#define K_COLOR_RGB 0u
#define K_COLOR_HSV 1u
#define K_COLOR_HSL 2u

#define K_CONVERT_COLOR_TO_FLOAT 0u  // luminance (Rec.709)
#define K_CONVERT_VECTOR_TO_FLOAT 1u // average
#define K_CONVERT_FLOAT_TO_VECTOR 2u // splat

#define K_TEXCO_GENERATED 0u
#define K_TEXCO_NORMAL 1u
#define K_TEXCO_OBJECT 2u
#define K_TEXCO_OBJECT_WITH_TRANSFORM 3u // 12 floats: rows of a Blender world -> object matrix
#define K_TEXCO_CAMERA 4u
#define K_TEXCO_WINDOW 5u
#define K_TEXCO_REFLECTION 6u

#define K_GEOM_POSITION 0u
#define K_GEOM_NORMAL 1u
#define K_GEOM_TANGENT 2u
#define K_GEOM_TRUE_NORMAL 3u
#define K_GEOM_INCOMING 4u
#define K_GEOM_PARAMETRIC 5u
#define K_GEOM_BACKFACING 6u

// Attribute outputs (Cycles' NodeAttributeOutputType).
#define K_ATTR_OUT_FLOAT3 0u
#define K_ATTR_OUT_FLOAT 1u
#define K_ATTR_OUT_ALPHA 2u

// Mesh attribute ids: K_ATTR_UV is the default (active render) UV map,
// others are per-scene name ids (KAttrDesc::id).
#define K_ATTR_UV 0u
#define K_ATTR_NONE 0xFFFFFFFFu

// KAttrDesc::type (Cycles' NodeAttributeType).
#define K_ATTR_FLOAT 0u
#define K_ATTR_FLOAT2 1u
#define K_ATTR_FLOAT3 2u
#define K_ATTR_FLOAT4 3u
#define K_ATTR_RGBA 4u

#define K_INFO_LOCATION 0u
#define K_INFO_COLOR 1u
#define K_INFO_ALPHA 2u
#define K_INFO_OBJECT_INDEX 3u
#define K_INFO_MATERIAL_INDEX 4u
#define K_INFO_RANDOM 5u

#define K_NMAP_TANGENT 0u
#define K_NMAP_OBJECT 1u
#define K_NMAP_WORLD 2u
#define K_NMAP_BLENDER_OBJECT 3u
#define K_NMAP_BLENDER_WORLD 4u

#define K_MAPPING_POINT 0u
#define K_MAPPING_TEXTURE 1u
#define K_MAPPING_VECTOR 2u
#define K_MAPPING_NORMAL 3u

#define K_IMG_PROJ_FLAT 0u
#define K_IMG_PROJ_BOX 1u
#define K_IMG_PROJ_SPHERE 2u
#define K_IMG_PROJ_TUBE 3u
#define K_ENV_EQUIRECT 0u
#define K_ENV_MIRROR_BALL 1u

// Image node flags (op bits 16+).
#define K_IMGF_SRGB 1u        // decode sRGB after filtering (Cycles' COMPRESS_AS_SRGB)
#define K_IMGF_UNASSOCIATE 2u // divide colour by alpha (Alpha output used)
#define K_IMGF_ASSOCIATE 4u   // byte images: premultiply before filtering, as Cycles stores them
#define K_IMGF_INTERP_SHIFT 3u // 2 bits: K_INTERP_*
#define K_IMGF_EXT_SHIFT 5u    // 2 bits: K_EXT_*
#define K_INTERP_LINEAR 0u
#define K_INTERP_CLOSEST 1u
#define K_INTERP_CUBIC 2u
#define K_EXT_REPEAT 0u
#define K_EXT_EXTEND 1u
#define K_EXT_CLIP 2u
#define K_EXT_MIRROR 3u

#endif
