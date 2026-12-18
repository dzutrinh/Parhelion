// Shader bytecode (M5): the layout the graph compiler
// (scene/svm_compiler.cpp) writes and the interpreter (kernel/svm/svm.h)
// reads. Node semantics follow Cycles 5.2's SVM (kernel/svm/*.h, Apache-2.0);
// the encoding is PARHELION's own.
//
// A shader is a run of uints in KernelScene::svm starting at
// KMaterial::svm_offset:
//   [C] [C constant floats] [node] [node] ... [K_SVM_END] [0] [0] [0] [0]
// A node is an opcode word (opcode in bits 0-7, node options above) and a
// fixed number of operand words per opcode. Operands are 16-bit references,
// two per word (low half first): below K_SVM_CONST a stack slot (a float3
// takes three), else constant (ref - K_SVM_CONST) of the shader. Outputs
// are stack slots or K_SVM_NONE. Values are in Blender's world space (Z up);
// the interpreter converts geometry from and closure normals to the
// kernel's glTF space (Y up).

#ifndef PARHELION_KERNEL_SVM_TYPES_H
#define PARHELION_KERNEL_SVM_TYPES_H

#define K_SVM_STACK_SIZE 255u
// Not an opcode (those are 8 bits): svm_step dispatches on the op word.
#define K_SVM_DISPATCH 0x100u

// Node groups a graph evaluation compiles in (template argument NM of
// svm_run, svm_step, material_eval...): Cycles' KERNEL_FEATURE_NODE_MASK_*
// for the groups whose code Parhelion's kernels carry. Shadow rays take
// KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW: no RAYTRACE (AO gives 1, Bevel the
// normal, Raycast no hit) and no AOV writes. Evaluations for shadow rays
// (K_LP_SHADOW) behave so under any mask, so the megakernel (one interpreter
// copy for all its off-path evaluations) and generated code agree with the
// wavefront's k_wf_shadow_shade, built with K_NODE_MASK_SHADOW alone.
#define K_NODE_RAYTRACE 1u
#define K_NODE_AOV 2u
#define K_NODE_MASK_ALL 0xFFFFFFFFu
#define K_NODE_MASK_SHADOW (K_NODE_MASK_ALL & ~(K_NODE_RAYTRACE | K_NODE_AOV))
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
#define K_SVM_ATTR 14u         // op: output<<8, uv_map<<16, splat radiance<<17 | attribute id, out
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
#define K_SVM_CLOSURE 25u      // op: kind<<8, options<<16 | weight|N, then the kind's operands (K_CLN_*;
                               // kernel/svm/closure.h). Closure trees only (K_MATF_SVM_CLOSURE).
// M5 step 5: procedural textures (K_FEAT_SVM_TEX; kernel/svm/noise.h,
// voronoi.h, gabor.h, radial_tiling.h, textures.h). Options in the op word.
#define K_SVM_TEX_NOISE 26u     // op: dims<<8, type<<12, normalize<<16, want_color<<17 | co|w, scale|detail,
                                // roughness|lacunarity, offset|gain, distortion|fac_out, color_out|-
#define K_SVM_TEX_WHITE_NOISE 27u // op: dims<<8 | co|w, value_out|color_out
#define K_SVM_TEX_VORONOI 28u   // op: dims<<8, feature<<12, metric<<16, normalize<<20 | co|w, scale|detail,
                                // roughness|lacunarity, smoothness|exponent, randomness|distance_out,
                                // color_out|position_out, w_out|radius_out
#define K_SVM_TEX_GABOR 29u     // op: type<<8 | co|scale, frequency|anisotropy, orientation_2d|orientation_3d,
                                // value_out|phase_out, intensity_out|-
#define K_SVM_TEX_WAVE 30u      // op: type<<8, bands<<12, rings<<16, profile<<20 | co|scale, distortion|detail,
                                // dscale|droughness, phase|fac_out, color_out|-
#define K_SVM_TEX_MAGIC 31u     // op: depth<<8 | co|scale, distortion|fac_out, color_out|-
#define K_SVM_TEX_BRICK 32u     // op: offset_frequency<<8, squash_frequency<<16 | co|color1, color2|mortar,
                                // scale|mortar_size, mortar_smooth|bias, brick_width|row_height,
                                // fac_out|color_out, offset_amount (float), squash_amount (float)
#define K_SVM_TEX_CHECKER 33u   // | co|color1, color2|scale, fac_out|color_out
#define K_SVM_TEX_GRADIENT 34u  // op: type<<8 | co|fac_out, color_out|-
#define K_SVM_RADIAL_TILING 35u // op: normalize<<8 | vector|sides, roundness|coordinates_out,
                                // segment_id_out|width_out, rotation_out|-
// M5 step 5: colour and vector nodes (K_FEAT_SVM_UTIL).
#define K_SVM_RAMP 36u          // op: interpolate<<8, n<<16 | fac|color_out, alpha_out|-, n RGBA entries
#define K_SVM_CURVES 37u        // op: extrapolate<<8, n<<16 | fac|color, out|-, min_x, max_x, n RGB entries
                                // (RGB and Vector Curves)
#define K_SVM_FLOAT_CURVE 38u   // op: extrapolate<<8, n<<16 | fac|value, out|-, min_x, max_x, n entries
#define K_SVM_HSV 39u           // | hue|saturation, value|fac, color|out
#define K_SVM_GAMMA 40u         // | color|gamma, out|-
#define K_SVM_BRIGHT_CONTRAST 41u // | color|bright, contrast|out
#define K_SVM_INVERT 42u        // | fac|color, out|-
#define K_SVM_BLACKBODY 43u     // | temperature|out
#define K_SVM_WAVELENGTH 44u    // | wavelength|out, 81 x 3 CIE colour-matching floats
#define K_SVM_VECTOR_ROTATE 45u // op: type<<8, invert<<12 | vector|center, axis|angle, rotation|out
#define K_SVM_VECTOR_TRANSFORM 46u // op: type<<8, from<<12, to<<16 | vector|out
// M5 step 6: shading-context inputs (K_FEAT_SVM_COORD). Normal refs may be
// K_SVM_NONE: the shading normal.
#define K_SVM_FRESNEL 47u       // | ior|normal, out|-
#define K_SVM_LAYER_WEIGHT 48u  // op: facing<<8 | blend|normal, out|-
#define K_SVM_CAMERA_DATA 49u   // | vector_out|zdepth_out, distance_out|-
#define K_SVM_LIGHT_PATH 50u    // op: output<<8 | out|-
#define K_SVM_WIREFRAME 51u     // op: pixel_size<<8 | size|out
#define K_SVM_BUMP_OFFSET 52u   // op: which<<8 (0 restore, 1 dx, 2 dy) | filter_width(const ref)|-
#define K_SVM_BUMP 53u          // op: invert<<8 | object_space<<9 | strength|distance, h_c|h_x, h_y|normal, out|filter_width
#define K_SVM_AO 54u            // op: samples<<8 | inside<<16 | local<<17 | color|dist, normal|ao_out, color_out|-
#define K_SVM_BEVEL 55u         // op: samples<<8 | radius|normal, out|-
#define K_SVM_RAYCAST 56u       // op: local<<8 | position|direction, length|hit, self|distance, position_out|normal_out
#define K_SVM_VOLUME 57u        // op: kind<<8, phase<<16 (K_VCL_*, kernel/svm/volume.h; volume programs only)
#define K_SVM_IES 58u           // | vector|strength, fac_out|-, h_num|v_num<<16, h angles, v angles, values (M5 step 8)
#define K_SVM_LIGHT_FALLOFF 59u // op: kind<<8 (K_FALLOFF_*) | strength|smooth, out|-
#define K_SVM_SKY 60u           // op: kind<<8 (K_SKY_*) | dir|out, then the sky's table (kernel/svm/sky.h)
#define K_SVM_DISPLACEMENT 61u  // op: object<<8 | height|midlevel, scale|normal, out|-
#define K_SVM_SET_NORMAL 62u    // | normal|-: the shading normal from here on (Cycles' bump from displacement)
#define K_SVM_ENTER_BUMP_EVAL 63u // | state|P attr, N attr|-: the undisplaced point and normal (Cycles' NODE_ENTER_BUMP_EVAL)
#define K_SVM_LEAVE_BUMP_EVAL 64u // | state|-: the displaced point back (Cycles' NODE_LEAVE_BUMP_EVAL)
#define K_SVM_VECTOR_DISPLACEMENT 65u // op: space<<8 (K_NMAP_TANGENT/OBJECT/WORLD) | vector|midlevel, scale|out, tangent attribute id
// Function nodes Cycles compiles natively (kernel/svm/integer_math.h, boolean_math.h,
// sepcomb_vector.h). Integer operands are ints stored in the float slots (Cycles' stack_load_int).
#define K_SVM_INTEGER_MATH 66u  // op: type<<8 (K_IMATH_*) | a|b, c|out
#define K_SVM_BOOLEAN_MATH 67u  // op: type<<8 (K_BMATH_*) | a|b, out|-
#define K_SVM_GET_VECTOR_COMPONENT 68u // | vector|index, out|-
// Attribute node of type Object or Instancer (Cycles' object attributes, ATTR_ELEMENT_OBJECT):
// column of the instance's row of float4s in attr_data (KObjectInfo::attr_row).
#define K_SVM_OBJECT_ATTR 69u // op: kind<<8 (K_ATTR_OUT_*) | column, out|-
// AOV Output (Cycles' NODE_AOV_COLOR / NODE_AOV_VALUE): adds to the view layer's AOV pass
// `index` when the path writes AOVs (SvmPath::aov).
#define K_SVM_AOV 70u // op: (index | K_SVM_AOV_COLOR)<<8 | input|-
#define K_SVM_AOV_COLOR 0x8000u

#define K_IES_MISSING 0xFFFFu // h_num of an IES Texture without a file: Cycles outputs 100
#define K_FALLOFF_QUADRATIC 0u
#define K_FALLOFF_LINEAR 1u
#define K_FALLOFF_CONSTANT 2u
#define K_SVM_WORDS_MAX 18u // fixed-size ops; ramps, curves and Wavelength carry tables after their operands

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
#define K_PRIN_DIFFUSE_ROUGHNESS 29u
#define K_PRIN_THIN_WALL 30u
#define K_PRIN_DISPERSION 31u // saturate(Transmission Dispersion Scale) / max(Abbe Number, 0)
#define K_PRIN_COUNT 32u

// Closure nodes (K_SVM_CLOSURE kinds). Operand words after weight|N, as
// pairs; options in the op word bits 16+.
// K_SVM_VOLUME kinds (M5 step 7). Operands (a|b = two refs in one word):
//   PRINCIPLED:   mix|color, density|anisotropy, absorption|emission_strength,
//                 emission_color|blackbody, tint|temperature,
//                 density grid|temperature grid (raw KGrid indices, K_SVM_NONE: none),
//                 colour grid x|y, colour grid z|-  (y K_SVM_NONE: a scalar grid)
//   ABSORPTION:   mix|color, density|-
//   SCATTER:      mix|color, density|param1, param_extra|-   (phase: K_PHASE_*)
//   COEFFICIENTS: mix|scatter, absorption|emission, param1|param_extra
//   EMISSION:     mix|color, strength|-
//   ATTR:         grid|out   (phase field: 0 colour, 1 vector, 2 factor, 3 alpha)
//   ATTR3:        grid x|out, grid y|grid z (a vector or colour grid by channel; phase 0-2)
#define K_VCL_PRINCIPLED 0u
#define K_VCL_ABSORPTION 1u
#define K_VCL_SCATTER 2u
#define K_VCL_COEFFICIENTS 3u
#define K_VCL_EMISSION 4u
#define K_VCL_ATTR 5u
#define K_VCL_ATTR3 6u

#define K_CLN_PRINCIPLED 0u  // Principled BSDF weight (N unused); its inputs come from K_SVM_PRINCIPLED.
                             // Option K_CLN_PRIN_EXTRA: a further Principled, its K_SVM_PRINCIPLED words inline
#define K_CLN_PRIN_EXTRA 1u  // option bit: expand this Principled into the closure list here
#define K_CLN_PRIN_MULTI 2u  // option bit: its distribution is Multiscatter GGX
#define K_CLN_DIFFUSE 1u     // color|roughness
#define K_CLN_TRANSLUCENT 2u // color|-
#define K_CLN_TRANSPARENT 3u // color|- (N unused)
#define K_CLN_GLOSSY 4u      // opt: K_CLD_*; color|roughness, anisotropy|rotation, tangent|-
#define K_CLN_REFRACTION 5u  // opt: K_CLD_*; color|roughness, ior|-
#define K_CLN_GLASS 6u       // opt: K_CLD_*; color|roughness, ior|film thickness, film ior|-
#define K_CLN_METALLIC 7u    // opt: K_CLD_* | 4 physical conductor; base (color or n)|edge tint (or k),
                             // roughness|anisotropy, rotation|tangent, film thickness|film ior
#define K_CLN_TOON 8u        // opt: 1 glossy; color|size, smooth|-
#define K_CLN_SHEEN 9u       // opt: 1 Ashikhmin velvet; color|roughness
#define K_CLN_SSS 10u        // opt: K_SSS_METHOD_*; color|scale, radius|ior, roughness|anisotropy
#define K_CLN_EMISSION 11u   // color|strength (N unused; Emission and Background)
#define K_CLN_PORTAL 12u     // color|position, direction|- (N unused)
#define K_CLN_HOLDOUT 13u    // no operands besides weight: film transparency (Cycles' holdout)
#define K_CLN_HAIR 14u       // Principled Hair (Chiang), K_FEAT2_HAIR. opt: K_HAIR_PARAM_* | K_HAIR_RANDOM_LINKED;
                             // color (or absorption)|roughness, radial roughness|coat, ior|offset,
                             // random roughness|random, melanin|melanin redness, tint|random color
#define K_CLN_HAIR_OLD 15u   // Hair BSDF, K_FEAT2_HAIR. opt: 1 transmission | 2 tangent linked;
                             // color|offset, roughness u|roughness v, tangent|-
#define K_HAIR_PARAM_ABSORPTION 0u
#define K_HAIR_PARAM_MELANIN 1u
#define K_HAIR_PARAM_COLOR 2u
#define K_HAIR_RANDOM_LINKED 4u
#define K_HAIR_HUANG 8u // Huang model: two more words, aspect ratio|R lobe, TT lobe|TRT lobe

// Microfacet distribution option of closure nodes.
#define K_CLD_GGX 0u
#define K_CLD_BECKMANN 1u
#define K_CLD_ASHIKHMIN_SHIRLEY 2u
#define K_CLD_MULTI_GGX 3u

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
// Cycles' NODE_CONVERT_FI/IF/IV/CI/VI (kernel/svm/convert.h): ints are stored as their bits.
#define K_CONVERT_FLOAT_TO_INT 3u    // truncate
#define K_CONVERT_INT_TO_FLOAT 4u
#define K_CONVERT_INT_TO_VECTOR 5u   // splat
#define K_CONVERT_COLOR_TO_INT 6u    // luminance, truncated
#define K_CONVERT_VECTOR_TO_INT 7u   // average, truncated

// Integer Math operations (Blender's NodeIntegerMathOperation order).
#define K_IMATH_ADD 0u
#define K_IMATH_SUBTRACT 1u
#define K_IMATH_MULTIPLY 2u
#define K_IMATH_DIVIDE 3u
#define K_IMATH_MULTIPLY_ADD 4u
#define K_IMATH_POWER 5u
#define K_IMATH_FLOORED_MODULO 6u
#define K_IMATH_ABSOLUTE 7u
#define K_IMATH_MINIMUM 8u
#define K_IMATH_MAXIMUM 9u
#define K_IMATH_GCD 10u
#define K_IMATH_LCM 11u
#define K_IMATH_NEGATE 12u
#define K_IMATH_SIGN 13u
#define K_IMATH_DIVIDE_FLOOR 14u
#define K_IMATH_DIVIDE_CEIL 15u
#define K_IMATH_DIVIDE_ROUND 16u
#define K_IMATH_MODULO 17u

// Boolean Math operations (Blender's NodeBooleanMathOperation order).
#define K_BMATH_AND 0u
#define K_BMATH_OR 1u
#define K_BMATH_NOT 2u
#define K_BMATH_NAND 3u
#define K_BMATH_NOR 4u
#define K_BMATH_XNOR 5u
#define K_BMATH_XOR 6u
#define K_BMATH_IMPLY 7u
#define K_BMATH_NIMPLY 8u

#define K_TEXCO_GENERATED 0u
#define K_TEXCO_NORMAL 1u
#define K_TEXCO_OBJECT 2u
#define K_TEXCO_OBJECT_WITH_TRANSFORM 3u // 12 floats: rows of a Blender world -> object matrix
#define K_TEXCO_CAMERA 4u
#define K_TEXCO_WINDOW 5u
#define K_TEXCO_REFLECTION 6u
#define K_TEXCO_BACKGROUND 0x80u // with CAMERA, WINDOW: the world (the point is camera + direction)

#define K_GEOM_POSITION 0u
#define K_GEOM_NORMAL 1u
#define K_GEOM_TANGENT 2u
#define K_GEOM_TRUE_NORMAL 3u
#define K_GEOM_INCOMING 4u
#define K_GEOM_PARAMETRIC 5u
#define K_GEOM_BACKFACING 6u
// Curves Info (Cycles' Hair Info): scalars except the tangent normal.
#define K_GEOM_CURVE_IS_STRAND 7u
#define K_GEOM_CURVE_INTERCEPT 8u
#define K_GEOM_CURVE_LENGTH 9u
#define K_GEOM_CURVE_THICKNESS 10u
#define K_GEOM_CURVE_TANGENT_NORMAL 11u
#define K_GEOM_CURVE_RANDOM 12u
#define K_GEOM_POINT_POSITION 13u // Point Info (Cycles' svm_node_point_info): 0 off point clouds
#define K_GEOM_POINT_RADIUS 14u
#define K_GEOM_POINT_RANDOM 15u

// Attribute outputs (Cycles' NodeAttributeOutputType).
#define K_ATTR_OUT_FLOAT3 0u
#define K_ATTR_OUT_FLOAT 1u
#define K_ATTR_OUT_ALPHA 2u

// Mesh attribute ids: K_ATTR_UV is the default (active render) UV map,
// others are per-scene name ids (KAttrDesc::id).
#define K_ATTR_UV 0u
#define K_ATTR_NONE 0xFFFFFFFFu
#define K_ATTR_ORCO 0xFFFFFFFEu // undeformed positions (scene/svm_compiler.h kOrcoAttribute)
// A splat cloud's own data, its mesh's first attributes in this order (kernel/gsplat.h).
#define K_ATTR_GSPLAT_SO 0xFFFFFFF0u  // scale xyz, opacity
#define K_ATTR_GSPLAT_ROT 0xFFFFFFF1u // rotation quaternion x y z w
#define K_ATTR_GSPLAT_RAD 0xFFFFFFF2u // radiance base rgb, number of SH coefficients
#define K_ATTR_GSPLAT_SH 0xFFFFFFE0u  // + k: SH coefficient k (k < 15)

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
#define K_IMGF_UDIM 128u       // UDIM tiles: after the op, a count and (tile, texture) pairs (Cycles' kernel_image_udim_map)
#define K_IMGF_TO_WS 256u      // Rec.709 colour into a working space other than Rec.709 (Cycles' OCIO conversion)
#define K_INTERP_LINEAR 0u
#define K_INTERP_CLOSEST 1u
#define K_INTERP_CUBIC 2u
#define K_EXT_REPEAT 0u
#define K_EXT_EXTEND 1u
#define K_EXT_CLIP 2u
#define K_EXT_MIRROR 3u

#endif
