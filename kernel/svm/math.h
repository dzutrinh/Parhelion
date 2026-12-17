// Pure shader-node functions: Math, Vector Math, Mix, Clamp, Map Range,
// colour separation, Mapping. Ported from Cycles 5.2 (kernel/svm/math_util.h,
// mix.h, color_util.h, map_range.h, mapping_util.h, util/math_base.h,
// util/math_float3.h, util/color.h; Apache-2.0). They read no scene data,
// so the graph compiler can also run them on the CPU.

#ifndef PARHELION_KERNEL_SVM_MATH_H
#define PARHELION_KERNEL_SVM_MATH_H

#include "../compat.h"
#include "types.h"

K_NAMESPACE_BEGIN

K_INLINE float svm_saturate(float x) { return min(max(x, 0.0f), 1.0f); }
K_INLINE float3 svm_f3(float x) { return make_float3(x, x, x); }
K_INLINE bool svm_is_zero3(float3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }
K_INLINE float svm_avg(float3 v) { return (v.x + v.y + v.z) * (1.0f / 3.0f); }
K_INLINE float3 svm_min3(float3 a, float3 b) { return make_float3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
K_INLINE float3 svm_max3(float3 a, float3 b) { return make_float3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
K_INLINE float3 svm_floor3(float3 a) { return make_float3(floor(a.x), floor(a.y), floor(a.z)); }
K_INLINE float3 svm_ceil3(float3 a) { return make_float3(ceil(a.x), ceil(a.y), ceil(a.z)); }
K_INLINE float3 svm_abs3(float3 a) { return make_float3(fabs(a.x), fabs(a.y), fabs(a.z)); }
K_INLINE float3 svm_saturate3(float3 a) { return make_float3(svm_saturate(a.x), svm_saturate(a.y), svm_saturate(a.z)); }
K_INLINE float3 svm_interp3(float3 a, float3 b, float t) { return a + (b - a) * t; }

K_INLINE float3 svm_safe_normalize(float3 a)
{
    float t = length(a);
    return t != 0.0f ? a * (1.0f / t) : a;
}

K_INLINE float3 svm_safe_normalize_fallback(float3 a, float3 fallback)
{
    float t = length(a);
    return t != 0.0f ? a * (1.0f / t) : fallback;
}

// ------------------------------------------------------------ scalar math

K_INLINE float svm_safe_divide(float a, float b) { return b != 0.0f ? a / b : 0.0f; }
K_INLINE float svm_fract(float x) { return x - floor(x); }
K_INLINE float svm_signf(float f) { return f < 0.0f ? -1.0f : 1.0f; }
K_INLINE float svm_compatible_signf(float f) { return f == 0.0f ? 0.0f : svm_signf(f); }
K_INLINE float svm_safe_sqrtf(float f) { return sqrt(max(f, 0.0f)); }
K_INLINE float svm_inversesqrtf(float f) { return f > 0.0f ? 1.0f / sqrt(f) : 0.0f; }
K_INLINE float svm_safe_asinf(float a) { return asin(min(max(a, -1.0f), 1.0f)); }
K_INLINE float svm_safe_acosf(float a) { return acos(min(max(a, -1.0f), 1.0f)); }
K_INLINE float svm_compatible_atan2(float y, float x) { return (x == 0.0f && y == 0.0f) ? 0.0f : atan2(y, x); }

// Cycles' compatible_powf in its GPU form (pow of a negative base is
// computed from |x|), which the CPU form equals for integer exponents.
K_INLINE float svm_compatible_powf(float x, float y)
{
    if (y == 0.0f)
        return 1.0f;
    if (x == 0.0f)
        return 0.0f;
    if (x < 0.0f) {
        if (fmod(-y, 2.0f) == 0.0f)
            return pow(-x, y);
        return -pow(-x, y);
    }
    return pow(x, y);
}

K_INLINE float svm_safe_powf(float a, float b)
{
    if (a < 0.0f && b != float(int(b)))
        return 0.0f;
    return svm_compatible_powf(a, b);
}

K_INLINE float svm_safe_logf(float a, float b)
{
    if (a <= 0.0f || b <= 0.0f)
        return 0.0f;
    return svm_safe_divide(log(a), log(b));
}

K_INLINE float svm_safe_modulo(float a, float b) { return b != 0.0f ? fmod(a, b) : 0.0f; }
K_INLINE float svm_safe_floored_modulo(float a, float b) { return b != 0.0f ? a - floor(a / b) * b : 0.0f; }

K_INLINE float svm_wrapf(float value, float vmax, float vmin)
{
    float range = vmax - vmin;
    return range != 0.0f ? value - range * floor((value - vmin) / range) : vmin;
}

K_INLINE float svm_pingpongf(float a, float b)
{
    return b != 0.0f ? fabs(svm_fract((a - b) / (b * 2.0f)) * b * 2.0f - b) : 0.0f;
}

K_INLINE float svm_smoothminf(float a, float b, float k)
{
    if (k != 0.0f) {
        float h = max(k - fabs(a - b), 0.0f) / k;
        return min(a, b) - h * h * h * k * (1.0f / 6.0f);
    }
    return min(a, b);
}

K_INLINE float svm_math(uint type, float a, float b, float c)
{
    switch (type) {
    case K_MATH_ADD: return a + b;
    case K_MATH_SUBTRACT: return a - b;
    case K_MATH_MULTIPLY: return a * b;
    case K_MATH_DIVIDE: return svm_safe_divide(a, b);
    case K_MATH_POWER: return svm_safe_powf(a, b);
    case K_MATH_LOGARITHM: return svm_safe_logf(a, b);
    case K_MATH_SQRT: return svm_safe_sqrtf(a);
    case K_MATH_INV_SQRT: return svm_inversesqrtf(a);
    case K_MATH_ABSOLUTE: return fabs(a);
    case K_MATH_RADIANS: return a * (K_PI / 180.0f);
    case K_MATH_DEGREES: return a * (180.0f / K_PI);
    case K_MATH_MINIMUM: return min(a, b);
    case K_MATH_MAXIMUM: return max(a, b);
    case K_MATH_LESS_THAN: return a < b ? 1.0f : 0.0f;
    case K_MATH_GREATER_THAN: return a > b ? 1.0f : 0.0f;
    case K_MATH_ROUND: return floor(a + 0.5f);
    case K_MATH_FLOOR: return floor(a);
    case K_MATH_CEIL: return ceil(a);
    case K_MATH_FRACTION: return a - floor(a);
    case K_MATH_MODULO: return svm_safe_modulo(a, b);
    case K_MATH_FLOORED_MODULO: return svm_safe_floored_modulo(a, b);
    case K_MATH_TRUNC: return a >= 0.0f ? floor(a) : ceil(a);
    case K_MATH_SNAP: return floor(svm_safe_divide(a, b)) * b;
    case K_MATH_WRAP: return svm_wrapf(a, b, c);
    case K_MATH_PINGPONG: return svm_pingpongf(a, b);
    case K_MATH_SINE: return sin(a);
    case K_MATH_COSINE: return cos(a);
    case K_MATH_TANGENT: return tan(a);
    case K_MATH_SINH: return sinh(a);
    case K_MATH_COSH: return cosh(a);
    case K_MATH_TANH: return tanh(a);
    case K_MATH_ARCSINE: return svm_safe_asinf(a);
    case K_MATH_ARCCOSINE: return svm_safe_acosf(a);
    case K_MATH_ARCTANGENT: return atan(a);
    case K_MATH_ARCTAN2: return svm_compatible_atan2(a, b);
    case K_MATH_SIGN: return svm_compatible_signf(a);
    case K_MATH_EXPONENT: return exp(a);
    case K_MATH_COMPARE: return ((a == b) || (fabs(a - b) <= max(c, 1.1920929e-7f))) ? 1.0f : 0.0f;
    case K_MATH_MULTIPLY_ADD: return a * b + c;
    case K_MATH_SMOOTH_MIN: return svm_smoothminf(a, b, c);
    case K_MATH_SMOOTH_MAX: return -svm_smoothminf(-a, -b, c);
    default: return 0.0f;
    }
}

// ------------------------------------------------------------ vector math

K_INLINE float3 svm_safe_divide3(float3 a, float3 b)
{
    return make_float3(b.x != 0.0f ? a.x / b.x : 0.0f, b.y != 0.0f ? a.y / b.y : 0.0f,
                       b.z != 0.0f ? a.z / b.z : 0.0f);
}

K_INLINE float3 svm_project(float3 v, float3 v_proj)
{
    float l2 = dot(v_proj, v_proj);
    return l2 != 0.0f ? v_proj * (dot(v, v_proj) / l2) : svm_f3(0.0f);
}

K_INLINE float3 svm_reflect(float3 incident, float3 unit_normal)
{
    return incident - unit_normal * (2.0f * dot(incident, unit_normal));
}

K_INLINE float3 svm_refract(float3 incident, float3 normal, float eta)
{
    float d = dot(normal, incident);
    float k = 1.0f - eta * eta * (1.0f - d * d);
    if (k < 0.0f)
        return svm_f3(0.0f);
    return incident * eta - normal * (eta * d + sqrt(k));
}

K_INLINE float svm_fmod_c(float a, float b) { return b != 0.0f ? fmod(a, b) : 0.0f; }
K_INLINE float svm_floored_fmod_c(float a, float b) { return b != 0.0f ? a - floor(a / b) * b : 0.0f; }

K_INLINE float3 svm_wrap3(float3 v, float3 vmax, float3 vmin)
{
    return make_float3(svm_floored_fmod_c(v.x - vmin.x, vmax.x - vmin.x) + vmin.x,
                       svm_floored_fmod_c(v.y - vmin.y, vmax.y - vmin.y) + vmin.y,
                       svm_floored_fmod_c(v.z - vmin.z, vmax.z - vmin.z) + vmin.z);
}

K_INLINE void svm_vector_math(uint type, float3 a, float3 b, float3 c, float param, K_OUT(float) value,
                              K_OUT(float3) vector)
{
    value = 0.0f;
    vector = svm_f3(0.0f);
    switch (type) {
    case K_VMATH_ADD: vector = a + b; break;
    case K_VMATH_SUBTRACT: vector = a - b; break;
    case K_VMATH_MULTIPLY: vector = a * b; break;
    case K_VMATH_DIVIDE: vector = svm_safe_divide3(a, b); break;
    case K_VMATH_CROSS_PRODUCT: vector = cross(a, b); break;
    case K_VMATH_PROJECT: vector = svm_project(a, b); break;
    case K_VMATH_REFLECT: vector = svm_reflect(a, svm_safe_normalize(b)); break;
    case K_VMATH_REFRACT: vector = svm_refract(a, svm_safe_normalize(b), param); break;
    case K_VMATH_FACEFORWARD: vector = dot(c, b) < 0.0f ? a : -a; break;
    case K_VMATH_MULTIPLY_ADD: vector = a * b + c; break;
    case K_VMATH_DOT_PRODUCT: value = dot(a, b); break;
    case K_VMATH_DISTANCE: value = length(a - b); break;
    case K_VMATH_LENGTH: value = length(a); break;
    case K_VMATH_SCALE: vector = a * param; break;
    case K_VMATH_NORMALIZE: vector = svm_safe_normalize(a); break;
    case K_VMATH_SNAP: vector = svm_floor3(svm_safe_divide3(a, b)) * b; break;
    case K_VMATH_ROUND: vector = svm_floor3(a + svm_f3(0.5f)); break;
    case K_VMATH_FLOOR: vector = svm_floor3(a); break;
    case K_VMATH_CEIL: vector = svm_ceil3(a); break;
    case K_VMATH_MODULO:
        vector = make_float3(svm_fmod_c(a.x, b.x), svm_fmod_c(a.y, b.y), svm_fmod_c(a.z, b.z));
        break;
    case K_VMATH_WRAP: vector = svm_wrap3(a, b, c); break;
    case K_VMATH_FRACTION: vector = a - svm_floor3(a); break;
    case K_VMATH_ABSOLUTE: vector = svm_abs3(a); break;
    case K_VMATH_POWER:
        vector = make_float3(svm_safe_powf(a.x, b.x), svm_safe_powf(a.y, b.y), svm_safe_powf(a.z, b.z));
        break;
    case K_VMATH_SIGN:
        vector = make_float3(svm_compatible_signf(a.x), svm_compatible_signf(a.y), svm_compatible_signf(a.z));
        break;
    case K_VMATH_MINIMUM: vector = svm_min3(a, b); break;
    case K_VMATH_MAXIMUM: vector = svm_max3(a, b); break;
    case K_VMATH_SINE: vector = make_float3(sin(a.x), sin(a.y), sin(a.z)); break;
    case K_VMATH_COSINE: vector = make_float3(cos(a.x), cos(a.y), cos(a.z)); break;
    case K_VMATH_TANGENT: vector = make_float3(tan(a.x), tan(a.y), tan(a.z)); break;
    default: break;
    }
}

// ------------------------------------------------------------ colour

K_INLINE float3 svm_rgb_to_hsv(float3 rgb)
{
    float cmax = max(rgb.x, max(rgb.y, rgb.z));
    float cmin = min(rgb.x, min(rgb.y, rgb.z));
    float cdelta = cmax - cmin;
    float v = cmax, s = 0.0f, h = 0.0f;
    if (cmax != 0.0f)
        s = cdelta / cmax;
    if (s != 0.0f) {
        float3 c = (svm_f3(cmax) - rgb) / cdelta;
        if (rgb.x == cmax)
            h = c.z - c.y;
        else if (rgb.y == cmax)
            h = 2.0f + c.x - c.z;
        else
            h = 4.0f + c.y - c.x;
        h /= 6.0f;
        if (h < 0.0f)
            h += 1.0f;
    }
    return make_float3(h, s, v);
}

K_INLINE float3 svm_hsv_to_rgb(float3 hsv)
{
    float h = hsv.x, s = hsv.y, v = hsv.z;
    if (s == 0.0f)
        return make_float3(v, v, v);
    if (h == 1.0f)
        h = 0.0f;
    h *= 6.0f;
    float i = floor(h);
    float f = h - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - s * f);
    float t = v * (1.0f - s * (1.0f - f));
    if (i == 0.0f)
        return make_float3(v, t, p);
    if (i == 1.0f)
        return make_float3(q, v, p);
    if (i == 2.0f)
        return make_float3(p, v, t);
    if (i == 3.0f)
        return make_float3(p, q, v);
    if (i == 4.0f)
        return make_float3(t, p, v);
    return make_float3(v, p, q);
}

K_INLINE float3 svm_rgb_to_hsl(float3 rgb)
{
    float cmax = max(rgb.x, max(rgb.y, rgb.z));
    float cmin = min(rgb.x, min(rgb.y, rgb.z));
    float l = min(1.0f, (cmax + cmin) / 2.0f);
    float h = 0.0f, s = 0.0f;
    if (cmax != cmin) {
        float cdelta = cmax - cmin;
        s = l > 0.5f ? cdelta / (2.0f - cmax - cmin) : cdelta / (cmax + cmin);
        if (cmax == rgb.x)
            h = (rgb.y - rgb.z) / cdelta + (rgb.y < rgb.z ? 6.0f : 0.0f);
        else if (cmax == rgb.y)
            h = (rgb.z - rgb.x) / cdelta + 2.0f;
        else
            h = (rgb.x - rgb.y) / cdelta + 4.0f;
    }
    h /= 6.0f;
    return make_float3(h, s, l);
}

K_INLINE float3 svm_hsl_to_rgb(float3 hsl)
{
    float h = hsl.x, s = hsl.y, l = hsl.z;
    float nr = min(max(fabs(h * 6.0f - 3.0f) - 1.0f, 0.0f), 1.0f);
    float ng = min(max(2.0f - fabs(h * 6.0f - 2.0f), 0.0f), 1.0f);
    float nb = min(max(2.0f - fabs(h * 6.0f - 4.0f), 0.0f), 1.0f);
    float chroma = (1.0f - fabs(2.0f * l - 1.0f)) * s;
    return make_float3((nr - 0.5f) * chroma + l, (ng - 0.5f) * chroma + l, (nb - 0.5f) * chroma + l);
}

K_INLINE float3 svm_combine_color(uint mode, float3 c)
{
    return mode == K_COLOR_HSV ? svm_hsv_to_rgb(c) : mode == K_COLOR_HSL ? svm_hsl_to_rgb(c) : c;
}

K_INLINE float3 svm_separate_color(uint mode, float3 c)
{
    return mode == K_COLOR_HSV ? svm_rgb_to_hsv(c) : mode == K_COLOR_HSL ? svm_rgb_to_hsl(c) : c;
}

// One channel of Overlay, Dodge and Burn (Cycles applies them per channel).
K_INLINE float svm_overlay1(float t, float a, float b)
{
    float tm = 1.0f - t;
    return a < 0.5f ? a * (tm + 2.0f * t * b) : 1.0f - (tm + 2.0f * t * (1.0f - b)) * (1.0f - a);
}

K_INLINE float svm_dodge1(float t, float a, float b)
{
    if (a == 0.0f)
        return a;
    float tmp = 1.0f - t * b;
    if (tmp <= 0.0f)
        return 1.0f;
    tmp = a / tmp;
    return tmp > 1.0f ? 1.0f : tmp;
}

K_INLINE float svm_burn1(float t, float a, float b)
{
    float tmp = (1.0f - t) + t * b;
    if (tmp <= 0.0f)
        return 0.0f;
    tmp = 1.0f - (1.0f - a) / tmp;
    return tmp < 0.0f ? 0.0f : tmp > 1.0f ? 1.0f : tmp;
}

K_INLINE float svm_div1(float t, float a, float b) { return b != 0.0f ? (1.0f - t) * a + t * a / b : a; }

K_INLINE float3 svm_mix(uint type, float t, float3 c1, float3 c2)
{
    float tm = 1.0f - t;
    float3 one = svm_f3(1.0f);
    switch (type) {
    case K_MIX_BLEND: return svm_interp3(c1, c2, t);
    case K_MIX_ADD: return svm_interp3(c1, c1 + c2, t);
    case K_MIX_MUL: return svm_interp3(c1, c1 * c2, t);
    case K_MIX_SCREEN: return one - (svm_f3(tm) + (one - c2) * t) * (one - c1);
    case K_MIX_OVERLAY:
        return make_float3(svm_overlay1(t, c1.x, c2.x), svm_overlay1(t, c1.y, c2.y), svm_overlay1(t, c1.z, c2.z));
    case K_MIX_SUB: return svm_interp3(c1, c1 - c2, t);
    case K_MIX_DIV: return make_float3(svm_div1(t, c1.x, c2.x), svm_div1(t, c1.y, c2.y), svm_div1(t, c1.z, c2.z));
    case K_MIX_DIFF: return svm_interp3(c1, svm_abs3(c1 - c2), t);
    case K_MIX_EXCLUSION: return svm_max3(svm_interp3(c1, c1 + c2 - c1 * c2 * 2.0f, t), svm_f3(0.0f));
    case K_MIX_DARK: return svm_interp3(c1, svm_min3(c1, c2), t);
    case K_MIX_LIGHT: return svm_interp3(c1, svm_max3(c1, c2), t);
    case K_MIX_DODGE: return make_float3(svm_dodge1(t, c1.x, c2.x), svm_dodge1(t, c1.y, c2.y), svm_dodge1(t, c1.z, c2.z));
    case K_MIX_BURN: return make_float3(svm_burn1(t, c1.x, c2.x), svm_burn1(t, c1.y, c2.y), svm_burn1(t, c1.z, c2.z));
    case K_MIX_HUE: {
        float3 hsv2 = svm_rgb_to_hsv(c2);
        if (hsv2.y == 0.0f)
            return c1;
        float3 hsv = svm_rgb_to_hsv(c1);
        hsv.x = hsv2.x;
        return svm_interp3(c1, svm_hsv_to_rgb(hsv), t);
    }
    case K_MIX_SAT: {
        float3 hsv = svm_rgb_to_hsv(c1);
        if (hsv.y == 0.0f)
            return c1;
        float3 hsv2 = svm_rgb_to_hsv(c2);
        hsv.y = tm * hsv.y + t * hsv2.y;
        return svm_hsv_to_rgb(hsv);
    }
    case K_MIX_VAL: {
        float3 hsv = svm_rgb_to_hsv(c1);
        float3 hsv2 = svm_rgb_to_hsv(c2);
        hsv.z = tm * hsv.z + t * hsv2.z;
        return svm_hsv_to_rgb(hsv);
    }
    case K_MIX_COL: {
        float3 hsv2 = svm_rgb_to_hsv(c2);
        if (hsv2.y == 0.0f)
            return c1;
        float3 hsv = svm_rgb_to_hsv(c1);
        hsv.x = hsv2.x;
        hsv.y = hsv2.y;
        return svm_interp3(c1, svm_hsv_to_rgb(hsv), t);
    }
    case K_MIX_SOFT: {
        float3 scr = one - (one - c2) * (one - c1);
        return c1 * tm + ((one - c1) * c2 * c1 + c1 * scr) * t;
    }
    case K_MIX_LINEAR: return c1 + (c2 * 2.0f - one) * t;
    default: return svm_f3(0.0f);
    }
}

// ------------------------------------------------------------ map range

K_INLINE float svm_smoothstep(float edge0, float edge1, float x)
{
    if (x < edge0)
        return 0.0f;
    if (x >= edge1)
        return 1.0f;
    float t = (x - edge0) / (edge1 - edge0);
    return (3.0f - 2.0f * t) * (t * t);
}

K_INLINE float svm_smootherstep(float edge0, float edge1, float x)
{
    x = min(max(svm_safe_divide(x - edge0, edge1 - edge0), 0.0f), 1.0f);
    return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

// Float Map Range; `clamp` is Blender's Clamp option (Cycles adds a Clamp
// node after linear and stepped ranges).
K_INLINE float svm_map_range(uint type, bool clamp_result, float value, float from_min, float from_max,
                             float to_min, float to_max, float steps)
{
    if (from_max == from_min)
        return 0.0f;
    float factor = value;
    switch (type) {
    case K_MAP_RANGE_STEPPED:
        factor = (value - from_min) / (from_max - from_min);
        factor = steps > 0.0f ? floor(factor * (steps + 1.0f)) / steps : 0.0f;
        break;
    case K_MAP_RANGE_SMOOTHSTEP:
        factor = from_min > from_max ? 1.0f - svm_smoothstep(from_max, from_min, factor)
                                     : svm_smoothstep(from_min, from_max, factor);
        break;
    case K_MAP_RANGE_SMOOTHERSTEP:
        factor = from_min > from_max ? 1.0f - svm_smootherstep(from_max, from_min, factor)
                                     : svm_smootherstep(from_min, from_max, factor);
        break;
    default:
        factor = (value - from_min) / (from_max - from_min);
        break;
    }
    float r = to_min + factor * (to_max - to_min);
    if (clamp_result && (type == K_MAP_RANGE_LINEAR || type == K_MAP_RANGE_STEPPED))
        r = to_min > to_max ? min(max(r, to_max), to_min) : min(max(r, to_min), to_max);
    return r;
}

K_INLINE float svm_stepped1(float f, float steps) { return steps > 0.0f ? floor(f * (steps + 1.0f)) / steps : 0.0f; }

K_INLINE float svm_clamp_range1(float r, float a, float b) { return a > b ? min(max(r, b), a) : min(max(r, a), b); }

K_INLINE float3 svm_map_range_vector(uint type, bool use_clamp, float3 value, float3 from_min, float3 from_max,
                                     float3 to_min, float3 to_max, float3 steps)
{
    float3 factor = svm_safe_divide3(value - from_min, from_max - from_min);
    switch (type) {
    case K_MAP_RANGE_STEPPED:
        factor = make_float3(svm_stepped1(factor.x, steps.x), svm_stepped1(factor.y, steps.y),
                             svm_stepped1(factor.z, steps.z));
        break;
    case K_MAP_RANGE_SMOOTHSTEP:
        factor = svm_saturate3(factor);
        factor = (svm_f3(3.0f) - factor * 2.0f) * (factor * factor);
        use_clamp = false;
        break;
    case K_MAP_RANGE_SMOOTHERSTEP:
        factor = svm_saturate3(factor);
        factor = factor * factor * factor * (factor * (factor * 6.0f - svm_f3(15.0f)) + svm_f3(10.0f));
        use_clamp = false;
        break;
    default: break;
    }
    float3 r = to_min + factor * (to_max - to_min);
    if (use_clamp)
        r = make_float3(svm_clamp_range1(r.x, to_min.x, to_max.x), svm_clamp_range1(r.y, to_min.y, to_max.y),
                        svm_clamp_range1(r.z, to_min.z, to_max.z));
    return r;
}

// ------------------------------------------------------------ mapping

// Cycles' euler_to_transform, applied as transform_direction (rows) or its
// transpose.
K_INLINE float3 svm_euler_rotate(float3 e, float3 v, bool transposed)
{
    float cx = cos(e.x), cy = cos(e.y), cz = cos(e.z);
    float sx = sin(e.x), sy = sin(e.y), sz = sin(e.z);
    // Rows of the matrix.
    float3 r0 = make_float3(cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz);
    float3 r1 = make_float3(cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz);
    float3 r2 = make_float3(-sy, cy * sx, cy * cx);
    if (!transposed)
        return make_float3(dot(r0, v), dot(r1, v), dot(r2, v));
    return r0 * v.x + r1 * v.y + r2 * v.z;
}

K_INLINE float3 svm_mapping(uint type, float3 v, float3 location, float3 rotation, float3 scale)
{
    switch (type) {
    case K_MAPPING_POINT: return svm_euler_rotate(rotation, v * scale, false) + location;
    case K_MAPPING_TEXTURE: return svm_safe_divide3(svm_euler_rotate(rotation, v - location, true), scale);
    case K_MAPPING_VECTOR: return svm_euler_rotate(rotation, v * scale, false);
    case K_MAPPING_NORMAL: return svm_safe_normalize(svm_euler_rotate(rotation, svm_safe_divide3(v, scale), false));
    default: return svm_f3(0.0f);
    }
}

// Rec.709 luminance (Cycles' linear_rgb_to_gray for a Rec.709 scene).
K_INLINE float svm_gray(float3 c) { return 0.2126729f * c.x + 0.7151522f * c.y + 0.0721750f * c.z; }

// ---- Integer and Boolean Math (Cycles' kernel/svm/integer_math.h, boolean_math.h).
// Sums and products wrap, as Cycles' int arithmetic does in practice.

K_INLINE int svm_iabs(int a) { return a < 0 ? int(0u - uint(a)) : a; }
K_INLINE int svm_iadd(int a, int b) { return int(uint(a) + uint(b)); }
K_INLINE int svm_imul(int a, int b) { return int(uint(a) * uint(b)); }

K_INLINE int svm_integer_math_divide_floor(int a, int b)
{
    int d = a / b;
    int r = a % b;
    return (r != 0) ? (d - int((a < 0) != (b < 0))) : d;
}

K_INLINE int svm_integer_math_gcd(int a, int b)
{
    a = svm_iabs(a);
    b = svm_iabs(b);
    while (b != 0) {
        int t = b;
        b = a % b;
        a = t;
    }
    return a;
}

K_INLINE int svm_integer_math_power(int base, int exponent)
{
    if (exponent < 0) {
        if (base == 1 || base == -1)
            return (base < 0 && (exponent & 1) != 0) ? -1 : 1;
        return 0;
    }
    int result = 1;
    while (exponent != 0) {
        if ((exponent & 1) != 0)
            result = svm_imul(result, base);
        exponent >>= 1;
        base = svm_imul(base, base);
    }
    return result;
}

K_INLINE int svm_integer_math(uint type, int a, int b, int c)
{
    switch (type) {
    case K_IMATH_ADD: return svm_iadd(a, b);
    case K_IMATH_SUBTRACT: return int(uint(a) - uint(b));
    case K_IMATH_MULTIPLY: return svm_imul(a, b);
    case K_IMATH_DIVIDE: return (b != 0) ? (a / b) : 0;
    case K_IMATH_MULTIPLY_ADD: return svm_iadd(svm_imul(a, b), c);
    case K_IMATH_POWER: return svm_integer_math_power(a, b);
    case K_IMATH_FLOORED_MODULO: return (b != 0) ? (((a % b) + b) % b) : 0;
    case K_IMATH_ABSOLUTE: return svm_iabs(a);
    case K_IMATH_MINIMUM: return a < b ? a : b;
    case K_IMATH_MAXIMUM: return a > b ? a : b;
    case K_IMATH_GCD: return svm_integer_math_gcd(a, b);
    case K_IMATH_LCM: {
        int gcd = svm_integer_math_gcd(a, b);
        return (gcd != 0) ? svm_iabs(svm_imul(a / gcd, b)) : 0;
    }
    case K_IMATH_NEGATE: return int(0u - uint(a));
    case K_IMATH_SIGN: return int(0 < a) - int(a < 0);
    case K_IMATH_DIVIDE_FLOOR: return (b != 0) ? svm_integer_math_divide_floor(a, b) : 0;
    case K_IMATH_DIVIDE_CEIL: return (b != 0) ? -svm_integer_math_divide_floor(a, -b) : 0;
    case K_IMATH_DIVIDE_ROUND: {
        int abs_b = svm_iabs(b);
        int sign_b = int(0 < b) - int(b < 0);
        if (a >= 0)
            return ((abs_b != 0) ? ((2 * a + abs_b) / (2 * abs_b)) : 0) * sign_b;
        return -((abs_b != 0) ? ((2 * -a + abs_b) / (2 * abs_b)) : 0) * sign_b;
    }
    case K_IMATH_MODULO: return (b != 0) ? (a % b) : 0;
    default: return 0;
    }
}

K_INLINE int svm_boolean_math(uint type, int a_int, int b_int)
{
    bool a = a_int > 0, b = b_int > 0, r = false;
    switch (type) {
    case K_BMATH_AND: r = a && b; break;
    case K_BMATH_OR: r = a || b; break;
    case K_BMATH_NOT: r = !a; break;
    case K_BMATH_NAND: r = !(a && b); break;
    case K_BMATH_NOR: r = !(a || b); break;
    case K_BMATH_XNOR: r = a == b; break;
    case K_BMATH_XOR: r = a != b; break;
    case K_BMATH_IMPLY: r = !a || b; break;
    case K_BMATH_NIMPLY: r = a && !b; break;
    default: break;
    }
    return r ? 1 : 0;
}

K_NAMESPACE_END

#endif
