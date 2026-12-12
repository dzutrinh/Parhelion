// Kernel compatibility layer.
//
// Every header in kernel/ compiles twice: as Metal Shading Language (K_MSL
// defined by cmake/embed_kernel.cmake) and as C++ for the CPU reference
// device. Kernel code stays inside what MSL allows: no recursion, no function
// pointers, no virtual calls, no globals other than #define constants.
//
// Rules for kernel code:
//   - build vectors with make_float2/3/4, never constructors;
//   - out-parameters are K_OUT(T), buffer pointers are `const K_GLOBAL T*`;
//   - never call two rng_next() in one expression: argument evaluation order
//     differs between compilers and the CPU and GPU images would diverge;
//   - use the k* math helpers below where MSL and C++ spell things
//     differently (clamp, bit casts).

#ifndef PARHELION_KERNEL_COMPAT_H
#define PARHELION_KERNEL_COMPAT_H

#ifdef K_MSL

#define K_NAMESPACE_BEGIN
#define K_NAMESPACE_END
#define K_INLINE static inline
// A real call: for code that must not be copied into every caller (Metal
// inlines everything it can, and each copy of the node interpreter adds
// minutes to the generic pipeline's compile).
#define K_NOINLINE __attribute__((noinline)) static
#define K_GLOBAL device
#define K_OUT(T) thread T&
#define K_THREAD_REF(T) thread const T&
#define K_THREAD thread
#define make_float2(x, y) float2(x, y)
#define make_float3(x, y, z) float3(x, y, z)
#define make_float4(x, y, z, w) float4(x, y, z, w)
#define K_FLOAT_AS_INT(x) as_type<int>(x)
#define K_INT_AS_FLOAT(x) as_type<float>(x)

#else // C++

#include <simd/simd.h>
#include <algorithm>
#include <bit>
#include <cmath>

#define K_NAMESPACE_BEGIN namespace parhelion { namespace kernel {
#define K_NAMESPACE_END }}
#define K_INLINE inline
#define K_NOINLINE inline
#define K_GLOBAL
#define K_OUT(T) T&
#define K_THREAD_REF(T) const T&
#define K_THREAD
#define K_FLOAT_AS_INT(x) std::bit_cast<int>(float(x))
#define K_INT_AS_FLOAT(x) std::bit_cast<float>(int(x))

K_NAMESPACE_BEGIN

using uint = unsigned int;

// simd vectors match MSL in size and alignment (float3 is 16 bytes in both),
// so structs in types.h have one layout on the host and in the shader.
using simd::float2;
using simd::float3;
using simd::float4;
using simd::uint4;
using simd::dot;
using simd::cross;
using simd::normalize;
using simd::length;

using std::sqrt;
using std::sin;
using std::cos;
using std::atan2;
using std::asin;
using std::acos;
using std::floor;
using std::fabs;
using std::min;
using std::max;
using std::pow;
using std::exp;
using std::log;
using std::tan;
using std::isfinite;
using std::log2;
using std::sinh;
using std::cosh;
using std::tanh;
using std::atan;
using std::ceil;
using std::fmod;
using std::trunc;

inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float3 make_float3(float x, float y, float z) { return float3{x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

K_NAMESPACE_END

#endif // K_MSL

K_NAMESPACE_BEGIN

// Fully unroll the next loop (constant trip count).
#define K_UNROLL _Pragma("unroll")

#define K_PI 3.14159265358979f
#define K_INV_PI 0.318309886183791f
#define K_2PI 6.28318530717959f

K_INLINE float kclamp(float x, float lo, float hi) { return min(max(x, lo), hi); }
K_INLINE int kclampi(int x, int lo, int hi) { return min(max(x, lo), hi); }

// Rec.709 luminance. Used for light power on the host and in the kernel;
// both must use this one function so light pdfs agree.
K_INLINE float luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

K_INLINE float max3(float3 c) { return max(c.x, max(c.y, c.z)); }
K_INLINE float3 abs3(float3 c) { return make_float3(fabs(c.x), fabs(c.y), fabs(c.z)); }

K_NAMESPACE_END

#endif
