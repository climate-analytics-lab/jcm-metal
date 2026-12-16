// Enough of the Metal Shading Language's standard library to compile this
// package's compute kernels as C++ and run them on a CPU. A kernel that uses
// something missing here fails to compile, with the name in the error; add it.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <memory>
#include <vector>
#include <ucontext.h>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;
typedef float half;  // no kernel stores a half; arithmetic only

struct uint2 { uint x, y; };
struct uint3 { uint x, y, z; };

template <class T> struct vec4 {
  T x, y, z, w;
  vec4() = default;
  vec4(T a) : x(a), y(a), z(a), w(a) {}
  vec4(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
  T &operator[](int i) { return (&x)[i]; }
  const T &operator[](int i) const { return (&x)[i]; }
};
#define JCM_VEC4_OP(op)                                                        \
  template <class T> inline vec4<T> operator op(vec4<T> a, vec4<T> b) {        \
    return {a.x op b.x, a.y op b.y, a.z op b.z, a.w op b.w}; }                 \
  template <class T> inline vec4<T> operator op(vec4<T> a, T b) { return a op vec4<T>(b); } \
  template <class T> inline vec4<T> operator op(T a, vec4<T> b) { return vec4<T>(a) op b; } \
  template <class T> inline vec4<T> &operator op##=(vec4<T> &a, vec4<T> b) { a = a op b; return a; }
JCM_VEC4_OP(+) JCM_VEC4_OP(-) JCM_VEC4_OP(*) JCM_VEC4_OP(/)
#undef JCM_VEC4_OP
typedef vec4<float> float4;
typedef vec4<float> packed_float4;

namespace jcm_emu {
// Defined in threadgroup.h.
void sync_point();
float simd_sum(float v);
}  // namespace jcm_emu

namespace metal {
#define JCM_F1(name, expr) inline float name(float x) { return expr; }
JCM_F1(sqrt, ::sqrtf(x)) JCM_F1(rsqrt, 1.0f / ::sqrtf(x)) JCM_F1(exp, ::expf(x))
JCM_F1(exp2, ::exp2f(x)) JCM_F1(exp10, ::powf(10.0f, x)) JCM_F1(log, ::logf(x))
JCM_F1(log2, ::log2f(x)) JCM_F1(log10, ::log10f(x)) JCM_F1(sin, ::sinf(x))
JCM_F1(cos, ::cosf(x)) JCM_F1(tan, ::tanf(x)) JCM_F1(asin, ::asinf(x))
JCM_F1(acos, ::acosf(x)) JCM_F1(atan, ::atanf(x)) JCM_F1(sinh, ::sinhf(x))
JCM_F1(cosh, ::coshf(x)) JCM_F1(tanh, ::tanhf(x)) JCM_F1(floor, ::floorf(x))
JCM_F1(ceil, ::ceilf(x)) JCM_F1(trunc, ::truncf(x)) JCM_F1(rint, ::rintf(x))
JCM_F1(round, ::roundf(x)) JCM_F1(fabs, ::fabsf(x)) JCM_F1(fract, x - ::floorf(x))
JCM_F1(sign, x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f))
JCM_F1(saturate, ::fminf(::fmaxf(x, 0.0f), 1.0f))
#undef JCM_F1
inline float pow(float a, float b) { return ::powf(a, b); }
inline float powr(float a, float b) { return ::powf(a, b); }
inline float atan2(float a, float b) { return ::atan2f(a, b); }
inline float fmod(float a, float b) { return ::fmodf(a, b); }
inline float copysign(float a, float b) { return ::copysignf(a, b); }
inline float fma(float a, float b, float c) { return ::fmaf(a, b, c); }
inline float step(float edge, float x) { return x < edge ? 0.0f : 1.0f; }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline bool isfinite(float x) { return std::isfinite(x); }
inline bool isnan(float x) { return std::isnan(x); }
inline float abs(float x) { return ::fabsf(x); }
inline int abs(int x) { return x < 0 ? -x : x; }
// The C++ ternary gives these the arithmetic promotion Metal's overloads do.
template <class A, class B> inline auto min(A a, B b) -> decltype(a + b) {
  typedef decltype(a + b) T; return T(b) < T(a) ? T(b) : T(a); }
template <class A, class B> inline auto max(A a, B b) -> decltype(a + b) {
  typedef decltype(a + b) T; return T(a) < T(b) ? T(b) : T(a); }
template <class A, class B, class C> inline auto clamp(A x, B lo, C hi) { return min(max(x, lo), hi); }
template <class T> inline T select(T a, T b, bool c) { return c ? b : a; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
template <class To, class From> inline To as_type(From f) {
  static_assert(sizeof(To) == sizeof(From)); To t; std::memcpy(&t, &f, sizeof t); return t; }
namespace precise { inline float divide(float a, float b) { return a / b; }
  using metal::sqrt; using metal::exp; using metal::log; using metal::pow; }
namespace fast { using metal::sqrt; using metal::exp; using metal::log; using metal::pow;
  inline float divide(float a, float b) { return a / b; } }
inline float simd_sum(float v) { return jcm_emu::simd_sum(v); }
enum class mem_flags { mem_none, mem_device, mem_threadgroup };
inline void threadgroup_barrier(mem_flags) { jcm_emu::sync_point(); }
}  // namespace metal

#define device
#define thread
#define constant const
// A threadgroup's fibers share one OS thread, so thread-local storage is
// exactly the memory they share.
#define threadgroup static thread_local
