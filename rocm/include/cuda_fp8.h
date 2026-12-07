// Minimal __nv_fp8_e4m3 (OCP E4M3FN: no infinities, 0x7f/0xff = NaN, conversions saturate).
#pragma once
#include <hip/hip_fp16.h>
#include <stdint.h>
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };

__host__ __device__ inline float carbon_e4m3_to_f32(uint8_t b) {
    const unsigned e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 0) v = (float)m * 0.001953125f;
    else if (e == 15 && m == 7) v = __builtin_nanf("");
    else v = __builtin_ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    return (b & 0x80) ? -v : v;
}
__host__ __device__ inline uint8_t carbon_f32_to_e4m3(float f) {
    union { float f; uint32_t u; } x; x.f = f;
    const uint8_t s = (x.u >> 24) & 0x80;
    x.u &= 0x7fffffff;
    if (x.u > 0x7f800000) return s | 0x7f;
    if (x.f >= 448.0f) return s | 0x7e;
    if (x.f < 0.015625f) return s | (uint8_t)(int)__builtin_rintf(x.f * 512.0f);  // subnormal (8 carries to normal)
    uint32_t r = (x.u >> 20) - ((127 - 7) << 3), rem = x.u & 0xfffff;
    if (rem > 0x80000 || (rem == 0x80000 && (r & 1))) ++r;
    return s | (uint8_t)(r > 0x7e ? 0x7e : r);
}
struct __nv_fp8_e4m3 {
    uint8_t __x;
    __nv_fp8_e4m3() = default;
    template <class T> __host__ __device__ explicit __nv_fp8_e4m3(T v) : __x(carbon_f32_to_e4m3((float)v)) {}
    __host__ __device__ operator float() const { return carbon_e4m3_to_f32(__x); }
    template <class T> __host__ __device__ __nv_fp8_e4m3& operator=(T v) { __x = carbon_f32_to_e4m3((float)v); return *this; }
    __nv_fp8_e4m3(const __nv_fp8_e4m3&) = default;
    __nv_fp8_e4m3& operator=(const __nv_fp8_e4m3&) = default;
};
__device__ inline __half __nv_cvt_fp8_to_halfraw(uint8_t x, __nv_fp8_interpretation_t) { return __float2half(carbon_e4m3_to_f32(x)); }
