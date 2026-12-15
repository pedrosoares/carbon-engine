// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// CUDA C++ spellings HIP does not have, for AMD builds of the .cu kernels. Prepended to every
// source by our nvrtc (carbon's kernels) and nvcc (candle's kernels).
#pragma once
#define CARBON_HIP 1
#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// 16-bit float forms the HIP headers lack (candle's kernels use them)
template <class T, class F> __device__ __forceinline__ T carbon_atomic_add16(T* p, F add) {
    unsigned* w = (unsigned*)((size_t)p & ~(size_t)3);
    const int sh = ((size_t)p & 2) ? 16 : 0;
    unsigned old = *w, seen;
    T v;
    do {
        seen = old;
        unsigned short b = (unsigned short)(old >> sh);
        __builtin_memcpy(&v, &b, 2);
        T n = add(v);
        __builtin_memcpy(&b, &n, 2);
        old = atomicCAS(w, seen, (seen & ~(0xffffu << sh)) | ((unsigned)b << sh));
    } while (old != seen);
    return v;
}
__device__ __forceinline__ __half atomicAdd(__half* p, __half x) {
    return carbon_atomic_add16(p, [=](__half v) { return __float2half(__half2float(v) + __half2float(x)); });
}
__device__ __forceinline__ __hip_bfloat16 atomicAdd(__hip_bfloat16* p, __hip_bfloat16 x) {
    return carbon_atomic_add16(p, [=](__hip_bfloat16 v) { return __float2bfloat16(__bfloat162float(v) + __bfloat162float(x)); });
}
__device__ __forceinline__ __hip_bfloat16 __hmax_nan(__hip_bfloat16 a, __hip_bfloat16 b) {
    return __hisnan(a) ? a : (__hisnan(b) ? b : __hmax(a, b));
}
__device__ __forceinline__ __hip_bfloat16 __hmin_nan(__hip_bfloat16 a, __hip_bfloat16 b) {
    return __hisnan(a) ? a : (__hisnan(b) ? b : __hmin(a, b));
}
#endif

// Lane exchanges by a power of two: one register-to-register instruction on RDNA2 and later (DPP
// row_xmask, permlanex16), where HIP's __shfl_xor goes through shared memory's queue.
__device__ __forceinline__ unsigned carbon_xor_lanes(unsigned v, int off) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__) || defined(__GFX11__) || defined(__GFX12__)
    switch (off) {
    case 1: return __builtin_amdgcn_update_dpp(v, v, 0x161, 0xf, 0xf, true);
    case 2: return __builtin_amdgcn_update_dpp(v, v, 0x162, 0xf, 0xf, true);
    case 4: return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xf, 0xf, true);
    case 8: return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xf, 0xf, true);
    case 16: return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, false);
    default: break;
    }
#endif
    return __shfl_xor(v, off);
}
template <class T> __device__ __forceinline__ T carbon_shfl_xor(T v, int off) {
    if constexpr (sizeof(T) == 2) {
        // half / bf16 (candle's reductions): the 16 bits in one word
        unsigned short h;
        __builtin_memcpy(&h, &v, 2);
        h = (unsigned short)carbon_xor_lanes((unsigned)h, off);
        __builtin_memcpy(&v, &h, 2);
        return v;
    } else {
        static_assert(sizeof(T) % 4 == 0, "whole words");
        unsigned w[sizeof(T) / 4];
        __builtin_memcpy(w, &v, sizeof(T));
        for (unsigned i = 0; i < sizeof(T) / 4; ++i) w[i] = carbon_xor_lanes(w[i], off);
        __builtin_memcpy(&v, w, sizeof(T));
        return v;
    }
}
// with a segment width (candle passes 32): an xor offset below the width stays in its segment
template <class T> __device__ __forceinline__ T carbon_shfl_xor(T v, int off, int /*width*/) {
    return carbon_shfl_xor(v, off);
}

// Every warp operation in these kernels covers the whole 32-lane warp, so the masks CUDA wants
// are dropped (HIP's _sync forms only take 64-bit masks and check them at run time).
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) carbon_shfl_xor(__VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __ballot_sync(mask, p) ((unsigned)__ballot(p))
#define __match_any_sync(mask, v) ((unsigned)__match_any(v))
#define __any_sync(mask, p) __any(p)
#define __all_sync(mask, p) __all(p)

// CUDA's L2-only load, which the decode kernels use to read what other blocks of the same launch
// wrote (HIP has it only for half types): device-coherent loads word by word, skipping the
// non-coherent per-CU cache. The non-template half overloads still win for half types.
template <class T> __device__ __forceinline__ T __ldcg(const T* p) {
    static_assert(sizeof(T) % 4 == 0, "whole words");
    unsigned w[sizeof(T) / 4];
    const unsigned* s = (const unsigned*)p;
    for (unsigned i = 0; i < sizeof(T) / 4; ++i) w[i] = __hip_atomic_load(s + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    T v;
    __builtin_memcpy(&v, w, sizeof(T));
    return v;
}
// a short pause in a spin wait
__device__ __forceinline__ void __nanosleep(unsigned) { __builtin_amdgcn_s_sleep(1); }

// 4 x 8-bit dot products: RDNA2 has signed x signed in hardware; mixed signs go through an
// offset (w_u8 = (w ^ 0x80)_s8 + 128)
__device__ __forceinline__ int carbon_sdot4(int a, int b, int acc) {
#if __has_builtin(__builtin_amdgcn_sdot4) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__))
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    for (int i = 0; i < 32; i += 8) acc += (int)(signed char)(a >> i) * (int)(signed char)(b >> i);
    return acc;
#endif
}
__device__ __forceinline__ int carbon_usdot4(unsigned w, int x, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(false, (int)w, true, x, acc, false);
#else
    acc = carbon_sdot4((int)(w ^ 0x80808080u), x, acc);
    return acc + 128 * carbon_sdot4(0x01010101, x, 0);
#endif
}
