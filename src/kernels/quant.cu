// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// carbon-engine quantized-weight kernels, compiled at runtime with NVRTC.
// No CUDA headers: bf16 / f16 are handled as raw 16-bit patterns so the same source builds
// for every architecture (compiled to compute_70 PTX, JIT-compiled by the driver).

typedef unsigned char u8;

// Programmatic dependent launch (sm_90+, kernels/pdl.rs): a kernel the host launches with the PDL
// attribute may start while the previous one is still running. PDL_ENTRY lets the next kernel
// launch, then waits until the previous kernel has finished and its writes are visible:
// everything after it (reads of activations, every write) is ordered as without PDL. Before it
// a kernel may only read immutable data (weights; pdl_prefetch starts them into L2).
// PDL_ENTRY_LATE waits first and lets the next kernel launch only then, so that kernel may also
// read, before its own wait, what the kernels before this one wrote. Without CARBON_PDL both are
// empty.
#if defined(CARBON_PDL) && !defined(CARBON_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_ON 1
#define PDL_ENTRY()                                                     \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#define PDL_ENTRY_LATE()                                                \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
// PDL_ENTRY in two halves, for a kernel that reads state no kernel of this step writes before
// its wait (PDL_TRIGGER at the top, PDL_WAIT before the first read of a previous kernel's output)
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define PDL_TRIGGER() \
    do {              \
    } while (0)
#define PDL_WAIT() \
    do {           \
    } while (0)
#define PDL_ENTRY() \
    do {            \
    } while (0)
#define PDL_ENTRY_LATE() PDL_ENTRY()
#endif

// One thread: start reading bytes [p, p + n) into L2 (the whole 16-byte units inside it).
__device__ __forceinline__ void pdl_prefetch(const void* p, long n) {
#if defined(PDL_ON) && !defined(CARBON_PDL_NOPF)
    unsigned long long a = ((unsigned long long)p + 15) & ~15ull, e = ((unsigned long long)p + n) & ~15ull;
    for (; a < e; a += 65536) {
        const unsigned sz = (unsigned)(e - a < 65536 ? e - a : 65536);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(sz) : "memory");
    }
#else
    (void)p;
    (void)n;
#endif
}
typedef unsigned short u16;

__device__ __forceinline__ float e4m3_to_f32(u8 b) {
    unsigned sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 0x7;
    float v;
    if (exp == 0) {
        v = (float)man * 0.001953125f;  // man/8 * 2^-6
    } else if (exp == 0xF && man == 0x7) {
        v = __int_as_float(0x7fc00000);  // NaN
    } else {
        v = (1.0f + (float)man * 0.125f) * __int_as_float((int)(exp + 120) << 23);  // 2^(exp-7)
    }
    return sign ? -v : v;
}

__device__ __constant__ float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float bf16_to_f32(u16 h) { return __int_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ u16 f32_to_bf16(float f) {
    unsigned u = __float_as_int(f);
    if ((u & 0x7fffffff) > 0x7f800000) return (u16)((u >> 16) | 0x40);  // quiet NaN
    u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
    return (u16)(u >> 16);
}
#if defined(CARBON_HIP)
__device__ __forceinline__ float f16_to_f32(u16 h) { union { u16 h; _Float16 f; } x; x.h = h; return (float)x.f; }
__device__ __forceinline__ u16 f32_to_f16(float f) { union { u16 h; _Float16 f; } x; x.f = (_Float16)f; return x.h; }
#elif !defined(CARBON_HOST_TEST)
__device__ __forceinline__ float f16_to_f32(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ u16 f32_to_f16(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}
#else
// host emulation (scripts/test_cuda_kernels_host.sh)
__device__ __forceinline__ float f16_to_f32(u16 h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
__device__ __forceinline__ u16 f32_to_f16(float f) { _Float16 x = (_Float16)f; u16 h; memcpy(&h, &x, 2); return h; }
#endif

// element loaders / storers per activation dtype
struct F32 { typedef float T;
    __device__ static float load(const float* p, long i) { return p[i]; }
    __device__ static void store(float* p, long i, float v) { p[i] = v; }
    __device__ static float round(float v) { return v; } };
struct BF16 { typedef u16 T;
    __device__ static float load(const u16* p, long i) { return bf16_to_f32(p[i]); }
    __device__ static void store(u16* p, long i, float v) { p[i] = f32_to_bf16(v); }
    __device__ static float round(float v) { return bf16_to_f32(f32_to_bf16(v)); } };
struct F16 { typedef u16 T;
    __device__ static float load(const u16* p, long i) { return f16_to_f32(p[i]); }
    __device__ static void store(u16* p, long i, float v) { p[i] = f32_to_f16(v); }
    __device__ static float round(float v) { return f16_to_f32(f32_to_f16(v)); } };

// ---- NVFP4: codes [n, k/2] (low nibble first), e4m3 scales [n, k/16], global multiplier ----

template <class D>
__device__ void nvfp4_dequant(const u8* packed, const u8* scales, float global, typename D::T* out,
                              int n, int k) {
    long half = k / 2;
    long total = (long)n * half;
    for (long b = (long)blockIdx.x * blockDim.x + threadIdx.x; b < total; b += (long)gridDim.x * blockDim.x) {
        long row = b / half, c = b % half;
        float s = e4m3_to_f32(scales[row * (k / 16) + c / 8]);
        u8 code = packed[b];
        D::store(out, row * k + 2 * c, E2M1[code & 15] * s * global);
        D::store(out, row * k + 2 * c + 1, E2M1[code >> 4] * s * global);
    }
}

// y[t, r] = sum_k x[t, k] * W[r, k]; one warp per output row, up to 8 rows of x.
template <class D>
__device__ void nvfp4_gemv(const u8* packed, const u8* scales, float global, const typename D::T* x,
                           typename D::T* y, int n, int k, int t) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    long row = (long)blockIdx.x * (blockDim.x / 32) + warp;
    if (row >= n) return;
    int half = k / 2, nb = k / 16;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // each lane takes whole 16-element blocks (8 bytes) so one scale serves the inner loop
    for (int blk = lane; blk < nb; blk += 32) {
        float s = e4m3_to_f32(scales[row * nb + blk]);
        const u8* codes = packed + row * half + blk * 8;
        for (int j = 0; j < 8; ++j) {
            u8 code = codes[j];
            float lo = E2M1[code & 15], hi = E2M1[code >> 4];
            int col = blk * 16 + 2 * j;
            for (int ti = 0; ti < t; ++ti) {
                acc[ti] += s * (lo * D::load(x, (long)ti * k + col) + hi * D::load(x, (long)ti * k + col + 1));
            }
        }
    }
    for (int ti = 0; ti < t; ++ti) {
        float v = acc[ti];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) D::store(y, (long)ti * n + row, v * global);
    }
}

// ---- FP8 e4m3: weights [n, k], f32 scales [sr, sc] over (b0 x b1) blocks (1x1 = per-tensor) ----

template <class D>
__device__ void fp8_dequant(const u8* w, const float* scale, typename D::T* out, int n, int k, int sc, int b0,
                            int b1) {
    long total = (long)n * k;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        long r = i / k, c = i % k;
        D::store(out, i, e4m3_to_f32(w[i]) * scale[(r / b0) * sc + c / b1]);
    }
}

template <class D>
__device__ void fp8_gemv(const u8* w, const float* scale, const typename D::T* x, typename D::T* y, int n, int k,
                         int t, int sc, int b0, int b1) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    long row = (long)blockIdx.x * (blockDim.x / 32) + warp;
    if (row >= n) return;
    const float* srow = scale + (row / b0) * sc;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = lane; c < k; c += 32) {
        float wv = e4m3_to_f32(w[row * k + c]) * srow[c / b1];
        for (int ti = 0; ti < t; ++ti) acc[ti] += wv * D::load(x, (long)ti * k + c);
    }
    for (int ti = 0; ti < t; ++ti) {
        float v = acc[ti];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) D::store(y, (long)ti * n + row, v);
    }
}

// ---- GGUF K-quants: rows of 256-weight super-blocks, kind 0 = Q4_K (144 bytes), 1 = Q6_K (224:
// the file's 210-byte block padded so both kinds are read as aligned 32-bit words) ----
//
// Q4_K block: f16 d, f16 dmin, 12 bytes of 6-bit (scale, min) per 32-weight sub-block, 128 code
// bytes; sub-blocks 2p / 2p+1 are the low / high nibbles of bytes [32p, 32p+32):
//   w = d * scale * code - dmin * min
// Q6_K block: ql[128], qh[64], i8 scales[16] (per 16 weights), f16 d; codes are 6 bits, biased 32:
//   w = d * scale * (code - 32)

#define Q4K_BLOCK 144
#define Q6K_BLOCK 224
// Q5_K (kind 2): Q4_K's d, dmin and scales, then qh[32] (bit 2p / 2p+1 of byte l is the fifth
// bit of code l of sub-block 2p / 2p+1), then the 128 low-nibble bytes:
//   w = d * scale * (nibble | fifth bit << 4) - dmin * min
#define Q5K_BLOCK 176
// Q8 (kind 3): GGUF Q8_0 repacked per 256 weights as 8 f16 scales (one per 32) then 256 i8
// codes, 272 bytes, so the codes are aligned words.
#define Q8B_BLOCK 272
#define KQ_BLOCK(kind)                                                                                     \
    ((kind) == 1 ? Q6K_BLOCK : (kind) == 2 ? Q5K_BLOCK : (kind) == 3 ? Q8B_BLOCK : (kind) == 4 ? IQ4XS_BLOCK \
     : (kind) == 5 ? IQ3XXS_BLOCK : (kind) == 6 ? IQ3S_BLOCK : Q4K_BLOCK)
#define KQ_QS(kind) ((kind) == 2 ? 48 : 16)

__device__ __forceinline__ float kq_half(const u8* p) { return f16_to_f32((u16)(p[0] | (p[1] << 8))); }

// ---- Code book formats: kind 4 = IQ4_XS (136 bytes), 5 = IQ3_XXS (100), 6 = IQ3_S (112) ----
//
// w = scale of the 32-weight sub-block * signed 8-bit code. Blocks start with f16 d; the IQ3
// blocks are the file's with 2 bytes of padding after it, so everything is read as words.
//   IQ4_XS   u16 high scale bits, 4 bytes of low scale nibbles, then per sub-block 16 bytes whose
//            low / high nibbles index the code book for weights 0..16 / 16..32
//   IQ3_XXS  64 grid indices (4 weights each), then per sub-block 4 x 7 signs and a 4-bit scale
//            (the eighth sign of 8 weights makes the number of negative ones even)
//   IQ3_S    64 low index bytes, 8 bytes of ninth bits, 32 bytes of signs, 4 of scale nibbles
#define IQ4XS_BLOCK 136
#define IQ3XXS_BLOCK 100
#define IQ3S_BLOCK 112

// llama.cpp's grids: four magnitudes per entry. Global memory: __constant__ reads serialise
// when the lanes' indices differ.
__device__ const unsigned IQ3XXS_GRID[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414, 0x04041c0c, 0x04042414,
    0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14, 0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14,
    0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404, 0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c,
    0x04141c1c, 0x04141c3e, 0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c, 0x042c043e, 0x042c1c14,
    0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34, 0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c,
    0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c, 0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404,
    0x0c0c0414, 0x0c0c0c0c, 0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c, 0x0c24042c, 0x0c242c04,
    0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414, 0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c,
    0x14040c1c, 0x14041404, 0x14041414, 0x14041434, 0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04,
    0x140c0c14, 0x140c140c, 0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24, 0x141c3e04, 0x141c3e24,
    0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24, 0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c,
    0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c, 0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414,
    0x1c0c1404, 0x1c0c1c0c, 0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414, 0x1c2c2c2c, 0x1c340c24,
    0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e, 0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e,
    0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404, 0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c,
    0x24243424, 0x242c142c, 0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14, 0x2c1c0414, 0x2c1c2c1c,
    0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c, 0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424,
    0x34042424, 0x34042434, 0x34043424, 0x340c140c, 0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424,
    0x342c042c, 0x342c2c14, 0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c, 0x3e1c1c1c, 0x3e1c3404,
    0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};
__device__ const unsigned IQ3S_GRID[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305, 0x01010309, 0x0101030d,
    0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905, 0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07,
    0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09, 0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301,
    0x01030303, 0x0103030b, 0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d, 0x01050503, 0x0105050b,
    0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03, 0x01050b07, 0x01050f01, 0x01050f07, 0x01070107,
    0x01070303, 0x0107030b, 0x01070501, 0x01070505, 0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05,
    0x01070d0f, 0x01070f03, 0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d, 0x010b0707, 0x010b0903,
    0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303, 0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03,
    0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501, 0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101,
    0x03010103, 0x03010105, 0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101, 0x03030103, 0x03030107,
    0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707, 0x03030903, 0x03030b01, 0x03030b05, 0x03030f01,
    0x03030f0d, 0x03050101, 0x03050305, 0x0305030b, 0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907,
    0x03050b0b, 0x03050d01, 0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305, 0x03090309, 0x03090703,
    0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103, 0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701,
    0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509, 0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301,
    0x030f0305, 0x030f0503, 0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f, 0x05010701, 0x05010705,
    0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f, 0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101,
    0x05030105, 0x05030301, 0x05030307, 0x0503030f, 0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03,
    0x05050103, 0x05050109, 0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509, 0x05070703, 0x05070707,
    0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501, 0x05090507, 0x05090705, 0x0509070b, 0x05090903,
    0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303, 0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101,
    0x050d0105, 0x050d010f, 0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703, 0x07010707, 0x0701070b,
    0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03, 0x07030103, 0x07030107, 0x0703010b, 0x07030309,
    0x07030503, 0x07030507, 0x07030901, 0x07030d01, 0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705,
    0x07050709, 0x07050b01, 0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505, 0x07090703, 0x07090b05,
    0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b, 0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07,
    0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107, 0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305,
    0x09010501, 0x09010509, 0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103, 0x09050107, 0x09050301,
    0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05, 0x09050f01, 0x09070109, 0x09070303, 0x09070307,
    0x09070501, 0x09070505, 0x09070703, 0x0907070b, 0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03,
    0x090b010b, 0x090b010f, 0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909, 0x0b01090f, 0x0b010b05,
    0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305, 0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101,
    0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d, 0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909,
    0x0b070b03, 0x0b070d0b, 0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307, 0x0d01030b, 0x0d010703,
    0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09, 0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b,
    0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309, 0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101,
    0x0d0b0107, 0x0d0b0709, 0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303, 0x0f030509, 0x0f030907,
    0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503, 0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705,
    0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b, 0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105,
    0x0f0d0703, 0x0f0f0101,
};

// IQ4_NL's code book for the four nibbles in the bytes of v
__device__ __forceinline__ unsigned iq4_codes(unsigned v) {
    const unsigned t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
#if defined(CARBON_HIP)
    const unsigned s = v & 0x07070707u, m = ((v >> 3) & 0x01010101u) * 255u;
    return (__builtin_amdgcn_perm(t1, t0, s) & ~m) | (__builtin_amdgcn_perm(t3, t2, s) & m);
#else
    unsigned r = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned c = (v >> (8 * j)) & 15u, t = c < 8 ? (c < 4 ? t0 : t1) : (c < 12 ? t2 : t3);
        r |= ((t >> (8 * (c & 3))) & 255u) << (8 * j);
    }
    return r;
#endif
}

// the magnitudes g (none is 0, so no borrow between bytes) negated where bits 0..4 of s are set
__device__ __forceinline__ unsigned iq_sign(unsigned g, unsigned s) {
    const unsigned m = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (g ^ (m * 255u)) + m;
}
__device__ __forceinline__ unsigned iq_sign8(unsigned s7) {
    return s7 | (((0x6996u >> ((s7 ^ (s7 >> 4)) & 15u)) & 1u) << 7);
}

// Codes of weights [16 * ci, 16 * ci + 16) of block b as 4 x 4 signed bytes; returns their scale.
__device__ __forceinline__ float iq_chunk(const u8* b, int kind, int ci, unsigned* w) {
    const unsigned* W = (const unsigned*)b;
    const int sb = ci >> 1, h = ci & 1;
    const unsigned h0 = W[0];
    const float d = f16_to_f32((u16)(h0 & 0xffff));
    if (kind == 4) {
        const int s = (int)(((W[1] >> (4 * sb)) & 15u) | (((h0 >> (16 + 2 * sb)) & 3u) << 4)) - 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = iq4_codes((W[2 + 4 * sb + i] >> (4 * h)) & 0x0F0F0F0Fu);
        return d * (float)s;
    }
    const unsigned idx = W[1 + 2 * sb + h];
    if (kind == 5) {
        const unsigned aux = W[17 + sb], a = aux >> (14 * h);
        const unsigned s = iq_sign8(a & 127u) | (iq_sign8((a >> 7) & 127u) << 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = iq_sign(IQ3XXS_GRID[(idx >> (8 * i)) & 255u], s >> (4 * i));
        return d * (0.5f + (float)(aux >> 28)) * 0.5f;
    }
    const unsigned hi = W[17 + (sb >> 2)] >> (8 * (sb & 3) + 4 * h), s = W[19 + sb] >> (16 * h);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = iq_sign(IQ3S_GRID[((idx >> (8 * i)) & 255u) | (((hi >> i) & 1u) << 8)], s >> (4 * i));
    return d * (float)(1u + 2u * ((W[27] >> (4 * sb)) & 15u));
}
__device__ __forceinline__ float iq_code(const unsigned* w, int j) {
    return (float)(signed char)((w[j >> 2] >> (8 * (j & 3))) & 255u);
}

__device__ __forceinline__ void q4k_scale_min(int j, const u8* q, float d, float dmin, float* s, float* m) {
    unsigned sc, mn;
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    *s = d * (float)sc;
    *m = dmin * (float)mn;
}

// weight `l` (0..32) of 32-weight group `j` (0..8) of a Q6_K block
__device__ __forceinline__ float q6k_weight(const u8* b, int j, int l, float d) {
    int half = j >> 2, which = j & 3;
    const u8* ql = b + 64 * half;
    u8 lo = ql[l + 32 * (which & 1)];
    int nib = which >= 2 ? (lo >> 4) : (lo & 15);
    int hb = (b[128 + 32 * half + l] >> (2 * which)) & 3;
    int sc = (signed char)b[192 + 8 * half + (l >> 4) + 2 * which];
    return d * (float)sc * (float)((nib | (hb << 4)) - 32);
}

// out [n, k]; one warp per 64-weight unit (Q4_K: a sub-block pair sharing 32 code bytes; Q6_K:
// two 32-weight groups), lane l taking weights l and 32 + l, so every load and store of the warp
// covers one contiguous run (a thread per group scattered each store over 32 cache lines).
template <class D>
__device__ void kq_dequant(const u8* data, typename D::T* out, int n, int k, int kind) {
    long units = (long)n * (k / 64);
    long row_bytes = (long)(k / 256) * KQ_BLOCK(kind);
    long warps = (long)gridDim.x * (blockDim.x / 32);
    int lane = threadIdx.x % 32;
    for (long u = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; u < units; u += warps) {
        long row = u / (k / 64);
        int s = (int)(u % (k / 64)), blk = s >> 2, pair = s & 3;
        long o = row * k + (long)s * 64 + lane;
        if (kind >= 4) {
            const u8* b = data + row * row_bytes + (long)blk * KQ_BLOCK(kind);
            const int ci = 4 * pair + (lane >> 4);
            unsigned w[4];
            float f = iq_chunk(b, kind, ci, w);
            D::store(out, o, f * iq_code(w, lane & 15));
            f = iq_chunk(b, kind, ci + 2, w);
            D::store(out, o + 32, f * iq_code(w, lane & 15));
        } else if (kind == 3) {
            const u8* b = data + row * row_bytes + (long)blk * Q8B_BLOCK;
            const signed char* q = (const signed char*)(b + 16) + 64 * pair;
            D::store(out, o, kq_half(b + 4 * pair) * (float)q[lane]);
            D::store(out, o + 32, kq_half(b + 4 * pair + 2) * (float)q[32 + lane]);
        } else if (kind != 1) {
            const u8* b = data + row * row_bytes + (long)blk * KQ_BLOCK(kind);
            float d = kq_half(b), dmin = kq_half(b + 2), s1, m1, s2, m2;
            q4k_scale_min(2 * pair, b + 4, d, dmin, &s1, &m1);
            q4k_scale_min(2 * pair + 1, b + 4, d, dmin, &s2, &m2);
            u8 c = b[KQ_QS(kind) + 32 * pair + lane];
            unsigned h1 = 0, h2 = 0;
            if (kind == 2) {
                u8 h = b[16 + lane];
                h1 = ((h >> (2 * pair)) & 1u) << 4;
                h2 = ((h >> (2 * pair + 1)) & 1u) << 4;
            }
            D::store(out, o, s1 * (float)((c & 15) | h1) - m1);
            D::store(out, o + 32, s2 * (float)((c >> 4) | h2) - m2);
        } else {
            const u8* b = data + row * row_bytes + (long)blk * Q6K_BLOCK;
            float d = kq_half(b + 208);
            D::store(out, o, q6k_weight(b, 2 * pair, lane, d));
            D::store(out, o + 32, q6k_weight(b, 2 * pair + 1, lane, d));
        }
    }
}

// y[t, r] = sum_c x[t, c] * W[r, c]; one warp per output row, up to 8 rows of x. Each lane takes
// whole 64-weight units (Q4_K: a sub-block pair, 32 code bytes; Q6_K: two 32-weight groups).
template <class D>
__device__ void kq_gemv(const u8* data, const typename D::T* x, typename D::T* y, int n, int k, int t, int kind) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    long row = (long)blockIdx.x * (blockDim.x / 32) + warp;
    if (row >= n) return;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int units = k / 64;
    if (kind >= 4) {
        const u8* rp = data + row * (long)(k / 256) * KQ_BLOCK(kind);
        for (int c = lane; c < k / 16; c += 32) {
            unsigned w[4];
            const float f = iq_chunk(rp + (long)(c >> 4) * KQ_BLOCK(kind), kind, c & 15, w);
            for (int j = 0; j < 16; ++j) {
                const float v = f * iq_code(w, j);
                for (int ti = 0; ti < t; ++ti) acc[ti] += v * D::load(x, (long)ti * k + 16 * c + j);
            }
        }
    } else if (kind == 3) {
        const u8* rp = data + row * (long)(k / 256) * Q8B_BLOCK;
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, pair = u & 3, col = u * 64;
            const u8* b = rp + (long)blk * Q8B_BLOCK;
            float d1 = kq_half(b + 4 * pair), d2 = kq_half(b + 4 * pair + 2);
            const signed char* q = (const signed char*)(b + 16) + 64 * pair;
            for (int l = 0; l < 32; ++l) {
                float lo = d1 * (float)q[l], hi = d2 * (float)q[32 + l];
                for (int ti = 0; ti < t; ++ti) {
                    acc[ti] += lo * D::load(x, (long)ti * k + col + l) + hi * D::load(x, (long)ti * k + col + 32 + l);
                }
            }
        }
    } else if (kind != 1) {
        const int bb = KQ_BLOCK(kind);
        const u8* rp = data + row * (long)(k / 256) * bb;
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, pair = u & 3;
            const u8* b = rp + (long)blk * bb;
            float d = kq_half(b), dmin = kq_half(b + 2), s1, m1, s2, m2;
            q4k_scale_min(2 * pair, b + 4, d, dmin, &s1, &m1);
            q4k_scale_min(2 * pair + 1, b + 4, d, dmin, &s2, &m2);
            const u8* q = b + KQ_QS(kind) + 32 * pair;
            int col = u * 64;
            for (int l = 0; l < 32; ++l) {
                u8 c = q[l];
                unsigned h1 = 0, h2 = 0;
                if (kind == 2) {
                    u8 h = b[16 + l];
                    h1 = ((h >> (2 * pair)) & 1u) << 4;
                    h2 = ((h >> (2 * pair + 1)) & 1u) << 4;
                }
                float lo = s1 * (float)((c & 15) | h1) - m1, hi = s2 * (float)((c >> 4) | h2) - m2;
                for (int ti = 0; ti < t; ++ti) {
                    acc[ti] += lo * D::load(x, (long)ti * k + col + l) + hi * D::load(x, (long)ti * k + col + 32 + l);
                }
            }
        }
    } else {
        const u8* rp = data + row * (long)(k / 256) * Q6K_BLOCK;
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, j = (u & 3) * 2;
            const u8* b = rp + (long)blk * Q6K_BLOCK;
            float d = kq_half(b + 208);
            int col = u * 64;
            for (int l = 0; l < 32; ++l) {
                float w0 = q6k_weight(b, j, l, d), w1 = q6k_weight(b, j + 1, l, d);
                for (int ti = 0; ti < t; ++ti) {
                    acc[ti] += w0 * D::load(x, (long)ti * k + col + l) + w1 * D::load(x, (long)ti * k + col + 32 + l);
                }
            }
        }
    }
    for (int ti = 0; ti < t; ++ti) {
        float v = acc[ti];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) D::store(y, (long)ti * n + row, v);
    }
}

// ---- K-quant GEMV on 8-bit activations (the fast path) ----
//
// kq_prep quantizes x per 32 inputs: x ~ xs * xq with xq in [-127, 127]. Per row of x the
// prepared buffer holds (in float units) [xq: k bytes][xs: k/32][sums: k/16], sums being
// xs * sum(xq) over each 16 inputs (the K-quants' offset terms).
// kq_gemv_i8 then takes 4 weights per dp4a: the packed codes are split into byte lanes with two
// masks, so a row costs about one instruction per weight and stays memory-bound.

#define KQ_PREP_STRIDE(k) ((k) / 4 + (k) / 32 + (k) / 16)

#if defined(CARBON_HIP)  // rocm/include/carbon_hip.h
// (the codes are at most 63, so the signed product RDNA2 has in hardware gives the same result)
__device__ __forceinline__ int kq_dp4a(unsigned w, int x, int acc) { return carbon_sdot4((int)w, x, acc); }
__device__ __forceinline__ int kq_dp4a_s(unsigned w, int x, int acc) { return carbon_sdot4((int)w, x, acc); }
#elif !defined(CARBON_HOST_TEST)
__device__ __forceinline__ int kq_dp4a(unsigned w, int x, int acc) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(x), "r"(acc));
    return r;
}
// signed weights (Q8)
__device__ __forceinline__ int kq_dp4a_s(unsigned w, int x, int acc) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(x), "r"(acc));
    return r;
}
#else
__device__ __forceinline__ int kq_dp4a_s(unsigned w, int x, int acc) {
    for (int i = 0; i < 4; ++i)
        acc += (int)(signed char)((w >> (8 * i)) & 0xff) * (int)(signed char)((x >> (8 * i)) & 0xff);
    return acc;
}
__device__ __forceinline__ int kq_dp4a(unsigned w, int x, int acc) {
    for (int i = 0; i < 4; ++i) acc += (int)((w >> (8 * i)) & 0xff) * (int)(signed char)((x >> (8 * i)) & 0xff);
    return acc;
}
#endif

// One scale group's contribution to a row's sum, shared by the dp4a and tensor-core kernels.
// The two kernels add the groups in different orders, so their results differ in the last
// bits: a weight must use the same kernel for every token count (`kquant_use_tc`), or a
// multi-token verify step would not reproduce what single-token steps compute. (Summing in f64
// would make the order irrelevant, but f64 is throttled on consumer GPUs: 2.5x slower steps.)
__device__ __forceinline__ float kq_term_q4k(float s, float m, float xs, float xsum, int isum) {
    return (s * xs) * (float)isum - m * xsum;
}
__device__ __forceinline__ float kq_term_q6k(float f, float xs, float xsum, int isum) {
    return (f * xs) * (float)isum - f * (32.0f * xsum);
}
__device__ __forceinline__ float kq_term_q8(float d, float xs, int isum) { return (d * xs) * (float)isum; }

// One group of 32 inputs by one warp whose lanes hold the values (coalesced loads, the
// reductions through shuffles).
__device__ __forceinline__ void kq_prep_warp(float v, float* base, int k, int s) {
    const int lane = threadIdx.x % 32;
    float mx = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float inv = mx > 0.0f ? 127.0f / mx : 0.0f, xs = mx / 127.0f;
    int q = __float2int_rn(v * inv);
    unsigned word = ((unsigned)q & 0xff) << (8 * (lane & 3));
    word |= __shfl_xor_sync(0xffffffff, word, 1);
    word |= __shfl_xor_sync(0xffffffff, word, 2);
    int sum = q;
    for (int off = 1; off < 16; off <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if ((lane & 3) == 0) ((unsigned*)base)[s * 8 + (lane >> 2)] = word;
    if (lane == 0) base[k / 4 + s] = xs;
    if ((lane & 15) == 0) base[k / 4 + k / 32 + 2 * s + (lane >> 4)] = xs * (float)sum;
}

template <class D>
__device__ void kq_prep(const typename D::T* x, float* out, int k, int t) {
    const long groups = (long)t * (k / 32), warps = (long)gridDim.x * (blockDim.x / 32);
    const int lane = threadIdx.x % 32;
    for (long g = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; g < groups; g += warps) {
        int ti = (int)(g / (k / 32)), s = (int)(g % (k / 32));
        kq_prep_warp(D::load(x, (long)ti * k + (long)s * 32 + lane), out + (long)ti * KQ_PREP_STRIDE(k), k, s);
    }
}

// SiLU(g) * u and its activation prep in one launch (the MLP's input to the down projection;
// the product itself is not kept). Both steps rounded to the activation type.
template <class D>
__device__ void kq_silu_mul_prep(const typename D::T* gt, const typename D::T* up, float* out, int k, int t) {
    const long groups = (long)t * (k / 32), warps = (long)gridDim.x * (blockDim.x / 32);
    const int lane = threadIdx.x % 32;
    for (long g = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; g < groups; g += warps) {
        int ti = (int)(g / (k / 32)), s = (int)(g % (k / 32));
        const long i = (long)ti * k + (long)s * 32 + lane;
        float a = D::load(gt, i);
        a = D::round(a / (1.0f + expf(-a)));
        kq_prep_warp(D::round(a * D::load(up, i)), out + (long)ti * KQ_PREP_STRIDE(k), k, s);
    }
}

// one warp: row `row` of an n-row weight
template <class D>
__device__ __forceinline__ void kq_gemv_i8_row(const u8* data, const float* prep, typename D::T* y, int n, int k,
                                               int t, int kind, long row) {
    int lane = threadIdx.x % 32;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int units = k / 64, stride = KQ_PREP_STRIDE(k);
    if (kind >= 4) {
        const u8* rp = data + row * (long)(k / 256) * KQ_BLOCK(kind);
        for (int u = lane; u < units; u += 32) {
            const u8* b = rp + (long)(u >> 2) * KQ_BLOCK(kind);
            const int c = 4 * (u & 3);
            unsigned w[16];
            const float d1 = iq_chunk(b, kind, c, w), d2 = iq_chunk(b, kind, c + 2, w + 8);
            iq_chunk(b, kind, c + 1, w + 4);
            iq_chunk(b, kind, c + 3, w + 12);
            _Pragma("unroll") for (int ti = 0; ti < 8; ++ti) {
                if (ti >= t) break;
                const float* base = prep + (long)ti * stride;
                const int* xq = (const int*)base + u * 16;
                int ia = 0, ib = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ia = kq_dp4a_s(w[i], xq[i], ia);
                    ib = kq_dp4a_s(w[8 + i], xq[8 + i], ib);
                }
                const float* xs = base + k / 4 + 2 * u;
                acc[ti] += kq_term_q8(d1, xs[0], ia) + kq_term_q8(d2, xs[1], ib);
            }
        }
    } else if (kind == 3 && (k & 511) == 0) {
        // coalesced: a half-warp reads a block's 256 codes, 16 bytes a lane; the loads of up to 8
        // block pairs are issued before any arithmetic
        const u8* rp = data + row * (long)(k / 256) * Q8B_BLOCK;
        const int c = lane & 15, half = lane >> 4, pairs = k / 512;
        for (int i0 = 0; i0 < pairs; i0 += 8) {
            uint4 w[8];
            float d[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (i0 + j < pairs) {
                    const u8* b = rp + (long)(2 * (i0 + j) + half) * Q8B_BLOCK;
                    w[j] = *(const uint4*)(b + 16 + 16 * c);
                    d[j] = f16_to_f32(*(const u16*)(b + 2 * (c >> 1)));
                }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (i0 + j >= pairs) break;
                const int blk = 2 * (i0 + j) + half;
#pragma unroll
                for (int ti = 0; ti < 8; ++ti) {
                    if (ti >= t) break;
                    const float* base = prep + (long)ti * stride;
                    const uint4 x = ((const uint4*)base)[blk * 16 + c];
                    int s = kq_dp4a_s(w[j].x, (int)x.x, 0);
                    s = kq_dp4a_s(w[j].y, (int)x.y, s);
                    s = kq_dp4a_s(w[j].z, (int)x.z, s);
                    s = kq_dp4a_s(w[j].w, (int)x.w, s);
                    acc[ti] += kq_term_q8(d[j], base[k / 4 + blk * 8 + (c >> 1)], s);
                }
            }
        }
    } else if (kind == 3) {
        const unsigned* rp = (const unsigned*)(data + row * (long)(k / 256) * Q8B_BLOCK);
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, pair = u & 3;
            const unsigned* b = rp + blk * (Q8B_BLOCK / 4);
            const unsigned sw = b[pair];  // the scales of groups 2 * pair and 2 * pair + 1
            const float d1 = f16_to_f32((u16)(sw & 0xffff)), d2 = f16_to_f32((u16)(sw >> 16));
            const unsigned* q = b + 4 + 16 * pair;
            unsigned w[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = q[i];
            _Pragma("unroll") for (int ti = 0; ti < 8; ++ti) {
                if (ti >= t) break;
                const float* base = prep + (long)ti * stride;
                const int* xq = (const int*)base + u * 16;
                int ia = 0, ib = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ia = kq_dp4a_s(w[i], xq[i], ia);
                    ib = kq_dp4a_s(w[8 + i], xq[8 + i], ib);
                }
                const float* xs = base + k / 4 + 2 * u;
                acc[ti] += kq_term_q8(d1, xs[0], ia) + kq_term_q8(d2, xs[1], ib);
            }
        }
    } else if (kind != 1) {
        const int bw = KQ_BLOCK(kind) / 4;
        const unsigned* rp = (const unsigned*)(data + row * (long)(k / 256) * KQ_BLOCK(kind));
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, pair = u & 3;
            const unsigned* b = rp + blk * bw;
            unsigned h0 = b[0];
            float d = f16_to_f32((u16)(h0 & 0xffff)), dmin = f16_to_f32((u16)(h0 >> 16)), s1, m1, s2, m2;
            q4k_scale_min(2 * pair, (const u8*)(b + 1), d, dmin, &s1, &m1);
            q4k_scale_min(2 * pair + 1, (const u8*)(b + 1), d, dmin, &s2, &m2);
            const unsigned* q = b + KQ_QS(kind) / 4 + 8 * pair;
            unsigned lo[8], hi[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned w = q[i];
                lo[i] = w & 0x0F0F0F0Fu;
                hi[i] = (w >> 4) & 0x0F0F0F0Fu;
            }
            if (kind == 2) {
                // the fifth bits: byte l of qh word i holds them for codes 4i..4i+3
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned h = b[4 + i];
                    lo[i] |= ((h >> (2 * pair)) & 0x01010101u) << 4;
                    hi[i] |= ((h >> (2 * pair + 1)) & 0x01010101u) << 4;
                }
            }
            _Pragma("unroll") for (int ti = 0; ti < 8; ++ti) {
                if (ti >= t) break;
                const float* base = prep + (long)ti * stride;
                const int* xq = (const int*)base + u * 16;
                int ia = 0, ib = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ia = kq_dp4a(lo[i], xq[i], ia);
                    ib = kq_dp4a(hi[i], xq[8 + i], ib);
                }
                const float* xs = base + k / 4 + 2 * u;
                const float* sm = base + k / 4 + k / 32 + 4 * u;
                acc[ti] += kq_term_q4k(s1, m1, xs[0], sm[0] + sm[1], ia) + kq_term_q4k(s2, m2, xs[1], sm[2] + sm[3], ib);
            }
        }
    } else {
        const unsigned* rp = (const unsigned*)(data + row * (long)(k / 256) * Q6K_BLOCK);
        for (int u = lane; u < units; u += 32) {
            int blk = u >> 2, half = (u >> 1) & 1, sh = (u & 1) * 4;
            const unsigned* b = rp + blk * (Q6K_BLOCK / 4);
            const unsigned* ql = b + 16 * half;
            const unsigned* qh = b + 32 + 8 * half;
            const signed char* sc = (const signed char*)(b + 48) + 8 * half + (u & 1) * 4;
            float d = f16_to_f32((u16)(b[52] & 0xffff));
            unsigned wa[8], wb[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned h = qh[i] >> sh;
                wa[i] = ((ql[i] >> sh) & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
                wb[i] = ((ql[8 + i] >> sh) & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
            }
            // scales per 16 weights: group a (which = 2*hi) and b (which + 1), each in two halves
            float sa0 = d * (float)sc[0], sa1 = d * (float)sc[1], sb0 = d * (float)sc[2], sb1 = d * (float)sc[3];
            _Pragma("unroll") for (int ti = 0; ti < 8; ++ti) {
                if (ti >= t) break;
                const float* base = prep + (long)ti * stride;
                const int* xq = (const int*)base + u * 16;
                int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a0 = kq_dp4a(wa[i], xq[i], a0);
                    a1 = kq_dp4a(wa[4 + i], xq[4 + i], a1);
                    b0 = kq_dp4a(wb[i], xq[8 + i], b0);
                    b1 = kq_dp4a(wb[4 + i], xq[12 + i], b1);
                }
                const float* xs = base + k / 4 + 2 * u;
                const float* sm = base + k / 4 + k / 32 + 4 * u;
                acc[ti] += kq_term_q6k(sa0, xs[0], sm[0], a0) + kq_term_q6k(sa1, xs[0], sm[1], a1) +
                           kq_term_q6k(sb0, xs[1], sm[2], b0) + kq_term_q6k(sb1, xs[1], sm[3], b1);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti >= t) break;
        float v = acc[ti];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) D::store(y, (long)ti * n + row, v);
    }
}

template <class D>
__device__ void kq_gemv_i8(const u8* data, const float* prep, typename D::T* y, int n, int k, int t, int kind) {
    long row = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    const long rb = (long)(k / 256) * KQ_BLOCK(kind);
    if (threadIdx.x % 32 == 0) pdl_prefetch(data + row * rb, rb);
    PDL_ENTRY();
    kq_gemv_i8_row<D>(data, prep, y, n, k, t, kind, row);
}

// kq_gemv_i8 for Q8 weights (k a multiple of 512) and 2+ tokens: 8 rows per 256-thread block, the
// prepared activations staged in shared memory (t * (k / 4 + k / 32) words) while the rows' first
// loads are in flight. Reading them from global memory per row made a 4-token step 1.6x a
// 1-token one. The same arithmetic in the same order as kq_gemv_i8_row's Q8 path.
template <class D>
__device__ void kq_gemv_i8_q8s(const u8* data, const float* prep, typename D::T* y, int n, int k, int t) {
    extern __shared__ float4 q8s_x4[];
    float* sx = (float*)q8s_x4;
    const int lane = threadIdx.x & 31, stride = KQ_PREP_STRIDE(k), ss = k / 4 + k / 32;
    const long row = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int c = lane & 15, half = lane >> 4, pairs = k / 512;
    const long rb = (long)(k / 256) * Q8B_BLOCK;
    const u8* rp = data + (row < n ? row : 0) * rb;
    if (lane == 0 && row < n) pdl_prefetch(rp, rb);
    uint4 w[8];
    float d[8];
    if (row < n) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < pairs) {
                const u8* b = rp + (long)(2 * j + half) * Q8B_BLOCK;
                w[j] = *(const uint4*)(b + 16 + 16 * c);
                d[j] = f16_to_f32(*(const u16*)(b + 2 * (c >> 1)));
            }
    }
    PDL_ENTRY();
    for (int ti = 0; ti < t; ++ti)
        for (int i = threadIdx.x * 4; i < ss; i += 256 * 4)
            *(float4*)(sx + ti * ss + i) = *(const float4*)(prep + (long)ti * stride + i);
    __syncthreads();
    if (row >= n) return;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i0 = 0; i0 < pairs; i0 += 8) {
        if (i0 > 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (i0 + j < pairs) {
                    const u8* b = rp + (long)(2 * (i0 + j) + half) * Q8B_BLOCK;
                    w[j] = *(const uint4*)(b + 16 + 16 * c);
                    d[j] = f16_to_f32(*(const u16*)(b + 2 * (c >> 1)));
                }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (i0 + j >= pairs) break;
            const int blk = 2 * (i0 + j) + half;
#pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                if (ti >= t) break;
                const float* base = sx + ti * ss;
                const uint4 x = ((const uint4*)base)[blk * 16 + c];
                int s = kq_dp4a_s(w[j].x, (int)x.x, 0);
                s = kq_dp4a_s(w[j].y, (int)x.y, s);
                s = kq_dp4a_s(w[j].z, (int)x.z, s);
                s = kq_dp4a_s(w[j].w, (int)x.w, s);
                acc[ti] += kq_term_q8(d[j], base[k / 4 + blk * 8 + (c >> 1)], s);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti >= t) break;
        float v = acc[ti];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) D::store(y, (long)ti * n + row, v);
    }
}

// Up to 4 weights that read the same activations, in one launch (a decode step otherwise pays
// each launch's ramp-up and tail: about 12% of the read rate on 50 MB weights). Rows are
// numbered through the weights; weight s writes y + t * (rows before it).
#define KQ_MULTI 4
struct KqSeg {
    const u8* data;
    int n, kind;
};

template <class D>
__device__ void kq_gemv_i8_multi(const u8* d0, const u8* d1, const u8* d2, const u8* d3, const float* prep,
                                 typename D::T* y, int n0, int n1, int n2, int n3, int kinds, int k, int t) {
    long row = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const u8* data[KQ_MULTI] = {d0, d1, d2, d3};
    const int n[KQ_MULTI] = {n0, n1, n2, n3};
    long before = 0;
#pragma unroll
    for (int s = 0; s < KQ_MULTI; ++s) {
        if (row < n[s]) {
            const int kind = (kinds >> (4 * s)) & 15;
            const long rb = (long)(k / 256) * KQ_BLOCK(kind);
            if (threadIdx.x % 32 == 0) pdl_prefetch(data[s] + row * rb, rb);
            PDL_ENTRY();
            kq_gemv_i8_row<D>(data[s], prep, y + before * t, n[s], k, t, kind, row);
            return;
        }
        row -= n[s];
        before += n[s];
    }
}

// ---- greedy pick over logits [R, V] f32: argmax (lowest index on ties) and its probability ----
//
// logit_pick_part: grid R * LP_PARTS blocks; block (r, p) reduces its slice of row r to
//   (max, argmax, sum exp(x - max)) in part [R, LP_PARTS, 3] (f32, the index as its bits).
// logit_pick_merge: one warp per row merges the parts: out [R, 2] = (index bits, probability).
#define LP_PARTS 32

extern "C" __global__ void logit_pick_part(const float* logits, float* part, int R, int V) {
    __shared__ float sm[32];
    __shared__ int si[32];
    int r = blockIdx.x / LP_PARTS, p = blockIdx.x % LP_PARTS;
    long lo = (long)V * p / LP_PARTS, hi = (long)V * (p + 1) / LP_PARTS;
    const float* x = logits + (long)r * V;
    float m = -3.0e38f;
    int mi = 0x7fffffff;
    for (long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float v = x[i];
        if (v > m) {
            m = v;
            mi = (int)i;
        }
    }
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, m, off);
        int oi = __shfl_xor_sync(0xffffffff, mi, off);
        if (om > m || (om == m && oi < mi)) {
            m = om;
            mi = oi;
        }
    }
    if (lane == 0) {
        sm[warp] = m;
        si[warp] = mi;
    }
    __syncthreads();
    float bm = sm[0];
    int bi = si[0];
    for (int w = 1; w < nw; ++w) {
        if (sm[w] > bm || (sm[w] == bm && si[w] < bi)) {
            bm = sm[w];
            bi = si[w];
        }
    }
    __syncthreads();
    float sum = 0.0f;
    for (long i = lo + threadIdx.x; i < hi; i += blockDim.x) sum += __expf(x[i] - bm);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nw; ++w) tot += sm[w];
        float* o = part + ((long)r * LP_PARTS + p) * 3;
        o[0] = bm;
        o[1] = __int_as_float(bi);
        o[2] = tot;
    }
}

extern "C" __global__ void logit_pick_merge(const float* part, float* out, int R) {
    int r = blockIdx.x, lane = threadIdx.x;
    if (r >= R || lane >= LP_PARTS) return;
    const float* p = part + ((long)r * LP_PARTS + lane) * 3;
    float m = p[0], pm = p[0], ps = p[2];
    int mi = __float_as_int(p[1]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, m, off);
        int oi = __shfl_xor_sync(0xffffffff, mi, off);
        if (om > m || (om == m && oi < mi)) {
            m = om;
            mi = oi;
        }
    }
    float sum = ps * __expf(pm - m);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) {
        out[2 * r] = __int_as_float(mi);
        out[2 * r + 1] = 1.0f / sum;
    }
}

#define DEFINE_KERNELS(SUFFIX, D)                                                                            \
    extern "C" __global__ void nvfp4_dequant_##SUFFIX(const u8* p, const u8* s, float g, D::T* o, int n,     \
                                                      int k) { nvfp4_dequant<D>(p, s, g, o, n, k); }          \
    extern "C" __global__ void nvfp4_gemv_##SUFFIX(const u8* p, const u8* s, float g, const D::T* x, D::T* y, \
                                                   int n, int k, int t) { nvfp4_gemv<D>(p, s, g, x, y, n, k, t); } \
    extern "C" __global__ void fp8_dequant_##SUFFIX(const u8* w, const float* s, D::T* o, int n, int k,      \
                                                    int sc, int b0, int b1) {                                \
        fp8_dequant<D>(w, s, o, n, k, sc, b0, b1);                                                            \
    }                                                                                                         \
    extern "C" __global__ void fp8_gemv_##SUFFIX(const u8* w, const float* s, const D::T* x, D::T* y, int n, \
                                                 int k, int t, int sc, int b0, int b1) {                     \
        fp8_gemv<D>(w, s, x, y, n, k, t, sc, b0, b1);                                                         \
    }                                                                                                         \
    extern "C" __global__ void kq_dequant_##SUFFIX(const u8* w, D::T* o, int n, int k, int kind) {           \
        kq_dequant<D>(w, o, n, k, kind);                                                                      \
    }                                                                                                         \
    extern "C" __global__ void kq_gemv_##SUFFIX(const u8* w, const D::T* x, D::T* y, int n, int k, int t,    \
                                                int kind) {                                                   \
        kq_gemv<D>(w, x, y, n, k, t, kind);                                                                   \
    }                                                                                                         \
    extern "C" __global__ void kq_prep_##SUFFIX(const D::T* x, float* o, int k, int t) {                     \
        PDL_ENTRY();                                                                                          \
        kq_prep<D>(x, o, k, t);                                                                               \
    }                                                                                                         \
    extern "C" __global__ void kq_silu_mul_prep_##SUFFIX(const D::T* g, const D::T* u, float* o, int k,      \
                                                         int t) {                                             \
        kq_silu_mul_prep<D>(g, u, o, k, t);                                                                   \
    }                                                                                                         \
    extern "C" __global__ void kq_gemv_i8_##SUFFIX(const u8* w, const float* p, D::T* y, int n, int k,       \
                                                   int t, int kind) {                                         \
        /* blockIdx.z: tokens 8z .. 8z + 7 (steps of up to 16 tokens in one launch) */                        \
        const long z = blockIdx.z;                                                                            \
        kq_gemv_i8<D>(w, p + 8 * z * KQ_PREP_STRIDE(k), y + 8 * z * n, n, k, min(8, t - 8 * (int)z), kind);   \
    }                                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) kq_gemv_i8_q8s_##SUFFIX(const u8* w, const float* p, D::T* y, \
                                                                        int n, int k, int t) {             \
        const long z = blockIdx.z;                                                                            \
        kq_gemv_i8_q8s<D>(w, p + 8 * z * KQ_PREP_STRIDE(k), y + 8 * z * n, n, k, min(8, t - 8 * (int)z));     \
    }                                                                                                         \
    extern "C" __global__ void kq_gemv_i8_multi_##SUFFIX(const u8* d0, const u8* d1, const u8* d2,           \
                                                         const u8* d3, const float* p, D::T* y, int n0,      \
                                                         int n1, int n2, int n3, int kinds, int k, int t) {  \
        kq_gemv_i8_multi<D>(d0, d1, d2, d3, p, y, n0, n1, n2, n3, kinds, k, t);                               \
    }

DEFINE_KERNELS(f32, F32)
DEFINE_KERNELS(bf16, BF16)
DEFINE_KERNELS(f16, F16)

// Token ids from logit_pick rows (picks [R, 2], column 0 the index bits): map[index] when a draft
// vocabulary maps them (map non-null), else the index.
extern "C" __global__ void pick_ids(const float* picks, const unsigned* map, unsigned* out, int R) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const unsigned i = __float_as_uint(picks[2 * r]);
    out[r] = map ? map[i] : i;
}
