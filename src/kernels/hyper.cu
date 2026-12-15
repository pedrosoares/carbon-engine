// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8 / Qwen4 hyper-connections (src/model/hyper.rs), compiled after quant.cu: the grouped
// RMS norm over the hc streams, the gated stream mean and the injection of a block's output,
// each one launch instead of a chain of small elementwise kernels. Rounding follows the
// unfused tensor code (intermediate results in the activation type where it rounds).

// One block per (token, stream) row of `H` values: y = x / rms(x) * w[stream].
template <class D>
__device__ void hc_norm(const typename D::T* x, const float* w, typename D::T* y, int G, int H, float eps) {
    __shared__ float red[32];
    const long row = blockIdx.x;
    const int g = (int)(row % G), tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const long base = row * H;
    float ss = 0.0f;
    for (int c = tid; c < H; c += blockDim.x) {
        float v = D::load(x, base + c);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int)(blockDim.x / 32) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        if (lane == 0) red[0] = ss;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(red[0] / (float)H + eps);
    const float* wg = w + (long)g * H;
    for (int c = tid; c < H; c += blockDim.x) D::store(y, base + c, D::load(x, base + c) * inv * wg[c]);
}

// grid (ceil(H / 256), T): out[t, h] = mean_i sigmoid(u[t, i, h]) * n[t, i, h].
template <class D>
__device__ void hc_mix(const typename D::T* u, const typename D::T* n, typename D::T* out, int G, int H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const long t = blockIdx.y;
    if (h >= H) return;
    float acc = 0.0f;
    for (int i = 0; i < G; ++i) {
        const long idx = (t * G + i) * H + h;
        const float s = D::round(1.0f / (1.0f + expf(-D::load(u, idx))));
        acc += D::round(s * D::load(n, idx));
    }
    D::store(out, t * H + h, acc / (float)G);
}

// out[t, i, h] = x[t, i, h] + y[t, h] * inj[t, i]
template <class D>
__device__ void hc_combine(const typename D::T* x, const typename D::T* y, const typename D::T* inj,
                           typename D::T* out, int G, int H, long total) {
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long)gridDim.x * blockDim.x) {
        const long t = idx / ((long)G * H);
        const int i = (int)((idx / H) % G), h = (int)(idx % H);
        D::store(out, idx, D::load(x, idx) + D::round(D::load(y, t * H + h) * D::load(inj, t * G + i)));
    }
}

// grid (ceil(H / 256), T): out[t, h] = sum_k ys[pos[t, k], h] (pos 0xffffffff = none), the
// grouped MoE path's combine: each token's expert rows summed in a fixed order, in f32.
template <class D>
__device__ void gather_sum(const typename D::T* ys, const unsigned* pos, typename D::T* out, int K, int H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const long t = blockIdx.y;
    if (h >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const unsigned p = pos[t * K + k];
        if (p != 0xffffffffu) acc += D::load(ys, (long)p * H + h);
    }
    D::store(out, t * H + h, acc);
}

// ---- A whole hyper-connection read (GatedResidual::mix) of a decode step in two launches ----
//
// Weights are dense in the activation type (q8 = 0) or the file's Q8 blocks (q8 = 1, quant.cu's
// kind 3), so a step reads half the bytes. The down projection is split by columns: a block needs
// only its own slice of the activations, and the second kernel folds the partial sums in its
// prologue (the split is Strata's, engine/src/kernels/cuda/rdna_gr.cu; this is our own code). The
// norm is one factor per stream, applied in the fold.
//   hc_read_down  x' = x + y * inj (the previous block's output, when given)
//                 part[t, slice, row] = down and inject rows over the slice of x' * nw, then |x'|^2
//   hc_read_up    n = norm(x'); w = silu(down n / G); inj = 2 sigmoid(inject n / G)
//                 out[h] = mean_i sigmoid(up w)[i, h] * n[i, h], also quantized as kq_prep does
// G = 4 streams, R = 256, T <= 8 tokens; a token's result does not depend on T.

#define HC_SL 128   // columns per block of hc_read_down (a slice lies in one stream)
#define HC_R 256
#define HC_G 4
#define HC_COLS 32  // output columns per block of hc_read_up (one kq_prep group)
#define HC_PART 264  // partials per slice: down rows, inject rows, sum of squares

// byte j of w as a signed value, exactly: 2^23 + (byte ^ 0x80) as a float, less 2^23 + 128 (a byte
// permute and an add, where a conversion runs at a quarter of the rate)
__device__ __forceinline__ float hc_s8(unsigned w, int j) {
    return __int_as_float((int)__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7540 + j)) - 8388736.0f;
}
// the four bytes of w, decoded once for several dot products
struct hc_w4 {
    float a, b, c, d;
};
__device__ __forceinline__ hc_w4 hc_dec4(unsigned w) { return {hc_s8(w, 0), hc_s8(w, 1), hc_s8(w, 2), hc_s8(w, 3)}; }
__device__ __forceinline__ float hc_dot4w(const hc_w4& w, float4 x) { return w.a * x.x + w.b * x.y + w.c * x.z + w.d * x.w; }
__device__ __forceinline__ float hc_dot4(unsigned w, const float4& v) {
    return hc_s8(w, 0) * v.x + hc_s8(w, 1) * v.y + hc_s8(w, 2) * v.z + hc_s8(w, 3) * v.w;
}

// acc[t] += weights [c, c + 32) of a row times v[t]
template <class D>
__device__ __forceinline__ void hc_group(const u8* row, int c, int q8, const float4* v, int stride4, int T, float* acc) {
    if (q8) {
        const u8* b = row + (long)(c >> 8) * Q8B_BLOCK;
        const int g = (c >> 5) & 7;
        const float f = f16_to_f32(((const u16*)b)[g]);
        const uint4 a = *(const uint4*)(b + 16 + 32 * g), d = *(const uint4*)(b + 32 + 32 * g);
        for (int t = 0; t < T; ++t) {
            const float4* x = v + t * stride4;
            acc[t] += f * (hc_dot4(a.x, x[0]) + hc_dot4(a.y, x[1]) + hc_dot4(a.z, x[2]) + hc_dot4(a.w, x[3]) +
                           hc_dot4(d.x, x[4]) + hc_dot4(d.y, x[5]) + hc_dot4(d.z, x[6]) + hc_dot4(d.w, x[7]));
        }
    } else {
        const typename D::T* w = (const typename D::T*)row + c;
        for (int j = 0; j < 8; ++j) {
            const float a = D::load(w, 4 * j), b = D::load(w, 4 * j + 1), e = D::load(w, 4 * j + 2), f = D::load(w, 4 * j + 3);
            for (int t = 0; t < T; ++t) {
                const float4 x = v[t * stride4 + j];
                acc[t] += a * x.x + b * x.y + e * x.z + f * x.w;
            }
        }
    }
}

// grid C / HC_SL, 256 threads: a thread per down row; a warp per inject row. part [T, C / HC_SL, HC_PART]
template <class D>
__device__ void hc_read_down(const typename D::T* x, const typename D::T* y, const typename D::T* yi,
                             typename D::T* xo, const float* nw, const u8* down, const u8* inject, float* part, int C,
                             int T, int q8) {
    __shared__ float4 sv[8 * HC_SL / 4];
    float* s = (float*)sv;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sl = blockIdx.x, NS = C / HC_SL, H = C / HC_G;
    const int c0 = sl * HC_SL, g = c0 / H;
    const long rb = q8 ? (long)(C / 256) * Q8B_BLOCK : (long)C * sizeof(typename D::T);
    for (int i = tid; i < T * HC_SL; i += 256) {
        const int t = i / HC_SL, c = c0 + i % HC_SL;
        const long xi = (long)t * C + c;
        float v = D::load(x, xi);
        if (y) {
            v = D::round(v + D::round(D::load(y, (long)t * H + c - g * H) * D::load(yi, (long)t * HC_G + g)));
            D::store(xo, xi, v);
        }
        s[i] = v;
    }
    __syncthreads();
    if (warp < T) {
        float q = 0.0f;
        for (int j = lane; j < HC_SL; j += 32) q += s[warp * HC_SL + j] * s[warp * HC_SL + j];
        for (int off = 16; off > 0; off >>= 1) q += __shfl_xor_sync(0xffffffff, q, off);
        if (lane == 0) part[((long)warp * NS + sl) * HC_PART + HC_R + HC_G] = q;
    }
    __syncthreads();
    for (int i = tid; i < T * HC_SL; i += 256) s[i] *= nw[c0 + i % HC_SL];
    __syncthreads();
    float acc[8];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    const u8* row = down + tid * rb;
    for (int j = 0; j < HC_SL; j += 32) hc_group<D>(row, c0 + j, q8, sv + j / 4, HC_SL / 4, T, acc);
    for (int t = 0; t < T; ++t) part[((long)t * NS + sl) * HC_PART + tid] = acc[t];
    if (inject && warp < HC_G) {
        row = inject + warp * rb;
        const int c = c0 + 4 * lane;
        float w[4];
        if (q8) {
            const u8* b = row + (long)(c >> 8) * Q8B_BLOCK;
            const float f = f16_to_f32(((const u16*)b)[(c >> 5) & 7]);
            const unsigned q = ((const unsigned*)(b + 16))[(c & 255) >> 2];
            for (int j = 0; j < 4; ++j) w[j] = f * hc_s8(q, j);
        } else {
            for (int j = 0; j < 4; ++j) w[j] = D::load((const typename D::T*)row, c + j);
        }
        for (int t = 0; t < T; ++t) {
            const float4 v = sv[t * (HC_SL / 4) + lane];
            float a = w[0] * v.x + w[1] * v.y + w[2] * v.z + w[3] * v.w;
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
            if (lane == 0) part[((long)t * NS + sl) * HC_PART + HC_R + warp] = a;
        }
    }
}

// sum of n (a multiple of 4) slices' partials; the loads of 8 are in flight together
__device__ __forceinline__ float hc_fold(const float* p, int n) {
    float q = 0.0f;
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = p[(j + i) * HC_PART];
#pragma unroll
        for (int i = 0; i < 8; ++i) q += a[i];
    }
    for (; j < n; ++j) q += p[j * HC_PART];
    return q;
}

// grid H / HC_COLS, 256 threads: two threads per up row, eight per output column
template <class D>
__device__ void hc_read_up(const typename D::T* x, const float* nw, const float* part, const u8* up,
                           typename D::T* out, typename D::T* inj, float* prep, int C, int T, int q8, float eps) {
    __shared__ float4 sw[8 * HC_R / 4];
    __shared__ float inv[8 * HC_G];
    __shared__ float so[8][HC_COLS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NS = C / HC_SL, SG = NS / HC_G, H = C / HC_G;
    if (tid < T * HC_G) {
        const float* p = part + ((long)(tid / HC_G) * NS + (tid % HC_G) * SG) * HC_PART + HC_R + HC_G;
        const float q = hc_fold(p, SG);
        inv[tid] = 1.0f / sqrtf(q / (float)H + eps);
    }
    __syncthreads();
    for (int r = tid; r < HC_R + HC_G; r += 256) {
        if (r >= HC_R && (inj == 0 || blockIdx.x != 0)) break;
        for (int t = 0; t < T; ++t) {
            const float* p = part + (long)t * NS * HC_PART + r;
            float v = 0.0f;
            for (int g = 0; g < HC_G; ++g) v += hc_fold(p + g * SG * HC_PART, SG) * inv[t * HC_G + g];
            v = D::round(D::round(v) / (float)HC_G);
            const float sg = 1.0f / (1.0f + expf(-v));
            if (r < HC_R) ((float*)sw)[t * HC_R + r] = D::round(v * sg);
            else D::store(inj, (long)t * HC_G + r - HC_R, 2.0f * D::round(sg));
        }
    }
    __syncthreads();
    const int half = tid & 1, i = (tid >> 1) & 3, h = blockIdx.x * HC_COLS + (tid >> 3);
    const long xi = (long)i * H + h;
    const u8* row = up + xi * (q8 ? (long)Q8B_BLOCK : (long)HC_R * sizeof(typename D::T));
    float acc[8];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int j = half * (HC_R / 2); j < (half + 1) * (HC_R / 2); j += 32) hc_group<D>(row, j, q8, sw + j / 4, HC_R / 4, T, acc);
    for (int t = 0; t < T; ++t) {
        float v = acc[t] + __shfl_xor_sync(0xffffffff, acc[t], 1);
        const float n = D::round(D::load(x, (long)t * C + xi) * inv[t * HC_G + i] * nw[xi]);
        v = D::round(D::round(1.0f / (1.0f + expf(-D::round(v)))) * n);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        v += __shfl_xor_sync(0xffffffff, v, 4);
        if ((tid & 7) == 0) so[t][tid >> 3] = v / (float)HC_G;
    }
    __syncthreads();
    if (warp < T) {
        const float v = D::round(so[warp][lane]);
        D::store(out, (long)warp * H + blockIdx.x * HC_COLS + lane, v);
        kq_prep_warp(v, prep + (long)warp * KQ_PREP_STRIDE(H), H, blockIdx.x);
    }
}

#define DEFINE_HC(SUFFIX, D)                                                                                   \
    extern "C" __global__ void hc_norm_##SUFFIX(const D::T* x, const float* w, D::T* y, int G, int H,           \
                                                float eps) {                                                   \
        hc_norm<D>(x, w, y, G, H, eps);                                                                        \
    }                                                                                                          \
    extern "C" __global__ void hc_mix_##SUFFIX(const D::T* u, const D::T* n, D::T* o, int G, int H) {          \
        hc_mix<D>(u, n, o, G, H);                                                                              \
    }                                                                                                          \
    extern "C" __global__ void hc_combine_##SUFFIX(const D::T* x, const D::T* y, const D::T* inj, D::T* o,     \
                                                   int G, int H, long total) {                                 \
        hc_combine<D>(x, y, inj, o, G, H, total);                                                              \
    }                                                                                                          \
    extern "C" __global__ void gather_sum_##SUFFIX(const D::T* ys, const unsigned* pos, D::T* o, int K,        \
                                                   int H) {                                                    \
        gather_sum<D>(ys, pos, o, K, H);                                                                       \
    }                                                                                                          \
    extern "C" __global__ void hc_read_down_##SUFFIX(const D::T* x, const D::T* y, const D::T* yi, D::T* xo,   \
                                                     const float* nw, const u8* dn, const u8* ij, float* part, \
                                                     int C, int T, int q8) {                                   \
        hc_read_down<D>(x, y, yi, xo, nw, dn, ij, part, C, T, q8);                                             \
    }                                                                                                          \
    extern "C" __global__ void hc_read_up_##SUFFIX(const D::T* x, const float* nw, const float* part,          \
                                                   const u8* up, D::T* o, D::T* inj, float* prep, int C,       \
                                                   int T, int q8, float eps) {                                 \
        hc_read_up<D>(x, nw, part, up, o, inj, prep, C, T, q8, eps);                                           \
    }

DEFINE_HC(f32, F32)
DEFINE_HC(bf16, BF16)
DEFINE_HC(f16, F16)

// ---- The same read with coalesced Q8 rows, for GPUs where a launch is cheap (NVIDIA) ----
//
// hc_read_down_q8: grid (C / 1024 slices, HC_RS row groups), 256 threads. A warp reads one weight
// row's four 272-byte blocks of the slice, a 4-byte word per lane and block at a time, so the
// weights stream in whole lines and the activations come out of shared memory without bank
// conflicts. 8 slices of partials, which hc_read_up_q8 folds itself (a few loads per thread).
// hc_read_up_q8: grid H / 32, 512 threads; a half warp reads an up row.
#define HC_RS 33  // row groups of 8 rows: one row per warp
#define HC_QSL 1024

template <class D>
__device__ void hc_read_down_q8(const typename D::T* x, const typename D::T* y, const typename D::T* yi,
                                typename D::T* xo, const float* nw, const u8* down, const u8* inject, float* part,
                                int C, int T) {
    extern __shared__ float4 s4[];  // [T][HC_QSL / 4], x' * nw
    float* s = (float*)s4;
    __shared__ float red[8][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sl = blockIdx.x, NS = C / HC_QSL, H = C / HC_G;
    const int c0 = sl * HC_QSL, g = c0 / H;
    const long rb = (long)(C / 256) * Q8B_BLOCK;
    const bool first = blockIdx.y == 0;
    const int rows = inject ? HC_R + HC_G : HC_R, r = blockIdx.y * 8 + warp;
    // this warp's row goes out before the activations are staged
    unsigned w[8];
    float f[8];
    if (r < rows) {
        const u8* b = (r < HC_R ? down + r * rb : inject + (r - HC_R) * rb) + (long)(c0 / 256) * Q8B_BLOCK;
        // block k (256 columns), word half * 32 + lane: columns 128 half + 4 lane .. + 3, group half * 4 + lane / 8
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const u8* bk = b + k * Q8B_BLOCK;
                w[2 * k + hf] = ((const unsigned*)(bk + 16))[hf * 32 + lane];
                f[2 * k + hf] = f16_to_f32(((const u16*)bk)[hf * 4 + (lane >> 3)]);
            }
    }
    PDL_ENTRY();
    // the slice of every token, 4 columns a thread: all loads in flight together
    {
        const int c = c0 + 4 * tid;
        float xv[8][4], yv[8][4], iv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) {
#pragma unroll
                for (int e = 0; e < 4; ++e) xv[t][e] = D::load(x, (long)t * C + c + e);
                if (y) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) yv[t][e] = D::load(y, (long)t * H + c + e - g * H);
                    iv[t] = D::load(yi, (long)t * HC_G + g);
                }
            }
        const float4 nv = *(const float4*)(nw + c);
        const float nn[4] = {nv.x, nv.y, nv.z, nv.w};
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) {
                float q = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = xv[t][e];
                    if (y) {
                        v = D::round(v + D::round(yv[t][e] * iv[t]));
                        if (first) D::store(xo, (long)t * C + c + e, v);
                    }
                    q += v * v;
                    s[t * HC_QSL + 4 * tid + e] = v * nn[e];
                }
                if (first) {
                    for (int off = 16; off > 0; off >>= 1) q += __shfl_xor_sync(0xffffffff, q, off);
                    if (lane == 0) red[t][warp] = q;
                }
            }
    }
    __syncthreads();
    if (first && warp < T) {
        float q = lane < 8 ? red[warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) q += __shfl_xor_sync(0xffffffff, q, off);
        if (lane == 0) part[((long)warp * NS + sl) * HC_PART + HC_R + HC_G] = q;
    }
    if (r < rows) {
        // each weight word decoded once; every token's sum still runs over q in order
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const hc_w4 wd = hc_dec4(w[q]);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= T) break;
                acc[t] += f[q] * hc_dot4w(wd, s4[t * (HC_QSL / 4) + q * 32 + lane]);
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= T) break;
            float a = acc[t];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
            if (lane == 0) part[((long)t * NS + sl) * HC_PART + r] = a;
        }
    }
}

template <class D>
__device__ void hc_read_up_q8(const typename D::T* x, const float* nw, const float* part, const u8* up,
                              typename D::T* out, typename D::T* inj, float* prep, int C, int T, float eps) {
    __shared__ float4 sw4[8 * HC_R / 4];
    __shared__ float inv[8 * HC_G];
    __shared__ float so[8][HC_COLS][HC_G + 1];
    float* sw = (float*)sw4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, H = C / HC_G, NS = C / HC_QSL, SG = NS / HC_G;
    // the weight loads go out first: a warp's 4 columns x 4 streams = 16 rows, two at a time
    const int hw = lane >> 4, hl = lane & 15;
    unsigned w[4][4];
    u16 sc[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int rq = 2 * q + hw, j = rq >> 2, i = rq & 3;
        const long xi = (long)i * H + blockIdx.x * HC_COLS + 2 * warp + j;
        const u8* b = up + xi * Q8B_BLOCK;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[q][k] = ((const unsigned*)(b + 16))[16 * k + hl];  // columns 64 k + 4 hl .. + 3
            sc[q][k] = ((const u16*)b)[2 * k + (hl >> 3)];
        }
    }
    PDL_ENTRY();
    // with at most 8 slices, every partial this thread folds below goes out now as well (they
    // depend on nothing), so the block waits for memory once
    const int rows = (inj && blockIdx.x == 0) ? HC_R + HC_G : HC_R;
    const bool early = NS <= 8;
    float pe[5][8];
    if (early) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int it = tid + 512 * k;
            if (it >= T * rows) break;
            const float* p = part + (long)(it / rows) * NS * HC_PART + it % rows;
#pragma unroll
            for (int j = 0; j < 8; ++j) pe[k][j] = j < NS ? p[(long)j * HC_PART] : 0.0f;
        }
    }
    // the block's streams [t][i][col] and norm weights [i][col]
    __shared__ float sx[8][HC_G][HC_COLS], snw[HC_G][HC_COLS];
    for (int it = tid; it < T * HC_G * HC_COLS; it += 512) {
        const int t = it / (HC_G * HC_COLS), i = (it / HC_COLS) % HC_G, col = it % HC_COLS;
        sx[t][i][col] = D::load(x, (long)t * C + (long)i * H + blockIdx.x * HC_COLS + col);
    }
    if (tid < HC_G * HC_COLS) snw[tid / HC_COLS][tid % HC_COLS] = nw[(long)(tid / HC_COLS) * H + blockIdx.x * HC_COLS + tid % HC_COLS];
    if (tid < T * HC_G) {
        const int t = tid / HC_G, gg = tid % HC_G;
        float q = 0.0f;
        for (int j = 0; j < SG; ++j) q += part[((long)t * NS + gg * SG + j) * HC_PART + HC_R + HC_G];
        inv[tid] = 1.0f / sqrtf(q / (float)H + eps);
    }
    __syncthreads();
    if (early) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int it = tid + 512 * k;
            if (it >= T * rows) break;
            const int t = it / rows, r = it % rows;
            float v = 0.0f;
            for (int gg = 0; gg < HC_G; ++gg) {
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j >= gg * SG && j < (gg + 1) * SG) a += pe[k][j];
                v += a * inv[t * HC_G + gg];
            }
            v = D::round(D::round(v) / (float)HC_G);
            const float sg = 1.0f / (1.0f + expf(-v));
            if (r < HC_R) sw[t * HC_R + r] = D::round(v * sg);
            else D::store(inj, (long)t * HC_G + r - HC_R, 2.0f * D::round(sg));
        }
    }
    for (int it = early ? T * rows : tid; it < T * rows; it += 512) {
        const int t = it / rows, r = it % rows;
        const float* p = part + (long)t * NS * HC_PART + r;
        // every slice's partial at once (NS <= 16), then the per-stream sums in order
        float pv[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) pv[j] = j < NS ? p[(long)j * HC_PART] : 0.0f;
        float v = 0.0f;
        for (int gg = 0; gg < HC_G; ++gg) {
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (j >= gg * SG && j < (gg + 1) * SG) a += pv[j];
            v += a * inv[t * HC_G + gg];
        }
        v = D::round(D::round(v) / (float)HC_G);
        const float sg = 1.0f / (1.0f + expf(-v));
        if (r < HC_R) sw[t * HC_R + r] = D::round(v * sg);
        else D::store(inj, (long)t * HC_G + r - HC_R, 2.0f * D::round(sg));
    }
    __syncthreads();
    // all the dot products first, then the half-warp sums in independent rounds
    // each weight word decoded once; every token's sum still runs over k in order
    float dt[4][8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int t = 0; t < 8; ++t) dt[q][t] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const hc_w4 wd = hc_dec4(w[q][k]);
            const float f = f16_to_f32(sc[q][k]);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= T) break;
                dt[q][t] += f * hc_dot4w(wd, sw4[t * (HC_R / 4) + 16 * k + hl]);
            }
        }
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t)
                if (t < T) dt[q][t] += __shfl_xor_sync(0xffffffff, dt[q][t], off);
    if (hl == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int rq = 2 * q + hw, j = rq >> 2, i = rq & 3, col = 2 * warp + j;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                if (t < T) so[t][col][i] = dt[q][t];
        }
    }
    __syncthreads();
    // the gates, a (token, column, stream) per thread
    for (int it = tid; it < T * HC_COLS * HC_G; it += 512) {
        const int t = it / (HC_COLS * HC_G), col = (it / HC_G) % HC_COLS, i = it % HC_G;
        const float n = D::round(sx[t][i][col] * inv[t * HC_G + i] * snw[i][col]);
        so[t][col][i] = D::round(D::round(1.0f / (1.0f + expf(-D::round(so[t][col][i])))) * n);
    }
    __syncthreads();
    if (warp < T) {
        const float v = D::round((so[warp][lane][0] + so[warp][lane][1] + so[warp][lane][2] + so[warp][lane][3]) / (float)HC_G);
        D::store(out, (long)warp * H + blockIdx.x * HC_COLS + lane, v);
        kq_prep_warp(v, prep + (long)warp * KQ_PREP_STRIDE(H), H, blockIdx.x);
    }
}

#define DEFINE_HC_Q8(SUFFIX, D)                                                                                \
    extern "C" __global__ void hc_read_down_q8_##SUFFIX(const D::T* x, const D::T* y, const D::T* yi,          \
                                                        D::T* xo, const float* nw, const u8* dn, const u8* ij, \
                                                        float* part, int C, int T) {                           \
        /* blockIdx.z: tokens 8z .. 8z + 7 (steps of up to 16 tokens in one launch) */                         \
        const long z = blockIdx.z, H = C / HC_G;                                                               \
        hc_read_down_q8<D>(x + 8 * z * C, y ? y + 8 * z * H : y, yi ? yi + 8 * z * HC_G : yi,                  \
                           xo ? xo + 8 * z * C : xo, nw, dn, ij, part + 8 * z * (C / HC_QSL) * HC_PART, C,     \
                           min(8, T - 8 * (int)z));                                                            \
    }                                                                                                          \
    extern "C" __global__ void hc_read_up_q8_##SUFFIX(const D::T* x, const float* nw, const float* part,       \
                                                      const u8* up, D::T* o, D::T* inj, float* prep, int C,    \
                                                      int T, float eps) {                                      \
        const long z = blockIdx.z, H = C / HC_G;                                                               \
        hc_read_up_q8<D>(x + 8 * z * C, nw, part + 8 * z * (C / HC_QSL) * HC_PART, up, o + 8 * z * H,          \
                         inj ? inj + 8 * z * HC_G : inj, prep + 8 * z * KQ_PREP_STRIDE(H), C,                  \
                         min(8, T - 8 * (int)z), eps);                                                         \
    }

DEFINE_HC_Q8(f32, F32)
DEFINE_HC_Q8(bf16, BF16)
DEFINE_HC_Q8(f16, F16)
