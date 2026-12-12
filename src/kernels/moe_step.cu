// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// A decode step's K-quant MoE block, compiled after quant.cu: routing, the routed experts and the
// shared expert (as one more expert) in three launches next to the slot cache's two.
//   moe_router       gate logits, softmax top-k and the shared expert's gate, one block per token
//   moe_gate_up_kqi  silu(gate x) * (up x) of every (token, expert) pair, quantized for the next
//   moe_down_kqi     the weighted sum of the experts' down projections
// Inputs are 8-bit activations (kq_prep's layout) and the weights' codes stay integers: 4 products
// per instruction. The IQ3 code books sit in shared memory, where lanes looking up different
// entries do not queue on a cache line (both as Strata does it on RDNA2; our own code).

typedef unsigned long long u64;

// Weights [32 j, 32 j + 32) of a super-block, decoded: codes, and the scale(s) that go with them.
struct KuW {
    unsigned w[8];
    float d, e;  // scale and minimum (Q4_K, Q5_K), both halves' scales (Q6_K), or the scale
};

template <int KIND>
__device__ __forceinline__ void ku_decode(const unsigned* b, int j, const unsigned* grid, KuW& o) {
    unsigned* w = o.w;
    o.e = 0.0f;
    if (KIND == 0 || KIND == 2) {
        const unsigned h0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
        const int jj = 8 * (j & 3);
        unsigned sc, mn;
        if (j < 4) {
            sc = (b1 >> jj) & 63u;
            mn = (b2 >> jj) & 63u;
        } else {
            sc = ((b3 >> jj) & 15u) | (((b1 >> (jj + 6)) & 3u) << 4);
            mn = ((b3 >> (jj + 4)) & 15u) | (((b2 >> (jj + 6)) & 3u) << 4);
        }
        o.d = f16_to_f32((u16)(h0 & 0xffff)) * (float)sc;
        o.e = f16_to_f32((u16)(h0 >> 16)) * (float)mn;
        const unsigned* q = b + KQ_QS(KIND) / 4 + 8 * (j >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = (q[i] >> (4 * (j & 1))) & 0x0F0F0F0Fu;
            if (KIND == 2) w[i] |= ((b[4 + i] >> j) & 0x01010101u) << 4;
        }
    } else if (KIND == 1) {
        const int half = j >> 2, wh = j & 3;
        const unsigned *ql = b + 16 * half + 8 * (wh & 1), *qh = b + 32 + 8 * half;
        const float d = f16_to_f32((u16)(b[52] & 0xffff));
        const unsigned sc = b[48 + 2 * half + (wh >> 1)] >> (16 * (wh & 1));
        o.d = d * (float)(signed char)(sc & 255u);
        o.e = d * (float)(signed char)((sc >> 8) & 255u);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            w[i] = ((ql[i] >> (wh >= 2 ? 4 : 0)) & 0x0F0F0F0Fu) | (((qh[i] >> (2 * wh)) & 0x03030303u) << 4);
    } else if (KIND == 3) {
        o.d = f16_to_f32((u16)(b[j >> 1] >> (16 * (j & 1))));
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = b[4 + 8 * j + i];
    } else if (KIND == 4) {
        o.d = f16_to_f32((u16)(b[0] & 0xffff)) *
            (float)((int)(((b[1] >> (4 * j)) & 15u) | (((b[0] >> (16 + 2 * j)) & 3u) << 4)) - 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned q = b[2 + 4 * j + i];
            w[i] = iq4_codes(q & 0x0F0F0F0Fu);
            w[4 + i] = iq4_codes((q >> 4) & 0x0F0F0F0Fu);
        }
    } else if (KIND == 5) {
        const unsigned i0 = b[1 + 2 * j], i1 = b[2 + 2 * j], aux = b[17 + j];
        o.d = f16_to_f32((u16)(b[0] & 0xffff)) * (0.5f + (float)(aux >> 28)) * 0.5f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned s = iq_sign8((aux >> (7 * i)) & 127u);
            const unsigned ix = i < 2 ? i0 : i1;
            w[2 * i] = iq_sign(grid[(ix >> (16 * (i & 1))) & 255u], s);
            w[2 * i + 1] = iq_sign(grid[(ix >> (16 * (i & 1) + 8)) & 255u], s >> 4);
        }
    } else {
        const unsigned i0 = b[1 + 2 * j], i1 = b[2 + 2 * j], hi = b[17 + (j >> 2)] >> (8 * (j & 3)), s = b[19 + j];
        o.d = f16_to_f32((u16)(b[0] & 0xffff)) * (float)(1u + 2u * ((b[27] >> (4 * j)) & 15u));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned ix = ((i < 4 ? i0 : i1) >> (8 * (i & 3))) & 255u;
            w[i] = iq_sign(grid[ix | (((hi >> i) & 1u) << 8)], s >> (4 * i));
        }
    }
}

// The decoded weights times x ~ xs * xq; sm = the sums of x's two halves.
template <int KIND>
__device__ __forceinline__ float ku_apply(const KuW& o, const uint4* xq, float xs, const float* sm) {
    const uint4 xa = xq[0], xb = xq[1];
    const int x[8] = {(int)xa.x, (int)xa.y, (int)xa.z, (int)xa.w, (int)xb.x, (int)xb.y, (int)xb.z, (int)xb.w};
    int a = 0, c = 0;
    if (KIND == 0 || KIND == 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) a = kq_dp4a(o.w[i], x[i], a);
        return kq_term_q4k(o.d, o.e, xs, sm[0] + sm[1], a);
    }
    if (KIND == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a = kq_dp4a(o.w[i], x[i], a);
            c = kq_dp4a(o.w[4 + i], x[4 + i], c);
        }
        return kq_term_q6k(o.d, xs, sm[0], a) + kq_term_q6k(o.e, xs, sm[1], c);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) a = kq_dp4a_s(o.w[i], x[i], a);
    return kq_term_q8(o.d, xs, a);
}

template <int KIND>
__device__ __forceinline__ float ku_dot(const unsigned* b, int j, const uint4* xq, float xs, const float* sm,
                                        const unsigned* grid) {
    KuW w;
    ku_decode<KIND>(b, j, grid, w);
    return ku_apply<KIND>(w, xq, xs, sm);
}

// A whole super-block (256 inputs from `c`) of prepared activations `sp` (length k, shared memory).
template <int KIND>
__device__ __forceinline__ float ku_block(const u8* b, const uint4* sp, int k, int c, const unsigned* grid) {
    const float* xs = (const float*)sp + k / 4 + c / 32;
    const float* sm = (const float*)sp + k / 4 + k / 32 + c / 16;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += ku_dot<KIND>((const unsigned*)b, j, sp + (c + 32 * j) / 16, xs[j], sm + 2 * j, grid);
    return acc;
}

__device__ __forceinline__ void ku_stage_grid(int kind, unsigned* grid) {
    if (kind == 5)
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = IQ3XXS_GRID[i];
    else if (kind == 6)
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = IQ3S_GRID[i];
}

#define KU_SWITCH(kind, CALL)      \
    switch (kind) {                \
        case 0: CALL(0); break;    \
        case 1: CALL(1); break;    \
        case 2: CALL(2); break;    \
        case 3: CALL(3); break;    \
        case 4: CALL(4); break;    \
        case 5: CALL(5); break;    \
        default: CALL(6); break;   \
    }

// The gate and up dot products of one feature; 8 lanes per feature, a super-block each.
template <int KIND>
__device__ void ku_gate_up(const u8* G, const u8* U, long f, const uint4* sp, int H, const unsigned* grid, float* g, float* u) {
    const long rb = (long)(H / 256) * KQ_BLOCK(KIND);
    for (int s = threadIdx.x & 7; s < H / 256; s += 8) {
        *g += ku_block<KIND>(G + f * rb + s * KQ_BLOCK(KIND), sp, H, 256 * s, grid);
        *u += ku_block<KIND>(U + f * rb + s * KQ_BLOCK(KIND), sp, H, 256 * s, grid);
    }
}

// grid (I / 32, T * KT), 256 threads, shared KQ_PREP_STRIDE(H) words. KT = K, or K + 1 with a shared
// expert (pair K of a token). act: [T * KT] rows of prepared activations of length I.
extern "C" __global__ void moe_gate_up_kqi(const u64* tab, const float* prep, const unsigned* ids, const u8* shg,
                                           const u8* shu, float* act, int K, int KT, int I, int H, int kind,
                                           int skind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512];
    __shared__ float so[32];
    const int tid = threadIdx.x, p = blockIdx.y, t = p / KT, r = p % KT, lane = tid & 31;
    const int kd = r == K ? skind : kind;
    const uint4* src = (const uint4*)(prep + (long)t * KQ_PREP_STRIDE(H));
    for (int i = tid; i < KQ_PREP_STRIDE(H) / 4; i += 256) sp[i] = src[i];
    ku_stage_grid(kd, grid);
    const u8 *G = shg, *U = shu;
    if (r < K) {
        const u64* te = tab + (long)ids[t * K + r] * 6;
        G = (const u8*)te[0];
        U = (const u8*)te[2];
    }
    __syncthreads();
    const long f = blockIdx.x * 32 + (tid >> 3);
    float g = 0.0f, u = 0.0f;
    if (G) {
#define KU_CALL(N) ku_gate_up<N>(G, U, f, sp, H, grid, &g, &u)
        KU_SWITCH(kd, KU_CALL)
#undef KU_CALL
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        g += __shfl_xor_sync(0xffffffff, g, off);
        u += __shfl_xor_sync(0xffffffff, u, off);
    }
    if ((tid & 7) == 0) so[tid >> 3] = g / (1.0f + expf(-g)) * u;
    __syncthreads();
    if (tid < 32) kq_prep_warp(so[lane], act + (long)p * KQ_PREP_STRIDE(I), I, blockIdx.x);
}

template <int KIND>
__device__ float ku_down(const u64* sW, const float* sw, long h, const uint4* sp, int K, int I, const unsigned* grid) {
    const int nb = I / 256;
    const long rb = (long)nb * KQ_BLOCK(KIND);
    float acc = 0.0f;
    for (int s = threadIdx.x & 15; s < K * nb; s += 16) {
        const int r = s / nb, b = s % nb;
        const u8* W = (const u8*)sW[r];
        if (W) acc += sw[r] * ku_block<KIND>(W + h * rb + b * KQ_BLOCK(KIND), sp + r * (KQ_PREP_STRIDE(I) / 4), I, 256 * b, grid);
    }
    return acc;
}

// The shared expert's part of row h: its 32-weight groups spread over the same 16 lanes.
template <int KIND>
__device__ float ku_down_shared(const u8* W, long h, const uint4* sp, int I, const unsigned* grid) {
    float acc = 0.0f;
    for (int c = threadIdx.x & 15; c < I / 32; c += 16) {
        const unsigned* b = (const unsigned*)(W + (h * (I / 256) + (c >> 3)) * KQ_BLOCK(KIND));
        acc += ku_dot<KIND>(b, c & 7, sp + 2 * c, ((const float*)sp)[I / 4 + c], (const float*)sp + I / 4 + I / 32 + 2 * c, grid);
    }
    return acc;
}

// grid (H / 16, T), 256 threads (16 lanes per row), shared KT * KQ_PREP_STRIDE(I) words. shw: the
// shared expert's gate per token.
template <class D>
__device__ void moe_down_kqi(const u64* tab, const float* act, const unsigned* ids, const float* wts, const float* shw,
                             const u8* shd, typename D::T* y, int K, int KT, int I, int H, int kind, int skind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512], sgrid[512];
    __shared__ u64 sW[16];
    __shared__ float sw[16];
    const int tid = threadIdx.x, t = blockIdx.y, n = KQ_PREP_STRIDE(I) / 4;
    const uint4* src = (const uint4*)(act + (long)t * KT * KQ_PREP_STRIDE(I));
    for (int i = tid; i < KT * n; i += 256) sp[i] = src[i];
    ku_stage_grid(kind, grid);
    if (KT > K) ku_stage_grid(skind, sgrid);
    if (tid < K) {
        sW[tid] = tab[(long)ids[t * K + tid] * 6 + 4];
        sw[tid] = wts[t * K + tid];
    }
    __syncthreads();
    const long h = blockIdx.x * 16 + (tid >> 4);
    float acc = 0.0f;
#define KU_CALL(N) acc = ku_down<N>(sW, sw, h, sp, K, I, grid)
    KU_SWITCH(kind, KU_CALL)
#undef KU_CALL
    if (KT > K) {
        float a = 0.0f;
#define KU_CALL(N) a = ku_down_shared<N>(shd, h, sp + K * n, I, sgrid)
        KU_SWITCH(skind, KU_CALL)
#undef KU_CALL
        acc += shw[t] * a;
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if ((tid & 15) == 0) D::store(y, (long)t * H + h, acc);
}

// ---- prefill: each weight is decoded once for up to KUG_T of the expert-sorted pairs ----
//
// `tiles` = (expert, first pair, pairs) triples, as moe_tc.cu's kernels take them. `xs` and `act`
// are rows of prepared activations, one per pair.
#ifndef KUG_T
#define KUG_T 8
#endif

// decoded weights of group c (32 columns) of a row against the tile's inputs
template <int KIND>
__device__ __forceinline__ void kug_group(const u8* row, int c, const uint4* sp, int k, int nr, const unsigned* grid, float* acc) {
    KuW w;
    ku_decode<KIND>((const unsigned*)(row + (long)(c >> 3) * KQ_BLOCK(KIND)), c & 7, grid, w);
    const int st = KQ_PREP_STRIDE(k) / 4;
#pragma unroll
    for (int t = 0; t < KUG_T; ++t)
        if (t < nr) {
            const uint4* x = sp + t * st;
            const float* f = (const float*)x + k / 4;
            acc[t] += ku_apply<KIND>(w, x + 2 * c, f[c], f + k / 32 + 2 * c);
        }
}

template <int KIND>
__device__ void kug_rows(const u8* W, long n, const uint4* sp, int k, int nr, const unsigned* grid, int lanes, float* acc) {
    const u8* row = W + n * (long)(k / 256) * KQ_BLOCK(KIND);
    for (int c = threadIdx.x & (lanes - 1); c < k / 32; c += lanes) kug_group<KIND>(row, c, sp, k, nr, grid, acc);
}

// grid (tiles, I / 32), 256 threads (8 lanes per feature), shared KUG_T * KQ_PREP_STRIDE(H) words
extern "C" __global__ void moe_grouped_gate_up_kqi(const u64* tab, const float* xs, const unsigned* tiles, float* act,
                                                   int I, int H, int kind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512];
    __shared__ float so[KUG_T][32];
    const unsigned* tl = tiles + 3 * blockIdx.x;
    const int e = tl[0], r0 = tl[1], nr = tl[2], tid = threadIdx.x, st = KQ_PREP_STRIDE(H);
    const uint4* src = (const uint4*)(xs + (long)r0 * st);
    for (int i = tid; i < nr * st / 4; i += 256) sp[i] = src[i];
    ku_stage_grid(kind, grid);
    __syncthreads();
    const u64* te = tab + (long)e * 6;
    const long f = blockIdx.y * 32 + (tid >> 3);
    float g[KUG_T], u[KUG_T];
#pragma unroll
    for (int t = 0; t < KUG_T; ++t) g[t] = u[t] = 0.0f;
#define KU_CALL(N)                                                      \
    kug_rows<N>((const u8*)te[0], f, sp, H, nr, grid, 8, g);            \
    kug_rows<N>((const u8*)te[2], f, sp, H, nr, grid, 8, u)
    KU_SWITCH(kind, KU_CALL)
#undef KU_CALL
#pragma unroll
    for (int t = 0; t < KUG_T; ++t) {
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            g[t] += __shfl_xor_sync(0xffffffff, g[t], off);
            u[t] += __shfl_xor_sync(0xffffffff, u[t], off);
        }
        if ((tid & 7) == 0) so[t][tid >> 3] = g[t] / (1.0f + expf(-g[t])) * u[t];
    }
    __syncthreads();
    for (int t = tid >> 5; t < nr; t += 8)
        kq_prep_warp(so[t][tid & 31], act + (long)(r0 + t) * KQ_PREP_STRIDE(I), I, blockIdx.y);
}

// grid (tiles, H / 16), 256 threads (16 lanes per row), shared KUG_T * KQ_PREP_STRIDE(I) words
extern "C" __global__ void moe_grouped_down_kqi_bf16(const u64* tab, const float* act, const float* wts,
                                                     const unsigned* tiles, u16* y, int I, int H, int kind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512];
    const unsigned* tl = tiles + 3 * blockIdx.x;
    const int e = tl[0], r0 = tl[1], nr = tl[2], tid = threadIdx.x, st = KQ_PREP_STRIDE(I);
    const uint4* src = (const uint4*)(act + (long)r0 * st);
    for (int i = tid; i < nr * st / 4; i += 256) sp[i] = src[i];
    ku_stage_grid(kind, grid);
    __syncthreads();
    const u8* W = (const u8*)tab[(long)e * 6 + 4];
    const long h = blockIdx.y * 16 + (tid >> 4);
    float d[KUG_T];
#pragma unroll
    for (int t = 0; t < KUG_T; ++t) d[t] = 0.0f;
#define KU_CALL(N) kug_rows<N>(W, h, sp, I, nr, grid, 16, d)
    KU_SWITCH(kind, KU_CALL)
#undef KU_CALL
#pragma unroll
    for (int t = 0; t < KUG_T; ++t) {
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) d[t] += __shfl_xor_sync(0xffffffff, d[t], off);
        if ((tid & 15) == 0 && t < nr) BF16::store(y, (long)(r0 + t) * H + h, d[t] * wts[r0 + t]);
    }
}

// grid (ceil((E + 1) / MR_WARPS), T), 256 threads, shared H floats (H a multiple of 256, weights
// 16-byte aligned): a warp per gate row. The block that finishes a token last picks its experts, so
// routing is one launch and nothing waits; `count` [T] starts at 0 and is left at 0. `logits`
// [T, E + 1] is scratch. ids / wts [T, K] as moe_topk gives them (ties go to the lower expert),
// shw [T] = sigmoid(shared gate x). E <= 1024.
#define MR_WARPS 8
// eight consecutive weights
template <class D> struct MrLoad {  // 16-bit types
    uint4 w;
    __device__ __forceinline__ void load(const typename D::T* p) { w = *(const uint4*)p; }
    __device__ __forceinline__ float dot(const float* x) const {
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u16 h[2] = {(u16)(u[i] & 0xffff), (u16)(u[i] >> 16)};
            a += D::load(h, 0) * x[2 * i] + D::load(h, 1) * x[2 * i + 1];
        }
        return a;
    }
};
template <> struct MrLoad<F32> {
    float4 a, b;
    __device__ __forceinline__ void load(const float* p) { a = *(const float4*)p; b = *(const float4*)(p + 4); }
    __device__ __forceinline__ float dot(const float* x) const {
        return a.x * x[0] + a.y * x[1] + a.z * x[2] + a.w * x[3] + b.x * x[4] + b.y * x[5] + b.z * x[6] + b.w * x[7];
    }
};
template <class D>
__device__ void moe_router(const typename D::T* x, const typename D::T* gate, const typename D::T* shg, float* logits,
                           int* count, unsigned* ids, float* wts, float* shw, int E, int K, int H, int norm) {
    extern __shared__ float xs[];
    __shared__ float lg[1025];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.y, rows = E + 1;
    const int r = blockIdx.x * MR_WARPS + warp;
    const bool on = r < E || (r == E && shg);
    const typename D::T* w = r < E ? gate + (long)r * H : shg;
    // the row's first 2048 weights go out before the activations are staged (they do not
    // depend on them): the two loads overlap instead of following each other
    MrLoad<D> v[8];
    const int n0 = min(H, 2048) / 256;
    if (on) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < n0) v[j].load(w + 256 * j + 8 * lane);
    }
    PDL_ENTRY();
    for (int c = tid; c < H; c += 32 * MR_WARPS) xs[c] = D::load(x, (long)t * H + c);
    __syncthreads();
    float* out = logits + (long)t * rows;
    if (on) {
        float a = 0.0f;
        // 8 weights per lane and 8 such loads in flight: one block has to pull the whole gate
        // through one compute unit, and waiting for each load would dominate
        for (int c0 = 0; c0 < H; c0 += 2048) {
            const int n = min(H - c0, 2048) / 256;
            if (c0 > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < n) v[j].load(w + c0 + 256 * j + 8 * lane);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < n) a += v[j].dot(xs + c0 + 256 * j + 8 * lane);
        }
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
        a = D::round(a);
        if (lane == 0) {
            if (r < E) out[r] = a;
            else shw[t] = D::round(1.0f / (1.0f + expf(-a)));
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&count[t], 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) count[t] = 0;
    __shared__ float red[MR_WARPS], topv[16], cv[1024];
    __shared__ int ci[1024], nc;
    if (tid == 0) nc = 0;
    for (int j = tid; j < E; j += 32 * MR_WARPS) lg[j] = *(volatile float*)(out + j);
    __syncthreads();
    // softmax, then the K best (larger first, ties to the lower index) as the warp-wide argmax
    // rounds would pick them: only values at least the least of the 8 warps' maxima can be among
    // the K <= 8 best, and those few are ranked against each other. The sums run in one warp's
    // order (lane-strided, then the xor tree), so the results are the rounds' bit for bit.
    float mx = -3.4e38f;
    for (int j = tid; j < E; j += 32 * MR_WARPS) mx = fmaxf(mx, lg[j]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < MR_WARPS; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float em = -1.0f;
    for (int j = tid; j < E; j += 32 * MR_WARPS) {
        const float e = expf(lg[j] - mx);
        lg[j] = e;
        em = fmaxf(em, e);
    }
    for (int off = 16; off > 0; off >>= 1) em = fmaxf(em, __shfl_xor_sync(0xffffffff, em, off));
    if (lane == 0) red[warp] = em;
    __syncthreads();
    float tau = red[0];
    if (K <= MR_WARPS) {
        for (int w = 1; w < MR_WARPS; ++w) tau = fminf(tau, red[w]);
    } else {
        tau = -1.0f;
    }
    for (int j = tid; j < E; j += 32 * MR_WARPS)
        if (lg[j] >= tau) {
            const int c = atomicAdd(&nc, 1);
            cv[c] = lg[j];
            ci[c] = j;
        }
    __syncthreads();
    const int n = nc;
    for (int c = tid; c < n; c += 32 * MR_WARPS) {
        const float v = cv[c];
        const int j = ci[c];
        int rank = 0;
        for (int d = 0; d < n; ++d) {
            const float u = cv[d];
            rank += (u > v) || (u == v && ci[d] < j);
        }
        if (rank < K) {
            ids[(long)t * K + rank] = (unsigned)j;
            topv[rank] = v;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    float sum = 0.0f;
    for (int j = lane; j < E; j += 32) sum += lg[j];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) {
        float topsum = 0.0f;
        for (int r = 0; r < K; ++r) topsum += topv[r];
        const float inv = 1.0f / (norm ? topsum : sum);
        for (int r = 0; r < K; ++r) wts[(long)t * K + r] = topv[r] * inv;
    }
}

// moe_router as tickets of moe_fused: row block bx of token t; the block that finishes token t
// last picks its experts and counts it in `routed`. xs: H floats of shared memory.
template <class D>
__device__ void moe_router_t(const typename D::T* x, const typename D::T* gate, const typename D::T* shg, float* logits,
                             int* count, unsigned* ids, float* wts, float* shw, int E, int K, int H, int norm, int bx,
                             int t, int nbx, float* xs, unsigned* routed) {
    __shared__ float lg[1025];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rows = E + 1;
    const int r = bx * MR_WARPS + warp;
    const bool on = r < E || (r == E && shg);
    const typename D::T* w = r < E ? gate + (long)r * H : shg;
    // the row's first 2048 weights go out before the activations are staged (they do not
    // depend on them): the two loads overlap instead of following each other
    MrLoad<D> v[8];
    const int n0 = min(H, 2048) / 256;
    if (on) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < n0) v[j].load(w + 256 * j + 8 * lane);
    }
    // (no wait: moe_fused orders the steps itself)
    for (int c = tid; c < H; c += 32 * MR_WARPS) xs[c] = D::load(x, (long)t * H + c);
    __syncthreads();
    float* out = logits + (long)t * rows;
    if (on) {
        float a = 0.0f;
        // 8 weights per lane and 8 such loads in flight: one block has to pull the whole gate
        // through one compute unit, and waiting for each load would dominate
        for (int c0 = 0; c0 < H; c0 += 2048) {
            const int n = min(H - c0, 2048) / 256;
            if (c0 > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < n) v[j].load(w + c0 + 256 * j + 8 * lane);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < n) a += v[j].dot(xs + c0 + 256 * j + 8 * lane);
        }
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
        a = D::round(a);
        if (lane == 0) {
            if (r < E) out[r] = a;
            else shw[t] = D::round(1.0f / (1.0f + expf(-a)));
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&count[t], 1) == nbx - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) count[t] = 0;
    __shared__ float red[MR_WARPS], topv[16], cv[1024];
    __shared__ int ci[1024], nc;
    if (tid == 0) nc = 0;
    for (int j = tid; j < E; j += 32 * MR_WARPS) lg[j] = *(volatile float*)(out + j);
    __syncthreads();
    // softmax, then the K best (larger first, ties to the lower index) as the warp-wide argmax
    // rounds would pick them: only values at least the least of the 8 warps' maxima can be among
    // the K <= 8 best, and those few are ranked against each other. The sums run in one warp's
    // order (lane-strided, then the xor tree), so the results are the rounds' bit for bit.
    float mx = -3.4e38f;
    for (int j = tid; j < E; j += 32 * MR_WARPS) mx = fmaxf(mx, lg[j]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < MR_WARPS; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float em = -1.0f;
    for (int j = tid; j < E; j += 32 * MR_WARPS) {
        const float e = expf(lg[j] - mx);
        lg[j] = e;
        em = fmaxf(em, e);
    }
    for (int off = 16; off > 0; off >>= 1) em = fmaxf(em, __shfl_xor_sync(0xffffffff, em, off));
    if (lane == 0) red[warp] = em;
    __syncthreads();
    float tau = red[0];
    if (K <= MR_WARPS) {
        for (int w = 1; w < MR_WARPS; ++w) tau = fminf(tau, red[w]);
    } else {
        tau = -1.0f;
    }
    for (int j = tid; j < E; j += 32 * MR_WARPS)
        if (lg[j] >= tau) {
            const int c = atomicAdd(&nc, 1);
            cv[c] = lg[j];
            ci[c] = j;
        }
    __syncthreads();
    const int n = nc;
    for (int c = tid; c < n; c += 32 * MR_WARPS) {
        const float v = cv[c];
        const int j = ci[c];
        int rank = 0;
        for (int d = 0; d < n; ++d) {
            const float u = cv[d];
            rank += (u > v) || (u == v && ci[d] < j);
        }
        if (rank < K) {
            ids[(long)t * K + rank] = (unsigned)j;
            topv[rank] = v;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    float sum = 0.0f;
    for (int j = lane; j < E; j += 32) sum += lg[j];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) {
        float topsum = 0.0f;
        for (int r = 0; r < K; ++r) topsum += topv[r];
        const float inv = 1.0f / (norm ? topsum : sum);
        for (int r = 0; r < K; ++r) wts[(long)t * K + r] = topv[r] * inv;
        // this token's ids, weights and shared gate are out
        __threadfence();
        atomicAdd(routed, 1u);
    }
}

// ---- A multi-token step (MTP verify) grouped by expert, for GPUs with cheap launches (NVIDIA) ----
//
// Each block finds the step's distinct experts among the T * K routing ids itself (T * K <= 32: a
// warp's match), so an expert's weights are decoded once for every token routed to it. The work
// items are (expert, super-block, 32-weight group): many independent loads in flight per lane,
// where the kernels above walk a whole super-block per lane.

// warp 0: s_e[u] = the u-th distinct expert (in order of first use), s_m[u] = its pairs (bit t * K + k)
__device__ __forceinline__ void kug_unique(const unsigned* ids, int P, unsigned* s_e, unsigned* s_m, int* s_U) {
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    const bool on = lane < P;
    const unsigned key = on ? ids[lane] : 0x80000000u | lane;
    const unsigned m = __match_any_sync(0xffffffffu, key);
    const bool lead = on && (__ffs(m) - 1) == lane;
    const unsigned leads = __ballot_sync(0xffffffffu, lead);
    if (lead) {
        const int u = __popc(leads & ((1u << lane) - 1u));
        s_e[u] = key;
        s_m[u] = m;
    }
    if (lane == 0) *s_U = __popc(leads);
}

// The tokens of block y's expert: n rows of `src` (row indices), whose results go to rows `dst`.
// y < U: the y-th distinct expert (its pairs t * K + k: act rows t * KT + k); y == P: the shared
// expert (pair K of every token). Returns the weights (or 0: nothing to do).
__device__ __forceinline__ const u8* kug_tokens(const u64* tab, int col, const u8* sh, const unsigned* s_e,
                                                const unsigned* s_m, int U, int y, int T, int K, int KT, int* src,
                                                int* dst, int* n) {
    const int P = T * K;
    int c = 0;
    const u8* W = 0;
    if (y == P) {
        W = sh;
        for (int t = 0; t < T; ++t) {
            src[c] = t * KT + K;
            dst[c++] = P + t;
        }
    } else if (y < U) {
        W = (const u8*)tab[(long)s_e[y] * 6 + col];
        const unsigned m = s_m[y], kmask = (1u << K) - 1u;
        for (int t = 0; t < T; ++t) {
            const unsigned mt = (m >> (t * K)) & kmask;
            if (mt) {
                const int k = __ffs(mt) - 1;
                src[c] = t * KT + k;
                dst[c++] = t * K + k;
            }
        }
    }
    *n = c;
    return W;
}


// moe_fused's form of the two above for up to 64 pairs (T * K <= 64): threads 0..63, the distinct
// experts in order of first use as kug_unique gives them, the pairs of each as a 64-bit mask
#define MF_MAXP 64
__device__ __forceinline__ void kug_unique64(const unsigned* ids, int P, unsigned* s_e, u64* s_m, int* s_U,
                                             int* s_lead) {
    if (P <= 32) {
        // one warp's match (kug_unique)
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        const bool on = lane < P;
        const unsigned key = on ? __ldcg(ids + lane) : 0x80000000u | lane;
        const unsigned m = __match_any_sync(0xffffffffu, key);
        const bool lead = on && (__ffs(m) - 1) == lane;
        const unsigned leads = __ballot_sync(0xffffffffu, lead);
        if (lead) {
            const int u = __popc(leads & ((1u << lane) - 1u));
            s_e[u] = key;
            s_m[u] = m;
        }
        if (lane == 0) *s_U = __popc(leads);
        return;
    }
    // the ids once from L2 (other blocks of the launch may have written them), then shared memory
    __shared__ unsigned s_ids[MF_MAXP];
    const int i = threadIdx.x;
    if (i < P) s_ids[i] = __ldcg(ids + i);
    __syncthreads();
    unsigned key = 0;
    bool lead = false;
    if (i < P) {
        key = s_ids[i];
        lead = true;
        for (int j = 0; j < i; ++j)
            if (s_ids[j] == key) { lead = false; break; }
        s_lead[i] = lead;
    }
    __syncthreads();
    if (i < P && lead) {
        int u = 0;
        for (int j = 0; j < i; ++j) u += s_lead[j];
        u64 m = 0;
        for (int j = i; j < P; ++j)
            if (s_ids[j] == key) m |= 1ull << j;
        s_e[u] = key;
        s_m[u] = m;
    }
    if (i == 0) {
        int c = 0;
        for (int j = 0; j < P; ++j) c += s_lead[j];
        *s_U = c;
    }
}
__device__ __forceinline__ void kug_tokens64(const unsigned* s_e, const u64* s_m, int U, int y, int T, int K,
                                             int KT, int* src, int* dst, int* n) {
    const int P = T * K;
    int c = 0;
    if (y == P) {
        for (int t = 0; t < T; ++t) {
            src[c] = t * KT + K;
            dst[c++] = P + t;
        }
    } else if (y < U) {
        const u64 m = s_m[y], kmask = (1ull << K) - 1ull;
        for (int t = 0; t < T; ++t) {
            const u64 mt = (m >> (t * K)) & kmask;
            if (mt) {
                const int k = __ffsll((long long)mt) - 1;
                src[c] = t * KT + k;
                dst[c++] = t * K + k;
            }
        }
    }
    *n = c;
}

template <int KIND>
__device__ void kug_feature(const u8* G, const u8* Uw, long f, const uint4* sp, int stride4, int H, int n,
                            const unsigned* grid, float* so, int slot) {
    const int lane = threadIdx.x & 31;
    const long rb = (long)(H / 256) * KQ_BLOCK(KIND);
    float g[8], u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] = u[j] = 0.0f;
    for (int it = G ? lane : (H / 256) * 8; it < (H / 256) * 8; it += 32) {  // (an absent expert adds nothing)
        const int sb = it >> 3, j = it & 7, col = 256 * sb + 32 * j;
        KuW wg, wu;
        ku_decode<KIND>((const unsigned*)(G + f * rb + sb * KQ_BLOCK(KIND)), j, grid, wg);
        ku_decode<KIND>((const unsigned*)(Uw + f * rb + sb * KQ_BLOCK(KIND)), j, grid, wu);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (q >= n) break;
            const uint4* x = sp + q * stride4;
            const float* xf = (const float*)x;
            g[q] += ku_apply<KIND>(wg, x + col / 16, xf[H / 4 + col / 32], xf + H / 4 + H / 32 + col / 16);
            u[q] += ku_apply<KIND>(wu, x + col / 16, xf[H / 4 + col / 32], xf + H / 4 + H / 32 + col / 16);
        }
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q >= n) break;
        float a = g[q], b = u[q];
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, off);
            b += __shfl_xor_sync(0xffffffffu, b, off);
        }
        if (lane == 0) so[q * 32 + slot] = a / (1.0f + expf(-a)) * b;
    }
}

// grid (I / 32, T * K + 1), 512 threads (a warp per two features), shared T * KQ_PREP_STRIDE(H) words: only
// the tokens of the block's expert are staged. T <= 8, T * K <= 32.
extern "C" __global__ void __launch_bounds__(512) moe_gate_up_kqg(const u64* tab, const float* prep, const unsigned* ids,
                                           const u8* shg, const u8* shu, float* act, int T, int K, int KT, int I,
                                           int H, int kind, int skind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512], s_e[32], s_m[32];
    __shared__ int s_U;
    __shared__ float so[8 * 32];
    const int P = T * K, y = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (y == P && shg && threadIdx.x == 0) {
        const long rb = (long)(H / 256) * KQ_BLOCK(skind);
        pdl_prefetch(shg + (long)blockIdx.x * 32 * rb, 32 * rb);
        pdl_prefetch(shu + (long)blockIdx.x * 32 * rb, 32 * rb);
    }
    // late: moe_down_kqe reads the router's ids before its wait
    PDL_ENTRY_LATE();
    kug_unique(ids, P, s_e, s_m, &s_U);
    __syncthreads();
    if (y != P && y >= s_U) return;
    __shared__ int src[8], dst[8], s_n;
    if (threadIdx.x == 0) kug_tokens(tab, 0, shg, s_e, s_m, s_U, y, T, K, KT, src, dst, &s_n);
    const u8* G = y == P ? shg : (const u8*)tab[(long)s_e[y] * 6];
    const u8* Uw = y == P ? shu : (const u8*)tab[(long)s_e[y] * 6 + 2];
    if (y == P && !shg) return;
    const int kd = y == P ? skind : kind, stride4 = KQ_PREP_STRIDE(H) / 4;
    __syncthreads();
    const int n = s_n;
    for (int q = 0; q < n; ++q) {
        const uint4* s = (const uint4*)(prep + (long)(src[q] / KT) * KQ_PREP_STRIDE(H));  // the token's input
        for (int i = threadIdx.x; i < stride4; i += blockDim.x) sp[q * stride4 + i] = s[i];
    }
    ku_stage_grid(kd, grid);
    __syncthreads();
#define KU_CALL(N)                                                                  \
    kug_feature<N>(G, Uw, blockIdx.x * 32 + warp, sp, stride4, H, n, grid, so, warp); \
    kug_feature<N>(G, Uw, blockIdx.x * 32 + 16 + warp, sp, stride4, H, n, grid, so, 16 + warp)
    KU_SWITCH(kd, KU_CALL)
#undef KU_CALL
    __syncthreads();
    if (warp < n) kq_prep_warp(so[warp * 32 + lane], act + (long)src[warp] * KQ_PREP_STRIDE(I), I, blockIdx.x);
}

// grid (H / 64, T * K + 1), 256 threads: 64 rows of one expert, 16 lanes a row, for the expert's tokens
// only (staged in shared memory, T * KQ_PREP_STRIDE(I) words at most). part[dst][h]: the unweighted
// row of each pair (rows t * K + k) and of the shared expert (rows T * K + t); moe_combine_kqg sums
// them. A pair's sum has the same order whatever the step's other tokens.
extern "C" __global__ void moe_down_kqe(const u64* tab, const float* act, const unsigned* ids, const u8* shd, float* part,
                                        int T, int K, int KT, int I, int H, int kind, int skind) {
    extern __shared__ uint4 sp[];
    __shared__ unsigned grid[512], s_e[32], s_m[32];
    __shared__ int s_U;
    const int P = T * K, y = blockIdx.y, tid = threadIdx.x;
    kug_unique(ids, P, s_e, s_m, &s_U);
    __syncthreads();
    if (y != P && y >= s_U) return;
    if (y == P && !shd) return;
    __shared__ int src[8], dst[8], s_n;
    if (tid == 0) kug_tokens(tab, 4, shd, s_e, s_m, s_U, y, T, K, KT, src, dst, &s_n);
    const u8* W = y == P ? shd : (const u8*)tab[(long)s_e[y] * 6 + 4];
    const int kd = y == P ? skind : kind, stride4 = KQ_PREP_STRIDE(I) / 4;
    if (tid == 0 && W) {
        const long rb = (long)(I / 256) * KQ_BLOCK(kd);
        pdl_prefetch(W + (long)blockIdx.x * 64 * rb, 64 * rb);
    }
    // the ids are the router's: moe_gate_up_kqg, launched in between, let this kernel start only
    // after the router had finished (PDL_ENTRY_LATE)
    PDL_ENTRY();
    __syncthreads();
    const int n = s_n;
    for (int q = 0; q < n; ++q) {
        const uint4* s = (const uint4*)(act + (long)src[q] * KQ_PREP_STRIDE(I));
        for (int i = tid; i < stride4; i += 256) sp[q * stride4 + i] = s[i];
    }
    ku_stage_grid(kd, grid);
    __syncthreads();
    const int l = tid & 15, nb = I / 256;
#define KU_CALL(KIND)                                                                                              \
    {                                                                                                              \
        const long rb = (long)nb * KQ_BLOCK(KIND);                                                                 \
        for (int pass = 0; pass < 4; ++pass) {                                                                     \
            const long h = blockIdx.x * 64 + pass * 16 + (tid >> 4);                                               \
            float acc[8];                                                                                          \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) acc[q] = 0.0f;                                           \
            for (int it = W ? l : nb * 8; it < nb * 8; it += 16) {                                                 \
                const int sb = it >> 3, j = it & 7, col = 256 * sb + 32 * j;                                       \
                KuW w;                                                                                             \
                ku_decode<KIND>((const unsigned*)(W + h * rb + sb * KQ_BLOCK(KIND)), j, grid, w);                  \
                _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                                    \
                    if (q >= n) break;                                                                             \
                    const uint4* x = sp + q * stride4;                                                             \
                    const float* xf = (const float*)x;                                                             \
                    acc[q] += ku_apply<KIND>(w, x + col / 16, xf[I / 4 + col / 32], xf + I / 4 + I / 32 + col / 16); \
                }                                                                                                  \
            }                                                                                                      \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                                        \
                if (q >= n) break;                                                                                 \
                float a = acc[q];                                                                                  \
                for (int off = 1; off < 16; off <<= 1) a += __shfl_xor_sync(0xffffffffu, a, off);                  \
                if (l == 0) part[(long)dst[q] * H + h] = a;                                                        \
            }                                                                                                      \
        }                                                                                                          \
    }
    KU_SWITCH(kd, KU_CALL)
#undef KU_CALL
}

// y[t][h] = sum_k wts[t * K + k] * part[t * K + k][h] (+ shw[t] * part[T * K + t][h]); grid ceil(T * H / 256)
template <class D>
__device__ void moe_combine_kqg(const float* part, const float* wts, const float* shw, typename D::T* y, int T, int K,
                                int H, int shared) {
    const long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long)T * H) return;
    const int t = i / H, h = i % H;
    float v = 0.0f;
    for (int k = 0; k < K; ++k) v += wts[t * K + k] * part[(long)(t * K + k) * H + h];
    if (shared) v += shw[t] * part[(long)(T * K + t) * H + h];
    D::store(y, i, v);
}

#define DEFINE_MOE_STEP(SUFFIX, D)                                                                                \
    extern "C" __global__ void moe_down_kqi_##SUFFIX(const u64* tab, const float* act, const unsigned* ids,       \
                                                     const float* wts, const float* shw, const u8* shd, D::T* y,  \
                                                     int K, int KT, int I, int H, int kind, int skind) {          \
        moe_down_kqi<D>(tab, act, ids, wts, shw, shd, y, K, KT, I, H, kind, skind);                               \
    }                                                                                                             \
    extern "C" __global__ void moe_combine_kqg_##SUFFIX(const float* part, const float* wts, const float* shw,    \
                                                        D::T* y, int T, int K, int H, int shared) {               \
        PDL_ENTRY();                                                                                              \
        moe_combine_kqg<D>(part, wts, shw, y, T, K, H, shared);                                                   \
    }                                                                                                             \
    extern "C" __global__ void moe_router_##SUFFIX(const D::T* x, const D::T* gate, const D::T* shg,              \
                                                   float* lg, int* cnt, unsigned* ids, float* wts, float* shw,    \
                                                   int E, int K, int H, int norm) {                               \
        moe_router<D>(x, gate, shg, lg, cnt, ids, wts, shw, E, K, H, norm);                                                \
    }

DEFINE_MOE_STEP(f32, F32)
DEFINE_MOE_STEP(bf16, BF16)
DEFINE_MOE_STEP(f16, F16)

// ---- The whole MoE step in one launch (T <= 8, T * K <= 32) ----
// Blocks loop taking tickets until there are none left (a grid of about what the GPU holds at once,
// so no block is launched for a slot the step does not use): tickets [0, G * S) are gate/up work
// (G = I / 32 blocks of 32 features for slot u = ticket / G; S slots: the shared expert first, whose
// Q8 rows take the longest, then the distinct experts), the rest down work (64 rows of slot u). A
// down ticket waits for the G gate/up tickets of its slot (all taken before it, by running blocks:
// no deadlock); the last down ticket of a 64-column range also sums the range (moe_combine_kqg).
// The last block to finish clears the counters for the next launch.
// cnt: [0] ticket, [1] finished, [2, 2 + 65) gate/up blocks done per slot, [67, 67 + H / 64) down
// blocks done per column range. 256 threads; shared T * KQ_PREP_STRIDE(H) words.
// slot counters: up to 2 token groups of (shared expert + MF_MAXP routed experts)
#define MF_NSLOT (2 * (MF_MAXP + 1))
#define MF_ROUTED (2 + MF_NSLOT)
#define MF_DOWN0 (2 + MF_NSLOT + 1)
__device__ __forceinline__ unsigned mf_load_acquire(const unsigned* p) {
    unsigned v;
#if defined(CARBON_HIP)
    v = *(volatile const unsigned*)p;
    __threadfence();
#else
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

struct MfRoute {  // moe_router's arguments, when moe_fused routes the step itself (x != 0)
    const void* x;
    const void* gate;
    const void* shgate;
    float* logits;
    int* count;
    int E, norm;
};
template <class D, int NGM = 1>
__device__ void moe_fused(const u64* tab, const float* prep, const unsigned* ids, const u8* shg, const u8* shu,
                          const u8* shd, float* act, float* part, typename D::T* yout, unsigned* cnt, int T, int K,
                          int KT, int I, int H, int kind, int kind_dn, int skind, int skind_dn,
                          const MfRoute& rt) {
    extern __shared__ uint4 mf_sp[];
    __shared__ unsigned grid[512], s_e[NGM][MF_MAXP];
    __shared__ u64 s_m[NGM][MF_MAXP];
    __shared__ int s_lead[MF_MAXP];
    __shared__ int s_U[NGM], s_ticket, src[8], dst[8], s_n, s_last;
    __shared__ float so[8 * 32];
    const int P = T * K, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gub = I / 32, nhb = H / 64;
    const bool has_sh = shg != 0;
    // more than 8 tokens: two groups (tokens [0, T0) and [T0, T)), each with its own slots, as two
    // launches of at most 8 tokens would run them; slots: the groups' shared experts, then group
    // 0's routed experts, then group 1's
    // (NGM = 1: one group, the kernel the steps of at most 8 tokens run)
    const int NG = (NGM == 2 && T > 8) ? 2 : 1, T0 = NGM == 1 ? T : (T + NG - 1) / NG;
    // with rt.x: the router's row blocks are the first R tickets (moe_router_t), then the shared
    // expert's gate/up (which needs no routing); a block's first later ticket waits until every
    // token is routed (cnt[MF_ROUTED] == T: those tickets were all taken before, by running blocks)
    const int nbx = rt.x ? (rt.E + 1 + MR_WARPS - 1) / MR_WARPS : 0, R = nbx * T;
    // tickets only for the step's live slots: S = the distinct experts (+ the shared one)
    const int sh0 = has_sh ? 1 : 0, NSH = NG * sh0;
    int U0 = 0, U1 = 0, S = 0, ngl = 0, ntot = 0x7fffffff;
    bool routed = false;
    // slot ys -> group g, the group's slot y (its P for the shared expert), and the group's tokens
    auto slot = [&](int ys, int& g, int& y, int& tok0, int& Tg) {
        if (ys < NSH) {
            g = ys;
        } else {
            const int e = ys - NSH;
            g = (NGM == 2 && NG == 2 && e >= U0) ? 1 : 0;
        }
        if (NGM == 1) g = 0;
        tok0 = g * T0;
        Tg = g == 0 ? T0 : T - T0;
        y = ys < NSH ? Tg * K : ys - NSH - (g ? U0 : 0);
    };
    // the slot's tokens (kug_tokens64 on the group), as rows of the whole step
    auto tokens = [&](int g, int y, int tok0, int Tg) {
        const int Pg = Tg * K;
        kug_tokens64(s_e[g], s_m[g], g ? U1 : U0, y, Tg, K, KT, src, dst, &s_n);
        if (NGM == 1) return;
        for (int q = 0; q < s_n; ++q) {
            src[q] += tok0 * KT;
            dst[q] = y == Pg ? P + tok0 + (dst[q] - Pg) : dst[q] + tok0 * K;
        }
    };
    for (;;) {
    if (tid == 0) s_ticket = (int)atomicAdd(&cnt[0], 1u);
    __syncthreads();
    const int traw = s_ticket;
    if (traw < R) {
        moe_router_t<D>((const typename D::T*)rt.x, (const typename D::T*)rt.gate, (const typename D::T*)rt.shgate,
                        rt.logits, rt.count, (unsigned*)ids, (float*)ids + P, (float*)ids + 2 * P, rt.E, K, H,
                        rt.norm, traw % nbx, traw / nbx, nbx, (float*)mf_sp, &cnt[MF_ROUTED]);
        __syncthreads();
        continue;
    }
    const int ticket = traw - R;
    if (!routed && ticket >= gub * NSH) {
        if (rt.x && tid == 0)
            while (mf_load_acquire(&cnt[MF_ROUTED]) < (unsigned)T) __nanosleep(64);
        __syncthreads();
        for (int g = 0; g < (NGM == 1 ? 1 : NG); ++g) {
            kug_unique64(ids + g * T0 * K, (g == 0 ? T0 : T - T0) * K, s_e[g], s_m[g], &s_U[g], s_lead);
            __syncthreads();
        }
        U0 = s_U[0];
        U1 = (NGM == 2 && NG == 2) ? s_U[NGM - 1] : 0;
        S = NSH + U0 + U1;
        ngl = gub * S;
        ntot = ngl + nhb * S;
        routed = true;
    }
    if (ticket >= ntot) break;
    if (!routed || ticket < ngl) {
        // ---- gate/up: slot y, features bx * 32 .. + 32 ----
        // slot order: the shared expert first (its blocks read the most: Q8 rows), then the routed experts
        const int ys = ticket / gub, bx = ticket % gub;
        int g, y, tok0, Tg;
        slot(ys, g, y, tok0, Tg);
        const bool sh = ys < NSH;
        const bool live = true;
        if (live) {
            if (tid == 0) tokens(g, y, tok0, Tg);
            const u8* G = sh ? shg : (const u8*)tab[(long)s_e[g][y] * 6];
            const u8* Uw = sh ? shu : (const u8*)tab[(long)s_e[g][y] * 6 + 2];
            const int kd = sh ? skind : kind, stride4 = KQ_PREP_STRIDE(H) / 4;
            __syncthreads();
            const int n = s_n;
            for (int q = 0; q < n; ++q) {
                const uint4* s = (const uint4*)(prep + (long)(src[q] / KT) * KQ_PREP_STRIDE(H));
                for (int i = tid; i < stride4; i += blockDim.x) mf_sp[q * stride4 + i] = s[i];
            }
            ku_stage_grid(kd, grid);
            __syncthreads();
#define KU_CALL(N)                                                                                           \
    for (int r = 0; r < 4; ++r)                                                                              \
        kug_feature<N>(G, Uw, bx * 32 + warp + 8 * r, mf_sp, stride4, H, n, grid, so, warp + 8 * r);
            KU_SWITCH(kd, KU_CALL)
#undef KU_CALL
            __syncthreads();
            if (warp < n) kq_prep_warp(so[warp * 32 + lane], act + (long)src[warp] * KQ_PREP_STRIDE(I), I, bx);
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&cnt[2 + ys], 1u);
            }
        }
    } else {
        // ---- down: slot y, rows hb * 64 .. + 64 ----
        const int dt = ticket - ngl, ys = dt / nhb, hb = dt % nhb;
        int g, y, tok0, Tg;
        slot(ys, g, y, tok0, Tg);
        const bool sh = ys < NSH;
        const bool live = true;
        if (live) {
            if (tid == 0) tokens(g, y, tok0, Tg);
            const u8* W = sh ? shd : (const u8*)tab[(long)s_e[g][y] * 6 + 4];
            const int kd = sh ? skind_dn : kind_dn, stride4 = KQ_PREP_STRIDE(I) / 4;
            if (tid == 0)
                while (mf_load_acquire(&cnt[2 + ys]) < (unsigned)gub) {
#if !defined(CARBON_HIP)
                    __nanosleep(64);
#endif
                }
            __syncthreads();
            const int n = s_n;
            for (int q = 0; q < n; ++q) {
                const uint4* s = (const uint4*)(act + (long)src[q] * KQ_PREP_STRIDE(I));
                for (int i = tid; i < stride4; i += 256) mf_sp[q * stride4 + i] = __ldcg(s + i);
            }
            ku_stage_grid(kd, grid);
            __syncthreads();
            const int l = tid & 15, nb = I / 256;
            const uint4* sp = mf_sp;
#define KU_CALL(KIND)                                                                                              \
    {                                                                                                              \
        const long rb = (long)nb * KQ_BLOCK(KIND);                                                                 \
        for (int pass = 0; pass < 4; ++pass) {                                                                     \
            const long h = hb * 64 + pass * 16 + (tid >> 4);                                                       \
            float acc[8];                                                                                          \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) acc[q] = 0.0f;                                           \
            for (int it = W ? l : nb * 8; it < nb * 8; it += 16) {                                                \
                const int sb = it >> 3, j = it & 7, col = 256 * sb + 32 * j;                                       \
                KuW w;                                                                                             \
                ku_decode<KIND>((const unsigned*)(W + h * rb + sb * KQ_BLOCK(KIND)), j, grid, w);                  \
                _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                                    \
                    if (q >= n) break;                                                                             \
                    const uint4* x = sp + q * stride4;                                                             \
                    const float* xf = (const float*)x;                                                             \
                    acc[q] += ku_apply<KIND>(w, x + col / 16, xf[I / 4 + col / 32], xf + I / 4 + I / 32 + col / 16); \
                }                                                                                                  \
            }                                                                                                      \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                                        \
                if (q >= n) break;                                                                                 \
                float a = acc[q];                                                                                  \
                for (int off = 1; off < 16; off <<= 1) a += __shfl_xor_sync(0xffffffffu, a, off);                  \
                if (l == 0) part[(long)dst[q] * H + h] = a;                                                        \
            }                                                                                                      \
        }                                                                                                          \
    }
            KU_SWITCH(kd, KU_CALL)
#undef KU_CALL
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                const unsigned want = (unsigned)S;
                s_last = atomicAdd(&cnt[MF_DOWN0 + hb], 1u) + 1u == want;
            }
            __syncthreads();
            if (s_last) {
                // every slot's rows of this range are written: sum them (moe_combine_kqg's order)
                __threadfence();
                const float* wts = (const float*)ids + P;
                const float* shw = (const float*)ids + 2 * P;
                for (int i = tid; i < T * 64; i += 256) {
                    const int t = i / 64, h = hb * 64 + i % 64;
                    float v = 0.0f;
                    for (int k = 0; k < K; ++k) v += __ldcg(wts + t * K + k) * __ldcg(part + (long)(t * K + k) * H + h);
                    if (has_sh) v += __ldcg(shw + t) * __ldcg(part + (long)(P + t) * H + h);
                    D::store(yout, (long)t * H + h, v);
                }
            }
        }
    }
    // shared memory (s_ticket, the staged rows) is reused by the next ticket
    __syncthreads();
    }
    // the last block out clears the counters (every other block is done with them)
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&cnt[1], 1u) + 1u == gridDim.x) {
            for (int i = 0; i < MF_DOWN0 + nhb; ++i) cnt[i] = 0;
            __threadfence();
        }
    }
}

#define DEFINE_MOE_FUSED(SUFFIX, D)                                                                              \
    extern "C" __global__ void __launch_bounds__(256) moe_fused_##SUFFIX(                                       \
        const u64* tab, const float* prep, const unsigned* ids, const u8* shg, const u8* shu, const u8* shd,     \
        float* act, float* part, D::T* y, unsigned* cnt, int T, int K, int KT, int I, int H, int kind,          \
        int kind_dn, int skind, int skind_dn, const D::T* rx, const D::T* rgate, const D::T* rshg, float* rlg,   \
        int* rcount, int rE, int rnorm) {                                                                        \
        const MfRoute rt{rx, rgate, rshg, rlg, rcount, rE, rnorm};                                               \
        moe_fused<D>(tab, prep, ids, shg, shu, shd, act, part, y, cnt, T, K, KT, I, H, kind, kind_dn, skind,     \
                     skind_dn, rt);                                                                              \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256) moe_fused2_##SUFFIX(                                      \
        const u64* tab, const float* prep, const unsigned* ids, const u8* shg, const u8* shu, const u8* shd,     \
        float* act, float* part, D::T* y, unsigned* cnt, int T, int K, int KT, int I, int H, int kind,          \
        int kind_dn, int skind, int skind_dn, const D::T* rx, const D::T* rgate, const D::T* rshg, float* rlg,   \
        int* rcount, int rE, int rnorm) {                                                                        \
        const MfRoute rt{rx, rgate, rshg, rlg, rcount, rE, rnorm};                                               \
        moe_fused<D, 2>(tab, prep, ids, shg, shu, shd, act, part, y, cnt, T, K, KT, I, H, kind, kind_dn, skind,  \
                        skind_dn, rt);                                                                           \
    }
DEFINE_MOE_FUSED(f32, F32)
DEFINE_MOE_FUSED(bf16, BF16)
DEFINE_MOE_FUSED(f16, F16)
