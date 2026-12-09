// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// carbon-engine paged-attention decode kernel, compiled at runtime with NVRTC (no CUDA headers).
//
// One block per (sequence, query head); 4 warps split the sequence's KV positions, lanes split
// the head dimension (D/32 elements each). Scores use an online softmax, so nothing of size
// kv_len is materialised; the 4 warp partials are merged through shared memory.

typedef unsigned char u8;
typedef unsigned short u16;

#if defined(CARBON_HIP)
__device__ __forceinline__ float f16_to_f32_a(u16 h) { union { u16 h; _Float16 f; } x; x.h = h; return (float)x.f; }
__device__ __forceinline__ u16 f32_to_f16_a(float f) { union { u16 h; _Float16 f; } x; x.f = (_Float16)f; return x.h; }
#elif !defined(CARBON_HOST_TEST)
__device__ __forceinline__ float f16_to_f32_a(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ u16 f32_to_f16_a(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}
#else
__device__ __forceinline__ float f16_to_f32_a(u16 h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
__device__ __forceinline__ u16 f32_to_f16_a(float f) { _Float16 x = (_Float16)f; u16 h; memcpy(&h, &x, 2); return h; }
#endif

struct AF32 { typedef float T;
    __device__ static float load(const float* p, long i) { return p[i]; }
    __device__ static void store(float* p, long i, float v) { p[i] = v; } };
struct ABF16 { typedef u16 T;
    __device__ static float load(const u16* p, long i) { return __int_as_float(((unsigned)p[i]) << 16); }
    __device__ static void store(u16* p, long i, float v) {
        unsigned u = __float_as_int(v);
        if ((u & 0x7fffffff) > 0x7f800000) { p[i] = (u16)((u >> 16) | 0x40); return; }
        u += 0x7fff + ((u >> 16) & 1);
        p[i] = (u16)(u >> 16);
    } };
struct AF16 { typedef u16 T;
    __device__ static float load(const u16* p, long i) { return f16_to_f32_a(p[i]); }
    __device__ static void store(u16* p, long i, float v) { p[i] = f32_to_f16_a(v); } };

#define ATT_WARPS 4
#define MAX_PER_LANE 8  // head_dim <= 256

// q:      [B, H, D]
// k, v:   [S, KVH, D] (the KV pool, slot-major)
// slots:  concatenated slot tables; starts[b] .. starts[b+1] are sequence b's positions
// out:    [B, H, D]
template <class A>
__device__ void paged_decode(const typename A::T* q, const typename A::T* kc, const typename A::T* vc,
                             const unsigned* slots, const unsigned* starts, typename A::T* out, int H, int KVH,
                             int D, float scale) {
    __shared__ float sm_m[ATT_WARPS];
    __shared__ float sm_l[ATT_WARPS];
    __shared__ float sm_acc[ATT_WARPS][MAX_PER_LANE * 32];

    int b = blockIdx.x / H, h = blockIdx.x % H;
    int kvh = h / (H / KVH);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int per = D / 32;
    unsigned s0 = starts[b], s1 = starts[b + 1];

    float qv[MAX_PER_LANE], acc[MAX_PER_LANE];
    for (int i = 0; i < per; ++i) {
        qv[i] = A::load(q, ((long)b * H + h) * D + lane * per + i) * scale;
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (unsigned j = s0 + warp; j < s1; j += ATT_WARPS) {
        long base = ((long)slots[j] * KVH + kvh) * D + lane * per;
        float s = 0.0f;
        for (int i = 0; i < per; ++i) s += qv[i] * A::load(kc, base + i);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new), p = __expf(s - m_new);
        l = l * corr + p;
        for (int i = 0; i < per; ++i) acc[i] = acc[i] * corr + p * A::load(vc, base + i);
        m = m_new;
    }
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    for (int i = 0; i < per; ++i) sm_acc[warp][lane * per + i] = acc[i];
    __syncthreads();
    if (warp == 0) {
        float mm = sm_m[0];
        for (int w = 1; w < ATT_WARPS; ++w) mm = fmaxf(mm, sm_m[w]);
        float ll = 0.0f;
        float o[MAX_PER_LANE];
        for (int i = 0; i < per; ++i) o[i] = 0.0f;
        for (int w = 0; w < ATT_WARPS; ++w) {
            float c = __expf(sm_m[w] - mm);
            ll += sm_l[w] * c;
            for (int i = 0; i < per; ++i) o[i] += sm_acc[w][lane * per + i] * c;
        }
        float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
        for (int i = 0; i < per; ++i) A::store(out, ((long)b * H + h) * D + lane * per + i, o[i] * inv);
    }
}

#define DEFINE_ATTN(SUFFIX, A)                                                                                \
    extern "C" __global__ void paged_decode_##SUFFIX(const A::T* q, const A::T* k, const A::T* v,            \
                                                     const unsigned* slots, const unsigned* starts, A::T* out, \
                                                     int H, int KVH, int D, float scale) {                    \
        paged_decode<A>(q, k, v, slots, starts, out, H, KVH, D, scale);                                      \
    }

DEFINE_ATTN(f32, AF32)
DEFINE_ATTN(bf16, ABF16)
DEFINE_ATTN(f16, AF16)

// ---- decode without tensor cores over long sequences ----
//
// paged_decode walks a sequence's positions one after the other in each head's block, so every
// position waits for memory. Here a block takes PC_POS positions of one (row, KV head) and all the
// query heads reading that KV head; blocks run at once, and paged_decode_join merges their softmax
// partials. 256 threads = (query head, one of 16 slices of the head dimension): a thread keeps its
// query slice in registers and has the keys and values of PC_SUB positions in flight together. No
// shared memory, so a compute unit overlaps the waits of many blocks. 16-bit types, H / KVH even and
// at most 16, D = 128 or 256.
//   part [B, H, NC, D + 2] f32: the weighted value sum, then max score and weight sum
#ifndef PC_POS
#define PC_POS 64
#endif
#define PC_SUB 8

template <class A> __device__ __forceinline__ float pc_lo(unsigned w) { const u16 h = (u16)(w & 0xffff); return A::load(&h, 0); }
template <class A> __device__ __forceinline__ float pc_hi(unsigned w) { const u16 h = (u16)(w >> 16); return A::load(&h, 0); }
template <> __device__ __forceinline__ float pc_lo<ABF16>(unsigned w) { return __int_as_float(w << 16); }
template <> __device__ __forceinline__ float pc_hi<ABF16>(unsigned w) { return __int_as_float(w & 0xffff0000u); }
template <class A> __device__ __forceinline__ float pc_dot(const uint4& a, const uint4& b) {
    return pc_lo<A>(a.x) * pc_lo<A>(b.x) + pc_hi<A>(a.x) * pc_hi<A>(b.x) + pc_lo<A>(a.y) * pc_lo<A>(b.y) + pc_hi<A>(a.y) * pc_hi<A>(b.y) +
           pc_lo<A>(a.z) * pc_lo<A>(b.z) + pc_hi<A>(a.z) * pc_hi<A>(b.z) + pc_lo<A>(a.w) * pc_lo<A>(b.w) + pc_hi<A>(a.w) * pc_hi<A>(b.w);
}

// grid (NC, B * KVH); W = D / 128 groups of 8 dimensions per thread
template <class A, int W>
__device__ __forceinline__ void pc_chunk(const u16* q, const u16* kc, const u16* vc, const unsigned* slots, unsigned s0,
                                         unsigned end, float* o, int KVH, int kvh, int D, float scale, int r) {
    uint4 qv[W];
    float m = -1e30f, l = 0.0f, acc[8 * W];
#pragma unroll
    for (int u = 0; u < W; ++u) qv[u] = ((const uint4*)q)[r * W + u];
#pragma unroll
    for (int i = 0; i < 8 * W; ++i) acc[i] = 0.0f;
    for (unsigned j0 = s0; j0 < end; j0 += PC_SUB) {
        uint4 k[PC_SUB][W], v[PC_SUB][W];
        float s[PC_SUB];
        // past the end: the last position again, with no weight
#pragma unroll
        for (int j = 0; j < PC_SUB; ++j) {
            const long base = ((long)slots[min(j0 + j, end - 1)] * KVH + kvh) * D;
#pragma unroll
            for (int u = 0; u < W; ++u) {
                k[j][u] = ((const uint4*)(kc + base))[r * W + u];
                v[j][u] = ((const uint4*)(vc + base))[r * W + u];
            }
        }
        float mx = -1e30f;
#pragma unroll
        for (int j = 0; j < PC_SUB; ++j) {
            s[j] = 0.0f;
#pragma unroll
            for (int u = 0; u < W; ++u) s[j] += pc_dot<A>(qv[u], k[j][u]);
        }
#pragma unroll
        for (int off = 1; off < 16; off <<= 1)
#pragma unroll
            for (int j = 0; j < PC_SUB; ++j) s[j] += __shfl_xor_sync(0xffffffff, s[j], off);
#pragma unroll
        for (int j = 0; j < PC_SUB; ++j) {
            s[j] = j0 + j < end ? s[j] * scale : -1e30f;
            mx = fmaxf(mx, s[j]);
        }
        const float m_new = fmaxf(m, mx), corr = __expf(m - m_new);
        l *= corr;
#pragma unroll
        for (int i = 0; i < 8 * W; ++i) acc[i] *= corr;
#pragma unroll
        for (int j = 0; j < PC_SUB; ++j) {
            const float p = j0 + j < end ? __expf(s[j] - m_new) : 0.0f;
            l += p;
#pragma unroll
            for (int u = 0; u < W; ++u) {
                const uint4 x = v[j][u];
                acc[8 * u] += p * pc_lo<A>(x.x);
                acc[8 * u + 1] += p * pc_hi<A>(x.x);
                acc[8 * u + 2] += p * pc_lo<A>(x.y);
                acc[8 * u + 3] += p * pc_hi<A>(x.y);
                acc[8 * u + 4] += p * pc_lo<A>(x.z);
                acc[8 * u + 5] += p * pc_hi<A>(x.z);
                acc[8 * u + 6] += p * pc_lo<A>(x.w);
                acc[8 * u + 7] += p * pc_hi<A>(x.w);
            }
        }
        m = m_new;
    }
#pragma unroll
    for (int i = 0; i < 8 * W; ++i) o[r * 8 * W + i] = acc[i];
    if (r == 0) {
        o[D] = m;
        o[D + 1] = l;
    }
}

template <class A>
__device__ void paged_decode_chunk(const u16* q, const u16* kc, const u16* vc, const unsigned* slots,
                                   const unsigned* starts, float* part, int H, int KVH, int D, float scale, int NC) {
    const int b = blockIdx.y / KVH, kvh = blockIdx.y % KVH, c = blockIdx.x, G = H / KVH;
    const unsigned s0 = starts[b] + c * PC_POS, end = min(starts[b + 1], s0 + PC_POS);
    const int g = threadIdx.x >> 4, r = threadIdx.x & 15;
    if (s0 >= end || g >= G) return;  // whole warps: G is even
    const int h = kvh * G + g;
    q += ((long)b * H + h) * D;
    float* o = part + (((long)b * H + h) * NC + c) * (D + 2);
    if (D == 256) pc_chunk<A, 2>(q, kc, vc, slots, s0, end, o, KVH, kvh, D, scale, r);
    else pc_chunk<A, 1>(q, kc, vc, slots, s0, end, o, KVH, kvh, D, scale, r);
}

// grid B * H, 256 threads, shared 2 NC floats: a thread per output element
template <class A>
__device__ void paged_decode_join(const float* part, const unsigned* starts, u16* out, int H, int D, int NC) {
    extern __shared__ float sm[];
    const int b = blockIdx.x / H, tid = threadIdx.x;
    const int n = ((int)(starts[b + 1] - starts[b]) + PC_POS - 1) / PC_POS;
    const float* p = part + (long)blockIdx.x * NC * (D + 2);
    for (int c = tid; c < n; c += 256) {
        sm[2 * c] = p[(long)c * (D + 2) + D];
        sm[2 * c + 1] = p[(long)c * (D + 2) + D + 1];
    }
    __syncthreads();
    if (tid >= D) return;
    float m = -1e30f, l = 0.0f, o = 0.0f;
    for (int c = 0; c < n; ++c) m = fmaxf(m, sm[2 * c]);
    int c = 0;
    for (; c + 8 <= n; c += 8) {  // eight loads in flight
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = p[(long)(c + i) * (D + 2) + tid];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(sm[2 * (c + i)] - m);
            l += w * sm[2 * (c + i) + 1];
            o += w * v[i];
        }
    }
    for (; c < n; ++c) {
        const float w = __expf(sm[2 * c] - m);
        l += w * sm[2 * c + 1];
        o += w * p[(long)c * (D + 2) + tid];
    }
    A::store(out, (long)blockIdx.x * D + tid, l > 0.0f ? o / l : 0.0f);
}

#define DEFINE_ATTN_CHUNK(SUFFIX, A)                                                                           \
    extern "C" __global__ void paged_decode_chunk_##SUFFIX(const u16* q, const u16* k, const u16* v,           \
                                                           const unsigned* slots, const unsigned* starts,      \
                                                           float* part, int H, int KVH, int D, float scale,    \
                                                           int NC) {                                           \
        paged_decode_chunk<A>(q, k, v, slots, starts, part, H, KVH, D, scale, NC);                             \
    }                                                                                                          \
    extern "C" __global__ void paged_decode_join_##SUFFIX(const float* part, const unsigned* starts, u16* out, \
                                                          int H, int D, int NC) {                              \
        paged_decode_join<A>(part, starts, out, H, D, NC);                                                     \
    }

DEFINE_ATTN_CHUNK(bf16, ABF16)
DEFINE_ATTN_CHUNK(f16, AF16)

// ---- prefill: tiled causal attention over the slot tables (flash-style, nothing O(kv_len)) ----
//
// One block per (query tile, head). The tile's BQ queries, then BK keys/values at a time, are
// staged in shared memory (rows padded by one 32-bit word against bank conflicts). Each of the
// 4 warps owns BQ/4 queries: lane j scores key j, the warp keeps an online softmax per query,
// and lanes split the head dimension (interleaved) for the output accumulation.
//   seqinfo [B, 4]: q_start, q_len, slot_start, kv_len   (the queries are the last q_len positions)
//   tiles   [n, 2]: sequence, first query of a 64-query tile (FP_SUB blocks of FP_BQ queries each)

#define FP_BQ 16
#define FP_TILE 64  // queries per entry of the tile table (shared with the tensor-core kernel)
#define FP_SUB (FP_TILE / FP_BQ)
#define FP_MAXD 256

template <class A, int BK>
__device__ void flash_prefill(const typename A::T* q, const typename A::T* kc, const typename A::T* vc,
                              const unsigned* slots, const unsigned* seqinfo, const unsigned* tiles,
                              typename A::T* out, int H, int KVH, int D, float scale) {
    typedef typename A::T T;
    const int PAD = 4 / sizeof(T);
    const int RS = D + PAD;
    __shared__ T sq[FP_BQ * (FP_MAXD + 2)];
    __shared__ T sk[BK * (FP_MAXD + 2)];
    __shared__ T sv[BK * (FP_MAXD + 2)];
    const int QPW = FP_BQ / ATT_WARPS;  // queries per warp

    int h = blockIdx.x % H, sub = (blockIdx.x / H) % FP_SUB, tile = blockIdx.x / H / FP_SUB;
    int kvh = h / (H / KVH);
    unsigned b = tiles[2 * tile], q0 = tiles[2 * tile + 1] + sub * FP_BQ;
    unsigned q_start = seqinfo[4 * b], q_len = seqinfo[4 * b + 1], s_start = seqinfo[4 * b + 2],
             kv_len = seqinfo[4 * b + 3];
    if (q0 >= q_len) return;  // whole block: past the end of a short last tile
    unsigned prefix = kv_len - q_len;
    int nq = min((int)(q_len - q0), FP_BQ);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int per = D / 32;

    for (int i = threadIdx.x; i < FP_BQ * D; i += blockDim.x) {
        int qi = i / D, d = i % D;
        if (qi < nq) sq[qi * RS + d] = q[((long)(q_start + q0 + qi) * H + h) * D + d];
    }

    float m[QPW], l[QPW], acc[QPW][MAX_PER_LANE];
    for (int a = 0; a < QPW; ++a) {
        m[a] = -1e30f;
        l[a] = 0.0f;
        for (int i = 0; i < MAX_PER_LANE; ++i) acc[a][i] = 0.0f;
    }
    unsigned kv_end = min(kv_len, prefix + q0 + (unsigned)nq);  // causal: last query sees kv_end-1
    for (unsigned k0 = 0; k0 < kv_end; k0 += BK) {
        int nk = min((int)(kv_end - k0), BK);
        __syncthreads();  // previous tile fully consumed (and, first time, the q tile written)
        for (int i = threadIdx.x; i < BK * D; i += blockDim.x) {
            int j = i / D, d = i % D;
            if (j < nk) {
                long row = ((long)slots[s_start + k0 + j] * KVH + kvh) * D + d;
                sk[j * RS + d] = kc[row];
                sv[j * RS + d] = vc[row];
            }
        }
        __syncthreads();
        for (int a = 0; a < QPW; ++a) {
            int qi = warp * QPW + a;
            if (qi >= nq) break;  // uniform per warp
            unsigned qpos = prefix + q0 + qi;
            float s = -1e30f;
            bool valid = lane < nk && k0 + lane <= qpos;
            if (valid) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += A::load(sq, qi * RS + d) * A::load(sk, lane * RS + d);
                s = dot * scale;
            }
            float tmax = s;
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
            float m_new = fmaxf(m[a], tmax);
            float p = valid ? __expf(s - m_new) : 0.0f;
            float corr = __expf(m[a] - m_new);
            float psum = p;
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
            l[a] = l[a] * corr + psum;
            m[a] = m_new;
            for (int i = 0; i < per; ++i) acc[a][i] *= corr;
            for (int j = 0; j < nk; ++j) {
                float pj = __shfl_sync(0xffffffff, p, j);
                for (int i = 0; i < per; ++i) acc[a][i] += pj * A::load(sv, j * RS + lane + 32 * i);
            }
        }
    }
    for (int a = 0; a < QPW; ++a) {
        int qi = warp * QPW + a;
        if (qi >= nq) break;
        float inv = l[a] > 0.0f ? 1.0f / l[a] : 0.0f;
        long base = ((long)(q_start + q0 + qi) * H + h) * D;
        for (int i = 0; i < per; ++i) A::store(out, base + lane + 32 * i, acc[a][i] * inv);
    }
}

// Whether query row `row` (position qpos) sees key `key`: QSA prefill (`qbits` non-null) lets it see
// its selected blocks of R keys and its trailing incomplete block.
__device__ __forceinline__ bool fpw_visible(const unsigned* qbits, int W, int R, unsigned row, unsigned key, unsigned qpos) {
    if (key > qpos) return false;
    if (!qbits) return true;
    const unsigned blk = key / (unsigned)R;
    if (blk >= (qpos + 1) / (unsigned)R) return true;
    return (qbits[(long)row * W + (blk >> 5)] >> (blk & 31)) & 1u;
}

// flash_prefill for 16-bit types and D = 128 or 256: shared memory is read 16 bytes at a time, a
// warp's 4 queries share each key and value it reads, and key tiles no query sees are not loaded.
// grid as flash_prefill's, 128 threads.
#define FPW_BK 32
#define FPW_Q 4
template <class A>
__device__ void flash_prefill_wide(const u16* q, const u16* kc, const u16* vc, const unsigned* slots,
                                   const unsigned* seqinfo, const unsigned* tiles, u16* out, int H, int KVH, int D,
                                   float scale, const unsigned* qbits, int W, int R) {
    __shared__ uint4 sq[FP_BQ * 32], sk[FPW_BK * 32], sv[FPW_BK * 32];
    __shared__ float4 sp[4][FPW_BK];
    __shared__ int any[2];
    const int h = blockIdx.x % H, sub = (blockIdx.x / H) % FP_SUB, tile = blockIdx.x / H / FP_SUB, kvh = h / (H / KVH);
    const unsigned b = tiles[2 * tile], q0 = tiles[2 * tile + 1] + sub * FP_BQ;
    const unsigned q_start = seqinfo[4 * b], q_len = seqinfo[4 * b + 1], s_start = seqinfo[4 * b + 2], kv_len = seqinfo[4 * b + 3];
    if (q0 >= q_len) return;
    const unsigned prefix = kv_len - q_len;
    const int nq = min((int)(q_len - q0), FP_BQ), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, U = D / 8;
    for (int i = tid; i < nq * U; i += 128) sq[i] = ((const uint4*)(q + ((long)(q_start + q0 + i / U) * H + h) * D))[i % U];
    const int wq = nq - warp * FPW_Q;  // this warp's queries (may be <= 0)
    float m[FPW_Q], l[FPW_Q], acc[FPW_Q][8];
#pragma unroll
    for (int a = 0; a < FPW_Q; ++a) {
        m[a] = -1e30f;
        l[a] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[a][i] = 0.0f;
    }
    if (tid == 0) any[0] = any[1] = 0;
    __syncthreads();
    const unsigned kv_end = min(kv_len, prefix + q0 + (unsigned)nq);
    int round = 0;
    for (unsigned k0 = 0; k0 < kv_end; k0 += FPW_BK, round ^= 1) {
        const int nk = min((int)(kv_end - k0), FPW_BK);
        bool vis[FPW_Q], mine = false;
#pragma unroll
        for (int a = 0; a < FPW_Q; ++a) {
            const unsigned r = q0 + warp * FPW_Q + a;
            vis[a] = a < wq && lane < nk && fpw_visible(qbits, W, R, q_start + r, k0 + lane, prefix + r);
            mine = mine || vis[a];
        }
        if (qbits) {
            if (mine) any[round] = 1;
            __syncthreads();
            const int go = any[round];
            if (tid == 0) any[round ^ 1] = 0;
            __syncthreads();
            if (!go) continue;
        }
        for (int i = tid; i < nk * U; i += 128) {
            const long row = ((long)slots[s_start + k0 + i / U] * KVH + kvh) * D;
            sk[i] = ((const uint4*)(kc + row))[i % U];
            sv[i] = ((const uint4*)(vc + row))[i % U];
        }
        __syncthreads();
        float s[FPW_Q];
#pragma unroll
        for (int a = 0; a < FPW_Q; ++a) s[a] = 0.0f;
        if (mine)
            for (int u = 0; u < U; ++u) {
                const uint4 k = sk[lane * U + u];
#pragma unroll
                for (int a = 0; a < FPW_Q; ++a) s[a] += pc_dot<A>(sq[(warp * FPW_Q + a) * U + u], k);
            }
        float p[FPW_Q];
#pragma unroll
        for (int a = 0; a < FPW_Q; ++a) {
            s[a] = vis[a] ? s[a] * scale : -1e30f;
            float mx = s[a];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            const float m_new = fmaxf(m[a], mx), corr = __expf(m[a] - m_new);
            p[a] = vis[a] ? __expf(s[a] - m_new) : 0.0f;
            float ps = p[a];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) ps += __shfl_xor_sync(0xffffffff, ps, off);
            l[a] = l[a] * corr + ps;
            m[a] = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][i] *= corr;
        }
        sp[warp][lane] = make_float4(p[0], p[1], p[2], p[3]);
        __syncthreads();
        if (lane < U)
            for (int j = 0; j < nk; ++j) {
                const uint4 v = sv[j * U + lane];
                const float4 w = sp[warp][j];
                const float pj[4] = {w.x, w.y, w.z, w.w};
                const float f[8] = {pc_lo<A>(v.x), pc_hi<A>(v.x), pc_lo<A>(v.y), pc_hi<A>(v.y),
                                    pc_lo<A>(v.z), pc_hi<A>(v.z), pc_lo<A>(v.w), pc_hi<A>(v.w)};
#pragma unroll
                for (int a = 0; a < FPW_Q; ++a)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[a][i] += pj[a] * f[i];
            }
        __syncthreads();  // the tile is consumed
    }
    if (lane < U)
        for (int a = 0; a < min(wq, FPW_Q); ++a) {
            const float inv = l[a] > 0.0f ? 1.0f / l[a] : 0.0f;
            const long base = ((long)(q_start + q0 + warp * FPW_Q + a) * H + h) * D + 8 * lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) A::store(out, base + i, acc[a][i] * inv);
        }
}

#define DEFINE_PREFILL_WIDE(SUFFIX, A)                                                                         \
    extern "C" __global__ void flash_prefill_wide_##SUFFIX(                                                    \
        const u16* q, const u16* k, const u16* v, const unsigned* slots, const unsigned* seqinfo,              \
        const unsigned* tiles, u16* out, int H, int KVH, int D, float scale, const unsigned* qbits, int W,     \
        int R) {                                                                                               \
        flash_prefill_wide<A>(q, k, v, slots, seqinfo, tiles, out, H, KVH, D, scale, qbits, W, R);             \
    }

DEFINE_PREFILL_WIDE(bf16, ABF16)
DEFINE_PREFILL_WIDE(f16, AF16)

#define DEFINE_PREFILL(SUFFIX, A, BK)                                                                          \
    extern "C" __global__ void flash_prefill_##SUFFIX(const A::T* q, const A::T* k, const A::T* v,            \
                                                      const unsigned* slots, const unsigned* seqinfo,          \
                                                      const unsigned* tiles, A::T* out, int H, int KVH, int D, \
                                                      float scale) {                                          \
        flash_prefill<A, BK>(q, k, v, slots, seqinfo, tiles, out, H, KVH, D, scale);                           \
    }

DEFINE_PREFILL(f32, AF32, 8)
DEFINE_PREFILL(bf16, ABF16, 32)
DEFINE_PREFILL(f16, AF16, 32)
