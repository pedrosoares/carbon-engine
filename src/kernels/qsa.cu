// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// QSA decode selection (Qwen3.8 sparse attention), one block of QSA_THREADS per sequence.
//
// A sequence with more complete blocks of R tokens than K is restricted to its K best blocks
// plus the trailing partial block; otherwise it attends to every token. Per block j the
// indexer key is the mean of the raw keys of its R tokens, RMS-normed (weights already 1+w),
// then roped at position j*R; its score is sum over the NH indexer query heads of
// relu(q_h . key) / sqrt(D). The best K scores win, ties to the lower block index (the host
// path's order). Selected blocks are written in ascending order, then the partial block.
//
// The output is a slot table for carbon's paged decode kernel: sequence b's selection at
// out_starts[b]..out_starts[b+1]. Its length depends only on the sequence length, so the
// tables have a fixed capacity and a decode step stays CUDA-graph capturable.
//
//   q      [B, NH, D]   indexer queries (normed + roped), model dtype
//   pool   [slots, D]   raw indexer keys, model dtype
//   knorm  [D]          k_layernorm weight (1 + w), model dtype
//   cos/sin [P, HALF]   rope tables, model dtype; the first 2*HALF dims rotate (rotate-half)
//   slots/starts        every sequence's slot table (starts [B+1])
//   bpos/boff           (images, else null) block j of row b ropes at the (t, h, w) position
//                       bpos[3 * (boff[b] + j) ..]: frequency f reads h if f % 3 == 1 and
//                       f < 3 * S1, w if f % 3 == 2 and f < 3 * S2, else t (interleaved mRoPE)
//   scores [B, MAXNB]   f32 scratch
//   out_slots [B*(K+1)*R], out_starts [B+1]

#define QSA_THREADS 256
#define QSA_WARPS (QSA_THREADS / 32)
#define QSA_MAX_D 256
#define QSA_MAX_NH 8
#define QSA_SEL_MAX 1024  // most threads of a select block
#define QSA_U 8           // scores a select thread loads ahead

__device__ __forceinline__ unsigned int qsa_key(float f) {
    unsigned int u = (unsigned int)__float_as_int(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ unsigned qsa_count(unsigned len, int K, int R) {
    return (len / R > (unsigned)K) ? (unsigned)(K * R) + len % R : len;
}

// exclusive scan of v over the block; returns this thread's prefix, *total gets the sum
__device__ int qsa_scan(int v, int* buf, int* total) {
    int t = threadIdx.x;
    buf[t] = v;
    __syncthreads();
    for (int off = 1; off < QSA_THREADS; off <<= 1) {
        int add = t >= off ? buf[t - off] : 0;
        __syncthreads();
        buf[t] += add;
        __syncthreads();
    }
    int incl = buf[t];
    *total = buf[QSA_THREADS - 1];
    __syncthreads();
    return incl - v;
}

// Block-wide exclusive prefix of a 0/1 flag in thread order, from warp ballots: two barriers
// (one count per warp in `wc`, which the caller does not touch between calls). *total = the sum.
__device__ __forceinline__ int qsa_ballot_scan(int flag, int* wc, int* total) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned m = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) wc[warp] = __popc(m);
    __syncthreads();
    int before = __popc(m & ((1u << lane) - 1u)), tot = 0;
    for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
        const int c = wc[w];
        if (w < warp) before += c;
        tot += c;
    }
    __syncthreads();
    *total = tot;
    return before;
}

// Key of block j (one warp): mean of its R raw keys (rounded to the model dtype as the host
// path does), RMS-normed, roped at j*R. Lane l gets dims l, l + 32, ... in rot[]; `k` is a
// D-float scratch of this warp.
// Block-wide exclusive prefix sum of v in thread order (warp shuffles, then the warp totals
// scanned by warp 0; `wb` holds one int per warp). *total = the block's sum.
__device__ __forceinline__ int qsa_block_scan(int v, int* wb, int* total) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wb[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < nw ? wb[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < nw) wb[lane] = w;
    }
    __syncthreads();
    const int before = (warp > 0 ? wb[warp - 1] : 0) + x - v;
    *total = wb[nw - 1];
    __syncthreads();
    return before;
}

template <class D>
__device__ __forceinline__ void qsa_block_key(float* k, const typename D::T* pool, const typename D::T* knorm,
                                              const typename D::T* cosv, const typename D::T* sinv,
                                              const unsigned* sl, int j, int Dm, int HALF, int R, float eps, int lane,
                                              float* rot, const unsigned* bp, int S1, int S2) {
    float ss = 0.0f;
    for (int i = lane; i < Dm; i += 32) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += D::load(pool, (long)sl[j * R + r] * Dm + i);
        typename D::T tmp;
        D::store(&tmp, 0, acc / (float)R);
        float v = D::load(&tmp, 0);
        k[i] = v;
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float inv = rsqrtf(ss / (float)Dm + eps);
    __syncwarp();
    for (int i = lane; i < Dm; i += 32) {
        typename D::T tmp;
        D::store(&tmp, 0, k[i] * inv * D::load(knorm, i));
        k[i] = D::load(&tmp, 0);
    }
    __syncwarp();
    // rope at the block's first position (rotate-half over the first 2*HALF dims)
    // (bp: the block's own (t, h, w) position, each frequency from its axis)
    long pos = (long)j * R;
    for (int i = lane, n = 0; i < Dm; i += 32, ++n) {
        float v = k[i];
        if (i < 2 * HALF) {
            int f = i % HALF;
            if (bp) pos = bp[3 * j + ((f % 3 == 1 && f < 3 * S1) ? 1 : (f % 3 == 2 && f < 3 * S2) ? 2 : 0)];
            float c = D::load(cosv, pos * HALF + f), s = D::load(sinv, pos * HALF + f);
            v = i < HALF ? k[i] * c - k[i + HALF] * s : k[i] * c + k[i - HALF] * s;
            typename D::T tmp;
            D::store(&tmp, 0, v);
            v = D::load(&tmp, 0);
        }
        rot[n] = v;
    }
    __syncwarp();
}

// sum over heads of relu(q_h . key) / sqrt(D), the key as qsa_block_key leaves it (all lanes)
__device__ __forceinline__ float qsa_key_score(const float* sq, const float* rot, int Dm, int NH, int lane) {
    float total = 0.0f;
    for (int h = 0; h < NH; ++h) {
        float d = 0.0f;
        for (int i = lane, n = 0; i < Dm; i += 32, ++n) d += sq[h * Dm + i] * rot[n];
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffff, d, o);
        total += fmaxf(d, 0.0f);
    }
    return total * rsqrtf((float)Dm);
}

// score of block j (one warp) into sc[j]; `sq` = the queries in f32
template <class D>
__device__ __forceinline__ void qsa_block_score(const float* sq, float* k, const typename D::T* pool,
                                                const typename D::T* knorm, const typename D::T* cosv,
                                                const typename D::T* sinv, const unsigned* sl, float* sc, int j,
                                                int Dm, int HALF, int NH, int R, float eps, int lane,
                                                const unsigned* bp, int S1, int S2) {
    float rot[QSA_MAX_D / 32];
    qsa_block_key<D>(k, pool, knorm, cosv, sinv, sl, j, Dm, HALF, R, eps, lane, rot, bp, S1, S2);
    const float v = qsa_key_score(sq, rot, Dm, NH, lane);
    if (lane == 0) sc[j] = v;
    __syncwarp();
}

#define QSA_RG 4  // query rows per scoring block

// grid (ceil(MAXNB / QSA_WARPS), ceil(B / QSA_RG)), QSA_THREADS threads, dynamic shared memory
// QSA_RG * NH * Dm floats: every complete block's score of rows b0 .. b0 + QSA_RG - 1, one warp
// per block j over the whole GPU (the select kernel then only ranks them). A row's block key
// is reused for the next row whose slots of that block are the same (the rows of one sequence's
// multi-token step), so a verify step builds each key once. Rows with no more than K complete
// blocks attend densely and need no scores.
template <class D>
__device__ void qsa_score(const typename D::T* q, const typename D::T* pool, const typename D::T* knorm,
                          const typename D::T* cosv, const typename D::T* sinv, const unsigned* slots,
                          const unsigned* starts, float* scores, int NH, int Dm, int HALF, int K, int R, int MAXNB,
                          float eps, int B, const unsigned* bpos, const unsigned* boff, int S1, int S2) {
    extern __shared__ float sq[];  // [QSA_RG][NH * Dm]
    __shared__ float sk[QSA_WARPS][QSA_MAX_D];
    const int b0 = blockIdx.y * QSA_RG, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int nrow = min(QSA_RG, B - b0);
    unsigned s0[QSA_RG];
    int nb[QSA_RG], maxnb = 0;
#pragma unroll
    for (int r = 0; r < QSA_RG; ++r) {
        s0[r] = 0;
        nb[r] = 0;
        if (r < nrow) {
            s0[r] = starts[b0 + r];
            const int n = (int)((starts[b0 + r + 1] - s0[r]) / R);
            nb[r] = n > K ? n : 0;
            maxnb = max(maxnb, nb[r]);
        }
    }
    if ((int)blockIdx.x * QSA_WARPS >= maxnb) return;
    for (int i = t; i < nrow * NH * Dm; i += QSA_THREADS) sq[i] = D::load(q, (long)b0 * NH * Dm + i);
    __syncthreads();
    // the grid is capped (not sized by the pool): blocks walk the block keys gridDim.x apart
    for (int bx = blockIdx.x; bx * QSA_WARPS < maxnb; bx += gridDim.x) {
    const int j = bx * QSA_WARPS + warp;
    if (j >= maxnb) break;
    float rot[QSA_MAX_D / 32];
    const unsigned* have = nullptr;  // the slot table rot[] was built from
#pragma unroll
    for (int r = 0; r < QSA_RG; ++r) {
        if (r >= nrow || j >= nb[r]) continue;
        const unsigned* sl = slots + s0[r];
        bool same = have != nullptr;
        for (int i = 0; same && i < R; ++i) same = sl[j * R + i] == have[j * R + i];
        if (!same) {
            const unsigned* bp = bpos ? bpos + 3L * boff[b0 + r] : nullptr;
            qsa_block_key<D>(sk[warp], pool, knorm, cosv, sinv, sl, j, Dm, HALF, R, eps, lane, rot, bp, S1, S2);
            have = sl;
        }
        const float v = qsa_key_score(sq + r * NH * Dm, rot, Dm, NH, lane);
        if (lane == 0) scores[(long)(b0 + r) * MAXNB + j] = v;
    }
    }
}

template <class D>
__device__ void qsa_select(const typename D::T* q, const typename D::T* pool, const typename D::T* knorm,
                           const typename D::T* cosv, const typename D::T* sinv, const unsigned* slots,
                           const unsigned* starts, float* scores, unsigned* out_slots, unsigned* out_starts,
                           int NH, int Dm, int HALF, int K, int R, int MAXNB, float eps, int scored,
                           const unsigned* bpos, const unsigned* boff, int S1, int S2) {
    __shared__ float sq[QSA_MAX_NH * QSA_MAX_D];
    __shared__ float sk[QSA_SEL_MAX / 32][QSA_MAX_D];
    __shared__ unsigned hist[256];
    __shared__ int scan[2 * (QSA_SEL_MAX / 32)];
    __shared__ int misc[4];
    const int b = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int NT = blockDim.x, NW = NT / 32;
    const unsigned s0 = starts[b], len = starts[b + 1] - s0;
    const unsigned* sl = slots + s0;
    const int nb = (int)(len / R);
    unsigned off = 0;
    for (int i = 0; i < b; ++i) off += qsa_count(starts[i + 1] - starts[i], K, R);
    if (t == 0) {
        if (b == 0) out_starts[0] = 0;
        out_starts[b + 1] = off + qsa_count(len, K, R);
    }
    unsigned* out = out_slots + off;
    if (nb <= K) {  // dense: the whole history
        for (unsigned i = t; i < len; i += NT) out[i] = sl[i];
        return;
    }
    if (!scored) {
        for (int i = t; i < NH * Dm; i += NT) sq[i] = D::load(q, (long)b * NH * Dm + i);
        __syncthreads();
        const unsigned* bp = bpos ? bpos + 3L * boff[b] : nullptr;
        for (int j = warp; j < nb; j += NW) qsa_block_score<D>(sq, sk[warp], pool, knorm, cosv, sinv, sl, scores + (long)b * MAXNB, j, Dm, HALF, NH, R, eps, lane, bp, S1, S2);
    }
    __syncthreads();
    const float* sc = scores + (long)b * MAXNB;

    // key of the K-th largest score (8-bit radix select), and how many of its ties to take
    unsigned prefix = 0, mask = 0;
    int remaining = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        // equal digits of a warp are counted with one atomic (most scores share the top
        // digits: per-element atomics on a few counters serialise)
        // (QSA_U scores loaded per thread before any is used: one memory latency per QSA_U)
        for (int base = 0; base < nb; base += NT * QSA_U) {
            unsigned kk[QSA_U];
#pragma unroll
            for (int u = 0; u < QSA_U; ++u) {
                const int j = base + u * NT + t;
                kk[u] = j < nb ? qsa_key(sc[j]) : 0u;
            }
#pragma unroll
            for (int u = 0; u < QSA_U; ++u) {
                const int j = base + u * NT + t;
                const unsigned dg = (j < nb && (kk[u] & mask) == prefix) ? (kk[u] >> shift) & 255u : 256u;
                const unsigned m = __match_any_sync(0xffffffffu, dg);
                if (dg != 256u && lane == __ffs(m) - 1) atomicAdd(&hist[dg], (unsigned)__popc(m));
            }
        }
        __syncthreads();
        // the digit where the count from the top reaches `remaining`: a suffix scan of the
        // histogram over the first 8 warps (thread i holds digit 255 - i)
        unsigned c = 0, x = 0;
        if (t < 256) {
            c = hist[255 - t];
            x = c;
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) scan[warp] = (int)x;
        }
        __syncthreads();
        if (t < 256) {
            unsigned incl = x;
            for (int w = 0; w < warp; ++w) incl += (unsigned)scan[w];
            const unsigned excl = incl - c;
            if (excl < (unsigned)remaining && (unsigned)remaining <= incl) {
                misc[0] = 255 - t;
                misc[1] = remaining - (int)excl;
            }
        }
        __syncthreads();
        prefix |= ((unsigned)misc[0]) << shift;
        mask |= 255u << shift;
        remaining = misc[1];
        __syncthreads();
    }
    // `remaining` blocks equal to the threshold are taken, lowest index first. Each thread takes
    // a contiguous slice of the blocks: its ties' rank and its output position come from two
    // block scans, so the selection is written in index order with a handful of barriers.
    const int seg = (nb + NT - 1) / NT, j0 = min(nb, t * seg), j1 = min(nb, j0 + seg);
    int ceq = 0, cgt = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned key = qsa_key(sc[j]);
        ceq += key == prefix;
        cgt += key > prefix;
    }
    int tot;
    const int eq_before = qsa_block_scan(ceq, scan, &tot);
    // the slice's ties are taken while their rank is below `remaining`
    int ctake = cgt + max(0, min(ceq, remaining - eq_before));
    int at = qsa_block_scan(ctake, scan, &tot);
    for (int j = j0, rank = eq_before; j < j1 && ctake > 0; ++j) {
        const unsigned key = qsa_key(sc[j]);
        bool take = key > prefix;
        if (key == prefix) take = rank++ < remaining;
        if (take) {
            for (int r = 0; r < R; ++r) out[(long)at * R + r] = sl[j * R + r];
            ++at;
            --ctake;
        }
    }
    for (unsigned i = t; i < len - (unsigned)nb * R; i += NT) out[(long)K * R + i] = sl[nb * R + i];
}

#define DEFINE_QSA(SUFFIX, D)                                                                                  \
    extern "C" __global__ void qsa_select_##SUFFIX(                                                            \
        const D::T* q, const D::T* pool, const D::T* knorm, const D::T* cosv, const D::T* sinv,               \
        const unsigned* slots, const unsigned* starts, float* scores, unsigned* out_slots, unsigned* out_starts, \
        int NH, int Dm, int HALF, int K, int R, int MAXNB, float eps, int scored, const unsigned* bpos,         \
        const unsigned* boff, int S1, int S2) {                                                                \
        qsa_select<D>(q, pool, knorm, cosv, sinv, slots, starts, scores, out_slots, out_starts, NH, Dm, HALF, K, \
                      R, MAXNB, eps, scored, bpos, boff, S1, S2);                                              \
    }                                                                                                          \
    extern "C" __global__ void qsa_score_##SUFFIX(const D::T* q, const D::T* pool, const D::T* knorm,          \
                                                  const D::T* cosv, const D::T* sinv, const unsigned* slots,   \
                                                  const unsigned* starts, float* scores, int NH, int Dm,       \
                                                  int HALF, int K, int R, int MAXNB, float eps, int B,         \
                                                  const unsigned* bpos, const unsigned* boff, int S1, int S2) { \
        qsa_score<D>(q, pool, knorm, cosv, sinv, slots, starts, scores, NH, Dm, HALF, K, R, MAXNB, eps, B, bpos, \
                     boff, S1, S2);                                                                            \
    }

DEFINE_QSA(f32, F32)
DEFINE_QSA(bf16, BF16)
DEFINE_QSA(f16, F16)

// QSA prefill selection: per query row of a chunk, its best K visible blocks as a bitmask.
// Query i sits at position first + i and sees its (first + i + 1) / R complete blocks; with no
// more than K of them every one is set (the whole history). Same order as the decode kernel:
// best K scores, ties to the lower block index.
//
//   scores [N, NB]  f32, block scores (sum over heads of relu(q . key) / sqrt(D))
//   bits   [N, W]   u32, W = ceil(NB / 32), written whole
extern "C" __global__ void qsa_topk_bits(const float* scores, unsigned* bits, int NB, int W, int K, int R,
                                         int first) {
    __shared__ unsigned hist[256];
    __shared__ int scan[QSA_THREADS];
    __shared__ int misc[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const float* sc = scores + (long)row * NB;
    unsigned* out = bits + (long)row * W;
    int vis = (first + row + 1) / R;
    if (vis > NB) vis = NB;
    for (int w = t; w < W; w += QSA_THREADS) {
        int lo = w * 32;
        unsigned v = 0u;
        if (vis <= K && lo < vis) v = (vis - lo >= 32) ? 0xffffffffu : ((1u << (vis - lo)) - 1u);
        out[w] = v;
    }
    if (vis <= K) return;
    __syncthreads();
    unsigned prefix = 0, mask = 0;
    int remaining = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += QSA_THREADS) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < vis; base += QSA_THREADS) {
            const int j = base + t;
            const unsigned key = j < vis ? qsa_key(sc[j]) : 0u;
            const unsigned dg = (j < vis && (key & mask) == prefix) ? (key >> shift) & 255u : 256u;
            const unsigned m = __match_any_sync(0xffffffffu, dg);
            if (dg != 256u && (int)(threadIdx.x % 32) == __ffs(m) - 1) atomicAdd(&hist[dg], (unsigned)__popc(m));
        }
        __syncthreads();
        if (t == 0) {
            int digit = 0;
            for (int d = 255; d >= 0; --d) {
                if (remaining <= (int)hist[d]) {
                    digit = d;
                    break;
                }
                remaining -= (int)hist[d];
            }
            misc[0] = digit;
            misc[1] = remaining;
        }
        __syncthreads();
        prefix |= ((unsigned)misc[0]) << shift;
        mask |= 255u << shift;
        remaining = misc[1];
        __syncthreads();
    }
    int ties = 0;
    for (int base = 0; base < vis; base += QSA_THREADS) {
        int j = base + t;
        unsigned key = j < vis ? qsa_key(sc[j]) : 0u;
        int eq = (j < vis && key == prefix) ? 1 : 0;
        int nt;
        int eq_before = qsa_ballot_scan(eq, scan, &nt);
        if (j < vis && (key > prefix || (eq && ties + eq_before < remaining))) atomicOr(&out[j >> 5], 1u << (j & 31));
        ties += nt;
    }
}

// Additive attention mask [N, L] (f32) from qsa_topk_bits rows: 0 for the selected blocks' tokens
// and the trailing partial block up to the query, `neg` elsewhere (including the future).
extern "C" __global__ void qsa_bits_mask(const unsigned* bits, float* mask, int W, int L, int R, int first,
                                         float neg) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= L) return;
    const int pos = first + row;
    float v = neg;
    if (j <= pos) {
        int blk = j / R;
        if (blk >= (pos + 1) / R || ((bits[(long)row * W + (blk >> 5)] >> (blk & 31)) & 1u)) v = 0.0f;
    }
    mask[(long)row * L + j] = v;
}

// grid (ceil(NB / 256), N): out[n, j] = scale * sum_h relu(x[n * NH + h, j]), the prefill
// indexer's block scores from the per-head products (f32).
extern "C" __global__ void qsa_head_relu_sum(const float* x, float* out, int NH, int NB, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const long n = blockIdx.y;
    if (j >= NB) return;
    float acc = 0.0f;
    for (int h = 0; h < NH; ++h) acc += fmaxf(x[(n * NH + h) * NB + j], 0.0f);
    out[n * NB + j] = acc * scale;
}
