// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

// K-quant GEMM for multi-token decode steps on integer tensor cores (sm_80+), compiled after
// quant.cu. y[t, r] = sum_c x[t, c] * W[r, c] for up to 8 rows of x at about the cost of one:
// a warp takes 16 weight rows and walks the columns; per 32 (Q4_K) or 16 (Q6_K) columns one
// mma.sync multiplies the 16 rows' codes (u8) with the 8 tokens' 8-bit activations (s8, from
// kq_prep), and the integer sums are scaled per row and sub-block into f32 accumulators.
//
// Fragment layouts (PTX ISA, .row.col, lane = 4 * group + tg):
//   m16n8k32  A[16x32] u8: reg0 row g cols 4tg..+3, reg1 row g+8 same cols,
//                          reg2 row g cols 16+4tg..+3, reg3 row g+8 same cols
//             B[32x8]  s8: reg0 rows 4tg..+3, reg1 rows 16+4tg..+3, column g
//   m16n8k16  A[16x16] u8: reg0 row g cols 4tg..+3, reg1 row g+8 same cols
//             B[16x8]  s8: reg0 rows 4tg..+3, column g
//   C[16x8] s32: c0, c1 row g cols 2tg, 2tg+1; c2, c3 row g+8 same cols
// So a lane owns rows (g, g+8) and tokens (2tg, 2tg+1) of the result and feeds token g's
// activations.
//
// Each super-block of the warp's 16 rows is first copied to shared memory with coalesced loads
// (all issued before the first store): fragments pick 4 bytes out of each row, which from global
// memory touches 16 lines per load and halves the throughput once the weights exceed the cache.

#define KQ_TC_WARPS 4
#define KQ_STAGE_WORDS (Q8B_BLOCK / 4)  // the largest block

// Copy block `blk` (W words) of 16 consecutive rows into st; rows past the end repeat row n-1.
__device__ __forceinline__ void kq_stage(unsigned (*st)[KQ_STAGE_WORDS], const unsigned* data, long r0, long n,
                                         long row_words, int blk, int W, int lane) {
    unsigned t0[16], t1[16], t2[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        long row = r0 + r < n ? r0 + r : n - 1;
        const unsigned* b = data + row * row_words + (long)blk * W;
        t0[r] = b[lane];
        t1[r] = lane + 32 < W ? b[lane + 32] : 0u;
        t2[r] = lane + 64 < W ? b[lane + 64] : 0u;
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        st[r][lane] = t0[r];
        if (lane + 32 < W) st[r][lane + 32] = t1[r];
        if (lane + 64 < W) st[r][lane + 64] = t2[r];
    }
}

__device__ __forceinline__ void kq_mma32(int* c, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// signed codes (Q8)
__device__ __forceinline__ void kq_mma32s(int* c, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void kq_mma16(int* c, const unsigned* a, unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}

__device__ __forceinline__ long kq_minl(long a, long b) { return a < b ? a : b; }
__device__ __forceinline__ int kq_mini(int a, int b) { return a < b ? a : b; }

// The GDN causal conv + SiLU in the epilogue of the qkv projection (kq_gemm_tc_multi_cv): a
// channel's outputs for every token of the step sit in one warp, so the conv (gdn_conv in gdn.cu,
// the same arithmetic in the same order) needs no launch of its own. pool [slots, KM1, C] and taps
// [KM1 + 1, C] of the activation dtype, act [t, C] f32; fresh / idx as gdn_conv's (bit 1: the row
// continues the chain of the row before, bit 0: the chain starts from zero, len in bits 8+).
struct KqCv {
    const void* pool;
    const unsigned* idx;
    const unsigned* fresh;
    const void* taps;
    float* act;
    int km1;
};
#define KQ_CV_MAXK 4

// What the epilogue reads besides the products, loaded before the GEMM (weights and state no
// kernel of the step writes): the channel's taps and the first chain's state.
struct KqCvPre {
    float tp[KQ_CV_MAXK + 1];
    float p[KQ_CV_MAXK];
    unsigned link[8], slot[8];
};

template <class D>
__device__ __forceinline__ void kq_cv_pre(const KqCv& cv, KqCvPre& pre, long r0, int n, int t, int g, int tg) {
    typedef typename D::T T;
    const long c = r0 + g + 8 * (tg & 1);
    const int KM1 = cv.km1;
    const long C = n;
    const bool live = tg < 2 && c < n;
    const T* taps = (const T*)cv.taps;
#pragma unroll
    for (int j = 0; j <= KQ_CV_MAXK; ++j) pre.tp[j] = (live && j <= KM1) ? D::load(taps, (long)j * C + c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        pre.link[j] = j < t ? cv.fresh[j] : 2u;
        pre.slot[j] = j < t ? cv.idx[j] : 0u;
    }
    const bool zero = (pre.link[0] & 1u) != 0;
    const T* src = (const T*)cv.pool + (long)pre.slot[0] * KM1 * C;
#pragma unroll
    for (int m = 0; m < KQ_CV_MAXK; ++m) pre.p[m] = (live && m < KM1 && !zero) ? D::load(src, (long)m * C + c) : 0.0f;
}

template <class D>
__device__ __forceinline__ void kq_cv_epilogue(const KqCv& cv, const KqCvPre& pre, const float* acc, long r0, int n,
                                               int t, int g, int tg) {
    typedef typename D::T T;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        T r;
        D::store(&r, 0, acc[i]);
        v[i] = D::load(&r, 0);
    }
    // lane (g, 0) takes channel r0 + g, lane (g, 1) channel r0 + g + 8: token j of either from
    // lane 4 g + j / 2
    float xs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int sl = 4 * g + (j >> 1);
        const float a0 = __shfl_sync(0xffffffffu, v[0], sl), a1 = __shfl_sync(0xffffffffu, v[1], sl);
        const float a2 = __shfl_sync(0xffffffffu, v[2], sl), a3 = __shfl_sync(0xffffffffu, v[3], sl);
        xs[j] = (tg & 1) ? ((j & 1) ? a3 : a2) : ((j & 1) ? a1 : a0);
    }
    const long c = r0 + g + 8 * (tg & 1);
    if (tg >= 2 || c >= n) return;
    const int KM1 = cv.km1;
    const long C = n;
    T* pool = (T*)cv.pool;
    float tp[KQ_CV_MAXK + 1];
#pragma unroll
    for (int j = 0; j <= KQ_CV_MAXK; ++j) tp[j] = pre.tp[j];
    // the window: the chain's state then its tokens so far, the last KM1 entries
    float p[KQ_CV_MAXK];
#pragma unroll
    for (int j = 0; j < KQ_CV_MAXK; ++j) p[j] = pre.p[j];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= t) break;
        const unsigned link = pre.link[j];
        if (j > 0 && !(link & 2u)) {
            // a chain starts: its state
            const bool zero = (link & 1u) != 0;
            const T* src = pool + (long)pre.slot[j] * KM1 * C;
#pragma unroll
            for (int m = 0; m < KQ_CV_MAXK; ++m) p[m] = (m < KM1 && !zero) ? D::load(src, (long)m * C + c) : 0.0f;
        }
        const float x = xs[j];
        float a = tp[KM1] * x;
#pragma unroll
        for (int m = 0; m < KQ_CV_MAXK; ++m)
            if (m < KM1) a += tp[m] * p[m];
#pragma unroll
        for (int m = 0; m + 1 < KQ_CV_MAXK; ++m)
            if (m + 1 < KM1) p[m] = p[m + 1];
        if (KM1 > 0) p[KM1 - 1] = x;
        T* dst = pool + (long)pre.slot[j] * KM1 * C;
#pragma unroll
        for (int m = 0; m < KQ_CV_MAXK; ++m)
            if (m < KM1) D::store(dst, (long)m * C + c, p[m]);
        cv.act[(long)j * C + c] = a * (1.0f / (1.0f + expf(-a)));
    }
}

// split = 1: each warp of a block takes its own 16 rows and all the columns.
// split = KQ_TC_WARPS: the block's warps share 16 rows and take a quarter of the columns each
// (wide weights with few rows: a warp walks its columns serially), then add up their sums.
// `tile`: the block's (split > 1) or the warp's 16-row tile of this weight.
// NT: 8-token tiles (tokens 8 nt .. 8 nt + 7 in the n8 operand of tile nt); the weights'
// fragments are shared, so up to 16 tokens still read each weight once.
template <class D, int NT = 1>
__device__ __forceinline__ void kq_gemm_tc_tile(const u8* data, const float* prep, typename D::T* y, int n, int k,
                                                int t, int kind, int split, long tile,
                                                unsigned (*stage)[16][KQ_STAGE_WORDS], float (*red)[32][8],
                                                const KqCv* cv = nullptr) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const long r0 = tile * 16;
    if (r0 >= n) return;
    if (lane == 0 && (split == 1 || warp == 0)) {
        const long rb = (long)(k / 256) * KQ_BLOCK(kind);
        pdl_prefetch(data + r0 * rb, kq_minl(16, n - r0) * rb);
    }
    KqCvPre cvp;
    if (NT == 1 && cv && (split == 1 || warp == 0)) kq_cv_pre<D>(*cv, cvp, r0, n, t, lane >> 2, lane & 3);
    PDL_ENTRY();
    // this warp's super-blocks
    const int nblk = k / 256;
    const int blk0 = split > 1 ? (int)((long)nblk * warp / split) : 0;
    const int blk1 = split > 1 ? (int)((long)nblk * (warp + 1) / split) : nblk;
    const int g = lane >> 2, tg = lane & 3;
    unsigned (*st)[KQ_STAGE_WORDS] = stage[warp];
    // tokens past the end read token t-1's scales and are not stored; their activations are zero
    const int stride = KQ_PREP_STRIDE(k);
    const unsigned* xq[NT];
    unsigned live[NT];
    const float* pa[NT];
    const float* pb[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int b8 = 8 * nt;
        const int ta = kq_mini(b8 + 2 * tg, t - 1), tb = kq_mini(b8 + 2 * tg + 1, t - 1);
        xq[nt] = (const unsigned*)(prep + (long)kq_mini(b8 + g, t - 1) * stride);
        live[nt] = b8 + g < t ? 0xffffffffu : 0u;
        pa[nt] = prep + (long)ta * stride + k / 4;
        pb[nt] = prep + (long)tb * stride + k / 4;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    if (kind == 3) {
        // Q8: per 64 columns two k32 products, the codes as stored (words 4 + 16 * pair ...)
        const int bw = Q8B_BLOCK / 4;
        const long row_words = (long)(k / 256) * bw;
        for (int blk = blk0; blk < blk1; ++blk) {
            kq_stage(st, (const unsigned*)data, r0, n, row_words, blk, bw, lane);
            __syncwarp();
            const unsigned* ba = st[g];
            const unsigned* bb = st[g + 8];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int u = blk * 4 + pair;
                const unsigned* qa = ba + 4 + 16 * pair;
                const unsigned* qb = bb + 4 + 16 * pair;
                unsigned lo[4] = {qa[tg], qb[tg], qa[4 + tg], qb[4 + tg]};
                unsigned hi[4] = {qa[8 + tg], qb[8 + tg], qa[12 + tg], qb[12 + tg]};
                const unsigned sa = ba[pair], sb = bb[pair];
                float d1a = f16_to_f32((u16)(sa & 0xffff)), d2a = f16_to_f32((u16)(sa >> 16));
                float d1b = f16_to_f32((u16)(sb & 0xffff)), d2b = f16_to_f32((u16)(sb >> 16));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    unsigned xl[2] = {xq[nt][u * 16 + tg] & live[nt], xq[nt][u * 16 + 4 + tg] & live[nt]};
                    unsigned xh[2] = {xq[nt][u * 16 + 8 + tg] & live[nt], xq[nt][u * 16 + 12 + tg] & live[nt]};
                    int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                    kq_mma32s(cl, lo, xl);
                    kq_mma32s(ch, hi, xh);
                    float xa0 = pa[nt][2 * u], xa1 = pa[nt][2 * u + 1], xb0 = pb[nt][2 * u], xb1 = pb[nt][2 * u + 1];
                    acc[nt][0] += kq_term_q8(d1a, xa0, cl[0]) + kq_term_q8(d2a, xa1, ch[0]);
                    acc[nt][1] += kq_term_q8(d1a, xb0, cl[1]) + kq_term_q8(d2a, xb1, ch[1]);
                    acc[nt][2] += kq_term_q8(d1b, xa0, cl[2]) + kq_term_q8(d2b, xa1, ch[2]);
                    acc[nt][3] += kq_term_q8(d1b, xb0, cl[3]) + kq_term_q8(d2b, xb1, ch[3]);
                }
            }
            __syncwarp();
        }
    } else if (kind != 1) {
        // Q4_K, or Q5_K (kind 2: the codes' fifth bits sit in words 4..11, the nibbles after)
        const int bw = KQ_BLOCK(kind) / 4, qs = KQ_QS(kind) / 4;
        const long row_words = (long)(k / 256) * bw;
        for (int blk = blk0; blk < blk1; ++blk) {
            kq_stage(st, (const unsigned*)data, r0, n, row_words, blk, bw, lane);
            __syncwarp();
            const unsigned* ba = st[g];
            const unsigned* bb = st[g + 8];
            unsigned ha[4] = {ba[0], ba[1], ba[2], ba[3]}, hb[4] = {bb[0], bb[1], bb[2], bb[3]};
            float da = f16_to_f32((u16)(ha[0] & 0xffff)), dma = f16_to_f32((u16)(ha[0] >> 16));
            float db = f16_to_f32((u16)(hb[0] & 0xffff)), dmb = f16_to_f32((u16)(hb[0] >> 16));
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int u = blk * 4 + pair;
                const unsigned* qa = ba + qs + 8 * pair;
                const unsigned* qb = bb + qs + 8 * pair;
                unsigned w[4] = {qa[tg], qb[tg], qa[4 + tg], qb[4 + tg]};
                unsigned lo[4], hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[i] = w[i] & 0x0F0F0F0Fu;
                    hi[i] = (w[i] >> 4) & 0x0F0F0F0Fu;
                }
                if (kind == 2) {
                    unsigned h[4] = {ba[4 + tg], bb[4 + tg], ba[8 + tg], bb[8 + tg]};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lo[i] |= ((h[i] >> (2 * pair)) & 0x01010101u) << 4;
                        hi[i] |= ((h[i] >> (2 * pair + 1)) & 0x01010101u) << 4;
                    }
                }
                float s1a, m1a, s2a, m2a, s1b, m1b, s2b, m2b;
                q4k_scale_min(2 * pair, (const u8*)(ha + 1), da, dma, &s1a, &m1a);
                q4k_scale_min(2 * pair + 1, (const u8*)(ha + 1), da, dma, &s2a, &m2a);
                q4k_scale_min(2 * pair, (const u8*)(hb + 1), db, dmb, &s1b, &m1b);
                q4k_scale_min(2 * pair + 1, (const u8*)(hb + 1), db, dmb, &s2b, &m2b);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    unsigned xl[2] = {xq[nt][u * 16 + tg] & live[nt], xq[nt][u * 16 + 4 + tg] & live[nt]};
                    unsigned xh[2] = {xq[nt][u * 16 + 8 + tg] & live[nt], xq[nt][u * 16 + 12 + tg] & live[nt]};
                    int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                    kq_mma32(cl, lo, xl);
                    kq_mma32(ch, hi, xh);
                    // token ta / tb: scale of each sub-block's activations and their sum
                    const float* sa = pa[nt] + k / 32 + 4 * u;
                    const float* sb = pb[nt] + k / 32 + 4 * u;
                    float xa0 = pa[nt][2 * u], xa1 = pa[nt][2 * u + 1], xb0 = pb[nt][2 * u], xb1 = pb[nt][2 * u + 1];
                    float ya0 = sa[0] + sa[1], ya1 = sa[2] + sa[3], yb0 = sb[0] + sb[1], yb1 = sb[2] + sb[3];
                    acc[nt][0] += kq_term_q4k(s1a, m1a, xa0, ya0, cl[0]) + kq_term_q4k(s2a, m2a, xa1, ya1, ch[0]);
                    acc[nt][1] += kq_term_q4k(s1a, m1a, xb0, yb0, cl[1]) + kq_term_q4k(s2a, m2a, xb1, yb1, ch[1]);
                    acc[nt][2] += kq_term_q4k(s1b, m1b, xa0, ya0, cl[2]) + kq_term_q4k(s2b, m2b, xa1, ya1, ch[2]);
                    acc[nt][3] += kq_term_q4k(s1b, m1b, xb0, yb0, cl[3]) + kq_term_q4k(s2b, m2b, xb1, yb1, ch[3]);
                }
            }
            __syncwarp();
        }
    } else {
        const long row_words = (long)(k / 256) * (Q6K_BLOCK / 4);
        for (int hb2 = 2 * blk0; hb2 < 2 * blk1; ++hb2) {
            const int blk = hb2 >> 1, half = hb2 & 1;
            if (half == 0) {
                __syncwarp();
                kq_stage(st, (const unsigned*)data, r0, n, row_words, blk, Q6K_BLOCK / 4, lane);
                __syncwarp();
            }
            const unsigned* ba = st[g];
            const unsigned* bb = st[g + 8];
            const unsigned* qla = ba + 16 * half;
            const unsigned* qlb = bb + 16 * half;
            // codes of weights 4tg..4tg+3 of each 16-column group j (0..3 within 64 columns:
            // ql words tg, 4+tg, 8+tg, 12+tg; the high bit pairs of groups j and j+2 share a word)
            unsigned la[4] = {qla[tg], qla[4 + tg], qla[8 + tg], qla[12 + tg]};
            unsigned lb[4] = {qlb[tg], qlb[4 + tg], qlb[8 + tg], qlb[12 + tg]};
            unsigned qa[2] = {ba[32 + 8 * half + tg], ba[32 + 8 * half + 4 + tg]};
            unsigned qb[2] = {bb[32 + 8 * half + tg], bb[32 + 8 * half + 4 + tg]};
            const signed char* sca = (const signed char*)(ba + 48) + 8 * half;
            const signed char* scb = (const signed char*)(bb + 48) + 8 * half;
            float da = f16_to_f32((u16)(ba[52] & 0xffff)), db = f16_to_f32((u16)(bb[52] & 0xffff));
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int u = hb2 * 2 + hi, sh = 4 * hi;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // group j: columns u*64 + 16j; j < 2 are the first 32 weights (ql words j,
                    // high bits qh >> sh), j >= 2 the next 32 (ql words j, high bits qh >> (sh+2))
                    const int hs = sh + 2 * (j >> 1);
                    unsigned a[2] = {
                        ((la[j] >> sh) & 0x0F0F0F0Fu) | (((qa[j & 1] >> hs) & 0x03030303u) << 4),
                        ((lb[j] >> sh) & 0x0F0F0F0Fu) | (((qb[j & 1] >> hs) & 0x03030303u) << 4),
                    };
                    // scale index: is (= j & 1) + 2 * which, which = 2 * hi + (j >> 1)
                    const int si = (j & 1) + 4 * hi + 2 * (j >> 1);
                    float fa = da * (float)sca[si], fb = db * (float)scb[si];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int c[4] = {0, 0, 0, 0};
                        kq_mma16(c, a, xq[nt][u * 16 + 4 * j + tg] & live[nt]);
                        float xa = pa[nt][2 * u + (j >> 1)], xb = pb[nt][2 * u + (j >> 1)];
                        float ya = pa[nt][k / 32 + 4 * u + j], yb = pb[nt][k / 32 + 4 * u + j];
                        acc[nt][0] += kq_term_q6k(fa, xa, ya, c[0]);
                        acc[nt][1] += kq_term_q6k(fa, xb, yb, c[1]);
                        acc[nt][2] += kq_term_q6k(fb, xa, ya, c[2]);
                        acc[nt][3] += kq_term_q6k(fb, xb, yb, c[3]);
                    }
                }
            }
        }
    }
    if (split > 1) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) red[warp][lane][4 * nt + e] = acc[nt][e];
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int w = 1; w < KQ_TC_WARPS; ++w)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[nt][e] += red[w][lane][4 * nt + e];
    }
    if (NT == 1 && cv) {
        kq_cv_epilogue<D>(*cv, cvp, acc[0], r0, n, t, g, tg);
        return;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t0 = 8 * nt + 2 * tg;
        if (r0 + g < n) {
            if (t0 < t) D::store(y, (long)t0 * n + r0 + g, acc[nt][0]);
            if (t0 + 1 < t) D::store(y, (long)(t0 + 1) * n + r0 + g, acc[nt][1]);
        }
        if (r0 + g + 8 < n) {
            if (t0 < t) D::store(y, (long)t0 * n + r0 + g + 8, acc[nt][2]);
            if (t0 + 1 < t) D::store(y, (long)(t0 + 1) * n + r0 + g + 8, acc[nt][3]);
        }
    }
}


template <class D, int NT = 1>
__device__ void kq_gemm_tc(const u8* data, const float* prep, typename D::T* y, int n, int k, int t, int kind,
                           int split) {
    __shared__ unsigned stage[KQ_TC_WARPS][16][KQ_STAGE_WORDS];
    __shared__ float red[KQ_TC_WARPS][32][8];
    const long tile = split > 1 ? (long)blockIdx.x : (long)blockIdx.x * KQ_TC_WARPS + threadIdx.x / 32;
    kq_gemm_tc_tile<D, NT>(data, prep, y, n, k, t, kind, split, tile, stage, red);
}

// Up to 4 weights that read the same activations in one launch (see kq_gemv_i8_multi); each
// weight's rows are padded to whole 16-row tiles in the numbering. split > 1: a block's warps
// share one tile, each over a slice of k (more blocks when there are few tiles).
template <class D, int NT = 1>
__device__ void kq_gemm_tc_multi(const u8* d0, const u8* d1, const u8* d2, const u8* d3, const float* prep,
                                 typename D::T* y, int n0, int n1, int n2, int n3, int kinds, int k, int t,
                                 int split, const KqCv* cv = nullptr) {
    __shared__ unsigned stage[KQ_TC_WARPS][16][KQ_STAGE_WORDS];
    __shared__ float red[KQ_TC_WARPS][32][8];
    long tile = split > 1 ? (long)blockIdx.x : (long)blockIdx.x * KQ_TC_WARPS + threadIdx.x / 32;
    const u8* data[4] = {d0, d1, d2, d3};
    const int n[4] = {n0, n1, n2, n3};
    long before = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        long tiles = (n[s] + 15) / 16;
        if (tile < tiles) {
            kq_gemm_tc_tile<D, NT>(data[s], prep, y + before * t, n[s], k, t, (kinds >> (4 * s)) & 15, split, tile, stage, red,
                               s == 0 ? cv : nullptr);
            return;
        }
        tile -= tiles;
        before += n[s];
    }
}

#define DEFINE_KQ_TC_MULTI(SUFFIX, D)                                                                        \
    extern "C" __global__ void kq_gemm_tc_multi_##SUFFIX(const u8* d0, const u8* d1, const u8* d2,           \
                                                         const u8* d3, const float* p, D::T* y, int n0,      \
                                                         int n1, int n2, int n3, int kinds, int k, int t,    \
                                                         int split) {                                         \
        kq_gemm_tc_multi<D>(d0, d1, d2, d3, p, y, n0, n1, n2, n3, kinds, k, t, split);                        \
    }

// kq_gemm_tc_multi with the GDN conv in the first weight's epilogue (KqCv); that weight's rows of
// y are not written
#define DEFINE_KQ_TC_MULTI_CV(SUFFIX, D)                                                                     \
    extern "C" __global__ void kq_gemm_tc_multi_cv_##SUFFIX(                                                  \
        const u8* d0, const u8* d1, const u8* d2, const u8* d3, const float* p, D::T* y, int n0, int n1,     \
        int n2, int n3, int kinds, int k, int t, int split, const void* pool, const unsigned* idx,           \
        const unsigned* fresh, const void* taps, float* act, int km1) {                                       \
        const KqCv cv = {pool, idx, fresh, taps, act, km1};                                                   \
        kq_gemm_tc_multi<D>(d0, d1, d2, d3, p, y, n0, n1, n2, n3, kinds, k, t, split, &cv);                   \
    }

DEFINE_KQ_TC_MULTI_CV(f32, F32)
DEFINE_KQ_TC_MULTI_CV(bf16, BF16)
DEFINE_KQ_TC_MULTI_CV(f16, F16)

DEFINE_KQ_TC_MULTI(f32, F32)
DEFINE_KQ_TC_MULTI(bf16, BF16)
DEFINE_KQ_TC_MULTI(f16, F16)

// 9 to 16 tokens: two n8 tiles per weight fragment
#define DEFINE_KQ_TC_MULTI16(SUFFIX, D)                                                                      \
    extern "C" __global__ void kq_gemm_tc_multi16_##SUFFIX(const u8* d0, const u8* d1, const u8* d2,         \
                                                           const u8* d3, const float* p, D::T* y, int n0,    \
                                                           int n1, int n2, int n3, int kinds, int k, int t,  \
                                                           int split) {                                       \
        kq_gemm_tc_multi<D, 2>(d0, d1, d2, d3, p, y, n0, n1, n2, n3, kinds, k, t, split);                     \
    }
DEFINE_KQ_TC_MULTI16(f32, F32)
DEFINE_KQ_TC_MULTI16(bf16, BF16)
DEFINE_KQ_TC_MULTI16(f16, F16)

#define DEFINE_KQ_TC(SUFFIX, D)                                                                              \
    extern "C" __global__ void kq_gemm_tc_##SUFFIX(const u8* w, const float* p, D::T* y, int n, int k,       \
                                                   int t, int kind, int split) {                              \
        kq_gemm_tc<D>(w, p, y, n, k, t, kind, split);                                                         \
    }

DEFINE_KQ_TC(f32, F32)
DEFINE_KQ_TC(bf16, BF16)
DEFINE_KQ_TC(f16, F16)

#define DEFINE_KQ_TC16(SUFFIX, D)                                                                            \
    extern "C" __global__ void kq_gemm_tc16_##SUFFIX(const u8* w, const float* p, D::T* y, int n, int k,     \
                                                     int t, int kind, int split) {                            \
        kq_gemm_tc<D, 2>(w, p, y, n, k, t, kind, split);                                                      \
    }

DEFINE_KQ_TC16(f32, F32)
DEFINE_KQ_TC16(bf16, BF16)
DEFINE_KQ_TC16(f16, F16)
