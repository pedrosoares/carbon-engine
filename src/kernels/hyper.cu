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
    }

DEFINE_HC(f32, F32)
DEFINE_HC(bf16, BF16)
DEFINE_HC(f16, F16)
