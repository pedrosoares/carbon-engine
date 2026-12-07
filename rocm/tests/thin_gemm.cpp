// The shim's thin GEMM kernel against a CPU reference, over operations, types, strides and batches.
//   g++ -D__HIP_PLATFORM_AMD__ rocm/tests/thin_gemm.cpp -Ltarget/rocm-toolkit/lib64 -lcublas -lcuda -lnvrtc -lamdhip64 -o /tmp/tg
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
extern "C" {
int cuInit(unsigned); int cuDevicePrimaryCtxRetain(void**, int); int cuCtxSetCurrent(void*);
int cublasCreate_v2(void**); int cublasSetStream_v2(void*, hipStream_t);
int cublasGemmStridedBatchedEx(void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long,
                               const void*, void*, int, int, long long, int, int, int);
}
static float bf(unsigned short h) { unsigned u = (unsigned)h << 16; float f; memcpy(&f, &u, 4); return f; }
static unsigned short tobf(float f) { unsigned u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
int main() {
    void *ctx, *h;
    cuInit(0); cuDevicePrimaryCtxRetain(&ctx, 0); cuCtxSetCurrent(ctx); cublasCreate_v2(&h); cublasSetStream_v2(h, (hipStream_t)2);
    std::mt19937 rng(1); std::normal_distribution<float> N;
    int bad = 0, n_cases = 0;
    int dims[][3] = {{4, 1, 8192}, {256, 1, 8192}, {8192, 1, 256}, {1, 1, 2048}, {3, 70, 33}, {65, 4, 100}, {1, 200, 7}, {2, 2, 1}, {512, 9, 2048}, {2048, 14, 512}, {512, 64, 2048}, {100, 17, 65}, {33, 8, 3}};
    for (auto& d : dims) for (int ta : {0, 1}) for (int tb : {0, 1}) for (int type : {0, 14}) for (int batch : {1, 3}) for (float beta : {0.f, 0.5f}) {
        int m = d[0], n = d[1], k = d[2], lda = (ta ? k : m) + 3, ldb = (tb ? n : k) + 2, ldc = m + 1;
        long sa = (long)lda * (ta ? m : k), sb = (long)ldb * (tb ? k : n), sc = (long)ldc * n;
        std::vector<float> A(sa * batch), B(sb * batch), C(sc * batch);
        auto fill = [&](std::vector<float>& v) { for (auto& x : v) { x = N(rng); if (type == 14) x = bf(tobf(x)); } };
        fill(A); fill(B); fill(C);
        auto up = [&](std::vector<float>& v) { void* p; size_t es = type ? 2 : 4; (void)hipMalloc(&p, v.size() * es);
            if (type) { std::vector<unsigned short> s(v.size()); for (size_t i = 0; i < v.size(); ++i) s[i] = tobf(v[i]); (void)hipMemcpyHtoD((hipDeviceptr_t)p, s.data(), s.size() * 2); }
            else (void)hipMemcpyHtoD((hipDeviceptr_t)p, v.data(), v.size() * 4); return p; };
        void *a = up(A), *b = up(B), *c = up(C); float alpha = 1.25f;
        int r = cublasGemmStridedBatchedEx(h, ta, tb, m, n, k, &alpha, a, type, lda, sa, b, type, ldb, sb, &beta, c, type, ldc, sc, batch, 68, 0);
        (void)hipDeviceSynchronize();
        std::vector<float> G(C.size());
        if (type) { std::vector<unsigned short> s(C.size()); (void)hipMemcpyDtoH(s.data(), (hipDeviceptr_t)c, s.size() * 2); for (size_t i = 0; i < s.size(); ++i) G[i] = bf(s[i]); }
        else (void)hipMemcpyDtoH(G.data(), (hipDeviceptr_t)c, G.size() * 4);
        double worst = 0;
        std::vector<char> inside(C.size());
        for (int z = 0; z < batch; ++z) for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            double s = 0, mag = 0;
            for (int l = 0; l < k; ++l) { double x = (double)A[z * sa + (ta ? l + (long)i * lda : i + (long)l * lda)] * B[z * sb + (tb ? j + (long)l * ldb : l + (long)j * ldb)]; s += x; mag += std::fabs(x); }
            size_t o = z * sc + i + (long)j * ldc; inside[o] = 1;
            double want = alpha * s + beta * C[o];
            worst = std::max(worst, std::fabs(G[o] - want) / (type ? std::fabs(want) / 200 + 1e-5 * mag + 1e-6 : 1e-5 * mag + 1e-6));
        }
        for (size_t o = 0; o < C.size(); ++o) if (!inside[o] && G[o] != C[o]) worst = 1e9;  // padding untouched
        ++n_cases;
        if (r || worst > 1) { ++bad; printf("BAD ta %d tb %d m %d n %d k %d type %d batch %d beta %g: rc %d err %g\n", ta, tb, m, n, k, type, batch, beta, r, worst); }
        (void)hipFree(a); (void)hipFree(b); (void)hipFree(c);
    }
    for (auto& d : {std::array<int, 3>{512, 10, 2048}, {2048, 10, 512}, {512, 32, 2048}, {512, 64, 2048}, {2048, 64, 512}}) {  // speed, bf16
        int m = d[0], n = d[1], k = d[2]; float one = 1, zero = 0; void *a, *b, *c;
        (void)hipMalloc(&a, 2l * m * k); (void)hipMalloc(&b, 2l * n * k); (void)hipMalloc(&c, 2l * m * n);
        for (int r = 0; r < 2; ++r) {
            (void)hipDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) cublasGemmStridedBatchedEx(h, 1, 0, m, n, k, &one, a, 14, k, 0, b, 14, k, 0, &zero, c, 14, m, 0, 1, 68, 0);
            (void)hipDeviceSynchronize();
            if (r) printf("m %d n %d k %d: %.3f ms\n", m, n, k, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200);
        }
        (void)hipFree(a); (void)hipFree(b); (void)hipFree(c);
    }
    printf("%d cases, %d bad\n", n_cases, bad);
    fflush(stdout);
    _Exit(bad != 0);
}
