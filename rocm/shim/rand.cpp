// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// libcurand.so: candle's rand / randn (tests and dummy weights only). Drawn on the host and
// copied over, so no rocRAND dependency.
#include <hip/hip_runtime.h>
#include <random>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))
extern "C" hipStream_t carbon_hip_stream(hipStream_t);  // driver.cpp
struct Gen { std::mt19937_64 rng; hipStream_t stream = nullptr; };

template <class T, class D> static int fill(Gen* g, T* out, size_t n, D dist) {
    std::vector<T> v(n);
    for (auto& x : v) x = dist(g->rng);
    if (hipStreamSynchronize(g->stream) != hipSuccess) return 400;
    return hipMemcpyHtoD((hipDeviceptr_t)out, v.data(), n * sizeof(T)) == hipSuccess ? 0 : 400;
}
API int curandCreateGenerator(Gen** g, int) { *g = new Gen; return 0; }
API int curandDestroyGenerator(Gen* g) { delete g; return 0; }
API int curandSetStream(Gen* g, hipStream_t s) { g->stream = carbon_hip_stream(s); return 0; }
API int curandSetPseudoRandomGeneratorSeed(Gen* g, unsigned long long s) { g->rng.seed(s); return 0; }
API int curandSetGeneratorOffset(Gen* g, unsigned long long o) { g->rng.discard(o); return 0; }
API int curandGenerateUniform(Gen* g, float* p, size_t n) { return fill(g, p, n, std::uniform_real_distribution<float>()); }
API int curandGenerateUniformDouble(Gen* g, double* p, size_t n) { return fill(g, p, n, std::uniform_real_distribution<double>()); }
API int curandGenerateNormal(Gen* g, float* p, size_t n, float m, float s) { return fill(g, p, n, std::normal_distribution<float>(m, s)); }
API int curandGenerateNormalDouble(Gen* g, double* p, size_t n, double m, double s) { return fill(g, p, n, std::normal_distribution<double>(m, s)); }
