// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// libcublas.so on rocBLAS: the GEMMs candle calls.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstring>

#define API extern "C" __attribute__((visibility("default")))
extern "C" hipStream_t carbon_hip_stream(hipStream_t);  // driver.cpp
static int rc(rocblas_status s, const char* what) {
    if (s == rocblas_status_success || s == rocblas_status_size_unchanged || s == rocblas_status_size_increased) return 0;
    if (getenv("CARBON_HIP_TRACE")) fprintf(stderr, "[carbon-hip] %s: %s\n", what, rocblas_status_to_string(s));
    return 14;  // CUBLAS_STATUS_INTERNAL_ERROR
}
static rocblas_operation op(int o) {
    return o == 0 ? rocblas_operation_none : o == 1 ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;
}
static rocblas_datatype dt(int t) {  // cudaDataType_t
    switch (t) {
    case 0: return rocblas_datatype_f32_r;
    case 1: return rocblas_datatype_f64_r;
    case 2: return rocblas_datatype_f16_r;
    case 14: return rocblas_datatype_bf16_r;
    default: return rocblas_datatype_invalid;
    }
}

// rocBLAS takes ~1 ms for a bf16 matrix-vector product on RDNA2 whatever its size, and decode steps
// run dozens. Products with few columns or rows go to this kernel instead: one block per output
// element, f32 accumulation, one rounding.
static const char THIN_SRC[] = R"SRC(
typedef unsigned short u16;
struct F32 { typedef float T; static __device__ float ld(float v) { return v; } static __device__ float st(float v) { return v; } };
struct F16 { typedef u16 T;
    static __device__ float ld(u16 h) { union { u16 h; _Float16 f; } x; x.h = h; return (float)x.f; }
    static __device__ u16 st(float f) { union { u16 h; _Float16 f; } x; x.f = (_Float16)f; return x.h; } };
struct BF16 { typedef u16 T;
    static __device__ float ld(u16 h) { return __int_as_float((int)((unsigned)h << 16)); }
    static __device__ u16 st(float f) {
        unsigned u = (unsigned)__float_as_int(f);
        if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40);
        u += 0x7fff + ((u >> 16) & 1);
        return (u16)(u >> 16);
    } };
// c[i + j ldc] = alpha sum_l a[i ai + l al] b[j bj + l bl] + beta c, per batch entry
template <class D> __device__ __forceinline__ void thin(const typename D::T* a, const typename D::T* b, typename D::T* c, long ai, long al,
                                        long sa, long bj, long bl, long sb, long ldc, long sc, int m, int k, float alpha, float beta) {
    __shared__ float part[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nt = blockDim.x;
    const long o = blockIdx.x, i = o % m, j = o / m, z = blockIdx.y;
    a += z * sa + i * ai;
    b += z * sb + j * bj;
    float v = 0;
    for (int l = threadIdx.x; l < k; l += nt) v += D::ld(a[l * al]) * D::ld(b[l * bl]);
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        v = 0;
        for (int w = 0; w < nt / 32; ++w) v += part[w];
        typename D::T* y = c + z * sc + i + j * ldc;
        v *= alpha;
        if (beta != 0.0f) v += beta * D::ld(*y);
        *y = D::st(v);
    }
}
// The same product, one block per row of A and 8 columns of B: A's row is read once for the 8.
template <class D> __device__ __forceinline__ void wide(const typename D::T* a, const typename D::T* b, typename D::T* c, long ai, long al,
                                        long sa, long bj, long bl, long sb, long ldc, long sc, int m, int n, int k, float alpha, float beta) {
    __shared__ float part[8][8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nt = blockDim.x;
    const long i = blockIdx.x, j0 = (long)blockIdx.y * 8, z = blockIdx.z;
    const int cols = n - j0 < 8 ? (int)(n - j0) : 8;
    a += z * sa + i * ai;
    b += z * sb + j0 * bj;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int l = threadIdx.x; l < k; l += nt) {
        const float x = D::ld(a[l * al]);
        for (int q = 0; q < cols; ++q) v[q] += x * D::ld(b[q * bj + l * bl]);
    }
    for (int q = 0; q < cols; ++q) {
        for (int off = 16; off > 0; off >>= 1) v[q] += __shfl_xor_sync(0xffffffff, v[q], off);
        if (lane == 0) part[warp][q] = v[q];
    }
    __syncthreads();
    const int q = threadIdx.x;
    if (q < cols) {
        float s = 0;
        for (int w = 0; w < nt / 32; ++w) s += part[w][q];
        typename D::T* y = c + z * sc + i + (j0 + q) * ldc;
        s *= alpha;
        if (beta != 0.0f) s += beta * D::ld(*y);
        *y = D::st(s);
    }
}
#define WIDE(name, D) extern "C" __global__ void name(const D::T* a, const D::T* b, D::T* c, long ai, long al, long sa, long bj, long bl, \
    long sb, long ldc, long sc, int m, int n, int k, float alpha, float beta) { wide<D>(a, b, c, ai, al, sa, bj, bl, sb, ldc, sc, m, n, k, alpha, beta); }
WIDE(wide_f32, F32)
WIDE(wide_f16, F16)
WIDE(wide_bf16, BF16)
#define DEF(name, D) extern "C" __global__ void name(const D::T* a, const D::T* b, D::T* c, long ai, long al, long sa, long bj, long bl, \
    long sb, long ldc, long sc, int m, int k, float alpha, float beta) { thin<D>(a, b, c, ai, al, sa, bj, bl, sb, ldc, sc, m, k, alpha, beta); }
DEF(thin_f32, F32)
DEF(thin_f16, F16)
DEF(thin_bf16, BF16)
// n values (and up to 7 past them: the caller pads) times s, 8 at a time
extern "C" __global__ void bf16_to_f16(const uint4* x, uint4* y, long n, float s) {
    const long step = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < (n + 7) / 8; i += step) {
        const uint4 v = x[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        unsigned o[4];
        for (int j = 0; j < 4; ++j)
            o[j] = (unsigned)F16::st(BF16::ld((u16)(w[j] & 0xffff)) * s) | ((unsigned)F16::st(BF16::ld((u16)(w[j] >> 16)) * s) << 16);
        y[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}
extern "C" __global__ void f16_to_bf16(const u16* x, u16* y, long n, float s) {
    const long step = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) y[i] = BF16::st(F16::ld(x[i]) * s);
}
)SRC";

extern "C" {  // the other shims
int nvrtcCreateProgram(void**, const char*, const char*, int, const char* const*, const char* const*);
int nvrtcCompileProgram(void*, int, const char* const*);
int nvrtcGetPTXSize(void*, size_t*);
int nvrtcGetPTX(void*, char*);
int nvrtcDestroyProgram(void**);
int cuModuleLoadData(hipModule_t*, const void*);
int cuModuleGetFunction(hipFunction_t*, hipModule_t, const char*);
int cuMemAllocAsync(void**, size_t, hipStream_t);
int cuMemFreeAsync(void*, hipStream_t);
int cuLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, hipStream_t, void**, void**);
}
struct Thin { bool tried = false; hipFunction_t f[8] = {}; };
static hipFunction_t shim_kernel(int which) {
    static std::mutex mu;
    static Thin dev[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> l(mu);
    Thin& t = dev[d];
    if (!t.tried) {
        t.tried = true;
        void* p = nullptr;
        hipModule_t m;
        size_t n = 0;
        if (nvrtcCreateProgram(&p, THIN_SRC, "thin_gemm.cu", 0, nullptr, nullptr) == 0 && nvrtcCompileProgram(p, 0, nullptr) == 0 &&
            nvrtcGetPTXSize(p, &n) == 0) {
            std::vector<char> ptx(n);
            nvrtcGetPTX(p, ptx.data());
            if (cuModuleLoadData(&m, ptx.data()) == 0) {
                const char* names[8] = {"thin_f32", "thin_f16", "thin_bf16", "wide_f32", "wide_f16", "wide_bf16", "bf16_to_f16", "f16_to_bf16"};
                for (int i = 0; i < 8; ++i)
                    if (cuModuleGetFunction(&t.f[i], m, names[i]) != 0) t.f[i] = nullptr;
            }
        } else fprintf(stderr, "[carbon-hip] the thin GEMM kernel did not compile: using rocBLAS\n");
        if (p) nvrtcDestroyProgram(&p);
    }
    return t.f[which];
}
static hipFunction_t thin_kernel(int type, bool wide) { return shim_kernel((type == 0 ? 0 : type == 2 ? 1 : 2) + (wide ? 3 : 0)); }

// rocBLAS multiplies bf16 matrices at a fifth of the f16 speed on RDNA2, which has no bf16
// instructions. Large products convert to f16 and keep f32 sums, which measured the same error as
// bf16's own rounding. `b` (the activations) is scaled by 1/64, an exact step, so that values up to
// 4 million fit f16; the output is scaled back. -1: not handled here. CARBON_HIP_F16_GEMM=0 turns it off.
static int f16_gemm(rocblas_handle h, int ta, int tb, int m, int n, int k, float alpha, const void* a, const void* b, void* c) {
    const hipFunction_t in = shim_kernel(6), out = shim_kernel(7);
    hipStream_t q;
    if (!in || !out || rocblas_get_stream(h, &q) != rocblas_status_success) return -1;
    const size_t na = (size_t)m * k, nb = (size_t)n * k, nc = (size_t)m * n;
    const auto up = [](size_t v) { return (v * 2 + 255) & ~(size_t)255; };
    char* t = nullptr;
    if (cuMemAllocAsync((void**)&t, up(na) + up(nb) + up(nc), q) != 0) return -1;
    void *fa = t, *fb = t + up(na), *fc = t + up(na) + up(nb);
    const auto conv = [&](hipFunction_t f, const void* x, void* y, size_t cnt, float s) {
        long cl = (long)cnt;
        void* args[] = {&x, &y, &cl, &s};
        return cuLaunchKernel(f, 1024, 1, 1, 256, 1, 1, 0, q, args, nullptr);
    };
    const float one = 1.0f, zero = 0.0f;
    const rocblas_datatype F = rocblas_datatype_f16_r;
    int r = conv(in, a, fa, na, 1.0f) || conv(in, b, fb, nb, 1.0f / 64) ? 14 : 0;
    if (!r)
        r = rc(rocblas_gemm_ex(h, op(ta), op(tb), m, n, k, &one, fa, F, ta ? k : m, fb, F, tb ? n : k, &zero, fc, F, m, fc, F, m,
                               rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0), "rocblas_gemm_ex (f16)");
    if (!r && conv(out, fc, c, nc, 64.0f * alpha)) r = 14;
    cuMemFreeAsync(t, q);
    return r ? -1 : 0;
}

API int cublasCreate_v2(rocblas_handle* h) {
    int r = rc(rocblas_create_handle(h), "rocblas_create_handle");
    if (!r) rocblas_set_pointer_mode(*h, rocblas_pointer_mode_host);
    return r;
}
extern "C" bool carbon_hip_exiting();  // driver.cpp
API int cublasDestroy_v2(rocblas_handle h) { if (carbon_hip_exiting()) return 0; return rc(rocblas_destroy_handle(h), "rocblas_destroy_handle"); }
API int cublasSetStream_v2(rocblas_handle h, hipStream_t s) { return rc(rocblas_set_stream(h, carbon_hip_stream(s)), "rocblas_set_stream"); }
API int cublasSetPointerMode_v2(rocblas_handle h, int m) {
    return rc(rocblas_set_pointer_mode(h, m ? rocblas_pointer_mode_device : rocblas_pointer_mode_host), "set_pointer_mode");
}
API const char* cublasGetErrorString(int) { return "rocBLAS error (set CARBON_HIP_TRACE=1 for details)"; }

API int cublasDgemmStridedBatched(rocblas_handle h, int ta, int tb, int m, int n, int k, const double* alpha, const double* a,
                                  int lda, long long sa, const double* b, int ldb, long long sb, const double* beta, double* c,
                                  int ldc, long long sc, int batch) {
    return rc(rocblas_dgemm_strided_batched(h, op(ta), op(tb), m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, batch),
              "rocblas_dgemm_strided_batched");
}
API int cublasGemmStridedBatchedEx(rocblas_handle h, int ta, int tb, int m, int n, int k, const void* alpha, const void* a,
                                   int at, int lda, long long sa, const void* b, int bt, int ldb, long long sb,
                                   const void* beta, void* c, int ct, int ldc, long long sc, int batch, int compute, int) {
    // 64/65: 16F (alpha, beta are f16); 70/71: 64F; everything else computes in f32
    rocblas_datatype comp = compute == 64 || compute == 65   ? rocblas_datatype_f16_r
                            : compute == 70 || compute == 71 ? rocblas_datatype_f64_r
                                                             : rocblas_datatype_f32_r;
    static const char* t = getenv("CARBON_HIP_TRACE");
    static const bool trace = t && !strcmp(t, "kernels");
    if (trace)
        fprintf(stderr, "[carbon-hip] gemm op %d,%d m %d n %d k %d a %p type %d ld %d stride %lld b %p type %d ld %d stride %lld c %p type %d ld %d stride %lld batch %d compute %d\n",
                ta, tb, m, n, k, a, at, lda, sa, b, bt, ldb, sb, c, ct, ldc, sc, batch, compute);
    static const bool profile = t && !strcmp(t, "profile");  // wait for every GEMM, time per shape
    typedef std::chrono::steady_clock C;
    C::time_point t0;
    if (profile) { (void)hipDeviceSynchronize(); t0 = C::now(); }
    int r = -1;
    static const bool no_thin = getenv("CARBON_HIP_THIN_GEMM") && !strcmp(getenv("CARBON_HIP_THIN_GEMM"), "0");
    if (!no_thin && (m <= 4 || n <= 28) && m > 0 && n > 0 && k > 0 && batch > 0 && at == bt && bt == ct && (at == 0 || at == 2 || at == 14) &&
        comp == rocblas_datatype_f32_r) {
        const bool wide = m > 4 && n > 4;
        if (hipFunction_t f = thin_kernel(at, wide)) {
            long ai = ta ? lda : 1, al = ta ? 1 : lda, bj = tb ? 1 : ldb, bl = tb ? ldb : 1, a_s = sa, b_s = sb, c_s = sc, lc = ldc;
            float al_ = *(const float*)alpha, be = *(const float*)beta;
            void* targs[] = {&a, &b, &c, &ai, &al, &a_s, &bj, &bl, &b_s, &lc, &c_s, &m, &k, &al_, &be};
            void* wargs[] = {&a, &b, &c, &ai, &al, &a_s, &bj, &bl, &b_s, &lc, &c_s, &m, &n, &k, &al_, &be};
            const unsigned nt = k <= 64 ? 32 : k <= 512 ? 64 : 256;
            hipStream_t q;
            if (rocblas_get_stream(h, &q) == rocblas_status_success)
                r = (wide ? cuLaunchKernel(f, m, (n + 7) / 8, batch, nt, 1, 1, 0, q, wargs, nullptr)
                          : cuLaunchKernel(f, (unsigned)m * (unsigned)n, batch, 1, nt, 1, 1, 0, q, targs, nullptr)) ? 14 : 0;
        }
    }
    static const bool no_f16 = getenv("CARBON_HIP_F16_GEMM") && !strcmp(getenv("CARBON_HIP_F16_GEMM"), "0");
    // (the conversion reads 16 bytes at a time)
    const auto whole = [](const void* p, size_t n) { return (size_t)p % 16 == 0 && n % 8 == 0; };
    if (r < 0 && !no_f16 && at == 14 && bt == 14 && ct == 14 && batch == 1 && comp == rocblas_datatype_f32_r &&
        (double)m * n * k >= 32e6 && *(const float*)beta == 0.0f && lda == (ta ? k : m) && ldb == (tb ? n : k) && ldc == m &&
        whole(a, (size_t)m * k) && whole(b, (size_t)n * k))
        r = f16_gemm(h, ta, tb, m, n, k, *(const float*)alpha, a, b, c);
    if (r < 0)
        r = rc(rocblas_gemm_strided_batched_ex(h, op(ta), op(tb), m, n, k, alpha, a, dt(at), lda, sa, b, dt(bt), ldb, sb, beta, c,
                                              dt(ct), ldc, sc, c, dt(ct), ldc, sc, batch, comp, rocblas_gemm_algo_standard, 0, 0),
              "rocblas_gemm_strided_batched_ex");
    if (profile) {
        (void)hipDeviceSynchronize();
        static std::map<std::string, std::pair<double, long>> sum;
        static C::time_point last = C::now();
        char key[128];
        snprintf(key, sizeof key, "gemm op %d%d m %d n %d k %d batch %d types %d,%d,%d", ta, tb, m, n, k, batch, at, bt, ct);
        C::time_point t1 = C::now();
        auto& x = sum[key];
        x.first += std::chrono::duration<double, std::milli>(t1 - t0).count();
        x.second++;
        if (t1 - last > std::chrono::seconds(10)) {
            std::vector<std::pair<double, std::string>> v;
            for (auto& q : sum) v.push_back({q.second.first, q.first});
            std::sort(v.rbegin(), v.rend());
            for (size_t q = 0; q < v.size() && q < 8; ++q)
                fprintf(stderr, "[carbon-hip]   %8.1f ms %6ld x %s\n", v[q].first, sum[v[q].second].second, v[q].second.c_str());
            sum.clear();
            last = t1;
        }
    }
    return r;
}
