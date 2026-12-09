// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// libcuda.so on HIP: the CUDA driver entry points cudarc / candle / carbon call, forwarded to
// the HIP runtime. Handles are HIP handles; contexts are one static object per device.
// "PTX" is whatever our nvrtc / nvcc emit: an AMD code object in base64 (see codeobj.h).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "codeobj.h"

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
struct Ctx { int dev; };
static Ctx g_ctx[64];
static thread_local Ctx* t_ctx = nullptr;

static bool tracing() { static bool t = getenv("CARBON_HIP_TRACE") != nullptr; return t; }
// hipError_t follows CUresult's numbering for the codes the callers look at
static CUresult rc(hipError_t e, const char* what) {
    if (e != hipSuccess && e != hipErrorNotReady && tracing())
        fprintf(stderr, "[carbon-hip] %s: %s (%d)\n", what, hipGetErrorString(e), (int)e);
    return (CUresult)e;
}
#define RC(call) rc((call), #call)
#define API extern "C" __attribute__((visibility("default")))
static hipDeviceptr_t P(CUdeviceptr p) { return (hipDeviceptr_t)p; }

// Set once exit() starts: HIP tears itself down in its own exit handlers, and buffers, events and
// modules dropped after that must not reach it. The OS reclaims everything anyway.
static std::atomic<bool> g_exiting{false};
API bool carbon_hip_exiting() { return g_exiting.load(); }

API CUresult cuInit(unsigned) {
    static std::once_flag once;
    std::call_once(once, [] { (void)hipInit(0); atexit([] { (void)hipDeviceSynchronize(); g_exiting = true; }); });
    for (int i = 0; i < 64; ++i) g_ctx[i].dev = i;
    return RC(hipInit(0));
}
API CUresult cuDriverGetVersion(int* v) { *v = 13000; return 0; }
API CUresult cuGetErrorString(CUresult e, const char** s) { *s = hipGetErrorString((hipError_t)e); return 0; }
API CUresult cuGetErrorName(CUresult e, const char** s) { *s = hipGetErrorName((hipError_t)e); return 0; }

API CUresult cuDeviceGet(CUdevice* d, int i) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || i >= n) return 101;  // INVALID_DEVICE
    *d = i;
    return 0;
}
API CUresult cuDeviceGetCount(int* n) {
    hipError_t e = hipGetDeviceCount(n);
    if (e == hipErrorNoDevice) { *n = 0; return 0; }
    return rc(e, "hipGetDeviceCount");
}
API CUresult cuDeviceGetName(char* s, int n, CUdevice d) { return RC(hipDeviceGetName(s, n, d)); }
API CUresult cuDeviceTotalMem_v2(size_t* b, CUdevice d) { return RC(hipDeviceTotalMem(b, d)); }
API CUresult cuDeviceGetUuid_v2(void* u, CUdevice d) { return RC(hipDeviceGetUuid((hipUUID*)u, d)); }
// CUdevice_attribute values from cuda.h
API CUresult cuDeviceGetAttribute(int* v, int a, CUdevice d) {
    auto get = [&](hipDeviceAttribute_t h) { return RC(hipDeviceGetAttribute(v, h, d)); };
    switch (a) {
    case 1: return get(hipDeviceAttributeMaxThreadsPerBlock);
    case 2: return get(hipDeviceAttributeMaxBlockDimX);
    case 3: return get(hipDeviceAttributeMaxBlockDimY);
    case 4: return get(hipDeviceAttributeMaxBlockDimZ);
    case 8: return get(hipDeviceAttributeMaxSharedMemoryPerBlock);
    case 10: *v = 32; return 0;  // warp size: kernels are built for wave32
    case 16: return get(hipDeviceAttributeMultiprocessorCount);
    case 18: return get(hipDeviceAttributeIntegrated);
    // Volta: the newest CUDA capability without bf16 tensor cores, so callers pick the plain paths
    case 75: *v = 7; return 0;
    case 76: *v = 5; return 0;
    case 88: case 89: case 100: *v = 0; return 0;
    case 115: *v = 1; return 0;  // our own stream-ordered allocator, see Pool
    default: *v = 0; return 0;
    }
}

API CUresult cuDevicePrimaryCtxRetain(Ctx** c, CUdevice d) { *c = &g_ctx[d]; return 0; }
API CUresult cuDevicePrimaryCtxRelease_v2(CUdevice) { return 0; }
API CUresult cuCtxGetCurrent(Ctx** c) { *c = t_ctx; return 0; }
API CUresult cuCtxSetCurrent(Ctx* c) { if (g_exiting) return 0;
    t_ctx = c;
    return c ? RC(hipSetDevice(c->dev)) : 0;
}
API CUresult cuCtxDestroy_v2(Ctx*) { return 0; }
API CUresult cuCtxGetDevice(CUdevice* d) { if (!t_ctx) return 201; *d = t_ctx->dev; return 0; }
API CUresult cuCtxSynchronize() { return RC(hipDeviceSynchronize()); }
API CUresult cuCtxSetFlags(unsigned) { return 0; }
API CUresult cuCtxGetFlags(unsigned* f) { *f = 0; return 0; }

// candle works on CUDA's per-thread stream (handle 2), one stream per thread behind one handle. Here
// it is one real stream per device, so blocks freed by one thread and reused by another stay in order.
API hipStream_t carbon_hip_stream(hipStream_t s) {
    if (s != (hipStream_t)2) return s;
    static std::mutex mu;
    static hipStream_t shared[64];
    const int d = t_ctx ? t_ctx->dev : 0;
    std::lock_guard<std::mutex> l(mu);
    if (!shared[d]) {
        hipError_t e = hipStreamCreateWithFlags(&shared[d], hipStreamNonBlocking);
        if (e != hipSuccess) { rc(e, "hipStreamCreateWithFlags"); shared[d] = nullptr; }
    }
    return shared[d];
}
#define Q(s) carbon_hip_stream(s)

API CUresult cuStreamCreate(hipStream_t* s, unsigned flags) { return RC(hipStreamCreateWithFlags(s, flags & 1)); }
API CUresult cuStreamDestroy_v2(hipStream_t s) { if (g_exiting) return 0; return RC(hipStreamDestroy(s)); }
API CUresult cuStreamSynchronize(hipStream_t s) { if (g_exiting) return 0; s = Q(s); return RC(hipStreamSynchronize(s)); }
API CUresult cuStreamQuery(hipStream_t s) { s = Q(s); return RC(hipStreamQuery(s)); }
API CUresult cuStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned f) { if (g_exiting) return 0; s = Q(s); return RC(hipStreamWaitEvent(s, e, f)); }
API CUresult cuStreamIsCapturing(hipStream_t s, int* st) {
    s = Q(s);
    hipStreamCaptureStatus h;
    hipError_t e = hipStreamIsCapturing(s, &h);
    *st = (int)h;
    return rc(e, "hipStreamIsCapturing");
}
// Replaying a captured decode step faults the GPU (ROCm 7.1, gfx1032), so captures are refused
// and carbon runs its steps eagerly; CARBON_HIP_GRAPHS=1 turns them on to work on that.
API CUresult cuStreamBeginCapture_v2(hipStream_t s, int mode) {
    s = Q(s);
    static const bool on = getenv("CARBON_HIP_GRAPHS") != nullptr;
    return on ? RC(hipStreamBeginCapture(s, (hipStreamCaptureMode)mode)) : 801;  // NOT_SUPPORTED
}
API CUresult cuStreamEndCapture(hipStream_t s, hipGraph_t* g) { s = Q(s); return RC(hipStreamEndCapture(s, g)); }
API CUresult cuGraphDestroy(hipGraph_t g) { return RC(hipGraphDestroy(g)); }
API CUresult cuGraphInstantiateWithFlags(hipGraphExec_t* x, hipGraph_t g, unsigned long long f) {
    return RC(hipGraphInstantiateWithFlags(x, g, f));
}
API CUresult cuGraphInstantiate_v2(hipGraphExec_t* x, hipGraph_t g, void*, unsigned long long f) {
    return RC(hipGraphInstantiateWithFlags(x, g, f));
}
API CUresult cuGraphExecDestroy(hipGraphExec_t x) { return RC(hipGraphExecDestroy(x)); }
API CUresult cuGraphLaunch(hipGraphExec_t x, hipStream_t s) { s = Q(s); return RC(hipGraphLaunch(x, s)); }
API CUresult cuGraphUpload(hipGraphExec_t x, hipStream_t s) { s = Q(s); return RC(hipGraphUpload(x, s)); }

API CUresult cuEventCreate(hipEvent_t* e, unsigned flags) {
    return RC(hipEventCreateWithFlags(e, flags & 3));
}
API CUresult cuEventDestroy_v2(hipEvent_t e) { if (g_exiting) return 0; return RC(hipEventDestroy(e)); }
API CUresult cuEventRecord(hipEvent_t e, hipStream_t s) { s = Q(s); return RC(hipEventRecord(e, s)); }
API CUresult cuEventQuery(hipEvent_t e) { return RC(hipEventQuery(e)); }
API CUresult cuEventSynchronize(hipEvent_t e) { return RC(hipEventSynchronize(e)); }
API CUresult cuEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) { return RC(hipEventElapsedTime(ms, a, b)); }

API CUresult cuMemGetInfo_v2(size_t* f, size_t* t) { return RC(hipMemGetInfo(f, t)); }
API CUresult cuMemAlloc_v2(CUdeviceptr* p, size_t n) { return RC(hipMalloc((void**)p, n)); }
API CUresult cuMemFree_v2(CUdeviceptr p) { if (g_exiting) return 0; return RC(hipFree((void*)p)); }
// Stream-ordered allocation. HIP's own pool (hipMallocAsync) hands out memory that faults under
// the engine's allocation pattern (ROCm 7.1, gfx1032), so freed blocks are kept here instead and
// reused by later allocations on the same stream, where work runs in order.
// CARBON_HIP_POOL (debugging): off = no reuse; sync = wait for the device before a block can be
// reused; poison = off, and new memory is filled with 0xff
static const char* pool_mode() { static const char* e = getenv("CARBON_HIP_POOL"); return e ? e : ""; }
struct Pool {
    static constexpr size_t MAX_IDLE = 768u << 20;
    typedef std::pair<int, hipStream_t> Key;  // device, stream
    std::mutex mu;
    std::map<void*, size_t> live;  // block sizes
    std::map<Key, std::multimap<size_t, void*>> idle;
    size_t idle_bytes = 0;
    static size_t round(size_t n) {
        if (n < 256) n = 256;
        if (n > (32u << 20)) return (n + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
        size_t step = (size_t)1 << (63 - __builtin_clzll(n));  // quarters of the power of two below n
        step = step / 4 < 64 ? 64 : step / 4;
        return (n + step - 1) / step * step;
    }
    hipError_t release() {  // give the current device's idle blocks back
        const int dev = t_ctx ? t_ctx->dev : 0;
        hipError_t e = hipDeviceSynchronize();
        if (e != hipSuccess) return e;
        for (auto& k : idle) {
            if (k.first.first != dev) continue;
            for (auto& b : k.second) { (void)hipFree(b.second); idle_bytes -= b.first; }
            k.second.clear();
        }
        return hipSuccess;
    }
    hipError_t alloc(void** p, size_t n, hipStream_t s) {
        std::lock_guard<std::mutex> l(mu);
        n = round(n);
        if (!strcmp(pool_mode(), "poison")) {
            hipError_t e = hipMalloc(p, n);
            return e == hipSuccess ? hipMemsetD8Async((hipDeviceptr_t)*p, 0xff, n, s) : e;
        }
        auto& f = idle[Key(t_ctx ? t_ctx->dev : 0, s)];
        auto it = f.lower_bound(n);
        if (it != f.end() && it->first <= n + n / 4) {
            *p = it->second;
            live[*p] = it->first;
            idle_bytes -= it->first;
            f.erase(it);
            return hipSuccess;
        }
        hipError_t e = hipMalloc(p, n);
        if (e == hipErrorOutOfMemory && idle_bytes) {
            if ((e = release()) == hipSuccess) e = hipMalloc(p, n);
        }
        if (e == hipSuccess) live[*p] = n;
        return e;
    }
    hipError_t free(void* p, hipStream_t s) {
        std::lock_guard<std::mutex> l(mu);
        auto it = live.find(p);
        const bool off = !strcmp(pool_mode(), "off");
        if (off || it == live.end() || !strcmp(pool_mode(), "sync")) {
            hipError_t e = hipDeviceSynchronize();
            if (e != hipSuccess) return e;
        }
        if (off || it == live.end()) {
            if (it != live.end()) live.erase(it);
            return hipFree(p);
        }
        const size_t n = it->second;
        live.erase(it);
        idle[Key(t_ctx ? t_ctx->dev : 0, s)].emplace(n, p);
        idle_bytes += n;
        return idle_bytes > MAX_IDLE ? release() : hipSuccess;
    }
};
static Pool& pool() { static Pool* p = new Pool; return *p; }  // never destroyed: used during exit
API CUresult cuMemAllocAsync(CUdeviceptr* p, size_t n, hipStream_t s) { s = Q(s); return rc(pool().alloc((void**)p, n, s), "pool alloc"); }
API CUresult cuMemFreeAsync(CUdeviceptr p, hipStream_t s) { if (g_exiting) return 0; s = Q(s); return rc(pool().free((void*)p, s), "pool free"); }
API CUresult cuMemAllocFromPoolAsync(CUdeviceptr* p, size_t n, hipMemPool_t pool, hipStream_t s) {
    s = Q(s);
    return RC(hipMallocFromPoolAsync((void**)p, n, pool, s));
}
// Memory from user-created pools is not mapped on the GPU (first use faults; ROCm 7.1, gfx1032).
// Refusing makes carbon allocate from the device's default pool, which works.
API CUresult cuMemPoolCreate(hipMemPool_t*, const void*) { return 801; }  // NOT_SUPPORTED
API CUresult cuMemPoolDestroy(hipMemPool_t p) { return RC(hipMemPoolDestroy(p)); }
API CUresult cuMemPoolSetAttribute(hipMemPool_t p, int a, void* v) { return RC(hipMemPoolSetAttribute(p, (hipMemPoolAttr)a, v)); }
API CUresult cuMemPoolGetAttribute(hipMemPool_t p, int a, void* v) { return RC(hipMemPoolGetAttribute(p, (hipMemPoolAttr)a, v)); }
API CUresult cuMemPoolTrimTo(hipMemPool_t p, size_t n) { return RC(hipMemPoolTrimTo(p, n)); }
API CUresult cuDeviceGetDefaultMemPool(hipMemPool_t* p, CUdevice d) { return RC(hipDeviceGetDefaultMemPool(p, d)); }
API CUresult cuDeviceGetMemPool(hipMemPool_t* p, CUdevice d) { return RC(hipDeviceGetMemPool(p, d)); }

// Host memory from cuMemHostAlloc / cuMemHostRegister: copies may use it directly.
static std::mutex g_pin_mu;
static std::map<uintptr_t, size_t> g_pin;
static void pin_add(const void* p, size_t n) { std::lock_guard<std::mutex> l(g_pin_mu); g_pin[(uintptr_t)p] = n; }
static void pin_del(const void* p) { std::lock_guard<std::mutex> l(g_pin_mu); g_pin.erase((uintptr_t)p); }
static bool pinned(const void* p, size_t n) {
    std::lock_guard<std::mutex> l(g_pin_mu);
    auto it = g_pin.upper_bound((uintptr_t)p);
    return it != g_pin.begin() && (--it, (uintptr_t)p + n <= it->first + it->second);
}

// CUDA has read a pageable source (and filled a pageable destination) when an "async" copy
// returns. HIP may instead pin the caller's pages and let the GPU read them later, after the
// caller freed them (and file mappings cannot be pinned reliably). So pageable copies go through
// pinned memory here: small uploads through a ring, without waiting; the rest in chunks.
struct Staging {
    static constexpr size_t RING = 32u << 20, SMALL = 1u << 20, CHUNK = 32u << 20;
    std::mutex mu;
    char *ring = nullptr, *chunk = nullptr;
    size_t pos = 0;
    hipError_t init() {
        if (ring) return hipSuccess;
        char *r = nullptr, *c = nullptr;
        hipError_t e = hipHostMalloc((void**)&r, RING, hipHostMallocPortable);
        if (e == hipSuccess) e = hipHostMalloc((void**)&c, CHUNK, hipHostMallocPortable);
        if (e != hipSuccess) { if (r) (void)hipHostFree(r); return e; }
        ring = r; chunk = c;
        return e;
    }
    hipError_t up(hipDeviceptr_t d, const void* src, size_t n, hipStream_t q) {
        std::lock_guard<std::mutex> l(mu);
        hipError_t e = init();
        if (e != hipSuccess) return e;
        if (n <= SMALL) {
            if (pos + n > RING) {  // wrap: every earlier copy must be done with the ring
                if ((e = hipDeviceSynchronize()) != hipSuccess) return e;
                pos = 0;
            }
            char* b = ring + pos;
            pos += (n + 255) & ~(size_t)255;
            memcpy(b, src, n);
            static const bool wait = getenv("CARBON_HIP_STAGE_SYNC") != nullptr;  // debugging
            e = hipMemcpyHtoDAsync(d, b, n, q);
            return e == hipSuccess && wait ? hipStreamSynchronize(q) : e;
        }
        for (size_t o = 0; o < n; o += CHUNK) {
            size_t k = n - o < CHUNK ? n - o : CHUNK;
            memcpy(chunk, (const char*)src + o, k);
            if ((e = hipMemcpyHtoDAsync((hipDeviceptr_t)((char*)d + o), chunk, k, q)) != hipSuccess) return e;
            if ((e = hipStreamSynchronize(q)) != hipSuccess) return e;
        }
        return hipSuccess;
    }
    hipError_t down(void* dst, hipDeviceptr_t s, size_t n, hipStream_t q) {
        std::lock_guard<std::mutex> l(mu);
        hipError_t e = init();
        for (size_t o = 0; e == hipSuccess && o < n; o += CHUNK) {
            size_t k = n - o < CHUNK ? n - o : CHUNK;
            if ((e = hipMemcpyDtoHAsync(chunk, (hipDeviceptr_t)((char*)s + o), k, q)) != hipSuccess) break;
            if ((e = hipStreamSynchronize(q)) != hipSuccess) break;
            memcpy((char*)dst + o, chunk, k);
        }
        return e;
    }
};
static Staging& staging() { static Staging* s = new Staging; return *s; }  // never destroyed: used during exit

API CUresult cuMemHostAlloc(void** p, size_t n, unsigned flags) {
    // PORTABLE / DEVICEMAP / WRITECOMBINED have the same bits; write-combined memory is slow
    // for the host reads some callers do, and buys nothing here
    CUresult r = RC(hipHostMalloc(p, n, (flags & 3) | hipHostMallocMapped));
    if (!r) pin_add(*p, n);
    return r;
}
API CUresult cuMemFreeHost(void* p) { if (g_exiting) return 0; pin_del(p); return RC(hipHostFree(p)); }
API CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* d, void* h, unsigned f) { return RC(hipHostGetDevicePointer((void**)d, h, f)); }
API CUresult cuMemHostRegister_v2(void* p, size_t n, unsigned f) {
    CUresult r = RC(hipHostRegister(p, n, f & 3));
    if (!r) pin_add(p, n);
    return r;
}
API CUresult cuMemHostUnregister(void* p) { pin_del(p); return RC(hipHostUnregister(p)); }

API CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr d, const void* s, size_t n, hipStream_t q) {
    q = Q(q);
    if (!pinned(s, n)) return rc(staging().up(P(d), s, n, q), "staged upload");
    return RC(hipMemcpyHtoDAsync(P(d), (void*)s, n, q));
}
API CUresult cuMemcpyDtoHAsync_v2(void* d, CUdeviceptr s, size_t n, hipStream_t q) {
    q = Q(q);
    if (!pinned(d, n)) return rc(staging().down(d, P(s), n, q), "staged download");
    return RC(hipMemcpyDtoHAsync(d, P(s), n, q));
}
API CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr d, CUdeviceptr s, size_t n, hipStream_t q) { q = Q(q); return RC(hipMemcpyDtoDAsync(P(d), P(s), n, q)); }
API CUresult cuMemcpyPeerAsync(CUdeviceptr d, Ctx*, CUdeviceptr s, Ctx*, size_t n, hipStream_t q) { q = Q(q); return RC(hipMemcpyDtoDAsync(P(d), P(s), n, q)); }
API CUresult cuMemcpyHtoD_v2(CUdeviceptr d, const void* s, size_t n) { return RC(hipMemcpyHtoD(P(d), (void*)s, n)); }
API CUresult cuMemcpyDtoH_v2(void* d, CUdeviceptr s, size_t n) { return RC(hipMemcpyDtoH(d, P(s), n)); }
API CUresult cuMemcpyDtoD_v2(CUdeviceptr d, CUdeviceptr s, size_t n) { return RC(hipMemcpyDtoD(P(d), P(s), n)); }
API CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, hipStream_t q) { q = Q(q); return RC(hipMemsetD8Async(P(d), v, n, q)); }
API CUresult cuMemsetD8_v2(CUdeviceptr d, unsigned char v, size_t n) { return RC(hipMemsetD8(P(d), v, n)); }

API CUresult cuModuleLoadData(hipModule_t* m, const void* image) {
    std::vector<char> co;
    if (!carbon_co::decode((const char*)image, co)) {
        fprintf(stderr, "[carbon-hip] cuModuleLoadData: not a carbon HIP code object (was this built with nvcc?)\n");
        return 300;
    }
    return RC(hipModuleLoadData(m, co.data()));
}
API CUresult cuModuleLoad(hipModule_t* m, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 301;
    std::string s;
    char buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    fclose(f);
    return cuModuleLoadData(m, s.c_str());
}
API CUresult cuModuleUnload(hipModule_t m) { if (g_exiting) return 0; return RC(hipModuleUnload(m)); }
// CARBON_HIP_TRACE=kernels: name every launch and wait for it, to find a faulting kernel
static bool trace_kernels() { static const char* t = getenv("CARBON_HIP_TRACE"); static bool k = t && !strcmp(t, "kernels"); return k; }
// CARBON_HIP_TRACE=profile: wait for every kernel and print the time per kernel, every 10 s
static bool profiling() { static const char* t = getenv("CARBON_HIP_TRACE"); static bool k = t && !strcmp(t, "profile"); return k; }
// CARBON_HIP_TRACE=count: launches and the host time inside them, every 10 s, without slowing the run
static bool counting() { static const char* t = getenv("CARBON_HIP_TRACE"); static bool k = t && !strcmp(t, "count"); return k; }
static std::mutex g_names_mu;
static std::map<hipFunction_t, std::string> g_names;
API CUresult cuModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* name) {
    hipError_t e = hipModuleGetFunction(f, m, name);
    if (e != hipSuccess && tracing()) fprintf(stderr, "[carbon-hip] no kernel %s\n", name);
    if (e == hipSuccess && (trace_kernels() || profiling())) { std::lock_guard<std::mutex> l(g_names_mu); g_names[*f] = name; }
    return (CUresult)e;
}
API CUresult cuModuleGetGlobal_v2(CUdeviceptr* p, size_t* n, hipModule_t m, const char* name) {
    return RC(hipModuleGetGlobal((hipDeviceptr_t*)p, n, m, name));
}
API CUresult cuFuncGetAttribute(int* v, int a, hipFunction_t f) { return RC(hipFuncGetAttribute(v, (hipFunction_attribute)a, f)); }
API CUresult cuLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                            unsigned shared, hipStream_t s, void** params, void** extra) {
    s = Q(s);
    if (profiling()) {
        typedef std::chrono::steady_clock C;
        static std::map<std::string, std::pair<double, long>> sum;
        static C::time_point last = C::now();
        hipError_t e = hipStreamSynchronize(s);  // whatever ran before is not this kernel's time
        C::time_point t0 = C::now();
        if (e == hipSuccess) e = hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, params, extra);
        if (e == hipSuccess) e = hipStreamSynchronize(s);
        C::time_point t1 = C::now();
        std::lock_guard<std::mutex> l(g_names_mu);
        auto& x = sum[g_names[f]];
        x.first += std::chrono::duration<double, std::milli>(t1 - t0).count();
        x.second++;
        const double wall = std::chrono::duration<double, std::milli>(t1 - last).count();
        if (wall > 10000) {
            std::vector<std::pair<double, std::string>> v;
            double all = 0;
            for (auto& k : sum) { v.push_back({k.second.first, k.first}); all += k.second.first; }
            std::sort(v.rbegin(), v.rend());
            fprintf(stderr, "[carbon-hip] profile: %.0f ms in kernels of %.0f ms\n", all, wall);
            for (size_t i = 0; i < v.size() && i < 40; ++i)
                fprintf(stderr, "[carbon-hip]   %8.1f ms %6ld x %s\n", v[i].first, sum[v[i].second].second, v[i].second.c_str());
            sum.clear();
            last = t1;
        }
        return rc(e, "profiled launch");
    }
    if (counting()) {
        typedef std::chrono::steady_clock C;
        static std::atomic<long> n{0}, ns{0};
        static C::time_point last = C::now();
        C::time_point t0 = C::now();
        hipError_t e = hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, params, extra);
        C::time_point t1 = C::now();
        ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        ++n;
        if (t1 - last > std::chrono::seconds(10)) {
            fprintf(stderr, "[carbon-hip] %ld launches, %.0f ms in them of %.0f ms\n", n.exchange(0), ns.exchange(0) / 1e6,
                    std::chrono::duration<double, std::milli>(t1 - last).count());
            last = t1;
        }
        return rc(e, "launch");
    }
    if (trace_kernels()) {
        std::string n;
        { std::lock_guard<std::mutex> l(g_names_mu); n = g_names[f]; }
        fprintf(stderr, "[carbon-hip] %s grid %u,%u,%u block %u,%u,%u shared %u\n", n.c_str(), gx, gy, gz, bx, by, bz, shared);
        hipError_t e = hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, params, extra);
        if (e == hipSuccess) e = hipStreamSynchronize(s);
        return rc(e, n.c_str());
    }
    return RC(hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, params, extra));
}
