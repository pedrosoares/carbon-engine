// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// libnvrtc.so on hipRTC: compiles carbon's .cu sources for the installed AMD GPU. Code objects
// are cached in $CARBON_HIP_CACHE (default ~/.cache/carbon-hip).
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "codeobj.h"
#include "prelude_str.h"  // generated from include/carbon_hip.h by rocm/build.sh

#define API extern "C" __attribute__((visibility("default")))
struct Prog { std::string src, name, log, ptx; };
// nvrtcResult values: 0 success, 3 invalid program, 6 compilation error

static std::string arch() {
    if (const char* a = getenv("CARBON_HIP_ARCH")) return a;
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, 0) == hipSuccess) return p.gcnArchName;
    return "gfx1030";
}

static std::string cache_path(const std::string& key) {
    std::string dir;
    if (const char* c = getenv("CARBON_HIP_CACHE")) dir = c;
    else if (const char* h = getenv("HOME")) { dir = std::string(h) + "/.cache"; mkdir(dir.c_str(), 0755); dir += "/carbon-hip"; }
    else return "";
    mkdir(dir.c_str(), 0755);
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull;  // two FNV-1a streams
    for (unsigned char c : key) { a = (a ^ c) * 1099511628211ull; b = (b ^ (c + 0x5bu)) * 1099511628211ull; }
    char n[64];
    snprintf(n, sizeof n, "/%016llx%016llx.co", (unsigned long long)a, (unsigned long long)b);
    return dir + n;
}

API int nvrtcVersion(int* a, int* b) { *a = 13; *b = 0; return 0; }
API const char* nvrtcGetErrorString(int r) { return r == 0 ? "success" : r == 6 ? "hipRTC compilation error" : "hipRTC error"; }

API int nvrtcCreateProgram(Prog** p, const char* src, const char* name, int, const char* const*, const char* const*) {
    *p = new Prog{src, name ? name : "carbon.cu", "", ""};
    return 0;
}
API int nvrtcDestroyProgram(Prog** p) { delete *p; *p = nullptr; return 0; }

API int nvrtcCompileProgram(Prog* p, int n, const char* const* opts) {
    // NVIDIA tensor-core assembly: refusing it makes carbon use its portable kernels
    if (p->src.find("mma.sync") != std::string::npos) {
        p->log = "tensor-core (mma.sync) kernels are not available on AMD GPUs";
        return 6;
    }
    std::vector<std::string> o = {"--offload-arch=" + arch(), "-std=c++17", "-O3"};
    for (int i = 0; i < n; ++i) {  // keep defines; CUDA architecture flags mean nothing here
        std::string s = opts[i];
        if (s.rfind("-D", 0) == 0) o.push_back(s);
    }
    std::string src = std::string(CARBON_HIP_PRELUDE) + "\n#line 1\n" + p->src;
    std::string key = src;
    for (auto& s : o) key += "\n" + s;
    const std::string path = cache_path(key);
    if (!path.empty()) {
        if (FILE* f = fopen(path.c_str(), "rb")) {
            std::vector<char> co;
            char buf[65536];
            for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) co.insert(co.end(), buf, buf + k);
            fclose(f);
            if (!co.empty()) { p->ptx = carbon_co::encode(co); return 0; }
        }
    }
    hiprtcProgram h;
    if (hiprtcCreateProgram(&h, src.c_str(), p->name.c_str(), 0, nullptr, nullptr) != HIPRTC_SUCCESS) return 3;
    std::vector<const char*> c;
    for (auto& s : o) c.push_back(s.c_str());
    hiprtcResult r = hiprtcCompileProgram(h, (int)c.size(), c.data());
    size_t ln = 0;
    if (hiprtcGetProgramLogSize(h, &ln) == HIPRTC_SUCCESS && ln > 1) {
        p->log.resize(ln);
        hiprtcGetProgramLog(h, p->log.data());
    }
    if (r != HIPRTC_SUCCESS) {
        if (getenv("CARBON_HIP_TRACE")) fprintf(stderr, "[carbon-hip] hipRTC: %s\n", p->log.c_str());
        hiprtcDestroyProgram(&h);
        return 6;
    }
    size_t cs = 0;
    hiprtcGetCodeSize(h, &cs);
    std::vector<char> co(cs);
    hiprtcGetCode(h, co.data());
    hiprtcDestroyProgram(&h);
    p->ptx = carbon_co::encode(co);
    if (!path.empty()) {  // write then rename: several processes may compile at once
        std::string tmp = path + "." + std::to_string(getpid());
        if (FILE* f = fopen(tmp.c_str(), "wb")) {
            bool ok = fwrite(co.data(), 1, co.size(), f) == co.size();
            ok = fclose(f) == 0 && ok;
            if (!ok || rename(tmp.c_str(), path.c_str()) != 0) unlink(tmp.c_str());
        }
    }
    return 0;
}
API int nvrtcGetProgramLogSize(Prog* p, size_t* n) { *n = p->log.size() + 1; return 0; }
API int nvrtcGetProgramLog(Prog* p, char* s) { memcpy(s, p->log.c_str(), p->log.size() + 1); return 0; }
API int nvrtcGetPTXSize(Prog* p, size_t* n) { *n = p->ptx.size() + 1; return 0; }
API int nvrtcGetPTX(Prog* p, char* s) { memcpy(s, p->ptx.c_str(), p->ptx.size() + 1); return 0; }
