// Compiles carbon's .cu files through the nvrtc shim, as the engine does at run time:
//   g++ rocm/tests/compile_kernels.cpp -Ltarget/rocm-toolkit/lib64 -lnvrtc -o /tmp/ck && /tmp/ck a.cu+b.cu ...
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
extern "C" {
int nvrtcCreateProgram(void**, const char*, const char*, int, const char* const*, const char* const*);
int nvrtcCompileProgram(void*, int, const char* const*);
int nvrtcGetProgramLogSize(void*, size_t*);
int nvrtcGetProgramLog(void*, char*);
}
int main(int c, char** v) {
    int bad = 0;
    for (int i = 1; i < c; ++i) {
        std::string src, f;
        std::stringstream names(v[i]);
        while (std::getline(names, f, '+')) { std::stringstream s; s << std::ifstream(f).rdbuf(); src += s.str() + "\n"; }
        void* p;
        nvrtcCreateProgram(&p, src.c_str(), nullptr, 0, nullptr, nullptr);
        int r = nvrtcCompileProgram(p, 0, nullptr);
        printf("%s: %s\n", v[i], r ? "FAILED" : "ok");
        if (r) {
            size_t n; nvrtcGetProgramLogSize(p, &n);
            std::vector<char> l(n + 1); nvrtcGetProgramLog(p, l.data());
            puts(l.data());
            bad = 1;
        }
    }
    return bad;
}
