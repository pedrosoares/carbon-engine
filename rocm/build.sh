#!/usr/bin/env bash
# Copyright 2026 Carbonis Fundatus
# SPDX-License-Identifier: Apache-2.0
#
# Builds the CUDA-on-HIP toolkit into target/rocm-toolkit, then carbon against it.
# Run inside the container (rocm/run.sh rocm/build.sh [cargo args]) or on a host with ROCm.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(dirname "$here")
tk=${CARBON_HIP_TOOLKIT:-$repo/target/rocm-toolkit}
mkdir -p "$tk/bin" "$tk/lib64" "$tk/include" "$tk/obj"
cp -r "$here/include/." "$tk/include/"; install -m755 "$here/bin/nvcc" "$tk/bin/nvcc"
{ echo 'static const char CARBON_HIP_PRELUDE[] = R"CARBONHIP('; cat "$here/include/carbon_hip.h"; echo ')CARBONHIP";'; } > "$tk/obj/prelude_str.h"
so() {  # name source libs...
  local name=$1 src=$2; shift 2
  g++ -std=c++17 -O2 -fPIC -shared -fvisibility=hidden -D__HIP_PLATFORM_AMD__ -Wno-deprecated-declarations \
    -I"$tk/obj" -I/opt/rocm/include "$here/shim/$src" -o "$tk/lib64/lib$name.so" -Wl,-soname,"lib$name.so" -L/opt/rocm/lib "$@"
}
so cuda driver.cpp -lamdhip64
so nvrtc nvrtc.cpp -lhiprtc -lamdhip64
so cublas blas.cpp -lrocblas -lamdhip64 -L"$tk/lib64" -lcuda -lnvrtc
so curand rand.cpp -lamdhip64 -L"$tk/lib64" -lcuda
# linked by the crates but nothing in them is called
for l in cublasLt cudart; do echo | gcc -x c -shared -fPIC - -o "$tk/lib64/lib$l.so" -Wl,-soname,"lib$l.so"; done
[[ ${1:-} == --toolkit-only ]] && exit 0
export CUDA_HOME=$tk CUDA_PATH=$tk PATH=$tk/bin:$PATH CUDA_COMPUTE_CAP=75 LD_LIBRARY_PATH=$tk/lib64:${LD_LIBRARY_PATH:-}
cd "$repo"
exec cargo "${@:-build}" --release --features cuda
