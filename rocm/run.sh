#!/usr/bin/env bash
# Copyright 2026 Carbonis Fundatus
# SPDX-License-Identifier: Apache-2.0
#
# Run a command in the ROCm container with the GPU, this checkout and the model directory:
#   podman build -t carbon-rocm -f docker/rocm/Containerfile docker/rocm
#   rocm/run.sh rocm/build.sh            # build
#   rocm/run.sh target/rocm/release/carbon serve --model /models/...
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cache=${CARBON_ROCM_CACHE:-$HOME/.cache/carbon-rocm}
mkdir -p "$cache"
args=(--rm --device /dev/kfd --device /dev/dri --security-opt label=disable --ulimit memlock=-1 --ulimit core=0 --network host --tmpfs /tmp:rw,exec,size=8g
  -v "$repo:$repo" -w "$repo" -v "$cache:/cache"
  -e HOME=/cache -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR="$repo/target/rocm" -e CARBON_HIP_TOOLKIT="$repo/target/rocm-toolkit"
  -e LD_LIBRARY_PATH="$repo/target/rocm-toolkit/lib64")
models=${CARBON_MODELS:-$HOME/carbon-models}  # seen as /models in the container
[[ -d $models ]] && args+=(-v "$models:/models:ro")
# gfx1031/1032/1034 (RX 6700, 6600, 6500) run gfx1030 code, the only one of them rocBLAS has kernels for
export HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION-10.3.0}
[[ -n $HSA_OVERRIDE_GFX_VERSION ]] || unset HSA_OVERRIDE_GFX_VERSION
for v in $(compgen -e | grep -E '^(CARBON_|RUST_|HSA_|HIP_|ROCBLAS_|AMD_)' | grep -vE '^CARBON_(ROCM_CACHE|MODELS)$' || true); do args+=(-e "$v"); done
[[ -t 0 && -t 1 ]] && args+=(-it)
exec podman run "${args[@]}" carbon-rocm "$@"
