# carbon-engine on AMD GPUs (ROCm)

`rocm/shim` implements the CUDA libraries the engine uses (driver, NVRTC, cuBLAS, cuRAND) on HIP, hipRTC and
rocBLAS, and `rocm/bin/nvcc` compiles candle's kernels with AMD's clang. The engine builds with its normal
`cuda` feature against that toolkit, and devices are still called `cuda:N`.

    podman build -t carbon-rocm -f docker/rocm/Containerfile docker/rocm
    rocm/run.sh rocm/build.sh                                   # -> target/rocm/release/carbon
    rocm/run.sh target/rocm/release/carbon devices --selftest

`run.sh` mounts `$CARBON_MODELS` (default `~/carbon-models`) as `/models`. Qwen4-35B-A3B (UD-Q4_K_XL) on an
8 GB card with 32 GB of RAM, experts in pinned host memory:

    CARBON_MOE_HOST_KEEP_GIB=4 rocm/run.sh target/rocm/release/carbon serve \
      --model /models/Qwen4-35B-A3B-GGUF --text-only --moe-strategy offload --max-seq-len 8192 \
      --max-running-requests 1 --state-snapshots 1 --max-prefill-tokens 512

Measured on an RX 6600 (2026-12-06): 11 tok/s decode on short prompts. A 2609-token prompt plus 120 output
tokens took 101 s on the first request and 38 s on the second. `--mtp` gave no speedup.

## Tests

    CARBON_TEST_DEVICE=cuda RUST_TEST_THREADS=1 CARBON_TEST_NO_GRAPHS=1 rocm/run.sh rocm/build.sh test --test parallel

`grouped_nvfp4_moe_matches_reference` fails: it tests an NVIDIA tensor-core kernel.
`rocm/tests/thin_gemm.cpp` checks the shim's matrix-vector kernel.

## Limits (ROCm 7.1, gfx1032)

- No tensor-core kernels: the portable ones run instead. Long prompts use slow tensor ops for QSA prefill.
- HIP graphs fault the GPU, so `--cuda-graphs` falls back to eager steps (`CARBON_HIP_GRAPHS=1` to try them).
- HIP's memory pools fault too; the shim has its own allocator.
- Only single-GPU use has been tried.

## Debugging

`CARBON_HIP_TRACE=1` prints failing calls, `=kernels` names every launch and waits for it (finds a faulting
kernel), `=profile` prints time per kernel and GEMM shape. `CARBON_HIP_POOL=off|sync|poison`,
`CARBON_HIP_STAGE_SYNC=1` and `CARBON_HIP_THIN_GEMM=0` switch off parts of the shim.
