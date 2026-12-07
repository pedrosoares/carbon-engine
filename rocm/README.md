# carbon-engine on AMD GPUs (ROCm)

`rocm/shim` implements the CUDA libraries the engine uses (driver, NVRTC, cuBLAS, cuRAND) on HIP, hipRTC and
rocBLAS, and `rocm/bin/nvcc` compiles candle's kernels with AMD's clang. The engine builds with its normal
`cuda` feature against that toolkit, and devices are still called `cuda:N`.

    podman build -t carbon-rocm -f docker/rocm/Containerfile docker/rocm
    rocm/run.sh rocm/build.sh                                   # -> target/rocm/release/carbon
    rocm/run.sh target/rocm/release/carbon devices --selftest

`run.sh` mounts `$CARBON_MODELS` (default `~/carbon-models`) as `/models`. Qwen4-35B-A3B (UD-Q4_K_XL) on an
8 GB card with 32 GB of RAM, experts in pinned host memory:

    CARBON_MOE_HOST_KEEP_GIB=4 CARBON_WORKSPACE_GIB=1.25 rocm/run.sh target/rocm/release/carbon serve \
      --model /models/Qwen4-35B-A3B-GGUF --text-only --moe-strategy offload --max-seq-len 8192 \
      --max-running-requests 1 --state-snapshots 1 --max-prefill-tokens 512 [--mtp --mtp-drafts 1]

Measured on an RX 6600 with a SATA SSD (2026-12-07, greedy, one request, after the preload below):

| | story (200 tok) | code (250 tok) | 2609-token prompt, then 160 tok |
|---|---|---|---|
| first ROCm version | 11.4 tok/s | 11.5 tok/s | first token 95 s, 12.1 tok/s |
| plain | 16.5 tok/s | 16.2 tok/s | first token 22 s, 16.1 tok/s |
| `--mtp --mtp-drafts 1` | 15.4 tok/s | 17.0 tok/s | first token 23 s, 17.0 tok/s |

Runs of the same setup differ by up to ~7% (a repeat of the MTP row gave 14.3 / 16.1 / 16.1 tok/s, 25 s), so
MTP is break-even here (70-87% of drafts accepted): its head takes the VRAM of 426 expert slots and
each verified token needs its own table rows. `--mtp-drafts 2` was slower.

What limits speed on this machine:

- Every token reads 16 rows of 72 bytes from random places of the 10.7 GiB per-layer embedding table. The
  SSD takes ~2.4 ms per cold row. With offloaded experts carbon reads as much of the table as fits into
  memory after loading (log line `PLE table: ...`, ~30 s; `CARBON_PLE_PRELOAD=0` turns it off) and, on slow
  disks, requests rows in file order. With every row in memory decode was 19.6-19.8 tok/s and the first token of the
  long prompt came after 17 s: more RAM or an NVMe disk is the cheapest speedup.
- Experts that miss the slot cache cross PCIe (~2.2 MB each). `CARBON_WORKSPACE_GIB` is the VRAM kept free for
  activations (default 1.9 GiB on 8 GB); 1.25 worked with 512-token prefill chunks, 1.0 filled the card, and
  3072-token chunks failed at 1.0.

## Tests

    CARBON_TEST_DEVICE=cuda RUST_TEST_THREADS=1 CARBON_TEST_NO_GRAPHS=1 rocm/run.sh rocm/build.sh test --test parallel

35 pass; `grouped_nvfp4_moe_matches_reference` fails: it tests an NVIDIA tensor-core kernel.
`rocm/tests/thin_gemm.cpp` checks the shim's matrix-vector kernel.

## Limits (ROCm 7.1, gfx1032)

- No tensor-core kernels: the portable ones run instead (grouped experts: `moe_grouped_*_kqp` in moe.cu).
- HIP graphs fault the GPU, so `--cuda-graphs` falls back to eager steps (`CARBON_HIP_GRAPHS=1` to try them).
- HIP's memory pools fault too; the shim has its own allocator.
- Only single-GPU use has been tried.

## Debugging

`CARBON_HIP_TRACE=1` prints failing calls, `=kernels` names every launch and waits for it (finds a faulting
kernel), `=profile` prints time per kernel and GEMM shape. `CARBON_HIP_POOL=off|sync|poison`,
`CARBON_HIP_STAGE_SYNC=1` and `CARBON_HIP_THIN_GEMM=0` switch off parts of the shim.
