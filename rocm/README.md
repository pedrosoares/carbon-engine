# carbon-engine on AMD GPUs (ROCm)

`rocm/shim` implements the CUDA libraries the engine uses (driver, NVRTC, cuBLAS, cuRAND) on HIP, hipRTC and
rocBLAS, and `rocm/bin/nvcc` compiles candle's kernels with AMD's clang. The engine builds with its normal
`cuda` feature against that toolkit, and devices are still called `cuda:N`.

    podman build -t carbon-rocm -f docker/rocm/Containerfile docker/rocm
    rocm/run.sh rocm/build.sh                                   # -> target/rocm/release/carbon
    rocm/run.sh target/rocm/release/carbon devices --selftest

`run.sh` mounts `$CARBON_MODELS` (default `~/carbon-models`) as `/models`. Qwen4-35B-A3B on an 8 GB card with
32 GB of RAM, experts in pinned host memory (both files of unsloth's UD-Q2_K_XL in `Qwen4-35B-A3B-Q2-GGUF`; the
second one, the per-layer embedding table, is the same file in UD-Q4_K_XL):

    CARBON_MOE_HOST_KEEP_GIB=4 CARBON_WORKSPACE_GIB=0.5 rocm/run.sh target/rocm/release/carbon serve \
      --model /models/Qwen4-35B-A3B-Q2-GGUF --text-only --moe-strategy offload --max-seq-len 8192 \
      --max-running-requests 1 --state-snapshots 1 --max-prefill-tokens 1024 --mtp --mtp-drafts 1

Measured on an RX 6600 with a SATA SSD (greedy, one request, one run each, after the preload below; 2026-12-07, the
last two rows 2026-12-08):

| | story (200 tok) | code (250 tok) | 2609-token prompt, then 160 tok |
|---|---|---|---|
| UD-Q4_K_XL, first ROCm version | 11.4 tok/s | 11.5 tok/s | first token 95 s, 12.1 tok/s |
| UD-Q4_K_XL, plain | 16.5 tok/s | 16.2 tok/s | first token 22 s, 16.1 tok/s |
| UD-Q4_K_XL, `--mtp --mtp-drafts 1` | 15.4 tok/s | 17.0 tok/s | first token 23 s, 17.0 tok/s |
| UD-Q2_K_XL, plain | 26.6 tok/s | 25.5 tok/s | first token 14 s, 21.5 tok/s |
| UD-Q2_K_XL, `--mtp --mtp-drafts 1` | 31.6 tok/s | 30.1 tok/s | first token 14.5 s, 26.8 tok/s |
| the same, `--max-prefill-tokens 1024` | 31.6 tok/s | 30.1 tok/s | first token 12.6 s, 27.4 tok/s |
| the same with the kernels below, workspace 0.5 GiB | 48.0 tok/s | 49.2 tok/s | first token 6.1 s, 45.1 tok/s |
| [Strata](https://github.com/Niko1221/Strata) 0.2.29, `--mtp --spec 3 --prefill 4096 --ple-io ram` | 45.6 tok/s | 50.1 tok/s | first token 5.3 s, 53.4 tok/s |

The rows above `--max-prefill-tokens 1024` used 512-token prefill chunks. Runs of the UD-Q4_K_XL setups differ by
up to ~14%. A 7,946-token prompt: first token 19.8 s, then 45.6 tok/s.

A launch costs ~6 us here and a decode step used to take over a thousand, so the kernels for GPUs without tensor
cores do more per launch, several of them after ideas in Strata (the code is ours):

- `hc_read_*` (hyper.cu): a hyper-connection read in two launches, Q8 weights kept packed (`CARBON_HC_READ=0` off).
- moe_step.cu: routing, experts and shared expert in three launches, 8-bit activations, code books in shared memory;
  prefill uses the same arithmetic (`CARBON_MOE_STEP=0`). Greedy texts differ from the older kernels'.
- attention.cu: `paged_decode_chunk` and `flash_prefill_wide` (`CARBON_ATTN_CHUNK=0`, `CARBON_ATTN_WIDE=0`).
- After a prefill chunk the slot cache keeps each layer's most-used experts (`CARBON_MOE_RETAIN=0`).
- The shim multiplies large bf16 matrices in f16 with f32 sums; this cut the first token after a 2,609-token prompt from 8.1 to 6.0 s (`CARBON_HIP_F16_GEMM=0` turns it off).

The first, second and fourth are off on NVIDIA GPUs, where they have not been run; `=1` turns them on.

UD-Q2_K_XL's experts are IQ3_XXS (gate, up) and IQ3_S or IQ4_XS (down), 12.6 GiB instead of 20.2 GiB, so the
whole table fits in memory and twice as many experts in VRAM. Both quants answered 24 of 24 short arithmetic,
code-reading and fact questions correctly, too easy a set to show a difference.

What limits speed on this machine:

- Every token reads 16 rows of 72 bytes from random places of the 10.7 GiB per-layer embedding table, and the
  SSD takes ~2.4 ms per cold row. With offloaded experts carbon drops the loaded weight files from the page
  cache, then reads as much of the table as fits into memory (log line `PLE table: ...`, 25-45 s;
  `CARBON_PLE_PRELOAD=0` turns both off) and, on slow disks, requests rows in file order. If other programs need
  the memory, the kernel takes table pages back and decode slows down.
- Experts that miss the slot cache cross PCIe (1.3 MB each in UD-Q2_K_XL, 2.2 MB in UD-Q4_K_XL).
  `CARBON_WORKSPACE_GIB` is the VRAM kept free for activations (default 1.9 GiB on 8 GB); 0.5 worked with
  1024-token prefill chunks (up to a 7,946-token prompt) and 0.9 with 2048.

## Tests

    CARBON_TEST_DEVICE=cuda RUST_TEST_THREADS=1 CARBON_TEST_NO_GRAPHS=1 rocm/run.sh rocm/build.sh test --test parallel

35 pass; `grouped_nvfp4_moe_matches_reference` fails: it tests an NVIDIA tensor-core kernel.
`rocm/tests/thin_gemm.cpp` checks the shim's matrix-vector kernel.

## Limits (ROCm 7.1, gfx1032)

- No tensor-core kernels: the portable ones run instead (grouped experts: `moe_grouped_*_kqi` in moe_step.cu).
- HIP graphs fault the GPU, so `--cuda-graphs` falls back to eager steps (`CARBON_HIP_GRAPHS=1` to try them).
- HIP's memory pools fault too; the shim has its own allocator.
- Only single-GPU use has been tried.

## Debugging

`CARBON_HIP_TRACE=1` prints failing calls, `=kernels` names every launch and waits for it (finds a faulting
kernel), `=profile` prints time per kernel and GEMM shape, `=count` the number of launches. `CARBON_HIP_POOL=off|sync|poison`,
`CARBON_HIP_STAGE_SYNC=1` and `CARBON_HIP_THIN_GEMM=0` switch off parts of the shim.
