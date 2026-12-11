# MTP decode loop on the GPU: design

Status: proposed, not started (2026-12-11). This document is the plan for moving the MTP
draft-and-verify cycle off the host, so the GPU does not wait for the CPU between steps.

## Why

Measured on an RTX 5090 with Qwen4-35B-A3B UD-Q4_K_XL, `--mtp --mtp-drafts 3
--mtp-draft-vocab <Strata's draft_vocab.bin>`, branch `qwen4-fast` at 02894ad, code prompt
(357 tok/s, about 2.9 tokens per cycle):

| Part of one cycle | Time |
|---|---|
| Whole cycle (verify plus drafts) | ~8.1 ms |
| Verify kernels (40 layers, 4 rows, output layer) | ~5.9 ms |
| Draft kernels (1 to 3 steps of ~0.3 ms, a CUDA graph each) | ~0.75 ms |
| GPU idle, waiting for the host | ~1.4 ms (~16%) |

Removing every idle microsecond would give at most about +19% (code 357 to ~425 tok/s). This
work alone does not reach Strata (503 tok/s on the same prompt); kernel time has to drop as well.

### Where the idle time comes from

From an nsys trace of one cycle (`~/strata-work/prof-carbon.sh`, timeline grouped by graph):

1. **Output layer after the verify graph.** The final hyper-connection read, the LM-head GEMM
   (~270 µs), the cast and the argmax/probability pick run eagerly after the layer graph: 8
   launches, a device-to-device copy and small uploads.
2. **Sampling readback.** `Scheduler::sample_rows` copies the picks to the host and waits; only
   then does the host decide acceptance and build the next step.
3. **Every draft step goes through the host.** `Scheduler::mtp_redraft` runs
   `Engine::mtp_draft_scored` once per draft. Each step:
   - reads the previous pick back,
   - checks `--mtp-min-prob`,
   - allocates KV slots,
   - builds a `BatchMeta` and a `DeviceBatch` (about 20 small host-to-device copies of 4-32 bytes
     each, ~3 µs apart),
   - gathers the next token's embedding,
   - launches the draft graph.

   The GPU idles ~30-100 µs between draft steps and ~300-400 µs before the first one.
4. **Graph launch cost.** A captured decode step holds ~1,200 `MEM_ALLOC` and ~1,200 `MEM_FREE`
   nodes next to ~980 kernels: every candle allocation inside the capture becomes a graph memory
   node. Under nsys, `cuGraphLaunch` of the verify graph blocks the host for ~320 µs and the GPU
   stalls ~1.1 ms after the last kernel. Without the profiler, removing the memory nodes made no
   measurable difference (see "Tried" below), but it does lower launch latency, which matters once
   the host overlaps its work with the GPU.

## Target

One host round trip per cycle: the host launches the cycle and reads back, once, the accepted
tokens, their count and the next drafts. Everything between happens on the GPU, in one or a few
CUDA graphs launched back to back.

## Design

### 1. Output layer inside the verify graph

Capture the final hyper-connection read, `ModelHead::project`, `logit_pick_dev` and (greedy)
the argmax into the layer graph. The graph then ends with a small device buffer:
`picks [rows] (token id, probability)`. This removes item 1 and shrinks item 2 to one small copy.

### 2. Acceptance on the GPU (greedy first)

A kernel compares the verify picks with the drafts stored on the device. It writes:

- `n_ok`: how many drafts matched, plus the bonus token,
- the accepted tokens,
- the row index the next draft starts from (`n_ok - 1`).

Sampled requests (temperature > 0, the probabilistic acceptance in `spec_prob`) keep the current
host path at first; the batch falls back to it when any request samples.

### 3. Data-dependent draft inputs

The first draft step depends on `n_ok`: its hidden row, its position (`pos + n_ok`) and its KV
slot. Today the host writes these into `DeviceBatch`. On the GPU:

- **Slots:** reserve slots for the maximum draft depth (`mtp_drafts`) before the cycle, as the
  scheduler already does for one step. A small kernel picks slot `base + n_ok + step` into the
  draft batch's `out_loc` and appends it to the slot table in place.
- **Positions and RoPE:** a kernel writes `positions[0] = pos + n_ok + step`. The rotary tables
  are indexed on the device, so no host upload is needed.
- **Hidden row:** gather `hidden[n_ok - 1]` with a device index (an `index_select` on a device
  tensor works under capture).
- **Embedding:** gather `embed[token]`, with the token taken from the device pick (drafts map
  through the draft vocabulary: `draft_ids[pick]`, uploaded once).

With this, `DeviceBatch` for a draft step is static apart from these few device-written words.
This removes the per-step `DeviceBatch::build` and its ~20 uploads.

### 4. Draft chain and early stop

Two options for `--mtp-min-prob`:

- **(a) Always run `mtp_drafts` steps** and drop the drafts after the first one under the
  threshold when the result is read back. Simple; it costs one ~0.3 ms step whenever the chain
  would have stopped early.
- **(b) CUDA conditional nodes** (`cuGraphConditionalHandleCreate`, IF nodes, CUDA 12.4+). Each
  later step sits in an IF node whose condition a tiny kernel sets from the previous
  probability. Exact, but cudarc has no wrapper (raw `sys` calls), and every kernel in the body
  must be capturable into a child graph.

Start with (a). Measure how often the chain stops early (`mtp_drafts` vs steps in
`carbon ctl stats`); move to (b) only if that cost shows.

### 5. Recurrent state (GatedDeltaNet) and KV rollback

Verify writes recurrent state for every row; `Engine::spec_rollback` restores the state of the
accepted prefix. Today that is host-driven per sequence; it has to take `n_ok` from the device:
a kernel that copies the per-token state slot `n_ok - 1` into the live slot. The KV of rejected
positions needs no rollback (it is overwritten), but the slot tables must only grow by `n_ok`.

### 6. Host side

The scheduler launches `verify graph`, then `accept`, then `draft graph x mtp_drafts`, and
issues one async copy of the result into pinned memory and an event. While that runs, it:

- streams the previous cycle's tokens to clients,
- checks stop conditions,
- prepares the next cycle's slot reservations.

Stop strings and max-token limits are checked on the readback; a cycle that overshoots discards
the extra tokens (they are already in KV; the request ends).

Strata's approach is an option for later: a persistent `wait_flag_ge_kernel` spins on a flag
the host writes into mapped memory, so the next cycle's work is already queued when the host
decides.

## Plan, in order

Each step stands alone and is measured with `~/strata-work/carbon-run.sh` (4 prompts, 2 runs)
and the self-test (`carbon devices --selftest`, 168 ok).

1. Output layer and picks inside the verify graph (design 1). Expect -0.1 to -0.2 ms per cycle.
2. Static draft `DeviceBatch` with device-written position, slot and row (design 3), still one
   launch per draft step from the host. Expect -0.2 to -0.4 ms.
3. Greedy acceptance and the draft chain without host round trips (designs 2 and 4a): one
   readback per cycle. Expect -0.5 to -0.8 ms.
4. Recurrent-state rollback from the device count (design 5).
5. Overlap host work with the GPU (design 6).
6. Optional: conditional nodes (design 4b), sampled acceptance on the GPU.

## Risks

- **Exactness.** Output must stay token-identical to the current MTP path for greedy decoding.
  Compare against `results/final-*.txt` from the same build without these changes.
- **Batches with several requests.** Acceptance counts differ per sequence, so the slot and
  position kernels work per sequence. Positions are already per-row tensors.
- **Prefix caching and shared slot tables** (`graph_fits` falls back to eager): the device path
  must fall back the same way.
- **CUDA graph capture rules.** Nothing in the captured region may read back to the host;
  carbon's `enable_cuda_graph_htod_cache` already makes accidental uploads fail the capture.

## Tried (2026-12-11)

- **Graph arena.** Carbon defined its own `cuMemAllocAsync` / `cuMemFreeAsync` (cudarc links
  the driver directly). While a graph was being captured, allocations on the capturing thread
  came from a pre-reserved buffer, with freed blocks reused last-freed-first. This is safe
  because the captured decode graph is one linear chain. Memory nodes per verify graph fell from
  1,199 to 12, and the working set was 2-4 MiB. Under nsys the launch went from 322 to 15 µs and
  idle time fell ~23%. Unprofiled throughput did not change (code 357.6 vs 356.9 tok/s), so it
  was not merged. Without reuse, the arena made kernels slower: fresh memory every allocation
  defeats the L2 cache.
- **Default memory pool release threshold** kept at 1 GiB, so freed memory survives
  synchronizations: no change.
