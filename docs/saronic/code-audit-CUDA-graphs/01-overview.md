# Code Audit: CUDA Graph Capture/Replay for v2 API

**Branch:** `performance-features-and-cuda-graphs-v2`
**Original audited commit:** `6723f71`
**Landed refactor commit:** `b734044`
**Platform validated:** Jetson AGX Orin 64GB · CUDA 12.6 · TensorRT 10.7.0.23 · SM 8.7

> **If you're new to GPU architecture**, start at [00-gpu-fundamentals.md](00-gpu-fundamentals.md): QMDs, GPFIFO, push buffers, semaphores, the CPU-to-GPU command path from first principles.
>
> **If you want the lay of the land first**, read [12-call-flow-diagrams.md](12-call-flow-diagrams.md): module layout, object graph, capture/replay call stacks, and the state machine all in ASCII.

---

## TL;DR

We kept the CUDA graph API, but changed the implementation so graph replay owns a dedicated TensorRT execution context instead of sharing the engine's normal mutable context.

That refactor was necessary because TensorRT graph replay is tied to execution-context state. The original implementation captured one context and then kept using that same context for ordinary `infer` and `infer_async` calls. That is the wrong invariant for a feature that is supposed to freeze replay state.

---

## Why CUDA Graphs exist — the hardware motivation

Every `engine.infer()` call triggers a cascade of CPU work before a single GPU instruction fires (see [00-gpu-fundamentals.md §8](00-gpu-fundamentals.md) for the complete breakdown):

1. **TensorRT** resolves tensor shapes, selects cuDNN/cuBLAS algorithms, binds workspace memory (~5-15 µs)
2. **TensorRT** calls `cuLaunchKernel()` once per network layer (~1-3 µs × N layers)
3. **CUDA driver** constructs a QMD (Queue Meta Descriptor — the 64-byte hardware data structure that tells the GPU what to compute) for each kernel, writes GPU methods into a push buffer, submits via GPFIFO ring, and pokes the doorbell MMIO register
4. **GPU hardware** reads the push buffer, parses QMDs, dispatches thread blocks to SMs

For a small model (3-layer MLP), GPU compute takes ~3 µs but the total dispatch path takes ~15-25 µs. **85% of wall time is overhead.**

CUDA Graph capture records all of steps 1-3 once, freezing the complete push buffer (with all QMDs, semaphore waits/signals, and launch commands pre-built). On replay, `cudaGraphLaunch()` submits the pre-built buffer directly — **skipping TRT dispatch, skipping per-kernel driver calls, skipping QMD construction.** One driver call replaces the entire stack.

---

## Why this refactor existed

- Fix the root cause, not the symptom: separate captured replay state from ordinary `enqueueV3` state.
- Keep the public API stable so downstream code does not have to be rewritten.
- Make re-capture safe: a failed capture should not destroy the previous good graph.
- Make builds reproducible: TensorRT headers should come from an explicit include path, not ambient shell state.

The hardware reason the context separation matters: TensorRT's `IExecutionContext` holds the mutable state that becomes QMD fields at capture time — tensor addresses become `constant_buf[0]` pointers in QMDs, batch size becomes `grid_dim_x`, optimization profile selects which SASS binary fills `program_address`. If you mutate the context after capture, you've invalidated the frozen QMDs. The fix is simple: **give replay its own context that nobody else touches.**

---

## What changed

| Area | Landed change | Why |
| --- | --- | --- |
| Engine ownership | `Engine` now holds `std::unique_ptr<CapturedGraph>` | A captured graph is not just two CUDA handles; it is a replay context plus graph resources |
| TensorRT contexts | Replay uses its own `IExecutionContext`; normal inference keeps using `mContext` | Prevents normal inference from mutating state baked into the captured graph |
| Capture flow | Build a fresh graph first, then swap it in on success | Preserves the last good graph if re-capture fails |
| Capture mode | `cudaStreamCaptureModeThreadLocal` | Less invasive than `Global` while still correct for this usage |
| Build contract | `build.rs` now requires `TENSORRT_INCLUDE_DIRS` | Deterministic header resolution across Nix shells and ad hoc environments |
| Regression coverage | Added tests for context mutation, failed re-capture, and multi-input replay | Locks the review findings into CI-visible behavior |

---

## Why the dedicated replay context matters

The caller-managed-pointer v2 API was already a good fit for CUDA graphs because the caller controls the device allocations and can keep pointer addresses stable. The actual bug was internal: TensorRT replay state was sharing the same mutable execution context as ordinary inference.

The landed design fixes that without changing the external API. Callers still capture once and replay many times, but replay is now backed by a context whose shape bindings and tensor addresses are not reused for unrelated inference calls.

---

## Validation summary (re-run against this branch, Orin AGX 64GB, TRT 10.7.0.23 / CUDA 12.6)

- **Tests:** `cargo test --tests` → **20 passed, 0 failed** (including multi-input capture, context-mutation survival, failed re-capture preservation, and `cudaGraphGetNodes()` introspection).
- **Empirical speedups** (32 768 timed iters, 2 048 warmup) — see [06-benchmark.md](06-benchmark.md) for full tables:

  | Model | Kernel nodes | Mean speedup | P99 speedup | Graph-path min |
  |---|---:|---:|---:|---:|
  | tiny (1-layer FP32, batch=4)    | 1 | **2.73×** | **2.22×** | 3.01 µs |
  | medium MLP (3-layer FP16, batch=8) | 3 | **1.66×** | **2.25×** | 3.04 µs |
  | deep MLP (6-layer FP16, batch=8)   | 8 | **1.82×** | **2.33×** | 3.10 µs |

- **Proof CUDA graphs are actually used, not just linked:**
  1. `cudaGraphGetNodes()` returns 1 / 2 / 3 / 8 kernel nodes for the four fixtures, zero before capture and after invalidate.
  2. The graph-path **min** collapses to a flat ~3 µs across all three benchmarks regardless of kernel count — that is the cost of one driver call + one GPFIFO entry + one doorbell. It is not achievable via `enqueueV3`, whose min scales with layer count.

- **Caveat for anyone reproducing this:** the repo's default direnv shell pins TensorRT 8.5 / CUDA 11.4 and cannot deserialize the checked-in fixtures. Use `nix develop ./examples/libinfer` (jetpack-nixos nvidia-jetpack6 → TRT 10.7 / CUDA 12.6) to build, test, and benchmark this branch. Exact commands in [06-benchmark.md §Validation commands](06-benchmark.md).

---

## Files changed in the landed refactor

| File | Summary |
| --- | --- |
| `src/engine.h` | Replaced raw graph-handle ownership with `CapturedGraph` and split context preparation from enqueue |
| `src/engine.cpp` | Added dedicated replay-context capture path, safe swap-on-success capture, and `ThreadLocal` capture mode |
| `src/lib.rs` | Kept the API stable and updated the safety/docs contract to describe the dedicated replay context |
| `tests/integration.rs` | Added regression tests for context mutation, failed re-capture preservation, and multi-input replay |
| `build.rs` | Requires explicit TensorRT include paths and splits include/lib search env vars deterministically |
| `flake.nix` | Exports `TENSORRT_INCLUDE_DIRS` for the libinfer dev shell |
| `README.md` | Documents the updated build contract and graph constraints |

---

## Net result

The landed version keeps the fast `cudaGraphLaunch()` replay path, but fixes the TensorRT context-lifetime bug at the root instead of treating CUDA graph state as just two extra CUDA handles attached to the main engine.

---

## How to use it

For a Saronic engineer adding graph replay to an existing inference call:

```rust
// Before: standard inference (CPU dispatch overhead on every call)
loop {
    engine.infer(&inputs, &outputs, stream.cu_stream(), batch)?;
}

// After: capture once, replay forever (one cudaGraphLaunch per call)
engine.capture_cuda_graph(&inputs, &outputs, stream.cu_stream(), batch)?;
loop {
    engine.launch_cuda_graph(stream.cu_stream())?;
    stream.synchronize()?;  // sync before reading outputs
}
```

Constraints:
- Reuse the **same device pointers** and **same batch size** for every replay.
- `infer()` / `infer_async()` still work after capture (they use a separate context).
- Call `invalidate_cuda_graph()` to free graph resources.

---

## Commit progression

The branch reads as a linear narrative (see [10-commit-walkthrough.md](10-commit-walkthrough.md) for details):

```
6723f71  Add CUDA graph API (v1 — shared context, correct API shape)
   ↓     code review finds shared-context bug
b734044  Fix the root bug (v2 — dedicated replay context, swap-on-success)
   ↓     hardening pass
6fc78ec  Polish (-Werror, delete-copy, remove dead deps)
   ↓     full code audit
7e35766  Remove dead fields/functions, add graph introspection + test
```

---

## Reading order

1. **[00-gpu-fundamentals.md](00-gpu-fundamentals.md)** — GPU architecture from first principles (QMDs, GPFIFO, push buffers, semaphores)
2. **[12-call-flow-diagrams.md](12-call-flow-diagrams.md)** — lay of the land: module layout, object graph, capture/replay call stacks, state machine
3. **This file** — what the refactor achieved and the empirical validation
4. **[10-commit-walkthrough.md](10-commit-walkthrough.md)** — the three-commit narrative
5. **[02-engine-h.md](02-engine-h.md)** → **[03-engine-cpp.md](03-engine-cpp.md)** → **[04-lib-rs.md](04-lib-rs.md)** — code-level walkthrough
6. **[05-tests.md](05-tests.md)** → **[06-benchmark.md](06-benchmark.md)** — what the tests and benchmarks prove
7. **[08-cuda-graphs-vs-tinygrad-hcqgraph.md](08-cuda-graphs-vs-tinygrad-hcqgraph.md)** — deep dive on what's actually in a push buffer
8. **[09-when-cuda-graphs-matter.md](09-when-cuda-graphs-matter.md)** — when this matters for Saronic
9. **[11-alternative-approaches.md](11-alternative-approaches.md)** — why stream-capture with a dedicated context beat the other options
10. **[07-observations.md](07-observations.md)** — readiness summary
