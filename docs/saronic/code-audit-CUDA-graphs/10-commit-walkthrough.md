# Commit Walkthrough — How the Branch Comes Together

This page shows the three commits in order so you can read the branch as a linear narrative: build it → fix the real bug → harden.

---

## Commit 1: `6723f71` — Add CUDA graph capture/replay

**What:** Added the CUDA graph API surface — `capture_cuda_graph`, `launch_cuda_graph`, `invalidate_cuda_graph`, `has_cuda_graph` — plus the `bench_cuda_graph` A/B benchmark example and initial integration tests.

**Key decisions:**
- The API takes the same `(input_ptrs, output_ptrs, stream, batch_size)` shape as `infer`, so callers already know how to use it.
- Capture goes through the real CUDA runtime: `cudaStreamBeginCapture` → `enqueueV3` → `cudaStreamEndCapture` → `cudaGraphInstantiateWithFlags`.
- Replay is a single `cudaGraphLaunch()` call.

**What was wrong (found in review):**
The v1 implementation shared `mContext` (the engine's single `IExecutionContext`) between graph capture/replay and normal `infer`/`infer_async`. That meant calling `infer()` after capture would mutate the context's shape bindings and tensor addresses, silently corrupting the captured graph's replay state. TensorRT replays are tied to the execution context state at capture time.

---

## Commit 2: `b734044` — Fix the root bug (dedicated replay context)

**What:** Refactored graph capture to use a dedicated `IExecutionContext` owned by a new `CapturedGraph` RAII struct, separate from the engine's normal `mContext`.

**The fix in detail:**

```
Before (v1):                        After (v2):
┌──────────────┐                    ┌──────────────┐
│   Engine     │                    │   Engine     │
│              │                    │              │
│  mContext ◄──┼── infer()          │  mContext ◄──┼── infer()
│       ▲      │                    │              │
│       └──────┼── graph replay     │  mCapturedGraph ──┐
│              │                    │              │    │
│  mGraph      │                    └──────────────┘    │
│  mGraphExec  │                    ┌──────────────────┐│
│              │                    │  CapturedGraph   ││
└──────────────┘                    │    context ◄─────┘│
                                    │    graph          │
                                    │    graphExec      │
                                    └──────────────────┘
```

v1 had one context doing double duty. v2 gives replay its own context so `infer()` and `launch_cuda_graph()` never interfere.

**Other changes in this commit:**
- Split `enqueue()` into `prepare_context()` + `enqueue_prepared()` so both contexts share one validation path.
- Swap-on-success: build the new graph fully, then replace `mCapturedGraph` only if capture succeeded. Failed re-capture preserves the old graph.
- `cudaStreamCaptureModeThreadLocal` instead of `Global` (less invasive).
- `build.rs` now requires explicit `TENSORRT_INCLUDE_DIRS` (deterministic builds).
- Added regression tests: context mutation survival, failed re-capture preservation, multi-input replay.

---

## Commit 3: `6fc78ec` — Harden

**What:** Polish pass for production readiness.

- `-Werror` added to C++ build flags (safety-critical code should fail on warnings).
- `CapturedGraph` marked non-copyable with `= delete` on copy ctor/assignment.
- Removed dead `cmake` build-dependency from `Cargo.toml`.
- Removed redundant `[[example]]` entries (Cargo auto-discovers examples).
- Clarified `UINT8`/`BOOL` byte-size comment.

---

## Post-audit cleanup (this audit)

Additional dead code removed after the full code audit:

- Removed `TensorMetadata::dataTypeSize` field (populated but never read — Rust computes byte sizes independently).
- Removed `getDataTypeSize()` function (only consumer was the removed field).
- Removed no-op `resize(info.dims, 0)` calls and the `resize()` template itself.
- Removed unused `#include <NvInferPluginUtils.h>`.
- Removed unused `rand = "0.8.5"` dev-dependency.
- Added explicit `CapturedGraph(CapturedGraph&&) = default` / `operator=(CapturedGraph&&) = default` (Rule of Five alongside deleted copy and user-declared destructor).

All 19 tests pass after cleanup.

---

## Reading order

If you want to understand the branch, read in this order:

1. **[00-gpu-fundamentals](00-gpu-fundamentals.md)** → GPU architecture from first principles: QMDs, GPFIFO, push buffers, semaphores, and the full CPU-to-GPU command path
2. **[12-call-flow-diagrams](12-call-flow-diagrams.md)** → lay of the land: module layout, object graph, capture/replay call stacks, and state machine in ASCII
3. **This file** → the narrative arc of the three commits
4. **[01-overview](01-overview.md)** → what the refactor achieved and the empirical validation
5. **[02-engine-h](02-engine-h.md)** → ownership model in the header
6. **[03-engine-cpp](03-engine-cpp.md)** → the actual capture/replay implementation
7. **[04-lib-rs](04-lib-rs.md)** → the Rust API surface
8. **[05-tests](05-tests.md)** → what the tests prove
9. **[06-benchmark](06-benchmark.md)** → benchmark methodology, fresh numbers, and introspection evidence
10. **[08-cuda-graphs-vs-tinygrad-hcqgraph](08-cuda-graphs-vs-tinygrad-hcqgraph.md)** → deep dive on what's in a push buffer at the hardware level
11. **[09-when-cuda-graphs-matter](09-when-cuda-graphs-matter.md)** → when this matters for Saronic, with the dispatch overhead model
12. **[11-alternative-approaches](11-alternative-approaches.md)** → why stream-capture-with-dedicated-context beat the other options
