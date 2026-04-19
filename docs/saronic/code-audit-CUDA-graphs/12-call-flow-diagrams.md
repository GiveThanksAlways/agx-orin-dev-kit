# Lay of the Land — Call Flow and Ownership Diagrams

This document is the "big picture" map. If you want to know **what calls what** and **what owns what** before reading the code, start here.

> Prereq: [00-gpu-fundamentals.md](00-gpu-fundamentals.md) introduces QMDs, push buffers, and the GPFIFO doorbell path that the bottom of every diagram eventually bottoms out on.

---

## 1. Module layout — three files, one feature

```
                      Saronic caller code (Rust)
                              │
                              ▼
   ┌───────────────────────────────────────────────────────────┐
   │ libinfer/src/lib.rs                                        │
   │   • safe Rust wrapper (struct Engine)                      │
   │   • cxx::bridge → C++ FFI                                  │
   │   • owns:  inner: UniquePtr<ffi::Engine>                   │
   └─────────────────────────┬──────────────────────────────────┘
                             │  (cxx-generated bridge, unsafe FFI)
                             ▼
   ┌───────────────────────────────────────────────────────────┐
   │ libinfer/src/engine.h                                      │
   │   • class Engine declaration                               │
   │   • struct CapturedGraph fwd-decl (opaque)                 │
   │   • class Logger : nvinfer1::ILogger                       │
   └─────────────────────────┬──────────────────────────────────┘
                             │
                             ▼
   ┌───────────────────────────────────────────────────────────┐
   │ libinfer/src/engine.cpp                                    │
   │   • Engine::load() → deserialize engine, build mContext    │
   │   • Engine::infer / infer_async  → use mContext            │
   │   • Engine::capture_cuda_graph   → build CapturedGraph     │
   │   • Engine::launch_cuda_graph    → replay                  │
   │   • struct CapturedGraph (defined here, hidden from .h)    │
   └─────────────────────────┬──────────────────────────────────┘
                             │
                             ▼
            NVIDIA TensorRT / CUDA Runtime / CUDA Driver
                             │
                             ▼
                  GPU hardware (GA10B on Orin)
```

Three source files, ~900 LOC total. The public Rust API is four methods for graphs (`capture_cuda_graph`, `launch_cuda_graph`, `invalidate_cuda_graph`, `has_cuda_graph`) plus two introspection helpers (`cuda_graph_num_nodes`, `get_input_dims`/`get_output_dims`).

---

## 2. Object graph — who owns what

This is the single most important diagram in the audit. The whole refactor is about getting this object graph right.

```
┌─────────────────────────────── Engine ─────────────────────────────────┐
│                                                                        │
│  mRuntime       : unique_ptr<IRuntime>         ← deserialize host      │
│  mEngine        : unique_ptr<ICudaEngine>      ← SASS binaries, plans  │
│  mContext       : unique_ptr<IExecutionContext>  ← NORMAL-INFER state  │
│                                                                        │
│  mTensorMetadata: vector<TensorMetadata>                               │
│  mMin/Opt/MaxBatchSize                                                 │
│  mOutputLengths                                                         │
│                                                                        │
│  mCapturedGraph : unique_ptr<CapturedGraph> ─┐                         │
│                                              │                         │
└──────────────────────────────────────────────┼─────────────────────────┘
                                               │
                                               ▼
                 ┌─────────── CapturedGraph ────────────┐
                 │                                      │
                 │  context   : unique_ptr<IExecution…> │ ← REPLAY state
                 │  graph     : cudaGraph_t             │   (topology only)
                 │  graphExec : cudaGraphExec_t         │ ← pre-built
                 │  batchSize : uint32_t                │   push buffer
                 │                                      │
                 └──────────────────────────────────────┘
```

Key invariant — **two independent TensorRT execution contexts**:

| Context | Mutated by | Consumed by |
|---|---|---|
| `Engine::mContext` | `infer`, `infer_async` via `prepare_context` | a fresh `enqueueV3` per call |
| `CapturedGraph::context` | `prepare_context` once at capture time | frozen inside the pre-built push buffer |

That isolation is the whole point of the v2 refactor. The QMDs baked into `graphExec` reference pointer values that came from `CapturedGraph::context` — and nothing else ever touches that context, so those QMDs stay valid indefinitely.

---

## 3. Happy-path call stack — `engine.infer()` (no graph)

Every frame of a perception loop that does NOT use graphs walks this full stack:

```
  Rust caller                        C++ Engine                    CUDA Runtime / Driver
  ───────────                        ──────────                    ─────────────────────
  engine.infer(                      Engine::infer(uint64_t*,…){
      &inputs,                          prepare_context(*mContext,…){
      &outputs,           ──►              for each tensor:
      stream,                                context.setInputShape(name, dims)
      batch)                                 context.setTensorAddress(name, ptr)
                                             ↑ TRT mutates mContext's internal
                                                plan-state → becomes QMD fields
                                          }
                                          enqueue_prepared(*mContext,stream){
                                            context.enqueueV3(stream) ─────┐
                                          }                                │
                                          cudaStreamSynchronize(stream)    ▼
                                        }                             TRT runtime:
                                                                       for each layer:
                                                                         cuLaunchKernel()
                                                                           → build QMD
                                                                           → write WAIT+
                                                                             QMD+LAUNCH+
                                                                             SIGNAL to
                                                                             push buffer
                                                                           → GPFIFO entry
                                                                           → doorbell @0x90
                                                                             (MMIO)
                                                                       ▼
                                                                     GPU: Host Interface
                                                                         → PBDMA
                                                                         → Compute Engine
                                                                         → SMs execute
```

**Cost profile (Orin, medium MLP, batch=8, FP16):**
- TRT shape binding + algorithm cache lookup: ~5–15 µs
- `enqueueV3` internal dispatch (iterate layers): ~2–5 µs
- N × `cuLaunchKernel` (QMD construction in driver): N × ~1–3 µs
- GPU compute itself: ~1–2 µs
- `cudaStreamSynchronize`: waits for GPU

Measured end-to-end: **~30 µs mean, ~45 µs P99** — roughly 90% of it is CPU dispatch, not GPU compute.

---

## 4. Capture-path call stack — `capture_cuda_graph()` (once)

```
  Rust caller                   Engine::capture_cuda_graph          Driver / TRT
  ───────────                   ───────────────────────────────     ────────────
  engine.capture_cuda_graph(    CapturedGraph::capture(engine,…){
      &inputs, &outputs,           // 1. fresh context
      stream, batch) ──►           createExecutionContext() ──────► TRT: alloc new
                                                                        context state

                                   // 2. bind shapes + addresses on NEW context
                                   prepare_context(*context,…)

                                   // 3. warm-up enqueue OUTSIDE capture
                                   enqueue_prepared(*context,stream) ─► cuLaunchKernel × N
                                   cudaStreamSynchronize(stream)           → GPU compute
                                                                           → workspace alloc
                                                                           → algo auto-tune

                                   // 4. ENTER capture mode
                                   cudaStreamBeginCapture(
                                       stream,ThreadLocal) ──────────► driver: flip stream
                                                                          into capture state

                                   // 5. enqueue AGAIN, intercepted by driver
                                   try{
                                     enqueue_prepared(*context,stream) ──► cuLaunchKernel × N
                                   } catch {                                 → driver records
                                     cudaStreamEndCapture(&graph);             QMDs into graph
                                     cudaGraphDestroy(graph);                  structure
                                     rethrow;                                → NO GPFIFO sub-
                                   }                                           mission happens

                                   // 6. FINALIZE
                                   cudaStreamEndCapture(stream,&graph) ──► driver: close
                                                                             graph topology
                                   cudaGraphInstantiateWithFlags(
                                       &graph_exec, graph, 0) ──────────► driver: pre-build
                                                                             push buffer
                                                                             (all QMDs +
                                                                              WAIT/SIGNAL
                                                                              methods) into
                                                                             one contiguous
                                                                             buffer
                                   return new CapturedGraph{
                                       context, graph, graph_exec, batch
                                   };
                                 }

                                 // swap-on-success: only NOW replace old
                                 mCapturedGraph = std::move(next);
```

Failure anywhere in steps 1–6 throws → the temporary `unique_ptr` unwinds → old `mCapturedGraph` is preserved. No stranded-engine state after a bad re-capture.

---

## 5. Replay hot path — `launch_cuda_graph()` (every frame)

This is the path that actually matters for Saronic's steady-state perception loop:

```
  Rust caller                       C++ Engine                       Driver
  ───────────                       ──────────                       ──────
  engine.launch_cuda_graph(         launch_cuda_graph(stream){
      stream) ──────────►             mCapturedGraph->launch(stream){
                                        cudaGraphLaunch(
                                          mCapturedGraph->graphExec,
                                          stream)   ─────────────────►  driver:
                                                                         • grab pre-built
                                      }                                    push buffer from
                                    }                                      graphExec
                                                                         • write 1 GPFIFO
                                                                           entry → GPPut++
                                                                         • dmb sy
                                                                         • MMIO @0x90
                                                                           doorbell
                                                                              ▼
                                                                         GPU Host Interface
                                                                         → PBDMA reads
                                                                           entire pre-built
                                                                           buffer
                                                                         → all N kernel QMDs
                                                                           + semaphore WAIT/
                                                                           SIGNAL sequenced
                                                                           in hardware
                                                                         → SMs execute
  stream.synchronize() ────────►                                         → caller waits
```

**Cost profile (same model/batch):** ~3 µs of CPU work, total.

No TRT shape binding. No algorithm selection. No per-kernel `cuLaunchKernel` overhead. One driver call, one GPFIFO entry, one doorbell — the GPU does the rest.

---

## 6. Lifecycle state machine

```
         ┌─────────────┐
         │ After load()│
         │             │
         │ mContext  ✓ │
         │ mCaptured   │
         │  Graph    ✗ │
         └──────┬──────┘
                │ capture_cuda_graph(inputs,outputs,stream,batch)
                ▼
         ┌─────────────┐        infer/infer_async are SAFE here
         │  Captured   │ ◄──── (they use mContext, not
         │             │        CapturedGraph::context)
         │ mContext  ✓ │
         │ mCaptured   │ ── launch_cuda_graph(stream)
         │  Graph    ✓ │          (N times, same pointers+batch)
         └──────┬──────┘
                │
                ├── capture_cuda_graph(...) again
                │      ├── success → new graph replaces old (old destroyed)
                │      └── failure → OLD graph preserved (swap-on-success)
                │
                ├── invalidate_cuda_graph()
                │      → CapturedGraph destructor runs:
                │          cudaGraphExecDestroy(graphExec)
                │          cudaGraphDestroy(graph)
                │          context.~IExecutionContext()
                │      → back to "After load()" state
                │
                └── ~Engine()
                       → invalidate_cuda_graph() first, then rest of Engine
```

Key: **invalidate is RAII**. Resetting the `unique_ptr<CapturedGraph>` tears down the pre-built push buffer, the graph topology, and the dedicated `IExecutionContext` in the correct order with no manual bookkeeping.

---

## 7. The v1 bug in one diagram

This is what the original `6723f71` commit shipped — and the reason the refactor existed:

```
            v1 (broken — shared context)
┌────────────────────────────────────────────────┐
│ Engine                                         │
│                                                │
│  mContext  ◄──── infer() mutates setInputShape │
│     ▲            and setTensorAddress every    │
│     │            call                          │
│     │                                          │
│     │            ← these are exactly the       │
│     │              values baked into the       │
│     │              captured QMDs               │
│     │                                          │
│  mGraph                                        │
│  mGraphExec  ─── references QMDs whose         │
│                  constant_buf[0] points to     │
│                  stale pointers after any      │
│                  subsequent infer() call       │
└────────────────────────────────────────────────┘

 → launch_cuda_graph after an infer() would replay
   QMDs whose addresses were overwritten. Silent
   memory corruption or incorrect outputs.
```

Compare to v2 (above in §2): the dedicated `CapturedGraph::context` is never re-used for ordinary inference, so the QMDs in `graphExec` never go stale.

---

## 8. Reading guide — which diagram maps to which code

| If you want to understand… | Look at this diagram | Then read |
|---|---|---|
| How the three source files relate | §1 module layout | [02-engine-h.md](02-engine-h.md) |
| Who owns what, the v2 fix | §2 object graph | [03-engine-cpp.md](03-engine-cpp.md) `struct CapturedGraph` |
| What a normal `infer()` costs | §3 call stack | [03-engine-cpp.md](03-engine-cpp.md) `Engine::infer` |
| What capture actually does | §4 capture flow | [03-engine-cpp.md](03-engine-cpp.md) `CapturedGraph::capture` |
| What replay actually does | §5 hot path | [03-engine-cpp.md](03-engine-cpp.md) `launch_cuda_graph` |
| The safety contract | §6 state machine | [04-lib-rs.md](04-lib-rs.md) |
| Why the refactor mattered | §7 the bug | [10-commit-walkthrough.md](10-commit-walkthrough.md) |
| GPU hardware primitives referenced above | — | [00-gpu-fundamentals.md](00-gpu-fundamentals.md) |
