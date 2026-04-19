# engine.cpp — Final Implementation Review

This file is where the real fix lives. The landed implementation no longer treats graph replay as a mode of the main `Engine` context. It treats replay as a separate owned execution object.

> What follows maps the C++ code to the hardware primitives described in [00-gpu-fundamentals.md](00-gpu-fundamentals.md). When we say "QMD" or "push buffer," we mean the specific structures the GPU hardware reads.

---

## Root fix: `Engine::CapturedGraph`

`engine.cpp` now defines an internal `Engine::CapturedGraph` type that owns:

- a dedicated `IExecutionContext` — the TensorRT object whose mutable state (shape bindings, tensor addresses) becomes **QMD fields** at kernel launch time
- `cudaGraph_t` — the driver's internal representation of the captured computation graph
- `cudaGraphExec_t` — the **pre-built push buffer** that the driver submits to the GPFIFO on `cudaGraphLaunch()`
- the batch size used at capture time — which became the `grid_dim_x` field in every QMD

This is the core correction. The original implementation shared `mContext` between graph replay and ordinary `infer` or `infer_async` calls. That meant the QMDs frozen in the captured graph could become inconsistent with the context that produced them.

---

## Capture flow — mapped to the hardware path

`CapturedGraph::capture(...)` does the following:

1. **Create a fresh execution context** from `mEngine`.
   - This creates a new TensorRT `IExecutionContext` that will hold tensor addresses and shape bindings. These values eventually become QMD fields (constant buffer pointers, grid dimensions) via `cuLaunchKernel`.

2. **Call `prepare_context(...)` on that fresh context** with the caller's pointers and batch size.
   - `setInputShape()` sets the batch dimension → this becomes `grid_dim_x` (or a derived value) in QMDs when kernels are launched.
   - `setTensorAddress()` binds device pointers → these become `constant_buf[0]` entries in QMDs (kernel argument pointers).

3. **Run one warm-up enqueue and synchronize** outside capture.
   - Why: TensorRT performs lazy initialization on the first enqueue — workspace allocation, cuDNN algorithm auto-tuning, internal buffer setup. These operations call `cuMemAlloc` and other driver functions that **cannot be captured** in a CUDA graph (they're not asynchronous GPU work — they're CPU-side resource allocation). If they happened inside capture, `cudaStreamEndCapture` would fail.
   - At the hardware level: the warm-up runs the full dispatch path (QMD construction → push buffer → GPFIFO → GPU compute) and ensures all internal driver state is settled.

4. **Begin stream capture in `cudaStreamCaptureModeThreadLocal`**.
   - The driver enters capture mode on this stream. Any `cuLaunchKernel` call on this stream will be recorded (driver builds QMDs and stores them in the graph structure) instead of submitted to the GPFIFO.
   - `ThreadLocal` means only THIS thread's operations on THIS stream are captured. Other threads using other streams are unaffected. `Global` mode would require all CUDA calls across all threads to be capture-safe — unnecessarily restrictive.

5. **Enqueue again on the dedicated replay context**.
   - TRT calls `cuLaunchKernel` for each layer. The driver records each QMD into the graph structure instead of submitting it. The push buffer methods (WAIT, QMD, LAUNCH, SIGNAL) are recorded but not sent to the GPFIFO.

6. **End capture and instantiate the executable graph**.
   - `cudaStreamEndCapture` finalizes the graph: the driver now has a complete DAG of recorded `cuLaunchKernel` nodes with their QMDs.
   - `cudaGraphInstantiateWithFlags` pre-builds the complete push buffer — all N kernel QMDs + semaphore methods + launch commands in a contiguous buffer. This is the "frozen command stream" that `cudaGraphLaunch` will submit via one GPFIFO entry.

7. **Return a new `CapturedGraph` object** only if all of the above succeeds.

---

## Re-capture is now swap-on-success

`Engine::capture_cuda_graph(...)` no longer destroys the old graph first.

Instead it:

- builds a new `CapturedGraph` in temporary state
- and only then replaces `mCapturedGraph`

That fixes one of the audit findings directly. A bad re-capture attempt no longer strands the engine with no usable graph.

---

## Standard inference and graph replay now share logic, not state

Normal inference now uses:

- `prepare_context(*mContext, ...)`
- `enqueue_prepared(*mContext, stream)`

Graph capture uses the same helper pair, but on the dedicated replay context inside `CapturedGraph`.

### What `prepare_context()` does at the hardware level

```cpp
context.setInputShape(meta.name.c_str(), inputDims);   // → determines QMD grid_dim fields
context.setTensorAddress(meta.name.c_str(), ptr);       // → determines QMD constant_buf[0]
```

These TRT calls configure the execution context's internal state. When `enqueueV3()` later calls `cuLaunchKernel()` for each layer, the CUDA driver reads these values to construct the QMD:
- **Batch size → grid dimensions.** A batch of 4 on a layer with 256 output channels might produce `grid_dim = (4, 1, 1)` or `(16, 1, 1)` depending on TRT's tiling strategy.
- **Tensor address → constant buffer pointer.** The kernel's `constant_buf[0]` (argument block) holds the input/output device pointers. The GPU reads these from the QMD to know where tensor data lives.

### What `enqueue_prepared()` does

```cpp
context.enqueueV3(stream);  // → TRT dispatches all layers → N × cuLaunchKernel → N QMDs
```

This single call triggers the full dispatch cascade described in [00-gpu-fundamentals.md §8](00-gpu-fundamentals.md). For a 6-layer MLP, it produces ~6-12 QMDs in the CUDA driver, each written as a set of GPU methods into a push buffer, sequenced by timeline semaphore WAIT/SIGNAL pairs.

### Why one validation path + two contexts is correct

The split ensures:

- One set of validation and tensor-binding rules (no duplicated logic)
- Two separate execution contexts (no shared mutable state)
- The QMDs produced during capture are independent of the QMDs produced during normal inference

---

## Launch and invalidation — the hot path

- `launch_cuda_graph(...)` delegates to `mCapturedGraph->launch(...)` and throws if no graph exists.

  At the hardware level, `launch()` calls `cudaGraphLaunch(graphExec, stream)`. The driver takes the pre-built push buffer (all QMDs + methods) from `graphExec`, writes a GPFIFO entry pointing to it, and pokes the doorbell. **This is the entire hot path:** one driver call → one GPFIFO entry → one doorbell → GPU reads the pre-built push buffer and processes all kernels via their frozen QMDs and semaphore ordering.

- `invalidate_cuda_graph()` resets `mCapturedGraph`.

  The `CapturedGraph` destructor calls `cudaGraphExecDestroy` (releases the pre-built push buffer and driver-internal graph resources) then `cudaGraphDestroy` (releases the graph topology). The dedicated `IExecutionContext` is also destroyed, freeing TRT's internal state for that context.

- `has_cuda_graph()` checks whether `mCapturedGraph` is present.

Because `CapturedGraph` owns its own cleanup logic, the engine no longer has to manually juggle raw graph handles in multiple code paths. RAII ensures the push buffer, graph resources, and dedicated execution context are freed together.

---

## Compatibility detail: TensorRT 8.5 vs 10.x

The file now guards `DataType::kINT64` handling with `NV_TENSORRT_MAJOR >= 10`.

Why this exists:

- the target runtime validation used TensorRT 10.7
- the repo's default flake still exposed TensorRT 8.5 headers during local checks

Without that guard, the refactor would not even compile in the older header environment.

---

## What this file fixes compared to the original reviewed version

- No shared mutable execution context between capture and normal inference.
- No destructive tear-down before a new capture has succeeded.
- Less invasive capture mode.
- Clearer lifetime ownership.
- A code path that matches TensorRT's real replay contract instead of merely wrapping CUDA graph handles.
