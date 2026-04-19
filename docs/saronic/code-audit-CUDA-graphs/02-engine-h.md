# engine.h — Final State After Refactor

The public CUDA graph API stayed intentionally small. The meaningful header change was not the method list; it was the ownership model behind it.

> For background on QMDs and execution contexts, see [00-gpu-fundamentals.md](00-gpu-fundamentals.md).

---

## Public API stayed stable

`Engine` still exposes four graph-related methods:

- `capture_cuda_graph(...)`
- `launch_cuda_graph(...)`
- `invalidate_cuda_graph()`
- `has_cuda_graph() const`

That stability is deliberate. The bug was internal TensorRT state ownership, not caller ergonomics. Callers already had the right information: device pointers, stream, and batch size.

---

## The important header change

The old mental model was effectively "Engine owns two raw graph handles." The landed header makes the real invariant explicit:

```cpp
struct CapturedGraph;
std::unique_ptr<CapturedGraph> mCapturedGraph;
```

A captured graph is now modeled as a distinct owned object instead of two CUDA fields hanging off the main engine.

That matters because a valid replay object is more than `cudaGraph_t` plus `cudaGraphExec_t`. It is also tied to a specific prepared TensorRT execution context — the context whose `setInputShape()` and `setTensorAddress()` calls determined the QMD fields (grid dimensions, constant buffer pointers, program addresses) frozen in the captured graph. If that context is mutated, the frozen QMDs become inconsistent with TRT's internal state.

---

## New private helper split

The header now separates context preparation from enqueue:

```cpp
void prepare_context(... ) const;
void enqueue_prepared(... ) const;
```

Why this split exists:

- `prepare_context` handles shape validation, batch checks, and tensor-address binding. These operations configure the `IExecutionContext` — setting the values that will become QMD fields when `enqueueV3()` triggers `cuLaunchKernel()` calls.
- `enqueue_prepared` assumes the context is already configured and only performs `enqueueV3`. This is where TensorRT dispatches all layers, each producing one or more `cuLaunchKernel()` calls that construct QMDs and write GPU methods (WAIT + QMD + LAUNCH + SIGNAL) into push buffers.

That lets the implementation reuse one validation path across two different contexts:

- `mContext` for normal inference — QMDs are built and submitted fresh each call
- the dedicated replay context inside `CapturedGraph` for capture — QMDs are built and recorded into the graph structure, then frozen into a pre-built push buffer at `cudaGraphInstantiate()`

---

## Why the ownership model is better

- It matches TensorRT's actual runtime contract: replay state is coupled to one execution context.
- It prevents the main inference context and replay context from being conflated.
- It gives graph lifetime RAII cleanup through `std::unique_ptr` and the `CapturedGraph` destructor.
- It makes the header tell the truth about the object graph instead of hiding the hard part in `.cpp` state transitions.

---

## Practical invariant after the refactor

- `mContext` is for ordinary `infer` and `infer_async`.
- `mCapturedGraph` is for replay only.
- A captured replay is still fixed to the batch size and device pointers used at capture time.
- Normal `infer` and `infer_async` calls after capture are now expected and safe.
