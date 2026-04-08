# engine.cpp — Final Implementation Review

This file is where the real fix lives. The landed implementation no longer treats graph replay as a mode of the main `Engine` context. It treats replay as a separate owned execution object.

---

## Root fix: `Engine::CapturedGraph`

`engine.cpp` now defines an internal `Engine::CapturedGraph` type that owns:

- a dedicated `IExecutionContext`
- `cudaGraph_t`
- `cudaGraphExec_t`
- the batch size used at capture time

This is the core correction. In TensorRT, a captured graph is tied to one prepared execution context. The original implementation shared `mContext` between graph replay and ordinary `infer` or `infer_async` calls. The landed version does not.

---

## Capture flow now matches the runtime invariant

`CapturedGraph::capture(...)` does the following:

1. Create a fresh execution context from `mEngine`.
2. Call `prepare_context(...)` on that fresh context with the caller's pointers and batch size.
3. Run one warm-up enqueue and synchronize outside capture.
4. Begin stream capture in `cudaStreamCaptureModeThreadLocal`.
5. Enqueue again on the dedicated context.
6. End capture and instantiate the executable graph.
7. Return a new `CapturedGraph` object only if all of the above succeeds.

Why this sequence matters:

- The warm-up enqueue keeps TensorRT lazy setup out of the graph body.
- `ThreadLocal` avoids the unnecessary strictness of `cudaStreamCaptureModeGlobal`.
- Returning a fully-built object lets `Engine::capture_cuda_graph(...)` swap it in only on success.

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

That is the right split:

- one set of validation and tensor-binding rules
- two separate execution contexts

This keeps behavior consistent without reintroducing the original state-sharing bug.

---

## Launch and invalidation are simpler

- `launch_cuda_graph(...)` delegates to `mCapturedGraph->launch(...)` and throws if no graph exists.
- `invalidate_cuda_graph()` resets `mCapturedGraph`.
- `has_cuda_graph()` checks whether `mCapturedGraph` is present.

Because `CapturedGraph` owns its own cleanup logic, the engine no longer has to manually juggle raw graph handles in multiple code paths.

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
