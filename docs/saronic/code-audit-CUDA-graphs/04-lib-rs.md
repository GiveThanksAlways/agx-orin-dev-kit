# lib.rs — Final API Surface

The Rust API stayed intentionally stable. The refactor was internal, but the docs and safety contract were tightened so the Rust surface now describes the real runtime invariant.

---

## Public graph API did not change

Rust callers still use:

- `capture_cuda_graph(...)`
- `launch_cuda_graph(...)`
- `invalidate_cuda_graph()`
- `has_cuda_graph()`

That was the right trade. The caller already manages device pointers and streams correctly in v2. The bug was in C++ TensorRT state sharing, not in the Rust method signatures.

---

## What changed in `lib.rs`

- The CXX FFI signatures stayed the same.
- The doc comments now explicitly say capture uses a dedicated TensorRT replay context.
- The safety notes now make the replay contract explicit:
  - replay is tied to the same device pointers used during capture
  - replay is tied to the same batch size used during capture
  - `launch_cuda_graph` does not synchronize the stream
  - `invalidate_cuda_graph` tears down the dedicated replay context as well as the graph resources

---

## Why keeping the API stable mattered

Changing the Rust surface would have created downstream migration work without addressing the root issue.

The refactor goal was:

- preserve the ergonomic shape of the v2 API
- fix the internal TensorRT ownership bug
- make the safety/docs contract match the implementation that actually ships

That is exactly what landed.

---

## Practical caller contract after the refactor

- Reuse the same input and output device pointers for replay.
- Reuse the same batch size for replay.
- Synchronize the stream before reading outputs after `launch_cuda_graph`.
- Continue using `infer` and `infer_async` after capture if needed; the dedicated replay context makes that safe now.

---

## What did not need to change

No new graph-specific Rust types were added. The API still reuses `CUdeviceptr` and `CUstream` from `cudarc`.

That remains the right design: CUDA graphs add replay behavior, not a new caller-side memory model.
