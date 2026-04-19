# integration tests — Final Coverage

The original graph tests stayed, and the landed refactor added targeted regression tests for the exact failure modes found in review.

> Tests validate that the hardware invariants described in [00-gpu-fundamentals.md](00-gpu-fundamentals.md) are preserved: captured QMDs remain valid after normal inference mutates the main context, and the pre-built push buffer survives failed re-capture attempts.

---

## What the new tests cover

### `test_cuda_graph_survives_standard_inference_mutation`

Flow:

- capture a graph at batch size 1
- run ordinary `infer(...)` at batch size 3 on the same engine
- replay the graph and verify output correctness

Why it matters:

This is the direct proof that replay no longer depends on a shared mutable TensorRT context. At the hardware level: the QMDs frozen in the captured graph (with `grid_dim` for batch=1 and `constant_buf[0]` pointing to the original tensor addresses) must remain valid even after `infer()` calls `prepare_context(*mContext, ...)` with different shape bindings and tensor addresses on the **separate** `mContext`. In the old code, both paths used the same context — so `infer()` would overwrite the shape bindings that the captured QMDs depended on.

---

### `test_cuda_graph_capture_failure_preserves_previous_graph`

Flow:

- capture one known-good graph
- force a bad re-capture attempt by passing the wrong number of inputs
- confirm the call fails
- confirm the previously captured graph still launches and produces correct output

Why it matters:

This validates the new swap-on-success capture flow. `CapturedGraph::capture()` builds the new graph in a temporary `std::unique_ptr` — which means constructing a new `IExecutionContext`, running the warm-up enqueue, and attempting `cudaStreamBeginCapture`. If any step fails, the temporary is destroyed and `mCapturedGraph` still points to the original pre-built push buffer with its valid QMDs. The old code destroyed the existing graph **before** attempting re-capture, so a failure would strand the engine with no graph at all.

---

### `test_cuda_graph_multi_input_capture_and_launch`

Flow:

- load the two-input test engine
- capture a graph with both input pointers bound
- replay and validate the expected output

Why it matters:

This closes a real coverage gap from the earlier audit notes. Each input tensor gets a separate `setTensorAddress()` call during `prepare_context()`, which means the captured QMDs for each layer reference **different** constant buffer entries depending on which inputs that layer consumes. Multi-input models have more complex QMD argument layouts, and this test proves the capture path handles them correctly.

---

## Existing graph tests still matter

The original graph tests remain useful and were not made obsolete by the refactor:

- `test_cuda_graph_capture_and_launch`
- `test_cuda_graph_repeated_launches`
- `test_cuda_graph_invalidate`
- `test_cuda_graph_launch_without_capture`

Together with the new regression tests, they cover:

- happy-path capture/replay
- repeated replay stability
- invalidation lifecycle
- launch-before-capture failure
- replay safety after normal inference mutates the main context
- failed re-capture preservation
- multi-input replay

---

## Validation result that matters

- **19 integration tests passed** under TensorRT 10.7 / CUDA 12.6.
- The repo's older TensorRT 8.5 shell is not a valid end-to-end runtime for the checked-in engine fixtures, so the passing target-runtime result is the one to trust for this feature.

---

## What remains intentionally out of scope

- Shape-keyed graph caches or `cudaGraphExecUpdate`, because the API does not implement them.
- Shared concurrent use of one `Engine` across threads; the type is `Send` but not `Sync`.
