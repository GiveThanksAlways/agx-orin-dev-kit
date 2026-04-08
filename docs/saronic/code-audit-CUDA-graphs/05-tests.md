# integration tests — Final Coverage

The original graph tests stayed, and the landed refactor added targeted regression tests for the exact failure modes found in review.

---

## What the new tests cover

### `test_cuda_graph_survives_standard_inference_mutation`

Flow:

- capture a graph at batch size 1
- run ordinary `infer(...)` at batch size 3 on the same engine
- replay the graph and verify output correctness

Why it matters:

This is the direct proof that replay no longer depends on a shared mutable TensorRT context.

---

### `test_cuda_graph_capture_failure_preserves_previous_graph`

Flow:

- capture one known-good graph
- force a bad re-capture attempt by passing the wrong number of inputs
- confirm the call fails
- confirm the previously captured graph still launches and produces correct output

Why it matters:

This validates the new swap-on-success capture flow. The old graph survives a failed re-capture attempt.

---

### `test_cuda_graph_multi_input_capture_and_launch`

Flow:

- load the two-input test engine
- capture a graph with both input pointers bound
- replay and validate the expected output

Why it matters:

This closes a real coverage gap from the earlier audit notes. Multi-input address binding now has explicit graph-path coverage.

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
