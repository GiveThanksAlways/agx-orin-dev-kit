# Observations and Final Readiness

> For the hardware model underlying these observations, see [00-gpu-fundamentals.md](00-gpu-fundamentals.md).

---

## What is better about the landed version

1. **It fixes the real bug at the root.** TensorRT replay state is isolated from ordinary inference state instead of sharing one mutable context. In hardware terms: the QMDs frozen in the captured push buffer are produced by a context that nobody else mutates — so `grid_dim`, `constant_buf[0]`, and `program_address` fields in those QMDs remain valid indefinitely.

2. **It keeps the external API stable.** The caller still captures and replays using the same four methods. That avoided unnecessary downstream churn.

3. **It makes re-capture non-destructive.** A failed re-capture no longer strands the engine without a usable graph. The existing `cudaGraphExec_t` (pre-built push buffer) is preserved until a new one is successfully created.

4. **It hardens the build contract.** Explicit TensorRT include paths mean the feature does not depend on whatever compiler include state happens to be present in a shell.

5. **It turns review findings into regression tests.** The most important correctness concerns — context mutation survival, re-capture preservation, multi-input binding — are now encoded in tests, not left as review comments.

---

## Why we did not add more machinery

- No shape-keyed graph cache: not needed to fix the correctness bug.
- No `cudaGraphExecUpdate`: premature without a concrete dynamic-shape workload that demands it.
- No API expansion: callers already had the right primitives.

This was the right scope choice. The review called for a root-cause fix, not a second system layered on top of a flawed one.

---

## Remaining constraints

- Replays are still fixed to the device pointers and batch size used during capture.
- A separate capture is still required per shape or batch configuration.
- The repo's older TensorRT 8.5 dev shell still needs fixture cleanup if it is meant to run the same integration tests as the 10.7 target runtime.

None of those are regressions from the refactor. They are normal constraints of the current feature boundary.

---

## Readiness conclusion

For the Jetson Orin target runtime we care about, the feature is in a much better state now:

- correct ownership model
- targeted regression coverage
- stable public API
- validated on TensorRT 10.7.0.23 / CUDA 12.6 with **20/20 integration tests passing** on this branch
- empirical speedup demonstrated on three model sizes: tiny **2.73×** mean / **2.22×** P99, medium MLP **1.66×** mean / **2.25×** P99, deep MLP **1.82×** mean / **2.33×** P99 (full tables in [06-benchmark.md](06-benchmark.md))
- programmatic proof CUDA graphs are actually used: `cudaGraphGetNodes()` returns non-zero kernel counts (1/2/3/8 for our four fixtures) and the graph-path *min* flatlines at ~3 µs regardless of model depth — exactly the expected cost of one `cudaGraphLaunch` → one GPFIFO entry → one doorbell

This is now the right libinfer CUDA graph baseline to build on. Any future work should extend this version rather than the original shared-context capture implementation.
