# Observations and Final Readiness

---

## What is better about the landed version

1. **It fixes the real bug at the root.** TensorRT replay state is isolated from ordinary inference state instead of sharing one mutable context.

2. **It keeps the external API stable.** The caller still captures and replays using the same four methods. That avoided unnecessary downstream churn.

3. **It makes re-capture non-destructive.** A failed re-capture no longer strands the engine without a usable graph.

4. **It hardens the build contract.** Explicit TensorRT include paths mean the feature does not depend on whatever compiler include state happens to be present in a shell.

5. **It turns review findings into regression tests.** The most important correctness concerns are now encoded in tests, not left as review comments.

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
- validated on TensorRT 10.7 / CUDA 12.6

This is now the right libinfer CUDA graph baseline to build on. Any future work should extend this version rather than the original shared-context capture implementation.
