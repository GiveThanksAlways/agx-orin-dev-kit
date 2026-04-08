# Benchmark and Validation Notes

## Important distinction

The landed refactor commit `b734044` was about **correctness and TensorRT best-practice usage**, not about changing the benchmark surface.

The earlier audit of `6723f71` included `examples/bench_cuda_graph.rs` and microbenchmark numbers. Those numbers are still useful motivation for why CUDA Graphs exist, but they are not the acceptance criteria for the refactor that actually shipped.

---

## What we validated instead

The final gating checks were:

- correct capture on a dedicated replay context
- safe coexistence of graph replay and normal inference
- preservation of the last good graph when re-capture fails
- multi-input replay behavior
- deterministic build setup via explicit TensorRT include paths

That is the right priority ordering because the review found a semantic bug, not an absence of speed.

---

## Why correctness came before benchmarking

A graph replay path that is fast but tied to an unsafe shared TensorRT context is the wrong trade.

The refactor fixes the invariant first:

- standard inference mutates `mContext`
- captured replay uses a different execution context

Once that is true, the feature is worth benchmarking. Before that, performance numbers are interesting but not trustworthy as a production recommendation.

---

## Current performance expectation

The refactor should preserve the original CUDA graph performance story because the hot path is still `cudaGraphLaunch()`.

The extra work introduced by the fix happens at capture time only:

- create a dedicated replay context
- warm it up
- capture and instantiate the graph

Steady-state replay remains a single graph launch.

---

## Final validation command shape

The passing end-to-end run used the libinfer repo shell with explicit TensorRT 10.7 / CUDA 12.6 paths:

```bash
cd external/libinfer
direnv exec . env \
  TENSORRT_LIBRARIES=... \
  TENSORRT_INCLUDE_DIRS=... \
  CUDA_INCLUDE_DIRS=... \
  CUDA_LIBRARIES=... \
  cargo test --tests
```

That target-runtime run passed.

---

## What to do with the older benchmark notes

Treat them as evidence that CUDA graphs matter for small, dispatch-bound models.

Do not treat them as proof that the original shared-context implementation was acceptable. The landed refactor exists precisely because the semantics needed to be corrected before the optimization could be considered production-ready.
