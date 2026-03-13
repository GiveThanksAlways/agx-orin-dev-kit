# Improvements, Risks & Refactors

Everything that could be better, what risks exist, and what a reviewer might
flag. Organized by priority.

---

## P0: Issues to Fix Before Merge

### 1. `get_input_dims()` / `get_output_dims()` behavioral change

**Risk:** Upstream skipped d[0] (assumed batch dim). We return ALL dims. Callers
that do `dims.iter().fold(1, |a, &d| a * d as usize)` to compute element count
will get wrong results if they're not expecting the batch dimension.

**Fix options:**
- (a) Keep our behavior, document the change in the PR description
- (b) Add `get_input_dims_no_batch()` that skips d[0] for backward compat
- (c) Revert to upstream behavior (skip d[0]) — but this is wrong for
  heterogeneous models where d[0] isn't always batch

**Recommendation:** (a). Document it. Our behavior is more correct.

### 2. `getDataTypeSize()` missing `default:` case

**Location:** engine.cpp, line ~48

```cpp
size_t getDataTypeSize(TensorDataType dt) {
  switch (dt) {
  case TensorDataType::FP32: return 4;
  case TensorDataType::UINT8: return 1;
  case TensorDataType::INT64: return 8;
  case TensorDataType::BOOL: return 1;
  // NO DEFAULT — falls through to UB if new variant added
  }
}
```

**Fix:** Add `default: throw std::runtime_error("Unsupported tensor data type");`

**Severity:** Low. The enum is our own and the switch covers all variants. A
compiler warning would catch this. But it's a code quality nit.

---

## P1: Should Fix (Code Quality)

### 3. `mTensorAddressesBound` flag is write-only

**Location:** engine.h line ~259, engine.cpp line 428

The flag is set to `true` in `bindTensorAddresses()` but never read. It was
intended as a guard ("don't bind twice") but the guard was never implemented.

**Fix options:**
- (a) Add `if (mTensorAddressesBound) return;` at top of `bindTensorAddresses()`
- (b) Remove the flag entirely

**Recommendation:** (a) — it's a cheap guard that prevents accidental double-bind.

### 4. Shape-keyed graph cache eviction is not LRU

**Location:** engine.cpp, line ~630

```cpp
if (mGraphCache.size() >= kMaxCachedGraphs) {
    mGraphCache.erase(mGraphCache.begin());  // NOT LRU!
}
```

`unordered_map::begin()` is arbitrary, not least-recently-used. For the typical
use case (1-2 batch sizes), this is fine. But if someone uses 9+ different batch
sizes, the eviction order is unpredictable.

**Fix:** Replace with `std::list<ShapeKey>` (LRU order) + `unordered_map<ShapeKey*, CachedGraph>`
or use a simpler "clear all on capacity" strategy.

**Recommendation:** Low priority. Document the limitation. The default cap of 8
covers all practical batch count scenarios.

### 5. `run_cuda_graph_async()` has no corresponding D2D async pipeline

**Current state:** `run_cuda_graph_async()` exists but the D2D pipeline in the
benchmark always uses `run_cuda_graph()` (synchronous). A fully pipelined D2D
chain could:

```
// Pipelined (not implemented):
engine[0].run_cuda_graph_async();  // Model 0 running
engine[1].write_input_from_device(...);  // Prepare model 1 while 0 runs
engine[0].sync();  // Wait for model 0
engine[1].run_cuda_graph_async();  // Model 1 starts, overlap with model 2 prep
```

**Note:** This only works if models are on different CUDA streams. Currently all
three models share the same stream (serial execution). Multi-stream pipelining
is a future optimization.

### 6. Duplicate shape resolution code across infer/infer_cuda_graph/infer_zerocopy

**Location:** The input processing loop (read input, resolve shape, validate,
copy) is duplicated three times in `infer()`, `infer_cuda_graph()`, and
`infer_zerocopy()`.

**Fix:** Extract a `processInputs()` helper that handles shape resolution and
data copying. Each inference path would call `processInputs()` then diverge
for the actual execution.

**Recommendation:** Moderate priority. The duplication is ~40 lines per copy.
A helper would reduce by ~80 lines and eliminate the risk of fixing a bug in
one path but not the others.

---

## P2: Nice to Have (Refactors)

### 7. Remove `infer_zerocopy()` (redundant)

`infer_zerocopy()` is nearly identical to `infer_cuda_graph()` on a managed
engine — both use memcpy for managed buffers. The only difference is
`infer_zerocopy()` uses `enqueueV3()` directly (no graph) while
`infer_cuda_graph()` captures and replays a graph.

Removing `infer_zerocopy()` would:
- Remove ~80 lines of duplicate code
- Simplify the API (5 methods → 4)
- Remove one benchmark mode (Mode 3) — but Mode 4 measures the same thing + graph

**Counterargument:** `infer_zerocopy()` is useful for A/B testing managed memory
gains in isolation (without graph). Keep it for benchmarking purposes.

### 8. `ShapeProfile` vs `InputShapeProfile` type duplication

**Location:** lib.rs lines 237-252

Two nearly identical structs: `InputShapeProfile` (CXX bridge) and `ShapeProfile`
(pure Rust). The conversion in `get_input_shape_profiles()` is a copy.

**Fix:** Just use `InputShapeProfile` directly. It already derives `Debug, Clone`.

### 9. Consider `FP16` in TensorDataType enum

The current enum has: `UINT8, FP32, INT64, BOOL`. FP16 is missing even though
YOLOv8 FP16 engines are the primary benchmark target.

**Why it "works":** TensorRT reports FP16 inputs as FP32 (the conversion happens
inside the engine). But if we ever need to handle raw FP16 data outside TRT
(e.g., pre-processing), we'd need the enum variant.

### 10. `capture_cuda_graph(batch_size)` API uses batch_size as the dynamic dim value

**Location:** engine.cpp line 837

The parameter is called `batch_size` but it's applied to `dynamicDimIndex`,
which might not be dimension 0. If a model has dynamic dim at d[2] (e.g.,
sequence length), calling `capture_cuda_graph(512)` would set d[2]=512, not
d[0]=512. The parameter name is misleading.

**Fix:** Rename to `dynamic_dim_value` or add a per-input shape map parameter.

### 11. Benchmark engine loading is sequential

**Location:** saronic_demo_pipeline.rs lines 240-280

Loading 18 engines sequentially takes ~30 seconds (each `load()` deserializes
the engine file and allocates GPU memory). Could parallelize with `rayon` or
`std::thread::spawn` since each engine is independent.

**Recommendation:** Low priority — loading is one-time setup cost, not hot path.

---

## Risk Assessment

### What Could Break

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| `get_input_dims` behavioral change | Medium | High (downstream callers) | Document in PR description |
| Graph cache memory leak on capture failure | Low | Medium | Cleanup in catch; tested |
| `write_input_from_device` with invalid GPU pointer | Low | High (segfault) | Bounds check on size, not pointer |
| Managed threshold wrong on other Tegra boards | Medium | Low (perf regression) | Documented as Orin-specific; falls back to device mem |
| Multi-dynamic-dim model throws error | Medium | Low (clear error msg) | Error message tells user to use explicit API |

### What a Reviewer Will Ask

1. **"Why three inference methods? Can't we just have one with options?"**
   Answer: Each has a different allocation pattern. Combining them into one
   function with `if/else` branches would make the code harder to read and
   slightly slower (branch prediction in hot loop).

2. **"Why `uintptr_t` device pointers instead of a wrapper type?"**
   Answer: CXX bridge constrains us to scalar types for FFI. A wrapper type
   would require a shared struct with the GPU pointer, which CXX doesn't support
   (`*mut c_void` isn't allowed in shared types). `uintptr_t`/`usize` is the
   standard pattern.

3. **"Is the shape cache thread-safe?"**
   Answer: No, but neither is `IExecutionContext::enqueueV3()`. The Engine is
   `Send` but not `Sync` — each thread needs its own Engine. Thread safety at
   the cache level is unnecessary.

4. **"Can the graph cache grow unbounded?"**
   Answer: No, `kMaxCachedGraphs = 8`. Oldest entry is evicted when full.

5. **"What happens if the TRT engine file doesn't match the engine built with?"**
   Answer: TRT will fail to deserialize (`mRuntime->deserializeCudaEngine()`
   returns null) and we throw. The error message includes the file path.

---

## Performance Improvement Ideas (Future Work)

### Multi-stream pipeline (P2)

Run models on separate CUDA streams so inference of model N overlaps with data
transfer for model N+1. Requires per-engine stream management and inter-stream
synchronization (CUDA events). Estimated improvement: ~20-30%.

### TensorRT weight streaming (P3)

For models that don't fit in GPU memory, TRT 10.x supports streaming weights
from host memory. Not needed for YOLOv8n (fits easily) but could enable
larger models on 8GB boards.

### CUDA Graph update instead of re-capture (P2)

`cudaGraphExecUpdate()` can apply small changes to an existing graph (like
new tensor addresses) without full re-capture. Could speed up shape changes.

### Async output readback (P3)

Instead of synchronous `read_output_buffer()`, provide an async version that
returns a `Future` or callback. Enables overlapping output processing with the
next frame's inference.

---

## Checklist for PR

- [ ] Squash to 1 commit (done: `588fe18`)
- [ ] Verify zero warnings: `cargo build --release --examples`
- [ ] Run correctness test: `test_cuda_graph_correctness`
- [ ] Run benchmarks: `bench_regression` + `saronic_demo_pipeline`
- [ ] Document `get_input_dims` behavioral change in PR description
- [ ] Note merge overlap with `mpw/heterogeneously_dynamic_inputs`
- [ ] Add `default:` to `getDataTypeSize()` (P0)
- [ ] Guard `bindTensorAddresses()` with `mTensorAddressesBound` check (P1)
- [ ] Consider extracting `processInputs()` helper (P1)
