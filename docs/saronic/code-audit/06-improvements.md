# Known Issues and Future Work

Observations from the full code review. Nothing here blocks the demo benchmark use case (fixed-resolution 3-model YOLOv8 pipeline in `saronic_demo_pipeline`), but worth tracking.

---

## 1. Graph Cache Eviction Is Not LRU

When `mGraphCache` hits `kMaxCachedGraphs` (8), `invalidate_cuda_graph()` destroys the entire cache. If a model encounters 9+ distinct input shapes, the cache thrashes: capture → fill → flush → re-capture. Each capture costs ~1–5 ms.

**Demo benchmark impact:** None. Fixed resolution = 1 entry per engine, never evicts.

**If needed:** Replace with LRU (`std::list<pair<ShapeKey, CachedGraph>>` + `unordered_map<ShapeKey, list::iterator>`) for O(1) lookup and eviction.

## 2. `batch_size` Parameter Naming

`capture_cuda_graph(int batch_size)` applies the value to `dynamicDimIndex`, which could be any dimension — not necessarily batch. For a model with dynamic sequence length at d[2], `capture_cuda_graph(512)` sets d[2]=512. Correct behavior, misleading name.

**Demo impact:** None (YOLOv8's dynamic dim is batch).

**Fix:** Rename to `dynamic_dim_value` or accept a map of dimension overrides.

## 3. Duplicated Input Processing

`infer()` and `infer_cuda_graph()` share ~25 lines of near-identical input iteration code (shape setting, H2D copy). This already caused a real divergence: `infer_cuda_graph()` was missing the bounds validation that `infer()` had, and we had to add it separately in `5d62197`. The structural issue that enabled the drift remains.

**Fix:** Extract a private `prepare_inputs()` helper returning the `ShapeKey`. A single function means the fix applies to both paths automatically.

## 4. Multiple Dynamic Dimensions Not Supported

If an input has >1 dynamic dim, `infer_cuda_graph()` only captures the first `-1` for the `ShapeKey`. Two configurations like `(batch=2, seq=128)` and `(batch=2, seq=256)` would produce the same cache key → wrong graph replayed.

The explicit `capture_cuda_graph()` similarly patches only the first `-1`.

**Demo impact:** None (YOLOv8 has one dynamic dim per input).

**Severity:** Correctness bug for models with multiple dynamic dims. Fix before supporting such models: remove the `break`, iterate all dimensions, push all dynamic values into the key.

## 5. Device Pointer as `usize`

`get_input_device_ptr()` returns `usize` in Rust — no type-level distinction from a regular integer. A caller could pass a host pointer or array index by mistake. Would manifest as a CUDA illegal memory access, not silent corruption.

**Optional fix:** Newtype `struct DevicePtr(usize)` restricting what can be passed to `write_input_from_device()`.

## 6. Mixed Error Styles in C++

`load()` and `capture_cuda_graph()` throw exceptions. `infer()` / `infer_cuda_graph()` return optionals. `_get_input_shape_profiles()` returns empty vec on error. From Rust they all look the same (CXX converts throws to `Result::Err`), but direct C++ callers would find this inconsistent.

**Demo impact:** None — consumed through Rust API only.

## 7. No `cudaGraphExecUpdate` Path

Shape changes trigger full destroy + re-capture. `cudaGraphExecUpdate()` can update an executable graph in-place if topology is unchanged — faster than destroy + reinstantiate.

**Demo impact:** None with fixed shapes.

**Future:** Try update first, fall back to full re-capture if topology changed.

## 8. `kMaxCachedGraphs = 8` Is Arbitrary

Each cached graph pins GPU memory proportional to kernel count (~1–2 MB for YOLOv8's ~50 kernels). 8 graphs × 3 models = ~48 MB — trivial on 64 GB Orin. Could be meaningful on 8 GB Orin Nano.

For YOLOv8 at fixed resolution, 1 entry per engine is sufficient.

**If needed:** Make configurable via `Options`.

## 9. Shared Logger

`sLoggerInitFlag` is file-static — all Engine instances share one logger named `"libinfer"`. Log lines don't identify which model produced them. Cosmetic issue in multi-model pipelines.

## 10. Future Work

Not issues — natural next steps:

- **Multi-stream capture:** Capture each model on its own stream for true concurrent execution without the async D2D workaround.
- **Async output readback:** `read_output_buffer()` does synchronous `cudaMemcpy`. An async variant would allow overlap with next frame's input processing.
- **Memory pool:** `cudaMalloc` in `load()` is fine for one-time setup. `cudaMemPool` would help if engines are created/destroyed frequently.
- **Graph topology merging:** Single fused graph for all 3 models would let the CUDA runtime optimize inter-model scheduling. Requires shared TRT execution context — larger architectural change.

---

## Summary

| # | Item | Severity | Demo Impact | Action |
|---|------|----------|----------------|--------|
| 1 | Cache eviction all-or-nothing | Medium | None (fixed shapes) | LRU if shapes vary |
| 2 | `batch_size` param misleading | Low | None | Rename in next API pass |
| 3 | Duplicated input processing | Low | None | Refactor for maintainability |
| 4 | Multi-dynamic-dim bug | **High** | None (single dim) | Fix before supporting other models |
| 5 | `usize` for device pointers | Low | None | Optional newtype |
| 6 | Mixed error styles (C++) | Low | None (Rust API) | Cosmetic |
| 7 | No `cudaGraphExecUpdate` | Low | None (fixed shapes) | Future optimization |
| 8 | `kMaxCachedGraphs` arbitrary | Low | None | Configurable if needed |
| 9 | Shared logger | Low | Cosmetic | Add model name to logs |
| 10 | Future work | — | — | Multi-stream, async readback, pools |

For the fixed-resolution 3-model YOLOv8 demo benchmark, none of these are blockers. Item 4 is the only correctness concern, and it only affects models with multiple dynamic dims (not YOLOv8). Production-ready for the stated use case.
