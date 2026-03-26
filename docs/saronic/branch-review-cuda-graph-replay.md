# Branch Review: `feat/cuda-graph-replay` vs `main`

## Summary

| Metric | Value |
|--------|-------|
| Commits ahead of `main` | 12 |
| Files changed | 10 |
| Lines added / removed | +2097 / −409 |
| Net new lines | +1688 |

### File breakdown

| File | Delta | Category |
|------|-------|----------|
| `src/engine.cpp` | +913 | Core C++ (biggest change) |
| `src/engine.h` | +160 | C++ header |
| `src/lib.rs` | +250 | Rust FFI bridge |
| `README.md` | +110 | Documentation |
| `Cargo.toml` | +12 | Dev deps (clap, tracing) |
| `build.rs` | +3/−1 | Minor |
| `examples/bench_regression.rs` | +201 (new) | Example |
| `examples/saronic_demo_pipeline.rs` | +590 (new) | Example |
| `examples/test_cuda_graph_correctness.rs` | +266 (new) | Example |

---

## What Changed: API Surface

### New functions added (not in `main`)

| Rust FFI | C++ method | Purpose |
|----------|-----------|---------|
| `infer_cuda_graph()` | `infer_cuda_graph()` | Auto-capture/replay CUDA graph with shape-keyed cache |
| `capture_cuda_graph(batch_size)` | `capture_cuda_graph()` | Explicit graph capture for a fixed batch |
| `run_cuda_graph()` | `run_cuda_graph()` | Bare-metal graph replay (sync) |
| `run_cuda_graph_async()` | `run_cuda_graph_async()` | Graph replay without stream sync |
| `sync_inference_stream()` | `sync_inference_stream()` | Manual stream sync |
| `invalidate_cuda_graph()` | `invalidate_cuda_graph()` | Clear captured graphs |
| `write_input_buffer(idx, data)` | `write_input_buffer()` | Direct H2D into engine's device buffer |
| `read_output_buffer(idx, dest)` | `read_output_buffer()` | Direct D2H from engine's device buffer |
| `get_input_buffer_size(idx)` | `get_input_buffer_size()` | Query allocated buffer size |
| `get_output_buffer_size(idx)` | `get_output_buffer_size()` | Query allocated buffer size |
| `get_input_device_ptr(idx)` | `get_input_device_ptr()` | Raw `uintptr_t` to device buffer |
| `get_output_device_ptr(idx)` | `get_output_device_ptr()` | Raw `uintptr_t` to device buffer |
| `write_input_from_device(idx, ptr, bytes)` | `write_input_from_device()` | D2D copy from arbitrary device ptr |
| `_get_input_shape_profiles()` | `_get_input_shape_profiles()` | Per-input min/opt/max shape profiles |
| `get_input_shape_profiles()` (Rust wrapper) | — | Ergonomic Rust wrapper for above |

### Functions removed from `main`

| Removed | Reason |
|---------|--------|
| `_get_batch_dims()` (C++ FFI) | Replaced by `_get_input_shape_profiles()` — per-input rather than global |
| `get_output_len()` | Was single-output-only; redundant with `get_output_dims()` |

### Functions modified (signature or behavior change)

| Function | Change |
|----------|--------|
| `infer()` | Per-input dynamic shape resolution (not batch-only); tensor address binding moved to `load()` |
| `get_batch_dims()` (Rust) | Reimplemented atop `_get_input_shape_profiles()`, backward compatible return type |
| `get_input_dims()` | Now returns full shape including dynamic dims as −1 (was: skip batch dim) |
| `get_output_dims()` | Same — full shape, no longer skipping d[0] |
| `TensorDataType` enum | Added `FP16` and `INT32` variants |
| `InputTensor` struct | Field renamed `tensor` → `data`, added `dtype` field |
| `OutputTensor` struct | Now has `dtype` field |

### New types

| Type | Purpose |
|------|---------|
| `InputShapeProfile` (FFI struct) | Per-input min/opt/max from TRT optimization profile |
| `ShapeProfile` (Rust struct) | Ergonomic Rust equivalent |

---

## Comparison with Upstream Branches

### `upstream/mpw/heterogeneously_dynamic_inputs` (4 commits, +426/−415)

This is Saronic's own in-progress branch for per-input dynamic shapes. Key overlap:
- **Identical concept**: Added `InputShapeProfile` struct, `_get_input_shape_profiles()`, per-input shape resolution in `infer()`.
- **Our version is a superset**: We implement the same heterogeneous dynamic logic AND add CUDA graphs, D2D, direct I/O, async pipelines.
- **Their branch does NOT add**: CUDA graphs, device pointers, direct I/O buffers, async execution — any of the performance features.
- **API compatibility**: Our `InputShapeProfile` struct is field-compatible with theirs. Our `get_input_shape_profiles()` Rust wrapper is functionally identical.

### `upstream/better-dynamic-axes` (10 commits, +574/−633)

A more aggressive refactor in a different direction:
- **Renames everything**: `InputTensor` → `TensorInstance`, `get_input_dims` → `get_input_tensor_info`, merged Input/Output into one type.
- **Removes `BatchDims` entirely** — no backward compatibility.
- **Adds shape info directly to `TensorInfo`** (shape, min_shape, opt_shape, max_shape as `Vec<i64>`).
- **Includes flake/build changes** (TRT 10.9 update).
- **Does NOT add**: CUDA graphs, device pointers, direct I/O, async.

**Risk**: If Saronic merges `better-dynamic-axes`, it would conflict with both our branch AND their own `heterogeneously_dynamic_inputs` branch. The naming is incompatible.

---

## Saronic Requirement #1: CUDA Graphs with Dynamic Batching + Graph Caching

> "CUDA graphs would be a great optimization to have, but we need to also support dynamic batching, so we will have to cache them."

### Assessment: **Fully addressed.**

Our implementation provides two paths:

1. **`infer_cuda_graph()`** — Automatic shape-keyed graph cache. On each call:
   - Computes a `ShapeKey` from all input tensor shapes
   - Looks up the cache (`std::unordered_map<ShapeKey, CachedGraph>`)
   - On cache miss: warm-up → capture → instantiate → store (capped at `kMaxCachedGraphs = 8`)
   - On cache hit: replays the cached `cudaGraphExec_t` directly
   - **This is exactly "dynamic batching with graph caching".**

2. **`capture_cuda_graph(batch_size)` + `run_cuda_graph()`** — Explicit capture for fixed shapes, giving callers full control.

The graph cache implementation is sound:
- Hash function uses dimension-aware hashing (`ShapeKeyHash`)
- RAII cleanup via `CachedGraph` destructor
- Cache eviction when `size >= kMaxCachedGraphs` (evicts `begin()` — effectively arbitrary; could improve to LRU)
- `invalidate_cuda_graph()` clears both single-graph mode and the cache

**Minor concern**: The eviction in `infer_cuda_graph()` uses `mGraphCache.erase(mGraphCache.begin())` which is not LRU but rather arbitrary (unordered_map iteration order). For production with many batch sizes, this could evict a hot entry. In practice, Saronic likely has 1–3 batch sizes, so this is fine.

---

## Saronic Requirement #2: Device Pointer Passing from Rust Side

> "We want more code... on the Rust side versus the C++ side. To that end, it would greatly enhance flexibility if we could pass device pointers to libinfer in order to execute operations. This will allow chained CUDA operations."

### Assessment: **Fully addressed.**

Our implementation provides:

1. **`get_input_device_ptr(index)` / `get_output_device_ptr(index)`** — Returns `uintptr_t` (Rust `usize`) raw device pointers to the engine's pre-allocated CUDA buffers. Enables:
   - Rust-side CUDA kernel launches that write directly to engine input
   - Reading engine output directly from Rust-side GPU code
   - Zero-copy integration with custom CUDA pipelines (debayer → resize → inference)

2. **`write_input_from_device(index, src_ptr, bytes)`** — D2D async copy from an arbitrary device pointer into the engine's input buffer. Enables:
   - Multi-model pipelines: `engine_A.get_output_device_ptr(0)` → `engine_B.write_input_from_device(0, ptr, size)`
   - No host roundtrip — pure GPU memory transfer
   - Uses `cudaMemcpyAsync(DeviceToDevice)` on the engine's inference stream

3. **`write_input_buffer()`** / `read_output_buffer()`** — Direct buffer access from Rust without going through `infer()`'s automatic copy. Enables the "explicit I/O + graph replay" hot path:
   ```rust
   engine.pin_mut().write_input_buffer(0, &data)?;
   engine.pin_mut().run_cuda_graph_async()?;
   // ... overlap other work ...
   engine.pin_mut().sync_inference_stream()?;
   engine.pin_mut().read_output_buffer(0, &mut output)?;
   ```

This directly maps to `main` README's "Future Work" section:
> "Allow passing device pointers and CUDA streams for stream synchronization events"

**What we deliver vs what they asked**:
- ✅ Device pointers — fully exposed via `uintptr_t`
- ✅ Chained CUDA operations — `write_input_from_device()` + `get_output_device_ptr()`
- ⚠️ CUDA stream passing — we do NOT expose the engine's `cudaStream_t` to Rust. Each engine uses its own internal stream. Cross-engine synchronization is done via `sync_inference_stream()` (blocking). For true zero-latency cross-engine overlap, exposing the stream or accepting an external stream would be needed.

---

## Is the Change Too Large?

### Quantitative comparison

| Branch | Files | Lines +/− | Scope |
|--------|-------|-----------|-------|
| Our `feat/cuda-graph-replay` | 10 files | +2097/−409 | CUDA graphs + D2D + dynamic shapes + examples |
| Saronic's `heterogeneously_dynamic_inputs` | 6 files | +426/−415 | Dynamic shapes only |
| Saronic's `better-dynamic-axes` | 13 files | +574/−633 | API rename + dynamic shapes |

Our branch is ~2.5× larger in net lines, but:
- **+1057 lines are examples** (3 new files) — not library code
- **+110 lines are README** — documentation
- **+12 lines are Cargo.toml** — dev-dependencies
- **Core library changes: ~900 net lines** across engine.cpp/h/lib.rs

### Is the complexity justified?

**Yes, for the performance features.** The CUDA graph cache alone adds ~150 lines of C++ (ShapeKey, CachedGraph, hash, cache lookup/eviction). Direct I/O buffers add ~80 lines. Device pointer access adds ~60 lines. These are individually small, well-bounded additions.

**However, there are concerns:**

1. **We made changes Saronic is also independently making** — the heterogeneous dynamic input resolution is nearly identical to `upstream/mpw/heterogeneously_dynamic_inputs`. Saronic may prefer to merge their own version and have us layer CUDA graphs on top.

2. **We removed `get_output_len()`** — this is a breaking change for any downstream code using it. It's minor (one-liner), but Saronic's own branches don't remove it in `heterogeneously_dynamic_inputs`.

3. **We changed `get_input_dims()` / `get_output_dims()` to include the batch dimension** — `main` and both upstream branches skip d[0]. This is a silent semantic change that could break downstream code expecting shapes without batch. Saronic's `better-dynamic-axes` renames these to `get_input_tensor_info()` to signal the API break.

4. **We added `FP16` and `INT32` to `TensorDataType`** — Saronic's branches don't add these. These are correct additions (TRT supports them), but it's scope expansion.

---

## Recommendations

### Option A: Submit as-is (risky)
PR the full branch. Risk: Saronic wants to merge their own dynamic shape handling first, leading to conflicts and redundancy.

### Option B: Split into layered PRs (recommended)

1. **PR 1 — Heterogeneous dynamic inputs** (~200 lines)
   - `InputShapeProfile`, `_get_input_shape_profiles()`, per-input shape resolution in `infer()`
   - `get_input_shape_profiles()` Rust wrapper, backward-compat `get_batch_dims()`
   - This aligns with and supersedes `upstream/mpw/heterogeneously_dynamic_inputs`
   - Small, reviewable, immediately useful
   - **Discuss with Saronic**: Do they want to merge theirs or ours? They're functionally identical.

2. **PR 2 — CUDA Graph capture/replay + cache** (~300 lines)
   - `infer_cuda_graph()` with shape-keyed cache
   - `capture_cuda_graph()` / `run_cuda_graph()` / `run_cuda_graph_async()` / `sync_inference_stream()`
   - `invalidate_cuda_graph()`
   - This is the core performance feature they asked for

3. **PR 3 — Direct I/O + Device pointers** (~250 lines)
   - `write_input_buffer()` / `read_output_buffer()`
   - `get_input_device_ptr()` / `get_output_device_ptr()` / `write_input_from_device()`
   - Buffer size queries
   - This is the D2D chaining they asked for

4. **PR 4 — Examples + docs** (separate, low-priority)
   - `bench_regression.rs`, `saronic_demo_pipeline.rs`, `test_cuda_graph_correctness.rs`
   - README updates with benchmark numbers

### Specific things to discuss with Saronic before PRing

1. **`get_input_dims()` semantic change** — should it include batch dim or not? Their `better-dynamic-axes` renames the function; our branch silently changes behavior.  
2. **`get_output_len()` removal** — is anyone using it?  
3. **`FP16`/`INT32` additions** — fine, but worth mentioning.  
4. **CUDA stream exposure** — their README says "allow passing CUDA streams." We don't do this yet. Should we add `get_inference_stream() -> uintptr_t` or accept an external stream?  
5. **Graph cache eviction policy** — current is arbitrary; should it be LRU, or is max-8 sufficient?

---

## What We Did NOT Address (Potential Future Work)

1. **External CUDA stream support** — accepting a caller-provided stream for true zero-copy overlap
2. **Multi-profile support** — TRT engines can have multiple optimization profiles; we only use profile 0
3. **Multi-GPU** — no cross-device support
4. **INT8 calibration** — tensor type support but no calibration workflow
5. **Engine building** — we removed the OnnxParser include, but Saronic may want to keep build-from-ONNX capability
