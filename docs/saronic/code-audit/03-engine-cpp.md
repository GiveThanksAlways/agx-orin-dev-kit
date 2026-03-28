# engine.cpp — Code Review

Implementation grew from ~290 to 912 lines. All CUDA work lives here: buffer allocation, inference paths, graph capture, metadata queries.

---

## Includes (lines 1–18)

Added `<cstring>` for `std::memcpy`. Removed upstream's `<NvOnnxParser.h>` and `nvonnxparser` linkage — the engine loads pre-built `.engine` files, not ONNX. One fewer dependency.

## Helper Functions (lines 19–85)

### `toTensorDataType()` / `getDataTypeSize()`

Added `kHALF → FP16` and `kINT32 → INT32` mappings (upstream was missing both — any model with native FP16/INT32 I/O bindings would throw). Added `default:` with `throw` — upstream had no default, which is UB if new DataType variants appear.

### `checkCudaErrorCode()` / `resize()`

Unchanged from upstream. `checkCudaErrorCode` wraps CUDA error codes in exceptions; `resize` fills a `rust::Vec<T>` with defaults.

### `dimsEqual()` — NEW (line 77)

Element-by-element comparison of two TRT `Dims`. Used by shape-caching logic to skip redundant `setInputShape()` calls.

## Factory Function (lines 87–93)

Same as upstream. Construct → `load()` → return. CXX bridge requires `UniquePtr<Engine>` return, so the factory keeps the constructor simple.

## ShapeKey / CachedGraph (lines 95–133)

**`ShapeKey::operator==`** (line 97) — Element-wise comparison of all input shapes.

**`ShapeKeyHash`** (line 107) — Boost-style hash combining (`0x9e3779b9`). Mixes dimension count + values.

**`CachedGraph::~CachedGraph()`** (line 118) — RAII: destroys `cudaGraphExec_t` then `cudaGraph_t`. Errors logged, not thrown (destructors must not throw). Graph template destroyed after exec because exec holds references to template node data.

## Constructor (lines 137–161)

`std::call_once` (line 141) replaces upstream's `if (!spdlog::get("libinfer"))` guard. The upstream check had a TOCTOU race — two threads could both find null and try to register the same logger name. `std::call_once` is the standard fix.

## Destructor (lines 163–201)

```cpp
// Destruction order matters:
// 1. Graph resources (reference buffers + stream)
// 2. mGraphCache.clear() → CachedGraph destructors
// 3. GPU buffers
// 4. CUDA stream
```

All error checks log-and-continue.

## Engine::load() (lines 203–362)

Longest function, most important change.

### Deserialization (lines 203–254)

Mostly unchanged. One improvement: error message now includes the filename (upstream just said "Could not open engine file" with no path).

### Per-Tensor Metadata + Input Allocation (lines 256–328)

Core of the `load()` rewrite. Upstream vs ours:

**Upstream:**
```cpp
// Global mMaxBatchSize for all inputs, assumed d[0] is batch
mMaxBatchSize = mEngine->getProfileShape(name, 0, kMAX).d[0];
uint32_t inputLen = 1;
for (int j = 1; j < shape.nbDims; ++j) inputLen *= shape.d[j];
inputLen *= mMaxBatchSize;
cudaMallocAsync(&mBuffers[i], inputLen, stream);
```

**Ours:**
```cpp
// Per-input profiles
metadata.minShape = mEngine->getProfileShape(name, 0, kMIN);
metadata.optShape = mEngine->getProfileShape(name, 0, kOPT);
metadata.maxShape = mEngine->getProfileShape(name, 0, kMAX);

// Detect dynamic dim
for (int j = 0; j < shape.nbDims; ++j) {
    if (shape.d[j] == -1) { metadata.hasDynamicShape = true; metadata.dynamicDimIndex = j; }
    else { metadata.staticByteCount *= shape.d[j]; }
}

// Allocate for max shape
size_t inputBufferBytes = metadata.dataTypeSize;
for (int j = 0; j < metadata.maxShape.nbDims; ++j) inputBufferBytes *= metadata.maxShape.d[j];
cudaMalloc(&mBuffers[i], inputBufferBytes);
mBufferSizes[i] = inputBufferBytes;
```

Key differences:

1. **Per-input profiles.** Each input gets its own min/opt/max shapes. Upstream used one global `mMaxBatchSize`.
2. **Dynamic dim detection.** Finds which dim is -1. Upstream assumed d[0]. Breaks on models with dynamic d[2] or d[3].
3. **`staticByteCount` precomputation.** Product of non-dynamic dims × dtype. On hot path: one division gives the dynamic dim value. No loops.
4. **`cudaMalloc` not `cudaMallocAsync`.** Graph capture requires pre-allocated memory — stream-ordered allocation would get captured into the graph, and replay would try to allocate again.
5. **Multiple-dynamic-dim guard.** Throws if >1 dim is -1. Resolving two unknowns from one byte count is ambiguous.

### Output Buffer Allocation (lines 330–350)

Upstream pre-computed `mOutputLengths` as `outputDims * mMaxBatchSize`. Our approach: set all inputs to max shapes, then ask TRT what the output shapes are via `getTensorShape()`. Correctly handles models where output shape depends on input shape (NMS, adaptive pooling, etc.).

### Shape Cache Init + Bind (lines 352–362)

Shape cache initialized with `nbDims = 0` sentinel — guarantees first `infer()` call triggers `setInputShape()`.

`bindTensorAddresses()` — the biggest non-graph hot-path win. Binds all tensor GPU pointers to the execution context once. Upstream called `setTensorAddress` for every tensor inside `infer()` on every frame.

## bindTensorAddresses() (lines 364–372)

Iterates all tensors, binds name → GPU buffer pointer. Error check catches mismatched names (wrong engine file, typos).

## Engine::infer() — Standard Path (lines 376–494)

Backward-compatible. Signature unchanged; internals rewritten.

**Input processing:**
1. Name-based lookup via `unordered_map<string, InputTensor*>` (same as upstream, kept for compatibility)
2. Per-input shape resolution: `dynamicDimValue = inputBytes / staticByteCount`
3. Validation against per-input `minShape` / `maxShape` bounds
4. Shape caching: `setInputShape()` only when shape actually changed
5. H2D copy via `cudaMemcpyAsync`
6. No `setTensorAddress` calls — already done in `load()`

**Output (lines 465–494):**
Output size computed from `getTensorShape()` (actual shape post-inference, not pre-computed estimate). `new_output_buffer(copySize)` allocates a `rust::Vec<u8>` through CXX into Rust's allocator — Rust-owned, no double-free.

## Engine::infer_cuda_graph() — Graph Path (lines 498–649)

**Input:** Index-based (no HashMap) and builds a `ShapeKey`. Callers must pass inputs in index order (matching `get_input_dims()` output). Tradeoff: `infer()` is flexible (name-based), `infer_cuda_graph()` is faster (index-based).

Validation now mirrors `infer()` exactly (added in `5d62197`):
1. Divisibility check: `data.size() % staticByteCount == 0` — catches truncated/padded inputs before any GPU work
2. Min/max bounds: resolved `dynamicDimValue` must be within the TRT optimization profile range
3. Static size: for non-dynamic inputs, `data.size() == staticByteCount` exactly

Memcpy runs after all validation (lines 556–559) — no bandwidth wasted copying data that would then throw.

This is also why item 3 in [06-improvements.md](06-improvements.md) exists: the same validation had to be added twice, once per code path.

**Graph cache lookup (lines 578–615):**
```cpp
auto it = mGraphCache.find(currentKey);
if (it != mGraphCache.end()) {
    execToLaunch = it->second->exec;   // cache hit
} else {
    // Warm-up enqueue (primes TRT's lazy internal allocations)
    mContext->enqueueV3(mInferenceCudaStream);
    cudaStreamSynchronize(mInferenceCudaStream);

    // Capture
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    mContext->enqueueV3(mInferenceCudaStream);
    cudaStreamEndCapture(stream, &newGraph);
    cudaGraphInstantiateWithFlags(&newExec, newGraph, 0);

    // Evict if at capacity
    if (mGraphCache.size() >= kMaxCachedGraphs) mGraphCache.erase(mGraphCache.begin());
    mGraphCache.emplace(currentKey, std::move(cached));
}
```

Warm-up enqueue before capture: TRT may lazily allocate scratch buffers on first call. Capturing that would bake the allocation into the graph, and replay would try to allocate again (fails during graph replay).

Capture mode `cudaStreamCaptureModeGlobal`: any CUDA API call reachable from the capturing stream gets captured.

Eviction: `erase(begin())` — not LRU (iteration order is implementation-defined). Fine for the expected 1–3 distinct batch sizes; see [06-improvements](06-improvements.md) for discussion.

## Explicit CUDA Graph API (lines 651–745)

### `capture_cuda_graph(batch_size)` — line 653

Sets `dynamicDimIndex` to `batch_size` for each input, warm-up enqueue, capture, instantiate. Note: the parameter is called `batch_size` but actually applies to whichever dim is dynamic — could be sequence length, etc. Name is slightly misleading but behavior is correct.

### `run_cuda_graph()` — line 708

```cpp
checkCudaErrorCode(cudaGraphLaunch(mGraphExec, mInferenceCudaStream));
checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
```

Two CUDA calls — that's the entire hot path. Compare to `infer()` which does HashMap build + shape parsing + validation + setInputShape × N + H2D × N + enqueueV3 + D2H × N + sync.

### `run_cuda_graph_async()` — line 717

Same as `run_cuda_graph()` without the `cudaStreamSynchronize`. For pipelines that want to overlap graph replay with CPU work. Caller is responsible for calling `sync_inference_stream()` before reading outputs.

### `sync_inference_stream()` — line 725

```cpp
void Engine::sync_inference_stream() {
    checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
}
```

One line. Exposed to Rust for fine-grained sync control.

### `invalidate_cuda_graph()` — line 729

Cleans up both single-graph state and the shape cache. Needed before re-capture with different shapes (e.g., switching from batch=1 to batch=4 at runtime). Also clears `mGraphCache`.

## Direct I/O Buffer Access (lines 747–809)

### `write_input_buffer()` — line 749

```cpp
void Engine::write_input_buffer(size_t index, rust::Slice<const uint8_t> data) {
    if (index >= mInputIndices.size()) throw ...;
    const size_t metaIdx = mInputIndices[index];
    if (data.size() > mBufferSizes[metaIdx]) throw ...;

    checkCudaErrorCode(cudaMemcpyAsync(mBuffers[metaIdx], data.data(),
                                       data.size(), cudaMemcpyHostToDevice,
                                       mInferenceCudaStream));
}
```

Bounds-checked at the top (system boundary: Rust → C++), then a single `cudaMemcpyAsync`. The `rust::Slice<const uint8_t>` parameter is CXX's zero-copy view into a Rust `&[u8]` — pointer + length, no allocation.

### `read_output_buffer()` — line 771

```cpp
void Engine::read_output_buffer(size_t index, rust::Slice<uint8_t> dest) {
    if (index >= mOutputIndices.size()) throw ...;
    const size_t metaIdx = mOutputIndices[index];
    if (dest.size() > mBufferSizes[metaIdx]) throw ...;

    checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
    checkCudaErrorCode(cudaMemcpy(dest.data(), mBuffers[metaIdx], dest.size(),
                                  cudaMemcpyDeviceToHost));
}
```

`cudaStreamSynchronize` runs first. The inference stream (`mInferenceCudaStream`) is not the default stream. `cudaMemcpy` runs on the default stream — without the explicit sync, calling `read_output_buffer()` after `run_cuda_graph_async()` would race: the D2H copy could start before the graph has finished writing to the output buffer. The sync eliminates this regardless of which replay function was used.

### `get_input_buffer_size()` / `get_output_buffer_size()` — lines 795, 803

Simple index → `mBufferSizes` lookups via the index vectors. Bounds-checked.

## Device Pointer Access (lines 811–849)

### `get_input_device_ptr()` / `get_output_device_ptr()` — lines 813, 821

```cpp
uintptr_t Engine::get_input_device_ptr(size_t index) const {
    if (index >= mInputIndices.size()) throw ...;
    return reinterpret_cast<uintptr_t>(mBuffers[mInputIndices[index]]);
}
```

Returns the GPU buffer address as an integer. The `reinterpret_cast` converts a device pointer to `uintptr_t` for transport across the CXX FFI — it's not being dereferenced, just passed as a number.

### `write_input_from_device()` — line 829

D2D copy primitive. Bounds-checked, then `cudaMemcpyAsync(DeviceToDevice)` on the engine's stream. On Tegra, `cudaMemcpyDeviceToDevice` traverses the internal memory fabric at >200 GB/s — effectively free compared to the ~6 GB/s of a host→device copy through the software-coherent path.

The source pointer comes from another engine's `get_input_device_ptr()` or `get_output_device_ptr()`. The `uintptr_t → void*` cast is safe because it was originally a valid device pointer obtained from another engine's buffer.

## Metadata Queries (lines 851–912)

### `get_input_dims()` / `get_output_dims()` — lines 853, 870

Iterates via `mInputIndices` (O(inputs) not O(all tensors)). Skips d[0] for backward compatibility with callers that compute element counts from dims. Dynamic dims appear as the unsigned cast of -1 (large number), which callers should not multiply — they should use `get_input_buffer_size()` instead.

### `_get_input_shape_profiles()` — line 887

Converts the cached `TensorMetadata` profile shapes into the CXX bridge `InputShapeProfile` struct. Cast from `int64_t` (TRT's `Dims::d`) to `int32_t` — all reasonable shapes fit in i32.

---

## Summary: Changes vs Upstream

| Area | Upstream | This branch |
|------|----------|-------------|
| Input dispatch | HashMap by name | Pre-computed index vectors |
| Shape handling | Global batch size for all inputs | Per-input dynamic dim resolution |
| Shape propagation | Skip d[0], multiply rest | `staticByteCount` precomputed, one division |
| Tensor binding | `setTensorAddress` every `infer()` call | Bound once in `load()` |
| Buffer allocation | `cudaMallocAsync` | `cudaMalloc` (graph-compatible) |
| Output sizing | Pre-computed `mOutputLengths` | Query TRT's `getTensorShape()` after shape propagation |
| CUDA graphs | Not supported | Shape-keyed cache + explicit capture API |
| Direct I/O | Not supported | Index-based write/read with bounds checking |
| D2D chaining | Not supported | `write_input_from_device` via device pointers |
| Logger init | `spdlog::get()` (race condition) | `std::once_flag` (thread-safe) |
| FP16/INT32 support | Missing from enum | Added with proper size calculation |
