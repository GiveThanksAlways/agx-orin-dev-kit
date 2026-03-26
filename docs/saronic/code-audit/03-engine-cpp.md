# engine.cpp — Code Review

Implementation grew from ~290 to 875 lines. All CUDA work lives here: buffer allocation, inference paths, graph capture, metadata queries.

---

## Includes (lines 1–17)

Added `<cstring>` for `std::memcpy`. Removed upstream's `<NvOnnxParser.h>` and `nvonnxparser` linkage — the engine loads pre-built `.engine` files, not ONNX. One fewer dependency.

## Helper Functions (lines 19–89)

### `toTensorDataType()` / `getDataTypeSize()`

Added `kHALF → FP16` and `kINT32 → INT32` mappings (upstream was missing both — any model with native FP16/INT32 I/O bindings would throw). Added `default:` with `throw` — upstream had no default, which is UB if new DataType variants appear.

### `dimsEqual()` — NEW

Element-by-element comparison of two TRT `Dims`. Used by shape-caching logic to skip redundant `setInputShape()` calls.

### Others

`checkCudaErrorCode()` and `resize()` — unchanged from upstream.

## Factory Function (lines 91–97)

Same as upstream. Construct → `load()` → return. CXX bridge requires `UniquePtr<Engine>` return, so the factory keeps the constructor simple.

## ShapeKey / CachedGraph (lines 99–145)

**`ShapeKey::operator==`** — Element-wise comparison of all input shapes.

**`ShapeKeyHash`** — Boost-style hash combining (`0x9e3779b9`). Mixes dimension count + values.

**`CachedGraph::~CachedGraph()`** — RAII: destroys `cudaGraphExec_t` then `cudaGraph_t`. Errors logged, not thrown (destructors must not throw). Graph template destroyed after exec because exec holds references to template node data.

## Constructor (lines ~136–159)

`std::call_once` replaces upstream's `if (!spdlog::get("libinfer"))` guard. The upstream check had a TOCTOU race — two threads could both find null and try to register the same logger name. `std::call_once` is the standard fix.

## Destructor (lines ~161–196)

```cpp
// Destruction order matters:
// 1. Graph resources (reference buffers + stream)
// 2. mGraphCache.clear() → CachedGraph destructors
// 3. GPU buffers
// 4. CUDA stream
```

All error checks log-and-continue.

## Engine::load() (lines ~198–320)

Longest function, most important change.

### Deserialization (~198–255)

Mostly unchanged. One improvement: error message now includes the filename (upstream just said "Could not open engine file" with no path).

### Per-Tensor Metadata + Input Allocation (~266–340)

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

### Output Buffer Allocation (~342–370)

Upstream pre-computed `mOutputLengths` as `outputDims * mMaxBatchSize`. Our approach: set all inputs to max shapes, then ask TRT what the output shapes are via `getTensorShape()`. Correctly handles models where output shape depends on input shape (NMS, adaptive pooling, etc.).

### Shape Cache Init + Bind (~372–395)

Shape cache initialized with `nbDims = 0` sentinel — guarantees first `infer()` call triggers `setInputShape()`.

`bindTensorAddresses()` — the biggest non-graph hot-path win. Binds all tensor GPU pointers to the execution context once. Upstream called `setTensorAddress` for every tensor inside `infer()` on every frame.

## bindTensorAddresses() (lines ~322–330)

Iterates all tensors, binds name → GPU buffer pointer. Error check catches mismatched names (wrong engine file, typos).

## Engine::infer() — Standard Path (lines ~334–463)

Backward-compatible. Signature unchanged; internals rewritten.

**Input processing:**
1. Name-based lookup via `unordered_map<string, InputTensor*>` (same as upstream, kept for compatibility)
2. Per-input shape resolution: `dynamicDimValue = inputBytes / staticByteCount`
3. Validation against per-input `minShape` / `maxShape` bounds
4. Shape caching: `setInputShape()` only when shape actually changed
5. H2D copy via `cudaMemcpyAsync`
6. No `setTensorAddress` calls — already done in `load()`

**Output:**
Output size computed from `getTensorShape()` (actual shape post-inference, not pre-computed estimate). `new_output_buffer(copySize)` allocates a `rust::Vec<u8>` through CXX into Rust's allocator — Rust-owned, no double-free.

## Engine::infer_cuda_graph() — Graph Path (lines ~467–620)

**Input:** Same processing as `infer()` but index-based (no HashMap) and builds a `ShapeKey`. Callers must pass inputs in index order (matching `get_input_dims()` output). Tradeoff: `infer()` is flexible (name-based), `infer_cuda_graph()` is faster (index-based).

**Graph cache lookup:**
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

## Explicit CUDA Graph API (lines ~624–730)

### `capture_cuda_graph(batch_size)`

Sets `dynamicDimIndex` to `batch_size` for each input, warm-up enqueue, capture, instantiate. Note: the parameter is called `batch_size` but actually applies to whichever dim is dynamic — could be sequence length, etc. Name is slightly misleading but behavior is correct.

### `run_cuda_graph()`

```cpp
checkCudaErrorCode(cudaGraphLaunch(mGraphExec, mInferenceCudaStream));
checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
```

Two CUDA calls — that's the entire hot path. Compare to `infer()` which does HashMap build + shape parsing + validation + setInputShape × N + H2D × N + enqueueV3 + D2H × N + sync.

### `run_cuda_graph_async()` / `sync_inference_stream()`

Same as sync variant minus the `cudaStreamSynchronize`. Caller responsible for syncing before reading outputs.

### `invalidate_cuda_graph()`

Cleans up single-graph state and clears the shape cache.

## Direct I/O Buffer Access (lines ~734–791)

### `write_input_buffer()`

Bounds-checked at top (system boundary: Rust → C++), then a single `cudaMemcpyAsync`. `rust::Slice<const uint8_t>` is CXX's zero-copy view into Rust's `&[u8]`.

### `read_output_buffer()`

Uses synchronous `cudaMemcpy` (not Async) — implicitly synchronizes the stream, ensuring GPU has finished writing before CPU reads. Data is ready when the function returns.

### `get_input_buffer_size()` / `get_output_buffer_size()`

Index → `mBufferSizes` lookups via index vectors. Bounds-checked.

## Device Pointer Access (lines ~795–825)

### `get_input_device_ptr()` / `get_output_device_ptr()`

Returns GPU buffer address as `uintptr_t` via `reinterpret_cast` — not dereferenced, just transported as an integer across FFI.

### `write_input_from_device()`

D2D copy primitive. Bounds-checked, then `cudaMemcpyAsync(DeviceToDevice)` on the engine's stream. On Tegra, D2D traverses the internal fabric at >200 GB/s vs ~6 GB/s for host→device through the coherent AXI fabric.

## Metadata Queries (lines ~829–875)

### `get_input_dims()` / `get_output_dims()`

Iterate via `mInputIndices` (O(inputs) not O(all tensors)). Skip d[0] for backward compatibility with callers computing element counts from dims.

### `_get_input_shape_profiles()`

Converts cached `TensorMetadata` profiles → CXX `InputShapeProfile` structs. `int64_t` → `int32_t` cast (all reasonable shapes fit in i32).

---

## Summary: Changes vs Upstream

| Area | Upstream | This branch |
|------|----------|-------------|
| Input dispatch | HashMap by name | Pre-computed index vectors |
| Shape handling | Global batch size | Per-input dynamic dim resolution |
| Shape propagation | Skip d[0], multiply rest | `staticByteCount` precomputed, one division |
| Tensor binding | `setTensorAddress` every call | Bound once in `load()` |
| Buffer allocation | `cudaMallocAsync` | `cudaMalloc` (graph-compatible) |
| Output sizing | Pre-computed `mOutputLengths` | Query TRT's `getTensorShape()` post-propagation |
| CUDA graphs | N/A | Shape-keyed cache + explicit capture API |
| Direct I/O | N/A | Index-based write/read with bounds checking |
| D2D chaining | N/A | `write_input_from_device` via device pointers |
| Logger init | `spdlog::get()` (race) | `std::once_flag` |
| FP16/INT32 | Missing from enum | Added with proper size calculation |

```cpp
void Engine::run_cuda_graph() {
    if (!mGraphCaptured) throw ...;
    checkCudaErrorCode(cudaGraphLaunch(mGraphExec, mInferenceCudaStream));
    checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
}
```

Two CUDA calls. That's the entire hot path. Compare this to what `infer()` does per call: HashMap build, shape parsing, shape validation, `setInputShape()` × N, H2D copy × N, `enqueueV3`, D2H copy × N, sync. With Direct I/O + `run_cuda_graph()`, the caller handles data transfer separately and this function is just launch + sync.

### run_cuda_graph_async() — line 658

Same as `run_cuda_graph()` without the `cudaStreamSynchronize`. For pipelines that want to overlap graph replay with CPU work. Caller is responsible for calling `sync_inference_stream()` before reading outputs.

### sync_inference_stream() — line 665

```cpp
void Engine::sync_inference_stream() {
    checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
}
```

One line. Exposed to Rust for fine-grained sync control.

### invalidate_cuda_graph() — line 669

```cpp
void Engine::invalidate_cuda_graph() {
    if (mGraphExec) { cudaGraphExecDestroy(mGraphExec); mGraphExec = nullptr; }
    if (mGraph) { cudaGraphDestroy(mGraph); mGraph = nullptr; }
    mGraphCaptured = false;
    mCapturedBatchSize = -1;
    mGraphCache.clear();
}
```

Cleans up both single-graph state and the shape cache. Needed before re-capture with different shapes (e.g., switching from batch=1 to batch=4 at runtime).

---

## Lines 686–760: Direct I/O Buffer Access

### write_input_buffer() — line 686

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

### read_output_buffer() — line 704

```cpp
void Engine::read_output_buffer(size_t index, rust::Slice<uint8_t> dest) {
    if (index >= mOutputIndices.size()) throw ...;
    const size_t metaIdx = mOutputIndices[index];
    if (dest.size() > mBufferSizes[metaIdx]) throw ...;

    checkCudaErrorCode(cudaMemcpy(dest.data(), mBuffers[metaIdx], dest.size(),
                                  cudaMemcpyDeviceToHost));
}
```

Note: uses synchronous `cudaMemcpy` (not Async). This implicitly synchronizes the stream, ensuring the GPU has finished writing the output before the CPU reads it. Safe choice — you know the data is ready when the function returns.

### get_input_buffer_size() / get_output_buffer_size() — lines 722, 730

Simple index → `mBufferSizes` lookups via the index vectors. Bounds-checked.

---

## Lines 740–790: Device Pointer Access (D2D Infrastructure)

### get_input_device_ptr() / get_output_device_ptr() — lines 740, 750

```cpp
uintptr_t Engine::get_input_device_ptr(size_t index) const {
    if (index >= mInputIndices.size()) throw ...;
    return reinterpret_cast<uintptr_t>(mBuffers[mInputIndices[index]]);
}
```

Returns the GPU buffer address as an integer. The `reinterpret_cast` converts a device pointer to `uintptr_t` for transport across the CXX FFI — it's not being dereferenced, just passed as a number.

### write_input_from_device() — line 760

```cpp
void Engine::write_input_from_device(size_t index, uintptr_t src_device_ptr,
                                     size_t bytes) {
    if (index >= mInputIndices.size()) throw ...;
    const size_t metaIdx = mInputIndices[index];
    if (bytes > mBufferSizes[metaIdx]) throw ...;

    checkCudaErrorCode(cudaMemcpyAsync(
        mBuffers[metaIdx],
        reinterpret_cast<const void *>(src_device_ptr),
        bytes, cudaMemcpyDeviceToDevice, mInferenceCudaStream));
}
```

This is the D2D copy primitive. The source pointer comes from another engine's `get_input_device_ptr()` or `get_output_device_ptr()`. On Tegra, `cudaMemcpyDeviceToDevice` traverses the internal memory fabric at >200 GB/s — effectively free compared to the ~6 GB/s of a host→device copy through the coherent AXI fabric.

Bounds-checked: validates `index` and `bytes` before touching GPU memory. The `src_device_ptr → void*` cast is safe because it was originally a valid device pointer obtained from another engine's buffer.

---

## Lines 792–875: Metadata Queries

### get_input_dims() / get_output_dims() — lines 792, 812

```cpp
rust::Vec<TensorInfo> Engine::get_input_dims() const {
  rust::Vec<TensorInfo> result;
  for (size_t metaIdx : mInputIndices) {
    TensorInfo info;
    info.name = metadata.name;
    // Skip batch dimension (index 0) for backward compatibility.
    for (int j = 1; j < metadata.dims.nbDims; ++j) {
      info.dims.push_back(static_cast<uint32_t>(metadata.dims.d[j]));
    }
    info.dtype = toTensorDataType(metadata.dataType);
    result.push_back(std::move(info));
  }
  return result;
}
```

Iterates via `mInputIndices` (O(inputs) not O(all tensors)). Skips d[0] for backward compatibility with callers that compute element counts from dims. Dynamic dims appear as the unsigned cast of -1 (large number), which callers should not multiply — they should use `get_input_buffer_size()` instead.

### _get_input_shape_profiles() — line 832

```cpp
rust::Vec<InputShapeProfile> Engine::_get_input_shape_profiles() const {
  rust::Vec<InputShapeProfile> result;
  for (size_t metaIdx : mInputIndices) {
    InputShapeProfile profile;
    profile.name = metadata.name;
    profile.has_dynamic_shape = metadata.hasDynamicShape;
    for (int j = 0; j < metadata.minShape.nbDims; ++j)
      profile.min_shape.push_back(static_cast<int32_t>(metadata.minShape.d[j]));
    // ... same for optShape, maxShape ...
    result.push_back(std::move(profile));
  }
  return result;
}
```

Converts the cached `TensorMetadata` profile shapes into the CXX bridge `InputShapeProfile` struct. Cast from `int64_t` (TRT's `Dims::d`) to `int32_t` — all reasonable shapes fit in i32.

---

## Summary of What Changed vs. Upstream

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
