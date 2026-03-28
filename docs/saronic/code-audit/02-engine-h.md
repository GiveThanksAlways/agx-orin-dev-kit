# engine.h — Code Review

Public API, types, and state. 137 → 219 lines vs upstream.

---

## Includes (lines 1–14)

Two additions over upstream:

- `<mutex>` — `std::once_flag` for thread-safe spdlog init. Upstream's `spdlog::get("libinfer")` check has a TOCTOU race if two engines construct on different threads.
- `<unordered_map>` — Shape-keyed CUDA graph cache.

No dead headers.

## Forward Declarations (lines 16–21)

New: `InputShapeProfile` — CXX bridge struct exposing per-input min/opt/max shapes. Replaces upstream's `_get_batch_dims()` which returned a flat `[min, opt, max]` assuming all inputs share the same batch dimension.

## Logger (lines 23–68)

Minor cleanup from upstream. `RUST_LOG` parsing slightly tightened but behavior is identical. The real fix is in the constructor (engine.cpp) where `std::call_once` replaces the racy `spdlog::get()` guard.

## Inference Methods (lines 78–90)

```cpp
rust::Vec<OutputTensor> infer(const rust::Vec<InputTensor> &input);
rust::Vec<OutputTensor> infer_cuda_graph(const rust::Vec<InputTensor> &input);
```

`infer()` — Name-based path, same signature as upstream. Internals rewritten (per-input shape resolution, shape caching, one-time tensor address binding) but backward compatible.

`infer_cuda_graph()` — Graph path, same I/O signature. Captures on first call (or cache miss) per shape key, replays on subsequent calls. Convenient but still allocates output Vecs per call.

Separate methods instead of a mode flag keeps each path's code clean.

## Explicit CUDA Graph API (lines 92–108)

```cpp
void capture_cuda_graph(int32_t batch_size);
void run_cuda_graph();
void run_cuda_graph_async();
void sync_inference_stream();
void invalidate_cuda_graph();
```

All new. These are the building blocks for the zero-allocation hot path:

```
engine.write_input_buffer(0, &frame_data);   // memcpy into pre-allocated buffer
engine.run_cuda_graph();                      // cudaGraphLaunch + sync
engine.read_output_buffer(0, &mut result);    // memcpy from pre-allocated buffer
```

vs the convenient path which allocates output Vecs every call:
```
let outputs = engine.infer_cuda_graph(&inputs);
```

- `capture_cuda_graph(batch_size)` — Captures once for a fixed batch size. Internally: set shapes → warm-up enqueue → begin capture → enqueue → end capture → instantiate.
- `run_cuda_graph()` / `run_cuda_graph_async()` — Replay. Sync variant blocks; async returns immediately (caller must `sync_inference_stream()` before reading).
- `invalidate_cuda_graph()` — Destroys current graph + clears shape cache. Needed for re-capture with different shapes.

## Tensor Metadata (lines 110–116)

```cpp
rust::Vec<TensorInfo> get_input_dims() const;
rust::Vec<TensorInfo> get_output_dims() const;
rust::Vec<InputShapeProfile> _get_input_shape_profiles() const;  // replaces _get_batch_dims()
size_t get_num_inputs() const { return mInputIndices.size(); }
size_t get_num_outputs() const { return mOutputIndices.size(); }
```

`_get_input_shape_profiles()` returns full per-input min/opt/max shapes. Upstream's `_get_batch_dims()` returned a single global `[min, opt, max]` — wrong for inputs with different dynamic ranges.

`get_num_inputs()` / `get_num_outputs()` — O(1) via pre-computed index vectors. Upstream iterated all tensors checking `ioMode`.

## Direct I/O + Device Pointers (lines 118–140)

```cpp
// Direct I/O
void write_input_buffer(size_t index, rust::Slice<const uint8_t> data);
void read_output_buffer(size_t index, rust::Slice<uint8_t> dest);
size_t get_input_buffer_size(size_t index) const;
size_t get_output_buffer_size(size_t index) const;

// Device pointers
uintptr_t get_input_device_ptr(size_t index) const;
uintptr_t get_output_device_ptr(size_t index) const;
void write_input_from_device(size_t index, uintptr_t src_device_ptr, size_t bytes);
```

All new.

**Direct I/O:** Access by index, not name. `rust::Slice` is zero-copy (pointer+length, no allocation across FFI). Bounds-checked then zero overhead.

**Device pointers:** Return GPU buffer address as `uintptr_t` — can't be accidentally dereferenced from Rust. Pointers are stable (allocated once in `load()`, never moved).

**D2D copy (`write_input_from_device`):** `cudaMemcpyAsync(DeviceToDevice)` on the engine's stream. Source pointer comes from another engine's `get_output_device_ptr()` / `get_input_device_ptr()`. On Tegra unified memory, D2D is a GPU-side cache-line transfer — effectively free vs host→device through the coherent fabric.

`uintptr_t` crosses CXX as `usize` in Rust. Only the C++ side casts back to `void*` for `cudaMemcpyAsync`. Standard pattern for device pointers across FFI.

## Private: `bindTensorAddresses()` (line 145)

Called once during `load()`. Sets every tensor's GPU pointer via `setTensorAddress()`. Buffer pointers never move after allocation, so this eliminates the per-call `setTensorAddress` loop upstream ran inside `infer()`.

## TensorMetadata Struct (lines 148–161)

Upstream had: `name`, `ioMode`, `dataType`, `dataTypeSize`, `dims`.

Added:

- `minShape / optShape / maxShape` — Per-input TRT optimization profile shapes. Upstream queried these inside `infer()` every call; now cached at load time.
- `hasDynamicShape` — Pre-computed flag, avoids scanning dims for -1 per inference.
- `dynamicDimIndex` — Which dim is dynamic (e.g., batch = dim 0). Throws if >1 dynamic dim — resolving multiple unknowns from a byte count is ambiguous.
- `staticByteCount` — Product of all non-dynamic dims × dtype size. Hot-path shape inference: `dynamicDimValue = inputBytes / staticByteCount`. One integer division, zero heap allocation. Upstream looped through all dims doing batch-size arithmetic every frame.

## Index Vectors (lines 163–165)

```cpp
std::vector<size_t> mInputIndices;
std::vector<size_t> mOutputIndices;
```

Pre-computed logical I/O index → `mTensorMetadata` index mapping. O(1) instead of O(N) filtering by `ioMode`.

## Buffer Bookkeeping (lines 167–169)

`mBufferSizes` (new) — allocated byte size per buffer. Needed for bounds checking in `write_input_buffer()` and for reporting sizes to Rust via `get_input_buffer_size()`.

## CUDA Graph State (lines 185–208)

**Single-graph mode** (explicit API):
```cpp
bool mGraphCaptured = false;
int32_t mCapturedBatchSize = -1;
cudaGraph_t mGraph = nullptr;
cudaGraphExec_t mGraphExec = nullptr;
```
One graph, one fixed batch size. For the production hot path where batch size is known at startup.

**Shape-keyed cache** (`infer_cuda_graph()` path):
```cpp
std::unordered_map<ShapeKey, std::unique_ptr<CachedGraph>, ShapeKeyHash> mGraphCache;
static constexpr size_t kMaxCachedGraphs = 8;
```
Maps input shape combinations to captured graphs. Different batch sizes each get their own graph. `CachedGraph::~CachedGraph()` handles RAII cleanup.

Two systems because: explicit API is for fixed-shape production use; cache is for development/testing with varying batch sizes.

## Remaining State (lines 210–219)

- `mLastInputShapes` — Shape cache. `setInputShape()` only called when shape actually changed. For fixed-batch inference, fires once on first frame then never again.
- `sLoggerInitFlag` — `std::once_flag` for thread-safe logger init, replacing upstream's racy `spdlog::get()` check.
- `load_engine()` factory function — same as upstream.
