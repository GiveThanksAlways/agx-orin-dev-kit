# engine.h — Line-by-Line Code Review

Every change in `src/engine.h` annotated. The header grew from 137 → 268 lines
(+131 lines). This is where the public API, types, and state live.

Open this file in VS Code: `src/engine.h`

---

## Lines 1-14: Includes (changes from upstream)

```cpp
#pragma once

#include "NvInfer.h"
#include <chrono>
#include <cstdlib>
#include <mutex>               // NEW: for std::once_flag
#include <unordered_map>       // NEW: for graph cache
#include <vector>
#include <cuda_runtime.h>
#include <fstream>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "rust/cxx.h"
```

**Changes vs upstream:**
- Added `<mutex>` — needed for thread-safe logger initialization (`std::once_flag`)
- Added `<unordered_map>` — needed for the shape-keyed CUDA graph cache

**Why `<mutex>` instead of upstream's `spdlog::get()` check?** Upstream used
`if (!spdlog::get("libinfer"))` to guard logger init, which is not thread-safe
if two engines are created simultaneously. `std::once_flag` + `std::call_once`
is the standard C++ pattern for exactly-once initialization.

**REVIEW NOTE:** All includes are used. No dead includes.

---

## Lines 16-21: Forward Declarations (changes from upstream)

```cpp
struct Options;
struct TensorInfo;
struct InputTensor;
struct OutputTensor;
struct InputShapeProfile;        // NEW
enum class TensorDataType : uint8_t;
```

**New:** `InputShapeProfile` — the CXX bridge struct that exposes per-input
min/opt/max shapes to Rust. This replaces the old `_get_batch_dims()` which
assumed all inputs share the same batch dimension.

---

## Lines 23-71: Logger Class (minor cleanup)

```cpp
class Logger : public nvinfer1::ILogger {
```

**Changes vs upstream:** Minor cleanup — removed intermediate variable
`rustLogLevelEnvVar` (the string `"RUST_LOG"` is now used directly), removed
`rustLogLevelStr` in favor of `level`. Semantically identical behavior.

**No functional change.** This is just code style tightening.

---

## Lines 73-143: Engine Public API

This is the most important section — it defines what Rust callers can do.

### Line 78-79: Constructor/Destructor (unchanged)

```cpp
  Engine(const Options &options);
  ~Engine();
```

### Line 81-82: load() (unchanged signature)

```cpp
  void load();
```

### Lines 84-90: Standard + Graph inference (NEW)

```cpp
  // ── Standard inference ────────────────────────────────────────────────
  rust::Vec<OutputTensor> infer(const rust::Vec<InputTensor> &input);

  // ── CUDA Graph paths ──────────────────────────────────────────────────
  rust::Vec<OutputTensor> infer_cuda_graph(const rust::Vec<InputTensor> &input);
  rust::Vec<OutputTensor> infer_zerocopy(const rust::Vec<InputTensor> &input);
```

**Upstream had only:** `infer()`.

**New methods:**
- `infer_cuda_graph()` — High-level: copy inputs, resolve shapes, auto-capture
  graph on first call (or shape change), replay on subsequent calls. Returns
  output Vecs like `infer()`.
- `infer_zerocopy()` — Like `infer()` but uses `memcpy` instead of
  `cudaMemcpyAsync` for managed-memory buffers. Requires `load_engine_managed()`.

**Design decision:** Three separate methods rather than a mode parameter. This
keeps each path's code clean and avoids branching in hot loops. CXX bridge maps
each to a separate Rust function.

### Lines 92-112: Explicit CUDA Graph API (NEW)

```cpp
  void capture_cuda_graph(int32_t batch_size);
  void run_cuda_graph();
  void run_cuda_graph_async();
  void sync_inference_stream();
  void invalidate_cuda_graph();
```

**Why two APIs?** The high-level `infer_cuda_graph()` is convenient (just pass
inputs, get outputs). But for the production hot path, you want zero allocation:

```
// Hot path (zero alloc):
engine.write_input_buffer(0, &frame_data);  // memcpy
engine.run_cuda_graph();                     // cudaGraphLaunch + sync
engine.read_output_buffer(0, &mut result);   // memcpy
```

vs the high-level path:
```
// High-level (allocates Vecs):
let outputs = engine.infer_cuda_graph(&inputs);  // allocs output Vecs
```

The explicit API (`capture_cuda_graph` + `run_cuda_graph` + Direct I/O buffers)
is zero-alloc and is what benchmarks show as fastest.

**`run_cuda_graph_async()`** — For pipelines that want to overlap graph replay
with CPU work. Launches the graph but doesn't sync. Caller must call
`sync_inference_stream()` before reading managed-memory outputs.

**`invalidate_cuda_graph()`** — Clears both the single-graph and the shape cache.
Needed if you want to force re-capture (e.g., after a model swap).

### Lines 114-120: Tensor Metadata (modified)

```cpp
  rust::Vec<TensorInfo> get_input_dims() const;
  rust::Vec<TensorInfo> get_output_dims() const;
  rust::Vec<InputShapeProfile> _get_input_shape_profiles() const;  // NEW
  size_t get_num_inputs() const { return mInputIndices.size(); }   // OPTIMIZED
  size_t get_num_outputs() const { return mOutputIndices.size(); } // OPTIMIZED
```

**Changes:**
- `_get_input_shape_profiles()` replaces `_get_batch_dims()`. Returns per-input
  min/opt/max shapes, not just one global batch range. This correctly handles
  heterogeneous models where different inputs have different dynamic dimensions.
- `get_num_inputs/outputs()` — now O(1) via pre-computed index vectors instead
  of O(N) loop over all tensors.

**🔧 IMPROVEMENT:** `get_input_dims()` and `get_output_dims()` still return full
dims including dynamic dims as -1 (engine shape). Upstream skipped d[0] assuming
it was always batch. Our version includes all dims for correctness with
heterogeneous inputs, but might surprise callers expecting batch-excluded dims.
Consider documenting this behavioral change explicitly.

### Lines 122-143: Direct I/O + Device Pointers (NEW)

```cpp
  void write_input_buffer(size_t index, rust::Slice<const uint8_t> data);
  void read_output_buffer(size_t index, rust::Slice<uint8_t> dest);
  size_t get_input_buffer_size(size_t index) const;
  size_t get_output_buffer_size(size_t index) const;

  uintptr_t get_input_device_ptr(size_t index) const;
  uintptr_t get_output_device_ptr(size_t index) const;
  void write_input_from_device(size_t index, uintptr_t src_device_ptr, size_t bytes);
```

**This is the Direct I/O + D2D API.** Let's break it down:

**Direct I/O (write_input_buffer / read_output_buffer):**
- Access engine buffers by numerical index, not string name
- `rust::Slice` is zero-copy — Rust passes a pointer+length, no allocation
- Automatically adapts: `memcpy` for managed buffers, `cudaMemcpyAsync` for device
- Bounds-checked at the start, then zero overhead

**Device pointers (get_input_device_ptr / get_output_device_ptr):**
- Return raw `uintptr_t` (GPU pointer as integer) for the engine's internal buffer
- These pointers are stable — allocated once during `load()`, never moved
- Used by Rust callers to set up D2D pipelines

**D2D copy (write_input_from_device):**
- `cudaMemcpyAsync(DeviceToDevice)` on the engine's stream
- Source pointer comes from another engine's `get_output_device_ptr()`
- This is how model chains work: Det output buffer IS Seg's input buffer

**⚠️ SAFETY:** `uintptr_t` is an integer, not a pointer — Rust can't
accidentally dereference it. The CXX bridge passes it as `usize` in Rust. Only
the C++ side casts it back to `void*` for `cudaMemcpyAsync`. This is the
standard pattern for passing device pointers across FFI boundaries.

---

## Lines 145-161: Private — Friends + Setters

```cpp
private:
  friend std::unique_ptr<Engine> load_engine_managed(const Options &);
  friend std::unique_ptr<Engine> load_engine_pinned(const Options &);

  void setManagedMemory(bool enabled) { mUseManagedMemory = enabled; }
  void setPinnedHostMemory(bool enabled) { mUsePinnedHostMemory = enabled; }

  void bindTensorAddresses();
  void captureGraphForCurrentShapes();
```

**New friends:** `load_engine_managed` and `load_engine_pinned` need to call
`setManagedMemory()` / `setPinnedHostMemory()` before `load()`. These setters
are private — callers must use the factory functions.

**`bindTensorAddresses()`** — Called once during `load()`. Sets every tensor's
GPU pointer on the execution context. Since buffer pointers never change after
allocation, this eliminates the per-call `setTensorAddress` loop that upstream
had inside `infer()`.

**`captureGraphForCurrentShapes()`** — Internal helper used by the graph cache
in `infer_cuda_graph()`. Captures a graph for whatever shapes are currently set
on the context.

---

## Lines 163-194: TensorMetadata Struct (significantly expanded)

```cpp
  struct TensorMetadata {
    std::string name;
    nvinfer1::TensorIOMode ioMode;
    nvinfer1::DataType dataType;
    size_t dataTypeSize;
    nvinfer1::Dims dims;              // Engine shape (may have -1 for dynamic)
    // Per-input profile shapes (INPUT tensors only)
    nvinfer1::Dims minShape;
    nvinfer1::Dims optShape;
    nvinfer1::Dims maxShape;
    bool hasDynamicShape = false;     // Any dim == -1?
    int dynamicDimIndex = -1;         // Which dim is dynamic (-1 if none)
    size_t staticByteCount = 0;       // Product of all non-dynamic dims × dtype size
  };
```

**Upstream had:** name, ioMode, dataType, dataTypeSize, dims (5 fields).
**Now:** 11 fields, all populated once during `load()`.

**Key additions:**
- `minShape/optShape/maxShape` — Per-input TensorRT optimization profile shapes.
  Upstream queried these inside `infer()` on every call. We cache them once.
- `hasDynamicShape` — Pre-computed flag. Avoids scanning dims for -1 on every call.
- `dynamicDimIndex` — Which dim is the dynamic one. Currently supports exactly
  one dynamic dim per input (throws if >1). This is a **design choice**: it
  keeps shape resolution to one integer division instead of solving a system.
- `staticByteCount` — Product of all non-dynamic dims × dtype size. This is the
  key to fast shape inference: `dynamicDimValue = inputBytes / staticByteCount`.
  One division, zero allocations.

**Why one dynamic dim?** TensorRT supports multiple dynamic dims, but
automatically inferring all of them from just a byte count is ambiguous. The
design choice is: if you have `[batch, seq_len, features]` with batch and
seq_len both dynamic, you'd need to tell the engine which is which. We throw
an error for models with multiple dynamic dims — they must use the explicit
`capture_cuda_graph(batch_size)` API where you set shapes manually.

**🔧 POTENTIAL IMPROVEMENT:** Support multiple dynamic dims by requiring the
caller to provide a shape alongside the data. This would be a new
`infer_with_shapes()` method. Not needed for YOLOv8 (only batch dim is dynamic).

---

## Lines 196-205: Index Vectors (NEW)

```cpp
  std::vector<size_t> mInputIndices;
  std::vector<size_t> mOutputIndices;
```

**What:** Pre-computed vectors mapping logical I/O index → metadata array index.

**Upstream** iterated over ALL tensors in every method, checking `ioMode` to
filter inputs from outputs. Our code builds these index vectors once during
`load()`, enabling O(1) access. The hot path does:
```cpp
const size_t metaIdx = mInputIndices[k];  // O(1) lookup
const auto &metadata = mTensorMetadata[metaIdx];
```

---

## Lines 207-210: Buffer Bookkeeping (expanded)

```cpp
  std::vector<void *> mBuffers;       // GPU (or managed) buffer per I/O tensor
  std::vector<size_t> mBufferSizes;   // NEW: Allocated byte size per buffer
  std::vector<bool> mBufferIsManaged; // NEW: Per-buffer: true if cudaMallocManaged
```

**Upstream had:** only `mBuffers`.

**New:**
- `mBufferSizes` — Needed for bounds checking in `write_input_buffer()` and for
  reporting buffer sizes to Rust via `get_input_buffer_size()`.
- `mBufferIsManaged` — Per-buffer flag, not per-engine. This is because of the
  `kManagedMemoryThreshold`: even in managed mode, small buffers fall back to
  device memory. The code needs to know PER BUFFER whether to use `memcpy`
  (managed) or `cudaMemcpyAsync` (device).

**Why per-buffer tracking?** Originally we had a single `mUseManagedMemory` flag
and assumed all buffers were the same. That caused a segfault: `memcpy` on a
device-memory buffer reads unmapped pages. The fix was per-buffer tracking — this
was one of our bug fix commits.

---

## Lines 212-215: Pinned Host Buffers (NEW)

```cpp
  std::vector<void *> mPinnedHostBuffers;
```

**What:** Optional host-side staging buffers allocated with `cudaMallocHost()`.

**Why:** When using `cudaMemcpyAsync` with pageable (normal) host memory, CUDA
secretly synchronizes the stream — it has to page-lock the memory first. With
pre-allocated pinned memory, the copy is truly async and can overlap with GPU
compute.

**The pipeline is:** `memcpy` host→pinned, then `cudaMemcpyAsync` pinned→device.
Two copies but the second one is truly overlapped.

Only allocated when `mUsePinnedHostMemory` is true (set by `load_engine_pinned()`).

---

## Lines 217-222: Removed Upstream Fields

**Upstream had:**
```cpp
  std::vector<uint32_t> mOutputLengths{};
  int32_t mMinBatchSize;
  int32_t mOptBatchSize;
  int32_t mMaxBatchSize;
```

**We removed ALL of these.** They assumed:
1. All inputs share the same batch dimension (`mMinBatchSize` etc.)
2. Output length is a simple product of non-batch dims × batch (`mOutputLengths`)

Our per-input `TensorMetadata` with `minShape/maxShape` replaces `mMinBatchSize`
etc. And output sizes are computed from TensorRT's `getTensorShape()` after shape
propagation, not from a pre-computed `mOutputLengths` array — this correctly
handles models where output shape depends on input shape (e.g., NMS outputs).

---

## Lines 223-252: CUDA Graph State (NEW)

### Single-graph mode (lines 235-239)

```cpp
  bool mGraphCaptured = false;
  int32_t mCapturedBatchSize = -1;
  cudaGraph_t mGraph = nullptr;
  cudaGraphExec_t mGraphExec = nullptr;
```

Used by `capture_cuda_graph()` / `run_cuda_graph()`. One graph, one batch size.

### Shape-keyed graph cache (lines 241-258)

```cpp
  struct ShapeKey {
    std::vector<nvinfer1::Dims> shapes;
    bool operator==(const ShapeKey &other) const;
  };
  struct ShapeKeyHash {
    size_t operator()(const ShapeKey &key) const;
  };
  struct CachedGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~CachedGraph();
  };
  std::unordered_map<ShapeKey, std::unique_ptr<CachedGraph>, ShapeKeyHash> mGraphCache;
  static constexpr size_t kMaxCachedGraphs = 8;
```

Used by `infer_cuda_graph()`. Maps input shape combinations to pre-captured
graphs. If you call `infer_cuda_graph()` with batch=1, it captures and caches a
graph for batch=1. Next call with batch=1 → cache hit, no re-capture. Call with
batch=4 → cache miss, capture new graph, cache it.

**Why two systems?** The explicit API (`capture_cuda_graph`) is for fixed-shape
production use — you know your batch size at startup. The shape-cached API
(`infer_cuda_graph`) is for development/testing where batch sizes may vary.

**`kMaxCachedGraphs = 8`** — Evicts oldest entry when full. Each cached graph
holds GPU memory (the graph nodes), so we cap it. 8 is generous for typical use.

**`CachedGraph::~CachedGraph()`** — RAII cleanup. When evicted from the cache or
when the engine is destroyed, the destructor calls `cudaGraphExecDestroy` and
`cudaGraphDestroy`. No leaks.

**⚠️ Eviction is FIFO via `mGraphCache.begin()`** — `unordered_map` iteration
order is implementation-defined.  This is not true LRU. For 8 entries with
well-separated shapes, it's fine. If you needed true LRU, you'd use a linked
list + map.

**🔧 IMPROVEMENT:** Replace FIFO eviction with LRU if graph cache misses become
a production concern. Not needed for YOLOv8 (fixed batch=1).

---

## Lines 254-268: Config State + Constants (NEW)

```cpp
  bool mUseManagedMemory = false;
  bool mUsePinnedHostMemory = false;
  bool mTensorAddressesBound = false;
  std::vector<nvinfer1::Dims> mLastInputShapes;

  const std::string kEnginePath;        // unchanged
  const uint32_t kDeviceIndex;          // unchanged

  static constexpr size_t kManagedMemoryThreshold = 8192;
  static std::once_flag sLoggerInitFlag;
```

**`mTensorAddressesBound`** — Guard flag. `bindTensorAddresses()` sets it true.
Prevents accidentally binding twice.

**`mLastInputShapes`** — Shape cache. Each entry tracks the last shape set for
that tensor. On the hot path, `setInputShape()` is only called when the shape
actually changes. For fixed-batch inference, this means `setInputShape` is
called once on the first frame, then never again.

**`kManagedMemoryThreshold = 8192`** — Empirically tuned on AGX Orin 64GB.
Buffers ≥ 8 KB get managed memory, smaller ones get device memory. The crossover
point was found by benchmarking YOLOv8n variants:
- Detection: 7.6 KB I/O → managed SLOWER
- Segmentation: 11.8 KB → managed 1.29× FASTER
- Crossover: ~8-10 KB

**`sLoggerInitFlag`** — `std::once_flag` for thread-safe, exactly-once logger
initialization. Replaces upstream's non-thread-safe `spdlog::get()` check.

---

## Lines 266-268: Factory Function Declarations

```cpp
std::unique_ptr<Engine> load_engine(const Options &options);        // upstream
std::unique_ptr<Engine> load_engine_managed(const Options &options); // NEW
std::unique_ptr<Engine> load_engine_pinned(const Options &options);  // NEW
```

Three constructors:
1. `load_engine` — Device memory, standard allocation (upstream behavior)
2. `load_engine_managed` — Unified memory (IO_COHERENCE on Tegra)
3. `load_engine_pinned` — Device memory + pinned host staging buffers
