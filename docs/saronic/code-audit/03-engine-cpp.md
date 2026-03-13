# engine.cpp — Line-by-Line Code Review

Every change in `src/engine.cpp` annotated. The file grew from 465 → 1148 lines
(+683 lines). This is where all the actual CUDA work happens.

Open this file in VS Code: `src/engine.cpp`

---

## Lines 1-20: Includes (minor changes)

```cpp
#include "engine.h"
#include <NvInferRuntimeBase.h>
#include <NvOnnxParser.h>
#include <algorithm>
#include <cstring>            // NEW: for std::memcpy
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include "libinfer/src/lib.rs.h"
#include <NvInferPlugin.h>
#include <NvInferPluginUtils.h>
```

**New:** `<cstring>` for `std::memcpy` used in managed-memory paths.

---

## Lines 22-80: Helpers (mostly unchanged)

### toTensorDataType / getDataTypeSize (unchanged)

These convert between TensorRT's `DataType` enum and our CXX `TensorDataType`.

**🔧 IMPROVEMENT:** `getDataTypeSize()` has no `default:` case — if a new
TensorDataType variant is added, the function falls through to undefined
behavior. The upstream code had the same issue. Consider adding a `default:`
throw. Low priority since the enum is our own.

### checkCudaErrorCode (unchanged)

```cpp
static inline void checkCudaErrorCode(cudaError_t code) {
  if (code != 0) {
    std::string errMsg = ...;
    throw std::runtime_error(errMsg);
  }
}
```

Wraps CUDA errors into C++ exceptions, which CXX converts to Rust `Result::Err`.

### resize (unchanged)

```cpp
template <typename T> static void resize(rust::Vec<T> &v, size_t len) {
```

`rust::Vec` lacks `resize()` — this shim fill-pushes to the desired length.

### dimsEqual (NEW, line 78)

```cpp
static bool dimsEqual(const nvinfer1::Dims &a, const nvinfer1::Dims &b) {
  if (a.nbDims != b.nbDims) return false;
  for (int i = 0; i < a.nbDims; ++i) {
    if (a.d[i] != b.d[i]) return false;
  }
  return true;
}
```

Compares two TensorRT `Dims` structs. Used by the shape-caching logic to skip
redundant `setInputShape()` calls.

---

## Lines 82-103: Factory Functions

```cpp
std::unique_ptr<Engine> load_engine(const Options &options) {
  auto engine = std::make_unique<Engine>(options);
  engine->load();
  return engine;
}

std::unique_ptr<Engine> load_engine_managed(const Options &options) {
  auto engine = std::make_unique<Engine>(options);
  engine->setManagedMemory(true);
  engine->load();
  return engine;
}

std::unique_ptr<Engine> load_engine_pinned(const Options &options) {
  auto engine = std::make_unique<Engine>(options);
  engine->setPinnedHostMemory(true);
  engine->load();
  return engine;
}
```

All three follow the same pattern: construct → set flags → load. The flags must
be set BEFORE `load()` because `load()` uses them to choose allocation strategy.

**Why not a constructor parameter?** CXX bridge can only call functions that
return `UniquePtr<Engine>`. The factory pattern keeps the C++ constructor simple
(just stores options) and defers all CUDA work to `load()`.

---

## Lines 105-146: ShapeKey / CachedGraph Implementation

### ShapeKey::operator== (line 107)

```cpp
bool Engine::ShapeKey::operator==(const ShapeKey &other) const {
  if (shapes.size() != other.shapes.size()) return false;
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (shapes[i].nbDims != other.shapes[i].nbDims) return false;
    for (int d = 0; d < shapes[i].nbDims; ++d) {
      if (shapes[i].d[d] != other.shapes[i].d[d]) return false;
    }
  }
  return true;
}
```

Element-wise comparison of all input shapes. Two shape keys are equal only if
every input has exactly the same dimensions.

### ShapeKeyHash::operator() (line 119)

```cpp
size_t Engine::ShapeKeyHash::operator()(const ShapeKey &key) const {
  size_t h = 0;
  for (const auto &dims : key.shapes) {
    h ^= std::hash<int>()(dims.nbDims) + 0x9e3779b9 + (h << 6) + (h >> 2);
    for (int d = 0; d < dims.nbDims; ++d) {
      h ^= std::hash<int64_t>()(dims.d[d]) + 0x9e3779b9 + (h << 6) + (h >> 2);
    }
  }
  return h;
}
```

Hash combining using the golden ratio constant (`0x9e3779b9`). This is the
standard Boost hash combine pattern. Mixes dimension count + all dimension values.

### CachedGraph::~CachedGraph() (line 131)

```cpp
Engine::CachedGraph::~CachedGraph() {
  if (exec) {
    auto err = cudaGraphExecDestroy(exec);
    if (err != cudaSuccess) {
      spdlog::error("cudaGraphExecDestroy failed: ...");
    }
  }
  if (graph) {
    auto err = cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
      spdlog::error("cudaGraphDestroy failed: ...");
    }
  }
}
```

RAII cleanup: destroy the executable graph and the graph template. Matches the
engine destructor pattern — log errors, don't throw from destructors.

---

## Lines 148-186: Engine Constructor (thread-safe logger)

```cpp
std::once_flag Engine::sLoggerInitFlag;

Engine::Engine(const Options &options)
    : kEnginePath(options.path), kDeviceIndex(options.device_index) {
  std::call_once(sLoggerInitFlag, [] {
    spdlog::set_pattern("%+", spdlog::pattern_time_type::utc);
    spdlog::set_default_logger(spdlog::stderr_color_mt("libinfer"));
    // ... log level parsing ...
  });
}
```

**Change from upstream:** Replaced `if (!spdlog::get("libinfer"))` with
`std::call_once`. The upstream check had a TOCTOU race: thread A checks
`spdlog::get()`, finds null, starts creating logger; thread B checks
`spdlog::get()`, also finds null, also starts creating logger → UB.

The lambda captures nothing (stateless) — it just reads `RUST_LOG` from the
environment and configures spdlog once per process lifetime.

---

## Lines 188-245: Engine Destructor (expanded)

```cpp
Engine::~Engine() {
  // Free CUDA Graph resources — single-graph mode.
  if (mGraphExec) {
    auto err = cudaGraphExecDestroy(mGraphExec);
    // ... error logging ...
  }
  if (mGraph) {
    auto err = cudaGraphDestroy(mGraph);
    // ... error logging ...
  }

  // Free shape-keyed graph cache
  mGraphCache.clear();

  // Free pinned host staging buffers.
  for (auto &buf : mPinnedHostBuffers) {
    if (buf) { cudaFreeHost(buf); }
  }

  // Free GPU buffers. (upstream code)
  for (auto &buffer : mBuffers) {
    cudaFree(buffer);
  }

  // Free stream (upstream code)
  if (mInferenceCudaStream) {
    cudaStreamDestroy(mInferenceCudaStream);
  }
}
```

**Destruction order matters:**
1. Graph resources — they reference the buffers and stream
2. Graph cache — `CachedGraph::~CachedGraph` destroys cached graphs
3. Pinned buffers — host-side staging memory
4. GPU buffers — the actual data pointers
5. CUDA stream — must be last since graphs launched on it

All error checks log-and-continue. Destructors must never throw.

---

## Lines 247-414: Engine::load() (significantly rewritten)

This is the longest and most important function change. Let me break it into
sections.

### Lines 247-280: Deserialization (mostly unchanged)

```cpp
void Engine::load() {
  initLibNvInferPlugins(&mLogger, "");
  std::ifstream file(kEnginePath, std::ios::binary | std::ios::ate);
  // ... read file, create runtime, set device, deserialize engine ...
```

Minor improvement: error message now includes the file path:
```cpp
  throw std::runtime_error("Could not open engine file: " + kEnginePath);
```

Upstream just said "Could not open engine file" — not helpful when you have 3.

### Lines 282-290: Buffer arrays + stream

```cpp
  const int nbTensors = mEngine->getNbIOTensors();
  mBuffers.resize(nbTensors);
  mBufferSizes.resize(nbTensors, 0);      // NEW
  mBufferIsManaged.resize(nbTensors, false); // NEW
  checkCudaErrorCode(cudaStreamCreate(&mInferenceCudaStream));
```

**New arrays:** `mBufferSizes` and `mBufferIsManaged`, both zero-initialized.

### Lines 292-365: Per-tensor metadata + input allocation (rewritten)

**Upstream's approach:**
```cpp
// Upstream — assumed d[0] is always batch, used global mMinBatchSize
mMinBatchSize = mEngine->getProfileShape(tensorName, 0, kMIN).d[0];
mOptBatchSize = mEngine->getProfileShape(tensorName, 0, kOPT).d[0];
mMaxBatchSize = mEngine->getProfileShape(tensorName, 0, kMAX).d[0];

uint32_t inputLen = 1;
for (int j = 1; j < tensorShape.nbDims; ++j) {
    inputLen *= tensorShape.d[j];  // Skip d[0] (batch)
}
inputLen *= mMaxBatchSize;
cudaMallocAsync(&mBuffers[i], inputLen, mInferenceCudaStream);
```

**Our approach:**
```cpp
// Per-input: query full shape profiles
metadata.minShape = mEngine->getProfileShape(tensorName, 0, kMIN);
metadata.optShape = mEngine->getProfileShape(tensorName, 0, kOPT);
metadata.maxShape = mEngine->getProfileShape(tensorName, 0, kMAX);

// Detect which dim is dynamic (-1 in engine shape)
for (int j = 0; j < tensorShape.nbDims; ++j) {
    if (tensorShape.d[j] == -1) {
        metadata.hasDynamicShape = true;
        metadata.dynamicDimIndex = j;
    } else {
        metadata.staticByteCount *= tensorShape.d[j];
    }
}

// Allocate for max shape (all dims)
size_t inputBufferBytes = metadata.dataTypeSize;
for (int j = 0; j < metadata.maxShape.nbDims; ++j) {
    inputBufferBytes *= metadata.maxShape.d[j];
}
```

**Key differences:**
1. **Per-input profiles** — Each input gets its own min/max shapes. Upstream used
   one global `mMaxBatchSize` which would be wrong if inputs had different ranges.
2. **Dynamic dim detection** — We find which dim is -1 (if any). Upstream assumed
   d[0] was always the dynamic dim. This breaks for models where d[2] or d[3] is
   dynamic (e.g., variable-length sequences).
3. **staticByteCount** — Product of all non-dynamic dims × dtype size. This
   enables O(1) shape resolution: `dynamicDimValue = inputBytes / staticByteCount`.
4. **Using `cudaMalloc` not `cudaMallocAsync`** — Upstream used `cudaMallocAsync`
   which is for stream-ordered allocation. We use plain `cudaMalloc` because
   managed memory (`cudaMallocManaged`) doesn't have an async variant.

### Lines 340-360: Managed memory adaptive threshold

```cpp
if (mUseManagedMemory && inputBufferBytes >= kManagedMemoryThreshold) {
    checkCudaErrorCode(cudaMallocManaged(&mBuffers[i], inputBufferBytes));
    checkCudaErrorCode(cudaMemset(mBuffers[i], 0, inputBufferBytes));
    mBufferIsManaged[i] = true;
} else {
    checkCudaErrorCode(cudaMalloc(&mBuffers[i], inputBufferBytes));
}
mBufferSizes[i] = inputBufferBytes;
```

**The threshold logic:** Even when managed mode is requested, buffers smaller
than 8 KB get device memory. This is the adaptive threshold from the Overview.

**Why `cudaMemset`?** Zero-initialize managed buffers. The GPU needs to "touch"
the memory at least once to map it into the GPU's page table. Without this, the
first inference call would take a page-fault penalty.

### Lines 362-397: Output buffer allocation (rewritten)

**Upstream:** Pre-computed `mOutputLengths` array, allocated output buffer as
`outputLen * mMaxBatchSize * dtypeSize`.

**Ours:** Set all inputs to their max shapes, then query TensorRT for resulting
output shapes via `mContext->getTensorShape()`. This correctly handles:
- Models where output shape depends on input shape (NMS, adaptive pooling)
- Models where different inputs have different max shapes

```cpp
// Set all inputs to max shapes
for (const auto &meta : mTensorMetadata) {
    if (meta.ioMode == kINPUT) {
        mContext->setInputShape(meta.name.c_str(), meta.maxShape);
    }
}

// Query TRT for the resulting output shapes
for (size_t metaIdx : mOutputIndices) {
    nvinfer1::Dims maxOutputShape = mContext->getTensorShape(meta.name.c_str());
    size_t outputBufferBytes = meta.dataTypeSize;
    for (int j = 0; j < maxOutputShape.nbDims; ++j) {
        outputBufferBytes *= maxOutputShape.d[j];
    }
    // ... same managed/device allocation logic ...
}
```

### Lines 399-414: Shape cache init + pinned buffers + bind

```cpp
// Initialize shape cache so the first inference always calls setInputShape.
mLastInputShapes.resize(nbTensors);
for (int i = 0; i < nbTensors; ++i) {
    mLastInputShapes[i].nbDims = 0; // sentinel: never matches a real shape
}

// Allocate pinned host staging buffers (if requested)
if (mUsePinnedHostMemory && !mUseManagedMemory) {
    mPinnedHostBuffers.resize(nbTensors, nullptr);
    for (int i = 0; i < nbTensors; ++i) {
        if (mBufferSizes[i] > 0) {
            checkCudaErrorCode(cudaMallocHost(&mPinnedHostBuffers[i], mBufferSizes[i]));
        }
    }
}

checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
bindTensorAddresses();  // Bind once, never again
```

**Shape cache sentinel:** `nbDims = 0` ensures the first call to `infer()` will
always call `setInputShape()` (since no real tensor has 0 dimensions).

**Pinned buffers:** Only allocated when both `mUsePinnedHostMemory` is true AND
`mUseManagedMemory` is false. Managed memory already has zero-copy access —
adding pinned staging would be wasteful.

**`bindTensorAddresses()`** — This is the key performance optimization: bind all
tensor GPU pointers to the execution context ONCE. Upstream did this INSIDE
`infer()` on every call (their loop at line ~373):
```cpp
// UPSTREAM (per-call, inside infer()):
for (int i = 0; i < mTensorMetadata.size(); ++i) {
    mContext->setTensorAddress(mTensorMetadata[i].name.c_str(), mBuffers[i]);
}
```

We moved this to `load()` because buffer pointers are stable. They never change
after allocation. This eliminates N string-to-pointer lookups per call.

---

## Lines 416-430: bindTensorAddresses()

```cpp
void Engine::bindTensorAddresses() {
  for (int i = 0; i < static_cast<int>(mTensorMetadata.size()); ++i) {
    if (!mContext->setTensorAddress(mTensorMetadata[i].name.c_str(),
                                   mBuffers[i])) {
      throw std::runtime_error("Unable to set tensor address for: " +
                               mTensorMetadata[i].name);
    }
  }
  mTensorAddressesBound = true;
}
```

Straightforward: iterate all tensors, set addresses. The `mTensorAddressesBound`
flag is set but never actually checked — it's a debug breadcrumb.

**🔧 IMPROVEMENT:** Either check `mTensorAddressesBound` at the start to prevent
double-binding, or remove the flag. Currently it's write-only.

---

## Lines 432-539: Engine::infer() (rewritten)

This is the standard inference path. Compare with upstream carefully.

### Input processing (lines 435-513)

**Upstream:**
```cpp
// Upstream: HashMap lookup, global batch size, per-call setTensorAddress
std::unordered_map<std::string, const InputTensor*> inputMap;
for (const auto &tensorInput : input) {
    inputMap[std::string(tensorInput.name)] = &tensorInput;
}
int32_t batchSize = -1;
for (int i = 0; i < mTensorMetadata.size(); ++i) {
    auto it = inputMap.find(metadata.name);
    // ... derive batchSize from input data ...
    // ... validate against global mMinBatchSize/mMaxBatchSize ...
}
```

**Ours:**
```cpp
// Ours: indexed access, per-input shape resolution, cached shapes
if (input.size() != mInputIndices.size()) {
    throw std::runtime_error("Expected N inputs, got M");
}

for (size_t k = 0; k < mInputIndices.size(); ++k) {
    const size_t metaIdx = mInputIndices[k];
    const auto &metadata = mTensorMetadata[metaIdx];
    const auto &tensorInput = input[k];

    nvinfer1::Dims actualShape = metadata.dims;
    if (metadata.hasDynamicShape) {
        int32_t dynamicDimValue = tensorInput.data.size() / metadata.staticByteCount;
        // ... validate against per-input minShape/maxShape ...
        actualShape.d[metadata.dynamicDimIndex] = dynamicDimValue;
    }

    if (!dimsEqual(mLastInputShapes[metaIdx], actualShape)) {
        mContext->setInputShape(metadata.name.c_str(), actualShape);
        mLastInputShapes[metaIdx] = actualShape;
    }

    cudaMemcpyAsync(mBuffers[metaIdx], tensorInput.data.data(), ...);
}
```

**Key improvements over upstream:**
1. **No HashMap** — Inputs are matched by index, not by name. The caller must
   pass inputs in the same order as `get_input_dims()` returns them. This is
   documented in the API.
2. **Per-input shape resolution** — Each input's dynamic dim is resolved
   independently: `dynamicDimValue = bytes / staticByteCount`. Upstream assumed
   ALL inputs had the same batch size.
3. **Shape caching** — `setInputShape()` is expensive (TRT recomputes internal
   state). We skip it when the shape hasn't changed.
4. **Range validation** — Checked against per-input `minShape/maxShape`, not
   global `mMinBatchSize/mMaxBatchSize`.
5. **No `setTensorAddress` per call** — Bound once during `load()`.

### Inference + output (lines 515-539)

```cpp
if (!mContext->enqueueV3(mInferenceCudaStream)) { ... }

rust::Vec<OutputTensor> outputs;
for (size_t metaIdx : mOutputIndices) {
    nvinfer1::Dims outputShape = mContext->getTensorShape(metadata.name.c_str());
    size_t copySize = /* compute from outputShape */;
    OutputTensor output;
    output.data = new_output_buffer(copySize);
    cudaMemcpyAsync(output.data.data(), mBuffers[metaIdx], copySize, D2H, stream);
    outputs.push_back(std::move(output));
}
cudaStreamSynchronize(mInferenceCudaStream);
return outputs;
```

**Difference from upstream:** Output size is computed from `getTensorShape()`
(the actual shape after inference), not from pre-computed `mOutputLengths`.
This correctly handles models whose output shape depends on input.

---

## Lines 541-680: Engine::infer_cuda_graph() (NEW)

This is the high-level CUDA graph path. It:
1. Copies inputs
2. Resolves shapes
3. Builds a shape key
4. Looks up or captures a graph
5. Replays the graph
6. Reads outputs

### Input + shape key (lines 555-600)

Same as `infer()` but also builds a `ShapeKey`:
```cpp
ShapeKey currentKey;
currentKey.shapes.reserve(mInputIndices.size());
// ... same input processing as infer() ...
currentKey.shapes.push_back(actualShape);
```

**Management memory adaptation:** For managed buffers, uses `std::memcpy` instead
of `cudaMemcpyAsync`:
```cpp
if (mBufferIsManaged[metaIdx]) {
    std::memcpy(mBuffers[metaIdx], tensorInput.data.data(), ...);
} else {
    cudaMemcpyAsync(...);
}
```

### Graph cache lookup (lines 602-640)

```cpp
auto it = mGraphCache.find(currentKey);
if (it != mGraphCache.end()) {
    execToLaunch = it->second->exec;  // Cache hit
} else {
    // Warm-up + capture
    mContext->enqueueV3(mInferenceCudaStream);           // warm-up
    cudaStreamSynchronize(mInferenceCudaStream);

    cudaStreamBeginCapture(mInferenceCudaStream, cudaStreamCaptureModeGlobal);
    mContext->enqueueV3(mInferenceCudaStream);           // captured
    cudaStreamEndCapture(mInferenceCudaStream, &newGraph);
    cudaGraphInstantiateWithFlags(&newExec, newGraph, 0);

    // Evict if full
    if (mGraphCache.size() >= kMaxCachedGraphs) {
        mGraphCache.erase(mGraphCache.begin());
    }
    mGraphCache.emplace(currentKey, std::move(cached));
}
```

**Why warm-up?** TensorRT may lazily allocate internal scratch buffers on the
first call. If we capture without warm-up, the graph captures that allocation
too — then replay tries to allocate again, which fails. The warm-up ensures all
lazy init is done before capture.

**Capture mode:** `cudaStreamCaptureModeGlobal` — any CUDA API call on any
stream will be captured if it's reachable from the capturing stream. This is the
safest mode.

### Conditional sync + output (lines 642-680)

```cpp
cudaGraphLaunch(execToLaunch, mInferenceCudaStream);

// Only sync before output reads if managed buffers exist
bool needPreOutputSync = false;
for (size_t metaIdx : mOutputIndices) {
    if (mBufferIsManaged[metaIdx]) {
        needPreOutputSync = true;
        break;
    }
}
if (needPreOutputSync) {
    cudaStreamSynchronize(mInferenceCudaStream);
}
```

**Why conditional sync?** Managed-memory outputs need synchronization before CPU
reads them (the GPU must finish writing). Device-memory outputs use
`cudaMemcpyAsync(D2H)` on the same stream, which is automatically ordered after
the graph — no extra sync needed.

This optimization saves one `cudaStreamSynchronize` (~2-5 µs) when all outputs
are device memory.

---

## Lines 682-830: Engine::infer_zerocopy() (NEW)

Almost identical to `infer()` but:
- Requires `mUseManagedMemory` (throws if not)
- Uses `memcpy` for managed buffers, `cudaMemcpyAsync` for device buffers
- Always synchronizes before reading outputs

This is the "safest" managed-memory path. It doesn't use graph replay — just
managed memory for zero-copy I/O.

**🔧 IMPROVEMENT:** `infer_zerocopy()` is somewhat redundant now that
`infer_cuda_graph()` handles managed memory too. Consider removing it or marking
it as a simpler alternative for debugging. It still has value for A/B testing
(isolate managed-memory gains vs graph gains).

---

## Lines 832-910: capture_cuda_graph() / run_cuda_graph() / etc. (NEW)

### capture_cuda_graph(batch_size) (line 835)

```cpp
void Engine::capture_cuda_graph(int32_t batch_size) {
    if (mGraphCaptured) invalidate_cuda_graph();

    // Set input shapes for the requested batch size
    for (size_t metaIdx : mInputIndices) {
        nvinfer1::Dims inputDims = metadata.dims;
        if (metadata.hasDynamicShape) {
            // Validate batch_size against per-input min/max
            inputDims.d[metadata.dynamicDimIndex] = batch_size;
        }
        mContext->setInputShape(metadata.name.c_str(), inputDims);
    }

    // Warm-up + capture (same pattern as infer_cuda_graph)
    mContext->enqueueV3(mInferenceCudaStream);           // warm-up
    cudaStreamSynchronize(mInferenceCudaStream);
    cudaStreamBeginCapture(...);
    mContext->enqueueV3(mInferenceCudaStream);           // captured
    cudaStreamEndCapture(mInferenceCudaStream, &mGraph);
    cudaGraphInstantiateWithFlags(&mGraphExec, mGraph, 0);

    mGraphCaptured = true;
    mCapturedBatchSize = batch_size;
}
```

**Compared to `infer_cuda_graph()`:** This is the explicit API. You give it a
batch size, it captures once. Then `run_cuda_graph()` is bare-metal replay.

**Why both?** `infer_cuda_graph()` allocates output Vecs and copies from GPU→host
every call. `capture_cuda_graph() + run_cuda_graph()` with Direct I/O does zero
allocation — the caller manages buffers.

### run_cuda_graph() (line 907)

```cpp
void Engine::run_cuda_graph() {
    if (!mGraphCaptured) throw ...;
    checkCudaErrorCode(cudaGraphLaunch(mGraphExec, mInferenceCudaStream));
    checkCudaErrorCode(cudaStreamSynchronize(mInferenceCudaStream));
}
```

Two CUDA calls. That's the entire hot path. Compare to upstream's `infer()` which
does: HashMap build, shape parsing, setInputShape ×N, H2D copy ×N, setTensorAddress ×N,
enqueueV3, D2H copy ×N, sync. This is why graph replay is faster.

### run_cuda_graph_async() (line 914)

Same but without `cudaStreamSynchronize`. For pipelines that overlap:
```
graph_A.run_async();
graph_B.run_async();
graph_C.run_async();
sync();  // sync once after all 3
```

### invalidate_cuda_graph() (line 922)

Cleans up both single-graph state and the shape cache. Needed before re-capture
with different shapes.

---

## Lines 940-1060: Direct I/O Buffer Access (NEW)

### write_input_buffer (line 940)

```cpp
void Engine::write_input_buffer(size_t index, rust::Slice<const uint8_t> data) {
    if (index >= mInputIndices.size()) throw ...;
    const size_t metaIdx = mInputIndices[index];
    if (data.size() > mBufferSizes[metaIdx]) throw ...;

    if (mBufferIsManaged[metaIdx]) {
        std::memcpy(mBuffers[metaIdx], data.data(), data.size());
    } else if (!mPinnedHostBuffers.empty() && mPinnedHostBuffers[metaIdx]) {
        // Pinned path: memcpy to pinned staging, then async H2D
        std::memcpy(mPinnedHostBuffers[metaIdx], data.data(), data.size());
        cudaMemcpyAsync(mBuffers[metaIdx], mPinnedHostBuffers[metaIdx], ...);
    } else {
        cudaMemcpyAsync(mBuffers[metaIdx], data.data(), ...);
    }
}
```

Three paths:
1. **Managed** → `memcpy` (CPU writes directly to unified memory)
2. **Pinned** → `memcpy` to pinned staging + `cudaMemcpyAsync` (truly async H2D)
3. **Default** → `cudaMemcpyAsync` from pageable memory (secretly synchronous)

**The `rust::Slice<const uint8_t>` parameter** is a CXX zero-copy view into a
Rust `&[u8]`. No allocation, just pointer + length.

**Bounds check:** Size validation at the top. If `data.size() > bufferSize`, 
throws before touching GPU memory. This is at the system boundary (Rust → C++),
so validation is appropriate.

### read_output_buffer (line 972)

Mirror image of `write_input_buffer` but D2H:
```cpp
if (mBufferIsManaged[metaIdx]) {
    std::memcpy(dest.data(), mBuffers[metaIdx], dest.size());
} else if (pinned) {
    cudaMemcpyAsync(pinned → device, ...); sync(); memcpy(dest ← pinned);
} else {
    cudaMemcpy(dest.data(), mBuffers[metaIdx], ..., D2H);
}
```

**Note:** The default path uses synchronous `cudaMemcpy` (no Async), which
implicitly syncs the stream. This ensures output data is ready by the time the
function returns.

### get_input_buffer_size / get_output_buffer_size (line 1004)

Simple lookups into `mBufferSizes` via the index vectors. Bounds-checked.

---

## Lines 1060-1110: Device Pointer Access (D2D Chain infrastructure) (NEW)

### get_input_device_ptr / get_output_device_ptr (line 1062)

```cpp
uintptr_t Engine::get_input_device_ptr(size_t index) const {
    if (index >= mInputIndices.size()) throw ...;
    return reinterpret_cast<uintptr_t>(mBuffers[mInputIndices[index]]);
}
```

Returns the GPU pointer as an integer. This is how Rust gets a handle to the
GPU buffer for D2D wiring. The `reinterpret_cast` is safe — we're converting a
device pointer to an integer for transport across FFI, not dereferencing it.

### write_input_from_device (line 1078) — THE D2D COPY

```cpp
void Engine::write_input_from_device(size_t index, uintptr_t src_device_ptr,
                                     size_t bytes) {
    if (index >= mInputIndices.size()) throw ...;
    if (bytes > mBufferSizes[metaIdx]) throw ...;

    checkCudaErrorCode(cudaMemcpyAsync(
        mBuffers[metaIdx],
        reinterpret_cast<const void *>(src_device_ptr),
        bytes,
        cudaMemcpyDeviceToDevice,
        mInferenceCudaStream));
}
```

**This is the core of D2D.** It takes:
- `index` — which input buffer to write to
- `src_device_ptr` — GPU pointer from another engine's `get_output_device_ptr()`
- `bytes` — how many bytes to copy

And does a `cudaMemcpyDeviceToDevice` on the engine's stream. On Tegra, this
is a GPU-side cache-line transfer — no CPU involvement, no DMA engine, just
the GPU's L2 cache moving data between buffers.

**How it's used in Rust (the D2D chain pattern):**
```rust
// Write frame to model 0 from host (once)
engines[0].write_input_buffer(0, &frame_data);

// D2D: replicate model 0's inputs to models 1 and 2
for model in 1..3 {
    for j in 0..num_inputs {
        let src_ptr = engines[0].get_input_device_ptr(j);
        let size = engines[model].get_input_buffer_size(j);
        engines[model].write_input_from_device(j, src_ptr, size);
    }
}

// Run all 3 graphs
for i in 0..3 { engines[i].run_cuda_graph(); }

// Read all outputs
for i in 0..3 {
    for j in 0..num_outputs {
        engines[i].read_output_buffer(j, &mut output_bufs[i][j]);
    }
}
```

---

## Lines 1112-1148: Metadata Queries (simplified)

### get_input_dims / get_output_dims (line 1114)

**Upstream:** Iterated ALL tensors, checked `ioMode`, skipped d[0] (batch dim).

**Ours:** Uses `mInputIndices` / `mOutputIndices` to iterate only relevant
tensors. Returns ALL dims including dynamic dims as their engine values (-1).

**Behavioral change:** Upstream skipped the batch dimension (d[0]). We include
ALL dimensions. This is more correct for heterogeneous models where d[0] isn't
always batch, but it's a **breaking change** for callers expecting batch-excluded dims.

### _get_input_shape_profiles (line 1136)

```cpp
rust::Vec<InputShapeProfile> Engine::_get_input_shape_profiles() const {
    rust::Vec<InputShapeProfile> result;
    for (size_t metaIdx : mInputIndices) {
        InputShapeProfile profile;
        profile.name = metadata.name;
        profile.has_dynamic_shape = metadata.hasDynamicShape;
        profile.min_shape = /* copy from metadata.minShape */;
        profile.opt_shape = /* copy from metadata.optShape */;
        profile.max_shape = /* copy from metadata.maxShape */;
        result.push_back(std::move(profile));
    }
    return result;
}
```

Replaces upstream's `_get_batch_dims()` which returned `[min, opt, max]` as a
flat `Vec<u32>`. Now returns a structured type with per-input profiles.
