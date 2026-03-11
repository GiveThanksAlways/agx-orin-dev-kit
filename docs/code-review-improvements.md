# libinfer Code Review — Improvement Roadmap

> **Status:** Active development on our fork. All work stays local / our GitHub fork.
> Do NOT open issues or PRs on any upstream repos. No public references.

## Git Context

| Repo | Branch | Remote |
|------|--------|--------|
| `external/libinfer` | `feat/cuda-graph-replay` | `origin` → `GiveThanksAlways/libinfer.git` |
| Parent (`agx-orin-dev-kit`) | `saronic-dev` | `origin` → `GiveThanksAlways/agx-orin-dev-kit.git` |

**Key files:**

| File | Purpose |
|------|---------|
| `external/libinfer/src/engine.h` | C++ header — Engine class, TensorMetadata, all public/private methods |
| `external/libinfer/src/engine.cpp` | C++ impl — inference paths, CUDA graph, Direct I/O, buffer management |
| `external/libinfer/src/lib.rs` | Rust cxx bridge — FFI boundary, `Engine` wrapper methods, `Options`, `BatchDims` |
| `external/libinfer/examples/bench_regression.rs` | Single-model 5-mode regression benchmark |
| `external/libinfer/examples/saronic_demo_pipeline.rs` | 3-model pipeline benchmark (det → seg → pose) |
| `external/libinfer/build.rs` | cxx build script — links TensorRT, CUDA, spdlog |
| `docs/cuda-graphs-io-coherence.md` | Technical doc with benchmark results |
| `docs/LIBINFER_HANDOFF.md` | Handoff doc with API reference |

**Build:**

```bash
cd examples/libinfer && nix develop --command bash -c \
  "cd ../../external/libinfer && cargo build --release --examples"
```

**Run benchmarks:**

```bash
ONNX=examples/learned-inertial-odometry/onnx

# Single model
cargo run --release --example bench_regression -- \
  --path $ONNX/yolov8n_640_fp16.engine --iterations 4096

# Pipeline
cargo run --release --example saronic_demo_pipeline -- \
  --det  $ONNX/yolov8n_640_fp16.engine \
  --seg  $ONNX/yolov8n_seg_640_fp16.engine \
  --pose $ONNX/yolov8n_pose_640_fp16.engine \
  --iterations 2048 --sustained-secs 15
```

**Platform:** Jetson AGX Orin 64GB · NixOS · CUDA 12.6 · TensorRT 10.7 · SM 8.7

---

## Current Benchmark Results (baseline for measuring improvements)

### Single YOLOv8n 640 FP16 (4096 iters)

Compute-bound — I/O optimizations have minimal impact on a single large model.

| Mode | Median (µs) | Hz | vs Stock |
|------|-------------|-----|----------|
| Stock | 4,112 | 243 | — |
| CUDA Graph | 3,878 | 258 | **1.06×** (−234 µs) |
| Direct I/O + Graph (device mem) | 3,899 | 257 | 1.05× |
| Pinned + Graph | 4,040 | 248 | 1.02× |
| Managed + Direct I/O + Graph | 4,189 | 239 | 0.98× (+78 µs) |

**Takeaway:** For a single compute-bound model, recommend CUDA Graph alone.

### 3-Model Pipeline: det → seg → pose (2048 iters + 15s sustained)

This is where the optimizations shine — multi-model pipelines are I/O + dispatch bound.

| Mode | µs/frame | Hz | P99 | vs Stock |
|------|----------|-----|-----|----------|
| Stock | 29,281 | 34 | 30,133 | — |
| CUDA Graph | 26,934 | 37 | 27,265 | 1.09× |
| Managed (IO_COHERENCE) | 28,993 | 34 | 29,552 | 1.01× |
| Managed + Graph | 25,877 | 39 | 26,588 | 1.13× |
| **Direct I/O** (all optimizations) | **25,108** | **40** | **25,348** | **1.17×** |

**Sustained (15s):** Stock 33.9 Hz → Direct I/O **40.2 Hz** (+6 Hz)

**Additive breakdown:**

| Layer | µs saved/frame | What it eliminates |
|-------|---------------|-------------------|
| CUDA Graph dispatch | −2,347 | Per-layer kernel launch overhead across 3 models |
| IO_COHERENCE memory | −1,057 | DMA H2D/D2H — uses memcpy since CPU/GPU share LPDDR5 |
| Direct I/O buffers | −769 | HashMap lookup, Vec alloc, validation per call |
| **Total** | **−4,173** | **1.17× throughput, P99 tightened 16%** |

**Per-model breakdown:**

| Model | Stock → Direct I/O | Speedup | Why |
|-------|-------------------|---------|-----|
| Segmentation | 11,976 → 9,280 µs | **1.29×** | Largest I/O footprint |
| Pose | 9,126 → 7,865 µs | **1.16×** | Medium I/O |
| Detection | 7,639 → 7,737 µs | **0.99×** | Compute-dominated, I/O savings negligible |

---

## What's Already Solid (no changes needed)

These design decisions are correct and should be preserved:

- **Safe FFI boundary** — cxx bridge maps all C++ exceptions to `Result<>`, no `unsafe` in user-facing Rust
- **Per-buffer managed tracking** (`mBufferIsManaged[]`) — handles adaptive threshold correctly; prevents segfault on small tensors (Cioffi TCN fixed in `136fb3d`)
- **Conditional sync in `infer_cuda_graph()`** — only syncs before output reads when managed buffers exist (fixed in `507eab4`)
- **Shape caching** (`mLastInputShapes[]` + `dimsEqual()`) — avoids redundant `setInputShape` TRT API calls
- **One-time `bindTensorAddresses()`** — called once in `load()`, no per-frame rebinding
- **`DirectBufs` in Rust** — zero-alloc hot path, pre-allocated `Vec<u8>` reused every frame
- **`IO_COHERENCE` adaptive threshold** (`kManagedMemoryThreshold = 8192`) — small tensors fall back to device memory

---

## P0 — Must Do (low-hanging fruit)

These are straightforward fixes that improve correctness, API clarity, or remove unnecessary overhead.

### P0-1: Remove or fix duplicate factory `load_engine_cuda_graph_managed()`

- [ ] **Fix:** `load_engine_cuda_graph_managed()` in `engine.cpp` (lines 100–104) is literally identical to `load_engine_managed()` — it doesn't capture a graph. Either:
  - **(a) Remove it entirely** — delete from `engine.cpp`, `engine.h`, `lib.rs` (the factory, the friend declaration, the Rust wrapper `new_cuda_graph_managed()`), and update `saronic_demo_pipeline.rs` Mode 4 to use `load_managed()` + manual `capture_cuda_graph()`. This is the cleaner option.
  - **(b) Make it actually capture a graph** — call `capture_cuda_graph(optBatch)` inside the factory after `load()`. But this requires knowing the batch size at construction time which may not always be desirable.
- [ ] **Update benchmark:** Mode 4 in `saronic_demo_pipeline.rs` uses `load_graph_managed()` — update to match whichever approach above.
- [ ] **Update `lib.rs` docs** on `new_cuda_graph_managed()` if kept.

**Where to look:**
- `engine.cpp` lines 100–104 (`load_engine_cuda_graph_managed`)
- `engine.h` line 143 (friend declaration)
- `lib.rs` line 157 (`load_engine_cuda_graph_managed` FFI), line 265 (`new_cuda_graph_managed` wrapper)
- `saronic_demo_pipeline.rs` line 155 (`load_graph_managed` helper), line 269 (Mode 4 usage)

### P0-2: Use `cudaMalloc` instead of `cudaMallocAsync` for persistent buffers

- [ ] **Fix:** In `engine.cpp` `load()` function, input and output buffer allocation uses `cudaMallocAsync` (lines ~371, ~398). These buffers are allocated once during engine construction and freed only in the destructor — they are not stream-ordered transient allocations. `cudaMalloc` is more appropriate and avoids CUDA memory pool metadata overhead.
- [ ] **Change:** Replace `cudaMallocAsync(&mBuffers[i], inputBufferBytes, mInferenceCudaStream)` with `cudaMalloc(&mBuffers[i], inputBufferBytes)` in both the input and output allocation paths.
- [ ] **Note:** The `cudaStreamSynchronize(mInferenceCudaStream)` near the end of `load()` was needed to wait for `cudaMallocAsync` — verify it's still needed for other reasons (it may still be needed for `cudaMemset` on managed buffers) or can be removed.

**Where to look:**
- `engine.cpp` line ~371 (input alloc, non-managed path)
- `engine.cpp` line ~398 (output alloc, non-managed path)
- `engine.cpp` line ~416 (`cudaStreamSynchronize` after alloc)

### P0-3: `io_bytes()` benchmark helper crosses FFI boundary unnecessarily

- [ ] **Fix:** `io_bytes()` in `saronic_demo_pipeline.rs` calls `get_input_dims()` + `get_output_dims()` which cross the FFI boundary and allocate `rust::Vec<TensorInfo>`. The Direct I/O API already has `get_input_buffer_size()` / `get_output_buffer_size()` which return the pre-computed sizes directly.
- [ ] **Change:** Rewrite `io_bytes()` to use:
  ```rust
  fn io_bytes(engine: &UniquePtr<Engine>) -> usize {
      let mut total = 0;
      for i in 0..engine.get_num_inputs() {
          total += engine.get_input_buffer_size(i).unwrap();
      }
      for i in 0..engine.get_num_outputs() {
          total += engine.get_output_buffer_size(i).unwrap();
      }
      total
  }
  ```
- [ ] **Impact:** Not hot-path, but cleaner and avoids unnecessary FFI allocations during setup.

**Where to look:**
- `saronic_demo_pipeline.rs` `io_bytes()` function (~line 175)

### P0-4: `get_batch_dims()` allocates on every call

- [ ] **Fix:** `get_batch_dims()` in `lib.rs` calls `_get_input_shape_profiles()` which crosses FFI and allocates a `Vec<InputShapeProfile>`. It's called in `make_inputs()` and `DirectBufs` setup — not hot-path, but wasteful. Consider caching batch dims in the benchmark helpers (call once, store the result).
- [ ] **Impact:** Minor — just unnecessary allocations during setup. Low priority within P0.

---

## P1 — Medium Impact (worth doing for Saronic production)

These require more design work but have measurable performance impact.

### P1-1: Device-to-device chaining between pipeline models (BIGGEST REMAINING WIN)

**This is likely the single most impactful optimization left.**

- [ ] **Problem:** The current 3-model pipeline does `write→graph→read` per model. Outputs go GPU→host then host→GPU for the next model. For managed memory this is `memcpy` through CPU cache, but for a real pipeline processing the same image, the intermediate tensors never need to leave the GPU.
- [ ] **Solution:** Use `get_output_device_ptr()` from model N and `get_input_device_ptr()` from model N+1 to do a device-to-device `cudaMemcpyAsync(dev→dev)` between models. This eliminates 4 host round-trips per frame (2 intermediate transfers × 2 directions).
- [ ] **API already exists:** `get_input_device_ptr()` and `get_output_device_ptr()` are already implemented in `engine.cpp` and exposed through `lib.rs`.
- [ ] **Estimate:** −2,000+ µs per frame (eliminates 4 host memcpys of intermediate tensors).
- [ ] **Caveat:** Only works when model N's output shape matches model N+1's input shape. In the current benchmark all models take the same 640×640 image so this would be a "same input, different heads" pattern. In production, Saronic would need to validate tensor compatibility.
- [ ] **Implementation sketch:**
  ```rust
  // Instead of per-model run_frame(), chain on device:
  bufs5[0].write_inputs(&mut m5[0]);  // host→device: frame data
  m5[0].pin_mut().run_cuda_graph();
  
  // Device-to-device: model0 output → model1 input (no host round-trip)
  // Need a new API: chain_output_to_input(src_engine, src_output_idx, dst_engine, dst_input_idx)
  
  m5[1].pin_mut().run_cuda_graph();
  // ... chain model1 → model2 ...
  m5[2].pin_mut().run_cuda_graph();
  
  bufs5[2].read_outputs(&mut m5[2]);  // device→host: final results only
  ```
- [ ] **New C++ API needed:** A helper that does `cudaMemcpyAsync(devptr_dst, devptr_src, size, cudaMemcpyDeviceToDevice, stream)` — or expose it at the Rust level using the existing `get_*_device_ptr()` methods.

**Where to look:**
- `engine.cpp` lines ~1034–1052 (`get_input_device_ptr`, `get_output_device_ptr`)
- `lib.rs` lines ~221–228 (FFI declarations for device ptr access)
- `saronic_demo_pipeline.rs` `DirectBufs::run_frame()` — this is what changes

### P1-2: Async graph replay (`run_cuda_graph_async`)

- [ ] **Problem:** `run_cuda_graph()` in `engine.cpp` (line ~919) always calls `cudaStreamSynchronize` after `cudaGraphLaunch`. For the Direct I/O path where the caller then calls `read_output_buffer()` (which also syncs for device memory), this is a double-sync.
- [ ] **Solution:** Add `run_cuda_graph_async()` that does only `cudaGraphLaunch` without the sync. The caller takes responsibility for synchronization (via `read_output_buffer()` which already handles it, or via explicit `cudaStreamSynchronize`).
- [ ] **For managed memory:** The sync in `run_cuda_graph()` IS needed before `read_output_buffer()` does `memcpy`. So `run_cuda_graph_async()` should only be used when the caller will explicitly sync later.
- [ ] **Estimate:** −50–100 µs per frame (one less `cudaStreamSynchronize` per model × 3 models).
- [ ] **NOTE:** For managed-memory Direct I/O, the sync IS needed before host-side memcpy in `read_output_buffer()`. If we add async, we need to either: (a) add a sync inside `read_output_buffer()` for managed buffers, or (b) document that async is only safe with device memory. Option (a) is safer.

**Where to look:**
- `engine.cpp` `run_cuda_graph()` (~line 915)
- `engine.h` — add `void run_cuda_graph_async();` declaration
- `lib.rs` — add FFI binding

### P1-3: Pipeline-level stream parallelism (multi-stream)

- [ ] **Problem:** All 3 models run sequentially on the same CUDA stream. If two models process the same input frame independently (e.g., detection and segmentation both take the raw image), they could run in parallel on separate streams.
- [ ] **Solution:** Allocate separate CUDA streams per engine. Use CUDA events for dependencies: event after frame write, wait on that event before each independent model's graph launch, then barrier-event before reading outputs.
- [ ] **Caveat:** On Orin's SM 8.7 with 2048 CUDA cores, two YOLOv8n models might not overlap well since each already saturates the SMs. Needs profiling.
- [ ] **Estimate:** Potentially +5–15% pipeline throughput IF models don't fully saturate the GPU.
- [ ] **Risk:** Higher complexity. May not help if GPU is already fully utilized.

**Where to look:**
- `engine.cpp` `mInferenceCudaStream` — currently one stream per engine, so this already works if engines are on different streams. The bottleneck is that `run_cuda_graph()` syncs before returning, serializing everything. Fix P1-2 first, then experiment with multi-stream.

### P1-4: Document `kManagedMemoryThreshold` as Tegra-specific tuning

- [ ] **Fix:** `kManagedMemoryThreshold = 8192` in `engine.h` (line ~230) is a Tegra-specific tuning constant. On discrete GPUs, managed memory has completely different perf characteristics (page migration vs. IO_COHERENCE). Add a comment noting this is tuned for Orin/Tegra where managed = IO_COHERENCE (no page migration).
- [ ] **Optional:** Make it a runtime-configurable option in `Options` struct for easier experimentation.

---

## P2 — Future / Architectural (longer-term roadmap)

These are larger efforts with significant potential payoff but require more validation.

### P2-1: DLA offload for detection model

- [ ] **Idea:** The AGX Orin has 2 DLA (Deep Learning Accelerator) cores. Detection shows 0.99× speedup from our optimizations (compute-dominated, ~7.6ms). Offloading it to a DLA would free GPU SM cycles for segmentation + pose which benefit more from GPU.
- [ ] **Estimate:** Could push pipeline to >45 Hz by parallelizing detection (DLA) with seg+pose (GPU).
- [ ] **Requires:** TRT engine built with `--useDLACore=0` flag. Some layers may fall back to GPU — need to profile which ops are DLA-compatible.
- [ ] **Risk:** DLA has limited op support. YOLOv8 might have incompatible layers.

### P2-2: INT8 quantization for segmentation model

- [ ] **Idea:** Segmentation has the biggest compute time (~9.3ms in the pipeline). INT8 quantization would roughly halve compute time AND halve I/O buffer sizes, amplifying both our CUDA Graph and IO_COHERENCE savings.
- [ ] **Requires:** Calibration dataset for INT8 quantization. Build engine with `--int8 --calib=<dataset>`.
- [ ] **Risk:** Accuracy degradation on segmentation masks — needs quality validation.

### P2-3: Mega-graph (single CUDA graph for entire pipeline)

- [ ] **Idea:** Instead of 3 separate `cudaGraphLaunch` calls (one per model), capture a single CUDA graph containing all 3 models' enqueueV3 calls. This eliminates 2 of the 3 graph launch + sync overheads.
- [ ] **Estimate:** −200–400 µs per frame.
- [ ] **Requires:** All 3 models on the same stream (already the case), capture the full det→seg→pose sequence as one graph.
- [ ] **Caveat:** Dynamic shapes between models become harder. The mega-graph is shape-locked at capture time. Only viable for fixed-resolution pipelines.

### P2-4: Fix `mGraphCache` eviction policy

- [ ] **Bug:** `mGraphCache` in `engine.cpp` (line ~649) evicts with `mGraphCache.erase(mGraphCache.begin())`, but `unordered_map::begin()` is arbitrary order, NOT FIFO. Under cache pressure, this could evict the most frequently used shape.
- [ ] **Fix:** Use `std::map` with an insertion-order counter, or a proper LRU (e.g., list + unordered_map). Alternatively, since `kMaxCachedGraphs = 8` and most pipelines use 1–2 shapes, this is unlikely to trigger in practice.
- [ ] **Impact:** None for fixed-batch pipelines (current Saronic use case). Only matters if dynamic batching is used.

### P2-5: Resolution sweep benchmark

- [ ] **Idea:** Run the pipeline benchmark at 320, 480, 640, and 960 resolution to characterize the compute-vs-I/O crossover point. This data would show customers exactly when our optimizations start paying off.
- [ ] **Requires:** YOLOv8n engines built at each resolution. Could use `trtexec` to convert existing ONNX exports.

---

## Priority-Sorted Implementation Order

For the AI agent executing this work, recommended order:

1. **P0-1** — Remove/fix duplicate factory (trivial, improves API correctness)
2. **P0-2** — `cudaMalloc` over `cudaMallocAsync` (trivial, correct semantics)
3. **P0-3** — Fix `io_bytes()` helper (trivial, cleaner benchmark code)
4. **P0-4** — Cache `get_batch_dims()` calls (trivial)
5. **P1-1** — Device-to-device chaining (**biggest win**, needs new API)
6. **P1-2** — Async graph replay (small win, enables P1-3)
7. **P1-4** — Document threshold constant (trivial)
8. **P1-3** — Multi-stream parallelism (experimental, profile first)
9. Re-run benchmarks after P0 + P1 changes to measure cumulative improvement

**After each change:** rebuild with `cargo build --release --examples`, run both benchmarks, record results.

---

## Architecture Quick Reference

The hot path for Mode 5 (Direct I/O) — what production code should look like:

```rust
// Setup (once):
let opts = Options { path: "model.engine".into(), device_index: 0 };
let mut engine = Engine::new_managed(&opts)?;
engine.pin_mut().capture_cuda_graph(1)?;

// Pre-allocate buffers (once):
let input_size = engine.get_input_buffer_size(0)?;
let output_size = engine.get_output_buffer_size(0)?;
let input_buf = vec![0u8; input_size];
let mut output_buf = vec![0u8; output_size];

// Per-frame hot path (zero heap allocs):
engine.pin_mut().write_input_buffer(0, &input_buf)?;   // memcpy (managed)
engine.pin_mut().run_cuda_graph()?;                     // cudaGraphLaunch + sync
engine.pin_mut().read_output_buffer(0, &mut output_buf)?; // memcpy (managed)
```

**Why it's fast on Tegra:**
- `write_input_buffer` → `std::memcpy` (IO_COHERENCE, no DMA through SMMU)
- `run_cuda_graph` → `cudaGraphLaunch` (single GPU command, not per-layer dispatch)
- `read_output_buffer` → `std::memcpy` (IO_COHERENCE, no DMA)
- No `Vec` allocation, no `HashMap` lookup, no shape validation per frame
