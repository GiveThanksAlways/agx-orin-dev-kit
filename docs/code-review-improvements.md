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

### P0-1: Remove or fix duplicate factory `load_engine_cuda_graph_managed()` ✅

- [x] **Fix:** Chose option (a) — removed entirely. Deleted `load_engine_cuda_graph_managed()` from `engine.cpp`, `engine.h` (friend + forward decl), `lib.rs` (FFI + `new_cuda_graph_managed()` wrapper). Also updated `benchmark_cuda_graph.rs` and `bench_baseline_comparison.rs`.
- [x] **Update benchmark:** Mode 4 in `saronic_demo_pipeline.rs` now uses `load_managed()`.
- [x] **Update docs:** Removed references from `BENCHMARK_REPORT.md` and `LIBINFER_HANDOFF.md`.

### P0-2: Use `cudaMalloc` instead of `cudaMallocAsync` for persistent buffers ✅

- [x] **Fix:** Replaced `cudaMallocAsync` with `cudaMalloc` in both input and output buffer allocation paths in `engine.cpp` `load()`. These buffers are allocated once and freed in the destructor — not stream-ordered transient allocations.
- [x] **Note:** `cudaStreamSynchronize` at end of `load()` is retained — still needed for `cudaMemset` on managed buffers.

### P0-3: `io_bytes()` benchmark helper crosses FFI boundary unnecessarily ✅

- [x] **Fix:** Rewrote `io_bytes()` in `saronic_demo_pipeline.rs` to use `get_input_buffer_size()` / `get_output_buffer_size()` instead of `get_input_dims()` / `get_output_dims()`. Cleaner, avoids unnecessary FFI allocations during setup.

### P0-4: `get_batch_dims()` allocates on every call ✅

- [x] **Fix:** Rewrote `make_inputs()` in both `saronic_demo_pipeline.rs` and `bench_regression.rs` to use `get_input_buffer_size()` instead of `get_batch_dims()` + manual dimension calculation. Removed unused `TensorDataType` and `repeat` imports.

---

## P1 — Medium Impact (worth doing for Saronic production)

These require more design work but have measurable performance impact.

### P1-1: Device-to-device chaining between pipeline models ✅

- [x] **New C++ API:** Added `write_input_from_device(index, src_device_ptr, bytes)` to `engine.h` / `engine.cpp` — copies from a raw device pointer into the engine's input buffer using `cudaMemcpyAsync(DeviceToDevice)` on the engine's inference stream.
- [x] **FFI binding:** Exposed via `lib.rs` as `fn write_input_from_device(self: Pin<&mut Engine>, index: usize, src_device_ptr: usize, bytes: usize) -> Result<()>`.
- [x] **Benchmark Mode 6 (D2D Chain):** Added to `saronic_demo_pipeline.rs` — writes frame to model 0 from host once, copies model 0's input to models 1 and 2 via device-to-device memcpy, runs all 3 graphs, reads all outputs. Eliminates 2 redundant host→device copies per frame.
- [x] **Full integration:** Mode 6 added to warmup, Part 2 pipeline latency, Part 3 sustained throughput, and summary sections.

### P1-2: Async graph replay (`run_cuda_graph_async`) ✅

- [x] **Added `run_cuda_graph_async()`:** `cudaGraphLaunch` without `cudaStreamSynchronize`. Declared in `engine.h`, implemented in `engine.cpp`, exposed via `lib.rs`.
- [x] **Added `sync_inference_stream()`:** Explicit stream sync for callers who use async mode with managed memory. Declared in `engine.h`, implemented in `engine.cpp`, exposed via `lib.rs`.
- [x] **Documented:** Async is safe with device-memory `read_output_buffer()` (ordered on same stream). For managed-memory outputs, caller must call `sync_inference_stream()` first.

### P1-3: Pipeline-level stream parallelism (multi-stream)

- [ ] **Problem:** All 3 models run sequentially on the same CUDA stream. If two models process the same input frame independently (e.g., detection and segmentation both take the raw image), they could run in parallel on separate streams.
- [ ] **Solution:** Allocate separate CUDA streams per engine. Use CUDA events for dependencies: event after frame write, wait on that event before each independent model's graph launch, then barrier-event before reading outputs.
- [ ] **Caveat:** On Orin's SM 8.7 with 2048 CUDA cores, two YOLOv8n models might not overlap well since each already saturates the SMs. Needs profiling.
- [ ] **Estimate:** Potentially +5–15% pipeline throughput IF models don't fully saturate the GPU.
- [ ] **Risk:** Higher complexity. May not help if GPU is already fully utilized.

**Where to look:**
- `engine.cpp` `mInferenceCudaStream` — currently one stream per engine, so this already works if engines are on different streams. The bottleneck is that `run_cuda_graph()` syncs before returning, serializing everything. Fix P1-2 first, then experiment with multi-stream.

### P1-4: Document `kManagedMemoryThreshold` as Tegra-specific tuning ✅

- [x] **Fix:** Enriched `kManagedMemoryThreshold = 8192` comment in `engine.h` with full provenance: empirically tuned on AGX Orin 64GB (detection 7.6 KB I/O slower, segmentation 11.8 KB I/O 1.29× faster, crossover ~8–10 KB). Notes that this is Tegra-specific (IO_COHERENCE architecture) and would need re-tuning for discrete GPUs.
- [x] **Cioffi cleanup:** Renamed all "Cioffi TCN" references to "Small TCN" in `BASELINE_COMPARISON.md` (4 occurrences). No Cioffi references remain in any source code.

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

## Implementation Status

All P0 and selected P1 items completed. Build verified (`cargo build --release --examples` — clean, zero warnings).

| Item | Status | What was done |
|------|--------|---------------|
| P0-1 | ✅ | Removed `load_engine_cuda_graph_managed` from all files (engine.cpp/h, lib.rs, 3 examples, 2 docs) |
| P0-2 | ✅ | Replaced `cudaMallocAsync` → `cudaMalloc` for persistent buffers |
| P0-3 | ✅ | Rewrote `io_bytes()` to use buffer size APIs |
| P0-4 | ✅ | Rewrote `make_inputs()` to use `get_input_buffer_size()`, removed unused imports |
| P1-1 | ✅ | Added `write_input_from_device()` C++/FFI API + Mode 6 (D2D chain) benchmark |
| P1-2 | ✅ | Added `run_cuda_graph_async()` + `sync_inference_stream()` C++/FFI API |
| P1-3 | ⏭️ | Skipped — not worth the complexity on edge compute |
| P1-4 | ✅ | Documented threshold provenance + renamed Cioffi references |

**Remaining (P2 — future):** DLA offload, INT8 quantization, mega-graph, graph cache eviction, resolution sweep.

---

## Architecture Quick Reference

### Single-model hot path (Mode 5 — Direct I/O):

```rust
let opts = Options { path: "model.engine".into(), device_index: 0 };
let mut engine = Engine::new_managed(&opts)?;
engine.pin_mut().capture_cuda_graph(1)?;

let input_size = engine.get_input_buffer_size(0)?;
let output_size = engine.get_output_buffer_size(0)?;
let input_buf = vec![0u8; input_size];
let mut output_buf = vec![0u8; output_size];

// Per-frame (zero heap allocs):
engine.pin_mut().write_input_buffer(0, &input_buf)?;
engine.pin_mut().run_cuda_graph()?;
engine.pin_mut().read_output_buffer(0, &mut output_buf)?;
```

### Multi-model pipeline hot path (Mode 6 — D2D chain):

```rust
// Write frame to first model only (host→device once)
engine0.pin_mut().write_input_buffer(0, &frame)?;

// Replicate input to other models (device-to-device, no host round-trip)
let src_ptr = engine0.get_input_device_ptr(0)?;
let size = engine0.get_input_buffer_size(0)?;
engine1.pin_mut().write_input_from_device(0, src_ptr, size)?;
engine2.pin_mut().write_input_from_device(0, src_ptr, size)?;

// Run all models
engine0.pin_mut().run_cuda_graph()?;
engine1.pin_mut().run_cuda_graph()?;
engine2.pin_mut().run_cuda_graph()?;

// Read outputs
engine0.pin_mut().read_output_buffer(0, &mut det_out)?;
engine1.pin_mut().read_output_buffer(0, &mut seg_out)?;
engine2.pin_mut().read_output_buffer(0, &mut pose_out)?;
```
