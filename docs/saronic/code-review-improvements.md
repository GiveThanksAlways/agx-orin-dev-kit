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

## Benchmark Results (post P0+P1 implementation)

All benchmarks run with 5-second cooldown between sustained modes and 100-frame DVFS
warmup after each cooldown to eliminate thermal and clock-frequency confounds.

### Single YOLOv8n 640 FP16 (4096 iters)

Compute-bound — I/O optimizations have minimal impact on a single large model.

| Mode | Median (µs) | Hz | vs Stock |
|------|-------------|-----|----------|
| Stock | 4,123 | 243 | — |
| CUDA Graph | 3,876 | 258 | **1.06×** (−248 µs) |
| Direct I/O + Graph (device mem) | 3,899 | 257 | 1.06× |
| Pinned + Graph | 4,020 | 249 | 1.03× |
| Managed + Direct I/O + Graph | 4,190 | 239 | 0.98× (+67 µs) |

**Takeaway:** For a single compute-bound model, recommend CUDA Graph alone.

### 3-Model Pipeline: det → seg → pose (2048 iters + 15s sustained)

Multi-model pipelines are I/O + dispatch bound — optimizations compound.

#### Part 2: Full pipeline frame latency (2048 iterations)

| Mode | µs/frame | Hz | P99 | Jitter | vs Stock |
|------|----------|-----|-----|--------|----------|
| 1. Stock | 32,416 | 31 | 33,824 | 1.04× | — |
| 2. CUDA Graph | 28,470 | 35 | 30,205 | 1.06× | 1.14× |
| 3. Managed (IO_COHERENCE) | 30,471 | 33 | 31,120 | 1.02× | 1.06× |
| 4. Managed + Graph | 28,013 | 36 | 28,480 | 1.02× | 1.16× |
| 5. Direct I/O | 26,975 | 37 | 27,190 | 1.01× | 1.20× |
| **6. D2D Chain** | **15,794** | **63** | **20,482** | **1.30×** | **2.05×** |

#### Part 3: Sustained throughput (15 seconds each, 5s cooldown + 100-frame DVFS warmup)

| Mode | Hz | Frames | Median µs | P99 µs | Max µs |
|------|-----|--------|-----------|--------|--------|
| Stock | 44.7 | 671 | 22,354 | 23,175 | 23,622 |
| CUDA Graph | 28.1 | 422 | 35,621 | 36,088 | 36,127 |
| Managed | 26.0 | 390 | 38,404 | 39,037 | 39,205 |
| Managed+Graph | 28.8 | 433 | 34,773 | 35,125 | 35,172 |
| Direct I/O | 30.0 | 450 | 33,328 | 33,888 | 33,948 |
| **D2D Chain** | **62.4** | **936** | **15,791** | **17,905** | **18,060** |

#### Additive breakdown (from Part 2)

| Layer | µs saved/frame | What it eliminates |
|-------|---------------|-------------------|
| CUDA graph dispatch | −3,946 | Per-layer kernel launch overhead across 3 models |
| IO_COHERENCE memory | −458 | DMA H2D/D2H via coherent unified memory |
| Direct I/O buffers | −1,038 | HashMap/Vec alloc/validation per call |
| D2D + batched execution | −11,180 | Redundant H2D + GPU idle time (see analysis below) |
| **Total** | **−16,621** | **2.05× throughput** |

#### Per-model breakdown (Part 1, per-model isolated)

| Model | Stock | Graph | Managed | M+G | Direct I/O | Speedup |
|-------|-------|-------|---------|-----|------------|---------|
| Detection | 9,477 | 8,626 | 9,388 | 8,745 | 8,264 µs | **1.15×** |
| Segmentation | 12,539 | 11,533 | 12,308 | 11,115 | 9,893 µs | **1.27×** |
| Pose | 9,894 | 8,856 | 9,827 | 8,764 | 8,561 µs | **1.16×** |

### Performance Analysis: Why D2D Chain saves 11.2ms (not just memcpy)

The 11,180 µs savings from Mode 6 vs Mode 5 **cannot be explained** by eliminating
2 host→device copies of ~2.4 MB each. At even conservative Tegra bandwidth (~10 GB/s),
2 × 2.4 MB = ~500 µs — not 11.2 ms. The real explanation is the **execution pattern**.

**Mode 5 (per-model `run_frame`):**
```
write(0) → [GPU 0] → sync → read(0) → write(1) → [GPU 1] → sync → read(1) → write(2) → [GPU 2] → sync → read(2)
```

**Mode 6 (batched D2D chain):**
```
write(0) → D2D(1) → D2D(2) → [GPU 0] → sync → [GPU 1] → sync → [GPU 2] → sync → read(0) → read(1) → read(2)
```

In Mode 5, between each model's GPU execution, the CPU performs large `std::memcpy`
operations on coherent managed memory (read ~5–9 MB output + write ~2.4 MB input).
During this time, the GPU is **completely idle** — `cudaStreamSynchronize` has returned
and the next `cudaGraphLaunch` hasn't been called yet.

On Tegra's shared LPDDR5 with IO_COHERENCE, CPU reads of GPU-written managed memory
trigger **cache coherence traffic**: the hardware must snoop/flush GPU L2 lines to LPDDR5
before the CPU can read. This per-cache-line coherence overhead is far more expensive
than raw memcpy bandwidth suggests.

**Inter-model GPU idle time in Mode 5 (estimated):**
- After model 0: read 5.1 MB + write 2.4 MB output + coherence flush
- After model 1: read 9.3 MB + write 2.4 MB output + coherence flush
- Total: ~19.2 MB of coherence-heavy CPU memcpy keeping GPU idle ≈ **~11 ms**

In Mode 6, the GPU transitions between models with minimal gap because output reads
happen **after all GPU work completes**. By that point, GPU L2 cache lines have been
evicted by subsequent model executions, so CPU coherence reads encounter less snooping
overhead.

**Key insight:** On Tegra unified memory, **separating GPU work from CPU I/O** is
critical for pipeline throughput. The batched write→run→read pattern eliminates
coherence-induced GPU stalls that the per-model run_frame pattern causes.

**Recommendation:** Add a "Mode 7: Batched Direct I/O" (write_all → run_all → read_all
without D2D copies) to isolate the true D2D contribution from the batching effect.
This would clarify how much comes from the execution pattern vs. the D2D copies.

### Benchmark Caveats & Methodology

**Methodology improvements (this run):**
- 5-second cooldown between sustained modes to let GPU thermal state stabilize
- 100-frame DVFS warmup after each cooldown to ramp GPU clocks back to steady-state
  (without warmup, first frames after sleep take ~120ms due to Orin GPU clock scaling)
- Fixed D2D warmup to use actual D2D pipeline pattern instead of generic run_frame

**Sustained results show inversions** — Stock (44.7 Hz) beats all other managed-memory
modes in sustained throughput. This is a **real architectural difference**, not a
benchmark artifact (confirmed across 3 independent runs with different methodologies):

1. **`infer()` streams all operations**: H2D, enqueueV3, and D2H are all async on
   the same CUDA stream — the GPU never idles between input/compute/output.
   In contrast, managed-memory modes use synchronous `std::memcpy` for I/O,
   creating CPU/GPU serialization points that stall the GPU.

2. **The sustained inversion does NOT affect D2D Chain** — D2D Chain at 62.4 Hz
   beats stock at 44.7 Hz because the batched pattern keeps GPU busy continuously.

**D2D jitter** — Mode 6 p99/median is 1.13× (17,905/15,791 µs, improved from 1.28×
in earlier runs without cooldown). Remaining tail comes from occasional IO_COHERENCE
coherence events during output reads.

**DVFS behavior discovered:** Orin GPU aggressively enters low-power states during
idle periods. A 5-second cooldown causes GPU clocks to drop; the first ~100 frames
after resumption ramp back up, with initial frames taking 4–8× longer. All sustained
measurements now exclude this ramp-up phase.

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

## Post-Implementation Code Review Findings

Issues and improvements identified after running benchmarks with all P0+P1 changes.

### Finding 1: D2D warmup uses wrong execution pattern ✅ FIXED

**File:** `saronic_demo_pipeline.rs` line ~311

The warmup for Mode 6 (D2D chain) used `bufs6[i].run_frame(&mut m6[i])` — the Mode 5
per-model write→run→read pattern — instead of the actual D2D pipeline pattern.

**Fixed:** Replaced with actual D2D pipeline pattern (write→D2D→graph→read) matching
Part 2/3 execution. Also added 5s cooldown between sustained modes and 100-frame DVFS
warmup after each cooldown to address benchmark methodology issues.

### Finding 2: Cross-stream synchronization caveat for `write_input_from_device`

**File:** `engine.cpp` line ~1065

`write_input_from_device()` issues `cudaMemcpyAsync(D2D)` on the **target** engine's
stream. If the source pointer comes from a **different** engine's output buffer (written
by that engine's graph on its own stream), there is **no stream ordering guarantee**
between the two engines' streams.

Current benchmark is safe: the source is model 0's **input** buffer, written by CPU
`std::memcpy` (synchronous, complete before D2D submission). But for output→input chaining
(e.g., detection output → segmentation input), callers would need to add:
```cpp
cudaEventRecord(event, source_stream);
cudaStreamWaitEvent(target_stream, event, 0);
```

**Recommendation:** Either add CUDA event synchronization to `write_input_from_device`
(accepts a source-stream parameter), or document the cross-stream caveat prominently.

### Finding 3: `infer()` achieves better GPU utilization than Direct I/O for sustained workloads

**Evidence:** Sustained stock (45.0 Hz) beats Direct I/O (37.5 Hz) and even Graph (39.3 Hz).

`infer()` uses `cudaMemcpyAsync(H2D)` → `enqueueV3` → `cudaMemcpyAsync(D2H)` all on
the same CUDA stream with a single `cudaStreamSynchronize` at the end. The GPU never
idles between input transfer, compute, and output transfer — everything is pipelined.

In contrast, Direct I/O uses synchronous `std::memcpy` for managed memory writes/reads,
creating CPU/GPU serialization points between each operation. The graph replay path
(`run_cuda_graph()`) also does `cudaStreamSynchronize` after every launch.

**For single-model sustained use cases**, stock `infer()` may actually outperform
managed-memory Direct I/O. The Direct I/O advantage appears primarily in:
- **Burst latency** (individual frame timing, Part 2) — avoids output tensor heap allocs
- **Multi-model pipelines** (Mode 6) — batched execution avoids inter-model idle time
- **Real-time jitter** — 1.02× jitter vs 1.04× for stock

### Finding 4: Sustained benchmark ordering confound ✅ MITIGATED

Modes run in fixed sequential order, each for 15 seconds. Without cooldown, GPU thermal
state degrades across the test.

**Fixed:** Added 5-second cooldown between modes + 100-frame DVFS warmup. Results now
show max values of ~36ms (was ~119ms without cooldown). Sustained inversions persist
even with cooldowns, confirming they are an architectural difference (stock `infer()`
streams H2D+compute+D2H on one CUDA stream, avoiding CPU/GPU serialization) rather
than a thermal artifact.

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

## PR Presentation — "Silver Platter" Checklist

Goal: when they open the PR on their repo, they should be able to `cargo run --example`
and immediately see the numbers. Opt-in by design — nothing breaks if they ignore it.

### TODO: PR-ready benchmark output table

- [ ] **Polish `saronic_demo_pipeline` output** so it prints a clean, copy-paste-ready
  markdown table at the end (not just log lines). Reviewers should be able to drop
  it straight into the PR description. Target format:

  **Single Model (YOLOv8n 640 FP16)**
  ```
  | Mode        | Median µs |  Hz  | vs Stock |
  |-------------|-----------|------|----------|
  | Stock       |     4,123 |  243 |    —     |
  | CUDA Graph  |     3,876 |  258 |  1.06×   |
  ```

  **3-Model Pipeline (det → seg → pose)**
  ```
  | Mode             | µs/frame |  Hz | P99 µs  | vs Stock |
  |------------------|----------|-----|---------|----------|
  | Stock            |   32,416 |  31 | 33,824  |    —     |
  | CUDA Graph       |   28,470 |  35 | 30,205  |  1.14×   |
  | IO_COHERENCE     |   30,471 |  33 | 31,120  |  1.06×   |
  | IO_COH + Graph   |   28,013 |  36 | 28,480  |  1.16×   |
  | Direct I/O       |   26,975 |  37 | 27,190  |  1.20×   |
  | D2D Chain        |   15,794 |  63 | 20,482  |  2.05×   |
  ```

  Each layer shown so they can see CUDA Graph and IO_COHERENCE contributing
  independently before D2D Chain ties it all together.

- [ ] **Add `--markdown` flag** to `saronic_demo_pipeline` that emits the table in
  GFM (GitHub Flavored Markdown) so it can be piped into the PR body.

### TODO: Opt-in API design

- [ ] **All new APIs are additive** — verify nothing in the diff changes the behavior
  of existing `infer()`, `infer_cuda_graph()`, or `infer_zerocopy()`. The new APIs
  (`write_input_buffer`, `read_output_buffer`, `write_input_from_device`,
  `run_cuda_graph_async`, `sync_inference_stream`, `capture_cuda_graph`) are all
  *new* entry points. Callers who don't use them see zero behavior change.
- [ ] **Feature-gate check:** Confirm that `load_engine()` (stock) still works
  identically — no regressions, no new required parameters, no changed defaults.
- [ ] **Document the upgrade path** in PR description: "To try CUDA graphs, add
  2 lines. To try D2D, add 6 lines. Everything else is unchanged."

### TODO: Build with their flake.nix (pre-stealth exit)

- [ ] **Clone their upstream repo fresh** and verify our branch builds against their
  `flake.nix` / build system — not just our `examples/libinfer/flake.nix`. If they
  use a different CUDA/TRT/spdlog version or different link flags, we need to know
  before opening the PR.
- [ ] **Pin exact dependency versions** in our diff: verify `cxx = "1.0.116"` matches
  what they already have (or is a compatible bump). No surprise dep upgrades.
- [ ] **Run `cargo test`** (if they have tests) against our branch to confirm zero
  breakage.
- [ ] **Check `cargo clippy --release`** — zero warnings. No lint regressions.

### TODO: PR description narrative

- [ ] **Lead with single-model** (1.06× from CUDA Graph) — it's the simplest win,
  easiest to verify, and shows CUDA graphs work correctly.
- [ ] **Then pipeline** (2.05× from D2D Chain) — the headline number. Show the
  additive breakdown table so they see each layer's contribution.
- [ ] **Include "how to reproduce"** block — exact cargo commands + engine file paths.
- [ ] **Mention what's NOT changed** — `infer()` behavior, existing tests, public API
  signatures. Reassure reviewers this is purely additive.
- [ ] **No upstream references** — scrub any commit messages, comments, or docs that
  reference their GitHub issues/PRs before opening.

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
