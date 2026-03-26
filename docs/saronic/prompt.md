# Prompt: Saronic Perception Stack Benchmark — libinfer with SOTA Models on Jetson AGX Orin

## What You're Working With

You're benchmarking Saronic Technologies' `libinfer` inference library on a **Jetson AGX Orin 64GB** running NixOS (jetpack-nixos). We've already implemented and validated these optimizations:

- **CUDA graph capture** + shape-keyed replay cache (up to 8 entries)
- **Device-to-device (D2D) input sharing** across multi-model pipelines
- **Direct I/O** (zero-alloc hot path via `write_input_buffer()` / `read_output_buffer()`)
- **Async multi-stream execution** (`run_cuda_graph_async()` + per-model CUDA streams)
- **IO_COHERENCE** leveraging Orin's unified memory SMMU

### Critical Understanding: Which Optimizations Matter When

Our prior YOLOv8n benchmark proved this conclusively — **understand it before you benchmark anything**:

**Single model running alone → only CUDA graphs matter.** Once you eliminate kernel launch overhead via graph replay, you're compute-bound. D2D doesn't help (no second model to share with). Direct I/O saves ~50-100µs of allocation overhead per call, which is noise against 3-4ms of GPU compute. IO_COHERENCE is a unified-memory optimization that helps with H2D coherence stalls but again, single model = one H2D copy = minimal savings.

**Multi-model pipeline sharing the same input frame → D2D is the biggest win.** The prior benchmark showed D2D saved 1,341µs out of 2,477µs total savings (54% of all optimization gains). This is because without D2D, the same 2.34MB input tensor gets copied from CPU→GPU three times. D2D copies it once, then shares the GPU pointer. The async multi-stream execution on top lets the GPU scheduler overlap independent models.

**Bottom line:** The interesting benchmark is always the multi-model pipeline. Single-model numbers establish the compute floor and verify compatibility, but the optimization story lives in the pipeline.

---

## What Saronic Actually Runs

Saronic builds autonomous surface vessels (ASVs) for the US Navy. Their perception stack runs on NVIDIA hardware (Orin-class) onboard the vessels. Based on public information about their autonomy stack, the perception pipeline needs to handle:

1. **Object Detection** — Identify vessels, buoys, obstacles, shoreline features, people in water
2. **Instance Segmentation** — Precise boundaries for collision avoidance (especially water/sky/obstacle separation, which is critical in maritime — wave reflections, glare, fog create constant false positives)
3. **Pose Estimation** — Less relevant for maritime than for humanoid robotics, but useful for crew/diver detection scenarios
4. **Depth Estimation** — Monocular or stereo depth for ranging when radar/LiDAR have blind spots at close range
5. **Classification** — Ship type classification (cargo, fishing, military, small craft) for threat assessment
6. **Tracking** — Multi-object tracking across frames for trajectory prediction and COLREGS compliance

We don't have cameras or real sensor data on the dev kit. But we can simulate the ML workload realistically by running the **actual TensorRT engines** that would execute in the perception loop, with synthetic input tensors. The GPU doesn't know the difference between a real camera frame and zeros — the compute, memory, and scheduling behavior is identical.

### The Benchmark Pipeline: What We're Simulating

A realistic Saronic perception frame looks like this:

```
Camera Frame (640×640 or 1280×1280 FP16)
    │
    ├──→ Object Detection     (YOLO26n/s det)    — "what's there"
    ├──→ Instance Segmentation (YOLO26n/s seg)    — "exact boundaries"
    ├──→ Depth Estimation      (Depth Anything v2) — "how far away"
    └──→ [optional] Classification / Pose
              │
              ▼
         Tracker + Fusion (CPU-side, not benchmarked here)
```

All four models consume the **same input frame**. This is exactly where D2D shines — one H2D copy, then D2D pointer sharing to all engines. And this is exactly the pipeline shape we need to benchmark.

---

## Repos

- **libinfer**: https://github.com/saronic-technologies/libinfer
- **ultralytics**: https://github.com/ultralytics/ultralytics (YOLO11, YOLO26 model export)
- **libdebayer**: https://github.com/saronic-technologies/libdebayer (Saronic's CUDA debayer — optional, for simulating camera→GPU path)

---

## Phase 1: Model Selection and Export

### Why YOLO26, Not Just YOLO11

YOLO26 (released Jan 14, 2026) is the latest Ultralytics model and is specifically interesting for libinfer because:

1. **NMS-free end-to-end inference** — The TensorRT graph has NO dynamic NMS ops. This means CUDA graph capture should be cleaner and more reliable (NMS dynamic shapes were a pain point in older YOLO versions).
2. **DFL removal** — Simpler box regression = leaner ONNX→TensorRT graph = potentially faster kernel fusion.
3. **Edge-optimized** — 43% faster CPU inference than YOLO11; TensorRT gains should also be significant.
4. YOLO26 still exports separate models per task (det, seg, pose are different weights/heads). It did NOT merge everything into one model.

### Models to Export

**Core pipeline models (all 640×640 FP16, batch 1):**

```bash
pip install ultralytics

# YOLO26 — primary benchmark targets
yolo export model=yolo26n.pt       format=onnx imgsz=640 simplify=True  # det nano
yolo export model=yolo26n-seg.pt   format=onnx imgsz=640 simplify=True  # seg nano
yolo export model=yolo26s.pt       format=onnx imgsz=640 simplify=True  # det small
yolo export model=yolo26s-seg.pt   format=onnx imgsz=640 simplify=True  # seg small
yolo export model=yolo26m.pt       format=onnx imgsz=640 simplify=True  # det medium

# YOLO11 — comparison to show generational improvement
yolo export model=yolo11n.pt       format=onnx imgsz=640 simplify=True  # det nano
yolo export model=yolo11n-seg.pt   format=onnx imgsz=640 simplify=True  # seg nano
yolo export model=yolo11s.pt       format=onnx imgsz=640 simplify=True  # det small
```

**Depth estimation model** (this is key — perception stacks need depth):

Depth Anything V2 is the current SOTA monocular depth model that exports cleanly to TensorRT. Export the small variant:

```bash
# Option A: Use Ultralytics wrapper if available
# Option B: Export from HuggingFace / official repo
#   https://github.com/DepthAnything/Depth-Anything-V2
# Export to ONNX, then build TensorRT engine

# The key is that the input tensor is the same shape as YOLO (3×H×W)
# so D2D input sharing works across YOLO + depth models
```

If Depth Anything V2 has a different input resolution or preprocessing than YOLO, that's fine — document it. The D2D optimization still applies as long as multiple models share any input tensor. If they truly need different inputs, then D2D won't help for that pair, and that's an important finding.

### TensorRT Engine Build

Build on the Orin itself (engines are hardware-specific):

```bash
trtexec --onnx=yolo26n.onnx \
        --saveEngine=yolo26n_640_fp16.engine \
        --fp16 \
        --workspace=4096 \
        --minShapes=images:1x3x640x640 \
        --optShapes=images:1x3x640x640 \
        --maxShapes=images:1x3x640x640 \
        --verbose
```

Repeat for every model. If YOLO26's NMS-free export causes any trtexec issues, document them — that's a finding.

### Verify Output Shapes

YOLO26 has different output tensor structure than YOLOv8 due to NMS-free design:

```
YOLOv8n det:     input [1,3,640,640] → output [1,84,8400]
YOLO11n det:     input [1,3,640,640] → output [1,84,8400] (same as v8)
YOLO26n det:     input [1,3,640,640] → output ??? (may be [1,300,6] end2end)

Segmentation adds a proto tensor:
  YOLOv8n-seg:   [1,116,8400] + [1,32,160,160]
  YOLO26n-seg:   verify — NMS-free may change this

Depth Anything V2 Small:
  input [1,3,518,518] → output [1,1,518,518] (depth map)
```

**Log all shapes.** Output tensor sizes directly affect I/O transfer time and how much D2D output sharing (if any) matters.

---

## Phase 2: Smoke Test Every Engine

Before benchmarking, verify every engine works through all libinfer modes. See the `libinfer` API reference at the end of this document.

Run each engine through:
1. `Engine::new()` — loads correctly?
2. `infer()` — stock path works?
3. `capture_cuda_graph()` → `infer_cuda_graph()` — graph capture succeeds? **This is the key test for YOLO26.**
4. `write_input_buffer()` → `run_cuda_graph()` → `read_output_buffer()` — direct I/O works?
5. `run_cuda_graph_async()` → `sync_inference_stream()` — async works?
6. `get_input_device_ptr()` → `write_input_from_device()` — D2D pointer sharing works?

If CUDA graph capture fails on any model, **document exactly why** (error message, which op caused it). This is critical data — it tells Saronic which models are graph-compatible and which aren't.

---

## Phase 3: Benchmark Design

### 3.1 — Single-Model Compute Floor (establishes baseline, not the interesting part)

For each model, run only **two modes** — there's no point running all five on a single model:

1. **Stock `infer()`** — to see the unoptimized per-call cost (includes allocation overhead)
2. **CUDA graph + Direct I/O** — to see the compute floor (this is as fast as a single model can go)

Measure 4096 iterations after 512 warmup. Record: median, P1, P99, σ, Hz, I/O bytes.

```
Model                   │ Stock µs │ Graph µs │ Speedup │ I/O bytes │ GFLOPs
────────────────────────┼──────────┼──────────┼─────────┼───────────┼────────
YOLO26n det             │          │          │         │           │  6.7
YOLO26n seg             │          │          │         │           │
YOLO26s det             │          │          │         │           │ 23.3
YOLO26s seg             │          │          │         │           │
YOLO26m det             │          │          │         │           │ 62.6
YOLO11n det             │          │          │         │           │  6.5
YOLO11n seg             │          │          │         │           │
YOLO11s det             │          │          │         │           │ 21.5
Depth Anything V2-S     │          │          │         │           │
YOLOv8n det (baseline)  │          │          │         │           │  8.7
YOLOv8n seg (baseline)  │          │          │         │           │
```

**The point of this table**: Establish per-model compute time so we can reason about pipeline composition. Also shows whether YOLO26's cleaner graph actually produces faster single-model inference than YOLOv8/YOLO11 (fewer ops in the graph = potentially fewer µs).

### 3.2 — Multi-Model Perception Pipelines (THIS IS THE MAIN EVENT)

Define three pipeline configurations that mirror realistic Saronic perception workloads:

**Pipeline A: "Minimal Perception" (2 models)**
```
det + seg sharing the same input frame
```
This is the simplest useful pipeline — you need to know what's there (det) and where exactly it is (seg) for collision avoidance.

**Pipeline B: "Standard Perception" (3 models)**
```
det + seg + depth sharing the same input frame
```
Add depth estimation for ranging. This is what you'd run per camera in a production stack.

**Pipeline C: "Full Perception" (4 models)**
```
det + seg + depth + pose sharing the same input frame
```
Maximum workload. Tests how optimization scales with pipeline width.

For each pipeline, run **all five modes**:

| Mode | What It Does | Why It Matters |
|------|-------------|----------------|
| 1. Stock `infer()` | Full overhead per model. Allocates output vecs, copies input N times. | Baseline to beat. |
| 2. CUDA Graph | Graph replay, but still copies input N times via high-level API. | Shows dispatch overhead savings only. |
| 3. Direct I/O + Graph | Zero-alloc, but still copies input N times to each engine. | Shows allocation savings. |
| 4. D2D Chain | One H2D copy, D2D share to others, sequential graph execution. | **The main optimization.** |
| 5. Async D2D | Same as D2D chain but parallel `run_cuda_graph_async()`. | Best possible throughput. |

**Measure for each**:
- 4096 iterations after 512 warmup
- Median, P1, P99, P99.9, σ, Hz
- I/O bytes (total across all models in pipeline)
- 15-second sustained throughput with 5-second thermal cooldowns

**Cross-generation comparison (the key deliverable):**

Run Pipeline B (det+seg+depth) using three YOLO generations:

```
Pipeline B (det+seg+depth)  │ YOLOv8n │ YOLO11n │ YOLO26n │
────────────────────────────┼─────────┼─────────┼─────────┤
Stock Hz                    │   ~72*  │         │         │
Async D2D Hz                │   ~87*  │         │         │
D2D speedup over stock      │  1.22×  │         │         │
D2D savings (µs)            │  2,477  │         │         │
Biggest optimization        │  D2D    │         │         │
Bottleneck after optim      │ compute │         │         │

* Prior results were det+seg+pose, not det+seg+depth.
  Re-run YOLOv8n with the depth model for apples-to-apples comparison.
```

### 3.3 — Model Size Scaling (How Does Pipeline Width + Model Size Interact?)

Run Pipeline A (det+seg) across nano/small/medium YOLO26:

```
Pipeline A (det+seg)    │  nano   │  small  │ medium  │
────────────────────────┼─────────┼─────────┼─────────┤
Stock Hz                │         │         │         │
Async D2D Hz            │         │         │         │
D2D speedup             │         │         │         │
% of time in compute    │         │         │         │
% of time in overhead   │         │         │         │
% of time in D2D copy   │         │         │         │
```

**Hypothesis to test**: As model size increases, the GPU compute time dominates more, and the D2D speedup shrinks as a percentage (but the absolute µs saved by D2D stays roughly constant, since input tensor size doesn't change with model complexity — only the compute graph gets bigger).

### 3.4 — YOLO26 NMS-Free Graph Capture Analysis

This is a specific investigation, not just "does it work":

1. Does `capture_cuda_graph()` succeed on YOLO26 on first try? Compare to YOLOv8 (which had NMS dynamic ops).
2. Time the graph capture itself — is it faster for YOLO26? (Simpler graph = faster capture.)
3. Does the graph cache `invalidate_cuda_graph()` + re-capture cycle work cleanly?
4. Run YOLO26 det with dynamic batch (build engine with dynamic batch shapes) and verify the shape-keyed cache handles different batch sizes.

### 3.5 — Resolution Scaling (optional, if time permits)

Export YOLO26n-det at multiple resolutions to find the crossover where compute stops dominating and memory/overhead start mattering:

```
320×320   → tiny tensor, might expose overhead-bound behavior
480×480   → moderate
640×640   → standard
960×960   → large
1280×1280 → max, stress test (Saronic may use higher res for long-range detection)
```

### 3.6 — INT8 Quantization (optional, if time permits)

Export YOLO26n in INT8:
```bash
yolo export model=yolo26n.pt format=engine imgsz=640 int8=True \
    data=coco.yaml workspace=4096 device=0
```

Compare FP16 vs INT8 through the full pipeline. This is a model-level optimization (not a libinfer optimization) but it's the logical next step once you're compute-bound — and it tests whether our CUDA graph / D2D optimizations compose correctly with INT8 precision.

---

## Phase 4: Implementation

Extend `physics_benchmark.rs` or create `sota_benchmark.rs` in `external/libinfer/examples/`.

### Argument Structure

```rust
#[derive(Parser)]
struct Args {
    // Models are organized by pipeline role, not by YOLO generation
    // This forces the benchmark to think in pipelines, not individual models
    
    /// Detection engine (required)
    #[arg(long)] det: PathBuf,
    /// Segmentation engine (required)
    #[arg(long)] seg: PathBuf,
    /// Depth estimation engine (optional — if provided, enables Pipeline B/C)
    #[arg(long)] depth: Option<PathBuf>,
    /// Pose engine (optional — if provided, enables Pipeline C)
    #[arg(long)] pose: Option<PathBuf>,
    
    /// Additional det engines for cross-generation comparison
    #[arg(long)] det_v8: Option<PathBuf>,
    #[arg(long)] seg_v8: Option<PathBuf>,
    #[arg(long)] det_y11: Option<PathBuf>,
    #[arg(long)] seg_y11: Option<PathBuf>,
    
    /// Additional det engines for scaling analysis
    #[arg(long)] det_small: Option<PathBuf>,
    #[arg(long)] seg_small: Option<PathBuf>,
    #[arg(long)] det_medium: Option<PathBuf>,
    
    #[arg(short, long, default_value_t = 4096)]
    iterations: usize,
    #[arg(long, default_value_t = 15)]
    sustained_secs: u64,
}
```

### Key Implementation Notes

1. **Reuse** `Stats`, `bench_fn`, `warmup_fn`, `DirectBufs` from the existing `physics_benchmark.rs`.

2. **D2D input sharing**: Verify input tensor sizes match before attempting D2D:
   ```rust
   let det_input_size = det.get_input_buffer_size(0).unwrap();
   let seg_input_size = seg.get_input_buffer_size(0).unwrap();
   if det_input_size != seg_input_size {
       info!("WARNING: det input ({} bytes) != seg input ({} bytes)", 
             det_input_size, seg_input_size);
       info!("D2D input sharing NOT possible for this pair.");
       info!("Falling back to separate H2D copies.");
       // This is a valid finding! Not all models in a perception
       // stack will share input dimensions.
   }
   ```
   If the depth model has a different input shape (e.g., 518×518 vs 640×640), you CAN'T D2D-share the input with the YOLO models. Document this. The pipeline would then be: one H2D for YOLO input (shared via D2D to det+seg), plus a separate H2D for depth input. The D2D savings are reduced but still nonzero.

3. **Thermal management**: Between sustained runs, sleep 5s and optionally log Orin thermal zones:
   ```bash
   cat /sys/devices/virtual/thermal/thermal_zone*/temp
   ```

4. **Output format**: Print human-readable tables AND emit CSV for downstream analysis:
   ```
   generation,pipeline,model,task,mode,median_us,p1_us,p99_us,stddev_us,hz,io_bytes
   ```

5. **Pipeline timing**: Time the entire pipeline (all models) per frame, not individual models within the pipeline. The individual model compute floors are established in §3.1.

---

## Phase 5: Report Structure

1. **Executive Summary** — One paragraph: best pipeline Hz, comparison to YOLOv8 baseline, recommendation for Saronic.

2. **Single-Model Compute Floor Table** — Every model × {stock, graph+direct_io}. Establishes per-model cost.

3. **Pipeline Results** — The main event. Pipeline A/B/C × all 5 modes. Cross-generation comparison table.

4. **Optimization Breakdown** — For the primary pipeline (YOLO26n det+seg+depth):
   ```
   Stock             ─── X,XXX µs
     ├─ CUDA graphs:     -XXX µs  (kernel dispatch overhead eliminated)
     ├─ Direct I/O:      -XXX µs  (allocation overhead eliminated)
     ├─ D2D sharing:    -X,XXX µs (redundant H2D copies eliminated)
     └─ Async streams:   -XXX µs  (GPU execution overlap)
   Async D2D         ─── X,XXX µs
   ```

5. **Scaling Analysis** — nano/small/medium showing D2D impact vs model size.

6. **YOLO26 Graph Capture Analysis** — Does NMS-free = better CUDA graph behavior?

7. **Physics Bottleneck Mapping** — For each pipeline×mode: compute-bound, memory-bound, or overhead-bound?

8. **Production Recommendations** — Updated for Saronic:
   - Which YOLO generation (v8/11/26)?
   - Which model size for the 30 Hz perception deadline?
   - Can they fit 3 or 4 models in the 33ms budget?
   - INT8 recommendation if tested
   - D2D feasibility for mixed-resolution models (YOLO + depth)
   - Updated hot-path code sample

---

## Reference: Prior Benchmark Baseline (YOLOv8n det+seg+pose)

```
Platform: Jetson AGX Orin 64GB, CUDA 12.6, TensorRT 10.7, SM 8.7

Pipeline (det+seg+pose), 4096 iterations:

Mode               │ Median µs │  Hz │ P99 µs │ Jitter
────────────────────┼───────────┼─────┼────────┼────────
Stock infer()       │   13,909  │  72 │ 14,778 │ 1.06×
CUDA Graph          │   13,295  │  75 │ 14,047 │ 1.06×
Direct I/O + Graph  │   13,025  │  77 │ 14,343 │ 1.10×
D2D Chain           │   11,684  │  86 │ 13,188 │ 1.13×
Async D2D           │   11,432  │  87 │ 12,386 │ 1.08×

Sustained (15s): 86.2 Hz

Additive breakdown:
  CUDA graph dispatch:   −615 µs
  Direct I/O buffers:    −269 µs
  D2D input sharing:   −1,341 µs  ← 54% of all savings
  Async multi-stream:    −252 µs
  Total:               −2,477 µs  (1.22× throughput)

Key insight: D2D is the biggest win because it eliminates redundant
H2D copies when multiple models share the same input frame.
Single-model optimizations (CUDA graph, direct I/O) are nice but
once you're compute-bound on a single model, they only save ~5-7%.

Per-model compute floors (graph + direct I/O):
  Detection:     3,903 µs (256 Hz)
  Segmentation:  5,344 µs (187 Hz)
  Pose:          3,956 µs (253 Hz)
  Sum:          13,203 µs
  Pipeline D2D: 11,684 µs → D2D saved 1,519 µs (exactly 2 redundant copies)
```

---

## Reference: libinfer API Surface

```rust
// ── Loading ──
let opts = Options { path: engine_path, device_index: 0 };
let mut engine = Engine::new(&opts)?;

// ── Metadata ──
engine.get_input_dims()            // Vec<TensorDim> {name, dims, dtype}
engine.get_output_dims()           // Vec<TensorDim>
engine.get_batch_dims()            // BatchDims { min, opt, max }
engine.get_num_inputs()            // usize
engine.get_num_outputs()           // usize
engine.get_input_buffer_size(i)    // usize (bytes)
engine.get_output_buffer_size(i)   // usize (bytes)

// ── Stock inference (allocates outputs each call) ──
engine.pin_mut().infer(&inputs)    // → Vec<OutputTensor>

// ── CUDA graph (shape-keyed cache, up to 8 entries) ──
engine.pin_mut().capture_cuda_graph(batch_size)?;
engine.pin_mut().infer_cuda_graph(&inputs)?;
engine.pin_mut().invalidate_cuda_graph()?;

// ── Direct I/O (zero-alloc, pre-allocated GPU buffers) ──
engine.pin_mut().write_input_buffer(index, &data)?;
engine.pin_mut().read_output_buffer(index, &mut data)?;
engine.pin_mut().run_cuda_graph()?;         // sync
engine.pin_mut().run_cuda_graph_async()?;   // async
engine.pin_mut().sync_inference_stream()?;

// ── D2D sharing (device pointer exchange) ──
engine.get_input_device_ptr(index)?;        // → usize (device ptr)
engine.pin_mut().write_input_from_device(index, src_ptr, size)?;
```

### Hot-Path Pattern for N-Model Pipeline with D2D

```rust
// === Setup (once) ===
for engine in &mut engines {
    engine.pin_mut().capture_cuda_graph(batch)?;
}
let primary_input_ptr = engines[0].get_input_device_ptr(0)?;
let input_size = engines[0].get_input_buffer_size(0)?;

// Verify all engines share the same input size for D2D
for (i, eng) in engines.iter().enumerate().skip(1) {
    assert_eq!(eng.get_input_buffer_size(0)?, input_size,
        "Engine {} has different input size — can't D2D share", i);
}

// === Hot path (per frame) ===
// 1. Write input to primary engine only (one H2D copy)
engines[0].pin_mut().write_input_buffer(0, &frame)?;

// 2. D2D share to all other engines (GPU→GPU, ~0 cost on unified memory)
for eng in engines.iter_mut().skip(1) {
    eng.pin_mut().write_input_from_device(0, primary_input_ptr, input_size)?;
}

// 3. Launch all models async
for eng in engines.iter_mut() {
    eng.pin_mut().run_cuda_graph_async()?;
}

// 4. Sync all streams
for eng in engines.iter_mut() {
    eng.pin_mut().sync_inference_stream()?;
}

// 5. Read outputs
for (i, eng) in engines.iter_mut().enumerate() {
    for j in 0..eng.get_num_outputs() {
        eng.pin_mut().read_output_buffer(j, &mut outputs[i][j])?;
    }
}
```

---

## Orin Environment

```
Hardware: Jetson AGX Orin 64GB Developer Kit
  GPU:     2048 CUDA cores, 64 Tensor Cores, SM 8.7, 1.3 GHz
  Memory:  64GB LPDDR5 @ 3200 MHz, 256-bit (204.8 GB/s peak)
  CPU:     12-core Cortex-A78AE @ 2.2 GHz
  DLA:     2× DLA v2.0

Software: NixOS (jetpack-nixos)
  CUDA:      12.6
  TensorRT:  10.7.0.23
  Rust:      1.91.1
  libinfer:  v0.0.5 (or latest main)
```

**Before benchmarking:**
```bash
sudo nvpmodel -m 0    # MAXN power mode
sudo jetson_clocks     # Lock clocks to max
```

---

## Success Criteria

1. All YOLO26 + YOLO11 + depth models load and run through all libinfer modes
2. CUDA graph capture works on YOLO26 NMS-free engines (the key validation)
3. Multi-model D2D sharing works across the perception pipeline
4. We have a clear answer: **can Saronic fit a 3-4 model perception pipeline in the 33ms (30 Hz) budget using async D2D?**
5. We know which YOLO generation gives the best latency-per-model
6. We know whether D2D savings scale with pipeline width (2 vs 3 vs 4 models)
7. Any libinfer bugs or limitations with newer models are documented with repro steps
8. If models have different input shapes (breaking D2D), we document the fallback and its cost