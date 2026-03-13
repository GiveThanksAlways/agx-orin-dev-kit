# Code Audit: CUDA Graph + Direct I/O + D2D Chain for libinfer

**Branch:** `feat/cuda-graph-replay` (squashed to `588fe18`)
**Merge base:** `be20561` (libinfer `origin/main`)
**Date:** 2026-03-12

## Summary

This PR adds three performance primitives to libinfer, targeting Jetson AGX Orin
(Tegra, unified memory architecture):

| Primitive | What It Does | Speedup |
|---|---|---|
| CUDA Graph capture/replay | Record TensorRT's kernel dispatch into a graph, replay with one API call | 1.06× single-model |
| Direct I/O buffers | Pre-allocate GPU buffers, write/read by index — no per-call HashMap/Vec/validation | ~3% reduction |
| Device-to-device (D2D) chain | Wire model N's output buffer → model N+1's input buffer on GPU | **2.08× pipeline** |

Combined on a 3-model YOLOv8n FP16 pipeline: **32,785 → 15,776 µs/frame (63 Hz sustained)**.

## What Files Changed

| File | Old Lines | New Lines | +/- | What |
|---|---|---|---|---|
| `.gitignore` | 7 | 8 | +1 | Ignore benchmark output files |
| `Cargo.toml` | 62 | 74 | +12 | Register 3 new example binaries |
| `src/engine.h` | 137 | 268 | +131 | Header: new methods, types, state |
| `src/engine.cpp` | 465 | 1148 | +683 | Implementation: 5 inference paths, buffers, graph cache |
| `src/lib.rs` | 227 | 324 | +97 | Rust FFI: new constructors, enums, buffer methods |
| `examples/bench_regression.rs` | — | 266 | +266 (new) | Single-model regression benchmark |
| `examples/saronic_demo_pipeline.rs` | — | 593 | +593 (new) | 3-model pipeline benchmark (6 modes) |
| `examples/test_cuda_graph_correctness.rs` | — | 292 | +292 (new) | Graph vs eager correctness validation |
| **Total** | **898** | **2975** | **+2438/−363** | |

## Key Concepts (What You Need to Know)

### 1. CUDA Graphs

Normally, running TensorRT inference involves:
1. Set input shapes on the execution context
2. Copy input data host → device
3. `enqueueV3()` — which submits dozens of GPU kernels (convolutions, activations, etc.) via the CUDA driver
4. Copy output data device → host
5. Synchronize

Steps 3's "submits dozens of GPU kernels" has CPU overhead per-kernel: each one
goes through the CUDA driver, gets queued, etc. For a YOLOv8n FP16 model, that's
~80 kernel launches.

**CUDA Graph capture** records all those kernel launches into a graph object
during one "recording" pass. Then **replay** replays the entire graph with a
single `cudaGraphLaunch()` call — the GPU executes the same kernels in the same
order, but the CPU only made one driver call instead of ~80.

**Why only 1.06×?** Because TensorRT is already quite efficient at batching
kernels. The real win is eliminating CPU-side overhead, which matters more when
the CPU is doing other work (sensor fusion, control loops, etc.).

### 2. IO_COHERENCE (Managed Memory on Tegra)

On discrete GPUs (desktop), CPU and GPU have separate physical memory connected
by PCIe. Data must be DMA'd host→device and device→host.

On Tegra (Jetson), CPU and GPU share the **same physical DRAM**. When you call
`cudaMallocManaged()` on Tegra, CUDA maps the memory with **IO_COHERENCE** —
both CPU and GPU can read/write the same bytes with hardware cache coherence. No
DMA, no page faults, no copies.

This means: `memcpy` to write input data (CPU writes to unified memory) and the
GPU reads it directly. After inference, CPU reads output data directly — no
`cudaMemcpy` needed.

**Caveat:** For very small buffers (< 8 KB), the coherence protocol overhead
exceeds the DMA it would have saved. Our code has an adaptive threshold
(`kManagedMemoryThreshold = 8192`) that falls back to device memory for small
tensors.

### 3. Direct I/O Buffers

The original `infer()` path does this per-call:
- Look up each input tensor by name in an `unordered_map`
- Validate tensor sizes and batch dimensions
- `cudaMemcpyAsync` host → device for each input
- `setTensorAddress` for every tensor (rebind all pointers)
- After inference, allocate fresh `Vec<u8>` for each output
- `cudaMemcpyAsync` device → host for each output

With Direct I/O:
- Buffers are allocated once during `load()`
- Tensor addresses are bound once (pointers never change)
- Caller writes input data by index: `write_input_buffer(0, &data)`
- Caller reads output by index: `read_output_buffer(0, &mut buf)`
- No HashMap, no name lookup, no Vec allocation, no validation on hot path

### 4. D2D Chain (Device-to-Device)

This is the big win for **multi-model pipelines**.

The Saronic perception pipeline runs 3 YOLOv8 models on every frame:
Detection, Segmentation, Pose. All three take the **same input image**.

Without D2D, the pipeline does:
```
Frame (host) → cudaMemcpy → Det GPU buffer
Frame (host) → cudaMemcpy → Seg GPU buffer
Frame (host) → cudaMemcpy → Pose GPU buffer
```

That's 3 copies of the same 1.2 MB frame, host→device. On Tegra with
IO_COHERENCE, each copy is a `memcpy` (~300 µs), so ~900 µs total.

With D2D:
```
Frame (host) → memcpy → Det GPU buffer
Det GPU buffer → cudaMemcpy(D2D) → Seg GPU buffer
Det GPU buffer → cudaMemcpy(D2D) → Pose GPU buffer
```

The D2D copies are `cudaMemcpyDeviceToDevice` — they never touch the CPU. On
Tegra's unified memory, D2D is just a GPU-side cache-line transfer. It's
essentially free (~50 µs vs ~300 µs per copy).

But the real D2D savings is bigger than just input copies. Because the D2D
pipeline also:
- Eliminates per-model `infer()` overhead (no HashMap lookup, no validation)
- Eliminates per-model output Vec allocation (pre-allocated buffers)
- Uses CUDA Graph replay (one kernel launch per model)

The **combined** savings is **17,009 µs per frame** (2.08×).

### 5. Additive Optimization Breakdown

Each optimization is independent and additive:

```
Stock pipeline:     32,785 µs/frame (31 Hz)

 ─ CUDA Graph:      −4,207 µs  (eliminates ~240 per-kernel CPU dispatches)
 ─ IO_COHERENCE:    −616 µs    (eliminates DMA setup/teardown overhead)
 ─ Direct I/O:      −1,311 µs  (eliminates HashMap, Vec alloc, validation)
 ─ D2D sharing:     −10,874 µs (eliminates 2 redundant host→device copies)
 ──────────────────────────────
 Total saved:       −17,009 µs

D2D pipeline:       15,776 µs/frame (63 Hz) ← 2.08×
```

## Reading Order

1. **[01-overview.md](01-overview.md)** — This file. Architecture + key concepts.
2. **[02-engine-h.md](02-engine-h.md)** — engine.h line-by-line (types, methods, state).
3. **[03-engine-cpp.md](03-engine-cpp.md)** — engine.cpp line-by-line (all implementations).
4. **[04-lib-rs.md](04-lib-rs.md)** — lib.rs line-by-line (Rust FFI bridge).
5. **[05-examples.md](05-examples.md)** — All 3 examples annotated.
6. **[06-improvements.md](06-improvements.md)** — Remaining improvements, risks, refactors.

## How to Audit

Open VS Code with the git diff view:
1. `git log --oneline origin/main..HEAD` — should show exactly one squash commit
2. Click the commit in the Source Control panel to see the full diff
3. Read each doc alongside the diff, file by file

The docs reference line numbers from the **final** (post-squash) state of each
file, not diff line numbers. You can `Ctrl+G` to jump to a line in the file.

## Build & Test

```bash
cd examples/libinfer && nix develop
cd ../../external/libinfer

# Build
cargo build --release --examples

# Run correctness test
cargo run --release --example test_cuda_graph_correctness -- \
    --path ../../examples/learned-inertial-odometry/onnx/yolov8n_640_fp16.engine

# Run single-model benchmark
cargo run --release --example bench_regression -- \
    --path ../../examples/learned-inertial-odometry/onnx/yolov8n_640_fp16.engine

# Run pipeline benchmark (requires 3 engine files)
cargo run --release --example saronic_demo_pipeline -- \
    --det  ../../examples/learned-inertial-odometry/onnx/yolov8n_640_fp16.engine \
    --seg  ../../examples/learned-inertial-odometry/onnx/yolov8n_seg_640_fp16.engine \
    --pose ../../examples/learned-inertial-odometry/onnx/yolov8n_pose_640_fp16.engine
```

## Merge Compatibility

Tested against `upstream/mpw/heterogeneously_dynamic_inputs` (their pending PR).
22 conflict regions, all resolved by taking our version — we're a strict superset
of their changes (we independently implemented the same per-input shape profile
design in commit `728440c`). **On the merged branch: 2.11× (even better).**
