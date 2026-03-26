# Code Audit: Performance Features + CUDA Graph Replay

**Branch:** `feat/performance-and-cuda-graphs`  
**Base:** Saronic's `mpw/heterogeneously_dynamic_inputs`  
**Platform:** Jetson AGX Orin 64GB · CUDA 12.6 · TensorRT 10.7.0.23 · SM 8.7  
**Diff:** 9 files changed, +1895 / -323 lines

---

## What Changed

Three performance primitives added to libinfer:

| Primitive | Summary | Savings |
|---|---|---|
| **CUDA Graph capture/replay** | Record TensorRT kernel dispatch once, replay via single API call | Eliminates ~80–120 per-kernel CPU dispatch calls per inference |
| **Direct I/O buffers** | Pre-allocated GPU buffers, accessed by index | Eliminates HashMap lookup, Vec allocation, size validation per frame |
| **Device pointer access (D2D)** | Wire model A's output buffer to model B's input on-GPU | Eliminates redundant host→device copies in multi-model pipelines |

Independent and composable — use any subset.

## Saronic Use Case

Saronic runs a 3-model YOLOv8 pipeline (det + seg + pose) per camera frame. All three models share the same 640×640 input. The stock `infer()` path copies that image H2D three times, rebuilds dispatch every frame, and allocates fresh output buffers.

With all three primitives:

- H2D the image once, D2D fan-out to the other two models
- Replay pre-captured CUDA graphs instead of rebuilding dispatch
- Read/write pre-allocated buffers by index

31 Hz → 63 Hz pipeline throughput.

## Files Changed

| File | Lines | Summary |
|---|---|---|
| `src/engine.h` | 137 → 219 | New methods, types, private state for graph + direct I/O + D2D |
| `src/engine.cpp` | ~290 → 875 | Five inference paths, buffer management, graph cache, metadata queries |
| `src/lib.rs` | 227 → 292 | Rust FFI bridge: new types, method declarations |
| `build.rs` | minor | Split colon-separated `CUDA_INCLUDE_DIRS`, drop unused `nvonnxparser` link |
| `Cargo.toml` | +12 | New example binaries |
| `README.md` | rewrite | Updated API docs and usage examples |
| `examples/bench_regression.rs` | new | Single-model benchmark, 3 inference modes |
| `examples/saronic_demo_pipeline.rs` | new | 3-model pipeline benchmark, 5 modes, D2D chain |
| `examples/test_cuda_graph_correctness.rs` | new | Graph vs eager correctness validation |

## Commits

```
ae165c1  feat: CUDA Graph replay, direct I/O buffers, and device pointer access
255028c  docs: examples, README, and Cargo.toml for performance features
7b2cf0b  chore: remove redundant cuda_runtime_api.h include
d7fdd86  chore: align examples with upstream heterogeneous dynamic input changes
```

The engine rewrite is `ae165c1`. The rest is docs/cleanup.

## GPU Dispatch Model (relevant context for CUDA graphs)

When TensorRT's `enqueueV3()` runs:

1. The CUDA driver builds a pushbuffer — a linear stream of GPU commands (copies, kernel launches, barriers).
2. Each kernel launch constructs a QMD (~256 bytes: grid dims, shmem size, register count, PC). YOLOv8n has ~80–100 of these.
3. The pushbuffer is written to the GPU's GPFIFO ring buffer. Host Interface fetches entries via DMA.
4. A single MMIO doorbell write wakes the GPU.

Steps 1–3 are CPU work. Per-kernel QMD allocation, dependency resolution, and ring buffer writes cost a few ms total on YOLOv8 FP16. Multiply by 3 models in a pipeline.

CUDA Graph capture records the entire pushbuffer DAG into a replayable object. On replay, the pre-built command stream goes straight to GPFIFO — no per-kernel setup, no dependency resolution, single doorbell.

## Unified Memory on Tegra

On Tegra (Jetson Orin), CPU and GPU share physical DRAM. `cudaMallocManaged()` maps memory with IO_COHERENCE — both processors see the same pages through their cache hierarchies, with hardware coherence via the AXI fabric. No DMA, no page migration.

`std::memcpy` into unified memory is all you need for input data — the GPU reads it directly during inference.

Tradeoff: coherent fabric access is slower than the GPU's internal memory controller path. For buffers < ~8 KB the coherence overhead exceeds the DMA savings.

## Docs

1. **[02-engine-h.md](02-engine-h.md)** — Header: public API, types, private state
2. **[03-engine-cpp.md](03-engine-cpp.md)** — Implementation: inference paths, buffer management, graph capture
3. **[04-lib-rs.md](04-lib-rs.md)** — Rust FFI bridge: type mapping, safety, wrappers
4. **[05-examples.md](05-examples.md)** — Example binaries annotated
5. **[06-improvements.md](06-improvements.md)** — Known issues, future work, reviewer notes
