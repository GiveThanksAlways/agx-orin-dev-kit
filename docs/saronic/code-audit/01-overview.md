# Code Audit: Performance Features + CUDA Graph Replay

**Branch:** `performance-features-and-cuda-graphs`  
**Base:** Saronic's `mpw/heterogeneously_dynamic_inputs`  
**Platform:** Jetson AGX Orin 64GB · CUDA 12.6 · TensorRT 10.7.0.23 · SM 8.7  
**Diff:** 10 files changed, +2359 / -324 lines

---

## What Changed

Three performance primitives added to libinfer:

| Primitive | Summary | Savings |
|---|---|---|
| **CUDA Graph capture/replay** | Record TensorRT kernel dispatch once, replay via single API call | Eliminates ~80–120 per-kernel CPU dispatch calls per inference |
| **Direct I/O buffers** | Pre-allocated GPU buffers, accessed by index | Eliminates HashMap lookup, Vec allocation, size validation per frame |
| **Device pointer access (D2D)** | Wire model A's output buffer to model B's input on-GPU | Eliminates redundant host→device copies in multi-model pipelines |

Independent and composable — use any subset.

## Demo Benchmark Use Case

The `saronic_demo_pipeline` benchmark (added in this branch) runs a 3-model YOLOv8 pipeline (det + seg + pose) per camera frame to exercise all three primitives together. All three models share the same 640×640 input. The stock `infer()` path copies that image H2D three times, rebuilds dispatch every frame, and allocates fresh output buffers.

*Note: this is a benchmark scenario constructed for this PR, not a pipeline Saronic runs in production. Saronic's upstream libinfer is a generic single-model inference library.*

With all three primitives:

- H2D the image once, D2D fan-out to the other two models
- Replay pre-captured CUDA graphs instead of rebuilding dispatch
- Read/write pre-allocated buffers by index

72 Hz → 87 Hz sustained pipeline throughput (+19%), measured on Jetson AGX Orin 64GB with YOLOv8n 640 FP16. Full additive breakdown in [05-examples.md](05-examples.md#saronic_demo_pipeliners).

## Files Changed

| File | Lines | Summary |
|---|---|---|
| `src/engine.h` | 137 → 219 | New methods, types, private state for graph + direct I/O + D2D |
| `src/engine.cpp` | ~290 → 912 | Five inference paths, buffer management, graph cache, metadata queries |
| `src/lib.rs` | 227 → 291 | Rust FFI bridge: new types, method declarations |
| `build.rs` | minor | Split colon-separated `CUDA_INCLUDE_DIRS`, drop unused `nvonnxparser` link |
| `Cargo.toml` | +12 | New example binaries |
| `README.md` | rewrite | Updated API docs and usage examples |
| `examples/bench_regression.rs` | new | Single-model benchmark, 3 inference modes |
| `examples/saronic_demo_pipeline.rs` | new | 3-model pipeline benchmark, 5 modes, D2D chain |
| `examples/test_cuda_graph_correctness.rs` | new | Graph vs eager correctness validation |
| `examples/test_d2d_and_direct_io.rs` | new | 4 tests: Direct I/O correctness, D2D chain, buffer sizes, bounds rejection |

## Commits

```
5d62197  fix: input validation in infer_cuda_graph, pub export Engine, add D2D test
d9fe737  chore: remove redundant cuda_runtime_api.h include
ad3ad5b  docs: examples, README, and Cargo.toml for performance features
ddc67f0  feat: CUDA Graph replay, direct I/O buffers, and device pointer access
```

The engine rewrite is `ddc67f0`. `5d62197` adds input validation and the `pub` Engine re-export — correctness fixes on top of the feature commit.

## GPU Dispatch Model (relevant context for CUDA graphs)

When TensorRT's `enqueueV3()` runs:

1. The CUDA driver builds a pushbuffer — a linear stream of GPU commands (copies, kernel launches, barriers).
2. Each kernel launch constructs a QMD (~256 bytes: grid dims, shmem size, register count, PC). YOLOv8n has ~80–100 of these.
3. The pushbuffer is written to the GPU's GPFIFO ring buffer. Host Interface fetches entries via DMA.
4. A single MMIO doorbell write wakes the GPU.

Steps 1–3 are CPU work. Per-kernel QMD allocation, dependency resolution, and ring buffer writes cost a few ms total on YOLOv8 FP16. Multiply by 3 models in the demo pipeline.

CUDA Graph capture records the entire pushbuffer DAG into a replayable object. On replay, the pre-built command stream goes straight to GPFIFO — no per-kernel setup, no dependency resolution, single doorbell.

## Unified Memory on Tegra

On Tegra (Jetson Orin), CPU and GPU share physical DRAM — device, host, and unified memory are all allocated from the same physical SoC DRAM. No DMA, no page migration.

`cudaMallocManaged()` on Orin (SM 8.7, `concurrentManagedAccess=0`) allocates memory **cached by both the CPU and the GPU**. Coherency is maintained by the CUDA driver via **software** cache-maintenance operations that fire at kernel launch, stream synchronization, and prefetch calls — not by hardware. This is distinct from:

- **I/O Coherency** (one-way: GPU can read CPU caches) — applies to **pinned memory** (`cudaMallocHost()`) on Xavier/Orin (CC ≥ 7.2).
- **Sysmem Full Coherency** (two-way hardware coherence) — **Thor SoC and later only**, not Orin.

You can write input data with `std::memcpy` directly into unified memory; no explicit `cudaMemcpy` is needed. Use `cudaStreamAttachMemAsync()` to hint the driver to prefetch data to the GPU before kernel launch — this avoids the unpredictable latency of on-demand cache maintenance mid-kernel.

Tradeoff: the software coherency overhead at kernel boundaries makes unified memory more expensive than pinned memory (no GPU L2 caching but zero coherency overhead) or pure device memory (no coherency ops at all). For small, write-once buffers the NVIDIA appnote recommends pinned memory (`cudaMallocHost()`) instead, since there is no cache-reuse benefit to offset the unified memory overhead.

## Docs

1. **[02-engine-h.md](02-engine-h.md)** — Header: public API, types, private state
2. **[03-engine-cpp.md](03-engine-cpp.md)** — Implementation: inference paths, buffer management, graph capture
3. **[04-lib-rs.md](04-lib-rs.md)** — Rust FFI bridge: type mapping, safety, wrappers
4. **[05-examples.md](05-examples.md)** — Four example binaries annotated
5. **[06-improvements.md](06-improvements.md)** — Known issues, future work, reviewer notes
