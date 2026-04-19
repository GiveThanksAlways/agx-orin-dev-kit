# When CUDA Graphs Matter — Industry, Research, and Edge

> **Prerequisite:** [00-gpu-fundamentals.md](00-gpu-fundamentals.md) explains the hardware command path. This document applies that model to real workloads.

---

## The dispatch overhead model — from first principles

Before looking at specific use cases, let's build a quantitative model. From [00-gpu-fundamentals.md §8](00-gpu-fundamentals.md), the CPU work for one `enqueueV3()` call is:

```
T_dispatch = T_trt_shape_bind + T_trt_algo_select + N × T_cuLaunchKernel + T_driver_gpfifo
           ≈ (5-15 µs)       + (2-5 µs)          + N × (1-3 µs)        + (1-2 µs)
```

For a 6-layer MLP (N ≈ 6-12 kernels), this is roughly **15-50 µs** of CPU work.

With CUDA Graphs:

```
T_replay = T_cudaGraphLaunch ≈ 2-5 µs
```

The speedup is:

```
Speedup = (T_dispatch + T_gpu_compute) / (T_replay + T_gpu_compute)
```

This formula tells you everything:
- When `T_gpu_compute` is small (small model) → speedup approaches `T_dispatch / T_replay` ≈ **5-10×**
- When `T_gpu_compute` is large (big model) → speedup approaches **1.0×**
- The crossover where graphs stop mattering: when `T_gpu_compute >> T_dispatch`

On Orin, this crossover is around **10 ms of GPU compute** — roughly a YOLOv8-m at 640² or a ResNet-50 at batch=32.

---

## Where CUDA Graphs are used today

### 1. LLM inference serving (the biggest adopter)

NVIDIA's TensorRT-LLM, vLLM, and NVIDIA Triton all use CUDA Graphs for the **decode phase** of autoregressive generation. Each decode step runs the same model with the same shapes (batch × 1 token), hundreds of times per response. Without graphs, each step pays ~500µs of CPU dispatch overhead through the TRT/PyTorch → CUDA driver stack. With graphs, each step is a single `cudaGraphLaunch` (~5-20µs).

At batch=1 on a small model, decode kernels might only take 200-400µs of GPU time. The 500µs CPU overhead *more than doubles* the wall-clock latency. CUDA Graphs cut it to near-zero, which is why every production LLM serving framework enables them by default.

The key constraint: decode shapes are fixed (same sequence length processing pattern per step), so graphs can be captured once and replayed indefinitely. The prefill phase (variable-length input) typically can't use graphs.

### 2. Robotics and autonomous vehicles (Saronic's domain)

Real-time perception stacks run fixed-shape models at fixed rates:
- **Object detection** (YOLOv8) at 30-60 Hz on fixed-resolution camera frames
- **Depth estimation** at 15-30 Hz
- **Pose estimation** at inference-per-frame

The frame size doesn't change. The model doesn't change. The batch size doesn't change. This is the ideal CUDA Graph scenario.

What matters here isn't raw throughput — it's **latency consistency**. A perception pipeline that runs at 30 Hz median but occasionally spikes to 15 Hz (because TRT decided to re-select algorithms or because the CUDA memory pool needed expansion) is worse than one that runs at 28 Hz with zero spikes. CUDA Graphs eliminate the spike sources by freezing all those decisions at capture time.

### 3. PyTorch training (torch.compile + CUDA Graphs)

`torch.compile(mode="reduce-overhead")` enables CUDA Graph capture under the hood. For training loops with fixed tensor shapes, this eliminates Python/dispatcher overhead per step. Typical speedup: 1.1-1.5x on transformer training, more on small models.

This is how Meta and others train large language models — the forward/backward graph is captured and replayed each step, with only the weight update happening outside the graph.

### 4. Reinforcement learning

RL environments (Isaac Gym, MuJoCo) run thousands of parallel simulations. The physics step + policy inference is the same computation every tick. CUDA Graphs remove the Python bottleneck from the simulation loop. NVIDIA's Isaac Gym documentation explicitly recommends CUDA Graphs for this.

---

## Are they useful on Jetson / edge?

**Yes, and arguably MORE useful than on datacenter GPUs.** The hardware architecture explains why.

### The CPU is weaker — dispatch takes longer to execute

Dispatch overhead (TRT shape binding, QMD construction via `cuLaunchKernel`, driver bookkeeping) is **CPU-bound code** — it runs on the ARM Cortex-A78AE cores, not on the GPU. The Orin's CPU cores run at 2.2 GHz with comparatively small caches (64 KB L1, 2 MB shared L2). A datacenter Xeon runs the same driver code at 4-5 GHz with 32+ MB of L3 cache.

The same `cuLaunchKernel()` call — which constructs a 64-byte QMD, writes ~20 GPU method words into a push buffer, and appends a GPFIFO entry — takes proportionally longer on the weaker CPU. CUDA Graphs eliminate that CPU work entirely, so the **weaker the CPU, the bigger the relative win**.

### The GPU is smaller — compute/dispatch ratio is worse

On an A100 (108 SMs, 312 tensor cores), a small MLP finishes in <0.1 ms of GPU compute. The dispatch overhead (~0.5 ms) is significant but not dominant.

On the Orin (16 SMs, 64 tensor cores), the same MLP takes longer because there are fewer SMs to parallelize across. But the dispatch overhead is the **same or worse** (slower CPU). This shifts the compute/dispatch ratio toward dispatch.

### Unified memory means command submission is cheap — but the rest isn't

The Orin's unified memory architecture (see [00-gpu-fundamentals.md §6](00-gpu-fundamentals.md)) means GPFIFO entries and push buffers don't need PCIe DMA to reach the GPU — they're in shared DRAM. This makes the lowest-level submission (the GPFIFO write + doorbell) very fast.

But that's the **smallest** component of dispatch overhead. The expensive parts — TRT shape binding, algorithm selection, N × QMD construction in the CUDA driver — are pure CPU computation that doesn't benefit from unified memory. CUDA Graphs skip all of it.

### Measured numbers on this Orin

From actual benchmarks on the AGX Orin 64GB (MAXN, JetPack 6):

| Model | Without Graph | With Graph | Speedup | Dispatch eliminated |
|-------|--------------|-----------|---------|-------------------|
| Cioffi TCN FP16 | 625 µs | 328 µs | **1.90×** | 297 µs |
| YOLOv8-n 320² | 2,044 µs | 1,578 µs | **1.30×** | 466 µs |
| YOLOv8-n 640² | 4,358 µs | 3,777 µs | **1.15×** | 581 µs |
| YOLOv8-s 640² | 5,587 µs | 4,982 µs | **1.12×** | 605 µs |

The pattern is clear: **smaller model = bigger relative speedup**, because dispatch overhead is a larger fraction of total time.

### Tail latency is the real story on edge — and GPU semaphores explain it

The most compelling Orin result isn't the median speedup — it's the P99:

| Model | Stock P99/Median | CUDA Graph P99/Median |
|-------|-----------------|----------------------|
| YOLOv8-n 320² | **3.37×** | **1.14×** |
| YOLOv8-n 640² | ~1.2× | **1.04×** |

Without graphs, 1-in-100 YOLOv8-n 320² inferences takes **3.4× longer** than the median. Where do these spikes come from?

**Hardware-level spike sources (all eliminated by CUDA Graphs):**

1. **TRT algorithm re-selection.** TRT's cuDNN heuristic sometimes re-evaluates algorithm choices, touching a lookup table that may be evicted from the CPU's small L1 cache. On the Orin's 64 KB L1, this happens more frequently than on a Xeon's cache.

2. **CUDA driver internal memory management.** The driver maintains a pool for push buffers and QMD staging. When the pool needs expansion (a kernel allocation path), it hits the kernel-mode driver (`nvidia.ko` on Tegra), which can block for microseconds on memory mapping.

3. **GPU context state writeback.** When `prepare_context()` writes new tensor addresses via `setTensorAddress()`, TRT may trigger internal state sync to ensure the execution context's memory is coherent. This is eliminated when the context is frozen.

4. **Timeline semaphore contention.** Without graphs, each `cuLaunchKernel` writes its own timeline WAIT/SIGNAL pair. If the driver's semaphore bookkeeping collides with a stream sync or event query from another thread, you get a lock contention spike in the driver.

With CUDA Graphs, **all of these are frozen at capture time.** The replay path touches no mutable TRT state, no driver memory pool, no semaphore bookkeeping. The pre-built push buffer goes straight to the GPFIFO. The GPU's hardware semaphores sequence the kernels. No CPU-side decision can cause a spike.

---

## When do they NOT help?

### Large models where GPU compute dominates

If GPU compute takes 20ms and dispatch takes 0.5ms, CUDA Graphs save 0.5ms → 2.5% speedup. Not worth the engineering complexity.

Using the dispatch model from the top of this document: when `T_gpu_compute >> T_dispatch`, the speedup formula approaches 1.0×. The pre-built push buffer still saves CPU cycles, but the GPU is the bottleneck and the CPU work was never on the critical path.

Rule of thumb: if your model takes **>10ms** on the target GPU, graph overhead is noise. Focus on model optimization (quantization, pruning, TensorRT layer fusion) instead.

### Dynamic shapes — QMDs become invalid

CUDA Graphs capture a fixed execution path. At the hardware level, this means every QMD field is frozen: `grid_dim` (determined by batch size), `program_address` (determined by algorithm selection), `constant_buf[0]` (determined by tensor addresses). If your batch size, sequence length, or image resolution changes between calls, the frozen QMDs contain wrong values and the captured graph is invalid.

Re-capture is expensive (~same cost as the first enqueue), so if shapes change every call, graphs are pure overhead.

Workaround: pre-capture graphs for a few common shape configurations (batch=1, batch=4, batch=8) and select at runtime. This is what TensorRT-LLM does for decode — each bucket gets its own `cudaGraphExec_t` with correctly-sized QMDs.

### Models with control flow

If the model contains `if` statements, dynamic loops, or early exits that change the execution graph between calls, CUDA Graphs can't capture them. The push buffer is a **linear sequence** of GPU methods — there is no conditional branch instruction at the PBDMA level. Everything inside the captured stream must be deterministic.

---

## For YOLOv8 on Jetson specifically

**Yes, CUDA Graphs help.** The numbers above show 1.15-1.30× speedup with near-elimination of tail latency spikes. Here's the nuance:

- **YOLOv8-n 320²** (your fastest config): 1.30× speedup + P99 fixed. Dispatch was 23% of total time. **Strong win.**
- **YOLOv8-n 640²**: 1.15× speedup. Dispatch is ~13% of total. **Moderate win, but the P99 fix alone justifies it.**
- **YOLOv8-s 640²**: 1.12× speedup. GPU compute dominates at this model size. **Marginal for throughput, still valuable for latency consistency.**

The killer use case on Jetson is **multi-model pipelines**. If you're running detection + segmentation + pose estimation sequentially, each model's dispatch overhead stacks. Three YOLOv8-n models: 9.5ms → 7.7ms (1.24× speedup, saving 1.8ms). That 1.8ms is the difference between making and missing a 120 Hz control deadline.

### What this means for Saronic

The perception stack runs YOLOv8 variants at fixed resolution on fixed-rate camera frames. Shapes never change. The models are small enough that dispatch overhead is a measurable fraction of total time (13-23%). Tail latency spikes are unacceptable for a real-time autonomy system. CUDA Graphs address all three.

The engineering cost is low (4 new API methods, zero changes to existing code). The performance cost is zero (graphs are opt-in). The measured benefit is 1.15-1.30× throughput improvement with virtual elimination of P99 spikes.
