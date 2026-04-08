# When CUDA Graphs Matter — Industry, Research, and Edge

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

**Yes, and arguably MORE useful than on datacenter GPUs.** Here's why:

### The CPU is weaker

Datacenter GPUs sit behind Xeon/EPYC CPUs with 4-5 GHz clocks and massive caches. The CPU dispatch overhead (TRT shape binding, cuLaunchKernel calls, driver bookkeeping) runs fast on those CPUs.

The Orin's Cortex-A78AE cores run at 2.2 GHz with smaller caches. The **same TRT dispatch code takes longer** on the weaker CPU, making dispatch overhead a larger fraction of total inference time. CUDA Graphs eliminate that CPU work entirely.

### The GPU is smaller

On an A100, YOLOv8-n FP16 takes ~0.3ms of GPU compute. The ~0.5ms dispatch overhead is significant but not dominant.

On the Orin, YOLOv8-n 320² FP16 takes ~1.6ms of GPU compute. But the total wall time is 2.0ms — meaning ~0.4ms is dispatch/overhead. That's **20% of total time** that CUDA Graphs can reclaim.

For smaller models, the ratio is even more dramatic. The Cioffi TCN (250K params) goes from 625µs → 328µs with CUDA Graphs on Orin — a **1.9x speedup**, because dispatch overhead was *half* the total.

### Measured numbers on this Orin

From actual benchmarks on the AGX Orin 64GB (MAXN, JetPack 6):

| Model | Without Graph | With Graph | Speedup | Dispatch eliminated |
|-------|--------------|-----------|---------|-------------------|
| Cioffi TCN FP16 | 625 µs | 328 µs | **1.90×** | 297 µs |
| YOLOv8-n 320² | 2,044 µs | 1,578 µs | **1.30×** | 466 µs |
| YOLOv8-n 640² | 4,358 µs | 3,777 µs | **1.15×** | 581 µs |
| YOLOv8-s 640² | 5,587 µs | 4,982 µs | **1.12×** | 605 µs |

The pattern is clear: **smaller model = bigger relative speedup**, because dispatch overhead is a larger fraction of total time.

### Tail latency is the real story on edge

The most compelling Orin result isn't the median speedup — it's the P99:

| Model | Stock P99/Median | CUDA Graph P99/Median |
|-------|-----------------|----------------------|
| YOLOv8-n 320² | **3.37×** | **1.14×** |
| YOLOv8-n 640² | ~1.2× | **1.04×** |

Without graphs, 1-in-100 YOLOv8-n 320² inferences takes **3.4× longer** than the median — a 5+ ms spike on a model that's normally 2ms. These spikes come from TRT's internal memory management, algorithm re-selection, and CUDA driver housekeeping. With CUDA Graphs, all of that is frozen. The P99 drops to within 14% of the median.

For a real-time system with a hard deadline (e.g., "perception must complete in 5ms or we miss the control loop tick"), eliminating tail latency spikes is more valuable than improving median throughput.

---

## When do they NOT help?

### Large models where GPU compute dominates

If GPU compute takes 20ms and dispatch takes 0.5ms, CUDA Graphs save 0.5ms → 2.5% speedup. Not worth the engineering complexity.

Rule of thumb: if your model takes **>10ms** on the target GPU, graph overhead is noise. Focus on model optimization (quantization, pruning, TensorRT layer fusion) instead.

### Dynamic shapes

CUDA Graphs capture a fixed execution path. If your batch size, sequence length, or image resolution changes between calls, the captured graph is invalid and must be re-captured. Re-capture is expensive (~same cost as the first enqueue), so if shapes change every call, graphs are pure overhead.

Workaround: pre-capture graphs for a few common shape configurations (batch=1, batch=4, batch=8) and select at runtime. This is what TensorRT-LLM does for decode.

### Models with control flow

If the model contains `if` statements, dynamic loops, or early exits that change the execution graph between calls, CUDA Graphs can't capture them. Everything inside the captured stream must be deterministic.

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
