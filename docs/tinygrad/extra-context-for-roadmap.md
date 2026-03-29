# Phase 0 Extra Context — Cost Function Foundation

## Context
You have the full roadmap. This document fills in what the roadmap omits for Phase 0 specifically — the pieces needed to make the cost function accurate enough to unlock everything else.

## Hardware: AGX Orin 64GB, NixOS (jetpack-nixos), TensorRT 10.7
Single device. All benchmarking happens here. Every measurement must account for thermal state — use `tegrastats` to confirm clock speeds are stable before recording numbers. The Orin throttles under sustained load and your benchmark suite will produce wrong numbers if you don't gate on this.

---

## What the Roadmap Understates

### 1. The cost function has four layers, not one
The roadmap implies "microbenchmark → cost function." The real architecture is:

```
Layer 1: Hardware parameter table     (raw measurements → orin_hw_model.toml)
Layer 2: Analytical model             (equations combining Layer 1 into cycle predictions)
Layer 3: Learned residual corrector   (ML model predicting error of Layer 2, not raw runtime)
Layer 4: Validation harness           (continuous ground truth, accuracy tracking per op type)
```

Most people build Layer 1 and stop. The gap between Layer 1 alone and all four is the difference between ~60% and ~90%+ ranking accuracy. Build the interface between layers first so agents can work in parallel.

### 2. Layer 1 — Measurements the roadmap doesn't list explicitly
Standard benchmarks (L2 latency, DRAM bandwidth, Tensor Core throughput) are table stakes. Add:

- **Coherence mode cost curve**: measure latency as a 3D surface over (buffer_size, access_stride, CPU_activity_level) with `IO_COHERENCE` on and off. Not a single number.
- **L2 partition under concurrent load**: run GPU + DLA simultaneously via `tegrastats`, measure effective L2 available to GPU kernels. This changes under your D2D pipeline.
- **Tensor Core shape sensitivity**: measure throughput for every non-power-of-2 shape your kernels actually use, not just published peak shapes. The fallback path for `m=33` vs `m=32` is dramatically different.
- **Register spill cliff**: find the exact register count per thread where spilling to local memory begins. This is a hard cliff, not a gradient.
- **Occupancy-latency tradeoff curve**: measure the optimal warp count for different arithmetic intensity levels. It's a curve, not a fixed number.
- **Inter-kernel interference**: measure DRAM bandwidth when two streams run concurrently vs one. The Orin's memory controller arbitration is not modeled by TensorRT and is your biggest edge.
- **Little's Law MLP**: measure memory level parallelism (outstanding requests the hardware sustains) via pointer-chain benchmarks. Feeds the bandwidth model directly.

Use `clock64()` intrinsic inside kernels for cycle-accurate timing — `ncu` adds overhead that distorts microbenchmark results.

### 3. Layer 2 — Use ECM model, not just roofline
The roadmap implies roofline. Roofline is too coarse. Use the **Execution-Cache-Bandwidth (ECM) model** instead:

```
predicted_cycles = max(compute_cycles, L1_cycles, L2_cycles, DRAM_cycles)
```

Each term models one stage of the memory pipeline independently. This catches cases where roofline says "compute bound" but you're actually L2-bandwidth bound — common on Orin under multi-stream.

Also model latency hiding explicitly:
```
warps_needed_to_hide_latency = memory_latency_cycles / instruction_issue_cycles
```
If active warps < this threshold, you're latency-bound regardless of what roofline says.

### 4. Layer 3 — Train on residuals, not raw runtime
Do not train the learned model to predict absolute cycle counts. Train it to predict the *error* of the analytical model:

```
predicted_cost(k) = analytical_model(k) × (1 + residual_model(features(k)))
```

The residual is a much simpler function to learn. The analytical model handles 80% of the variance; the learned model patches the systematic biases.

**Use active learning for data collection**: you have one Orin. Don't sample randomly. After each batch of measurements, use the current GP model's uncertainty to select the next 50 candidates to benchmark (Expected Improvement acquisition). Converges to 90%+ accuracy in far fewer hardware runs than random sampling.

**Additional features beyond Ansor's set**:
- Loop trip count modulo tile size (remainder handling cost)
- Distinct cache lines per warp per instruction (scatter-gather cost)
- Ratio of compute to memory instructions in inner loop
- Synchronization density (`__syncthreads()` per N instructions)
- Bank conflict stride signature (not just "has conflicts")

### 5. Layer 4 — Validation the roadmap omits entirely
Without this you can't trust anything else:

- **Profile-guided gap analysis**: run the full YOLO pipeline under `ncu` with full metrics. Compare predicted vs actual L2 hit rates, Tensor Core utilization, memory throughput. The gaps tell you exactly what the model is missing.
- **Competitive validation**: for kernels where TensorRT has a known-good schedule, check whether your cost model correctly ranks TensorRT's schedule above TinyGrad's current best. If it can't rank existing good vs bad, it can't guide search.
- **Per-op accuracy tracking**: track prediction error distribution separately for conv2d, matmul, depthwise, etc. Systematic bias in one op type = something missing in the analytical model for that op.
- **Adversarial probe**: periodically run beam search with and without the cost function, compare quality. This is your ground truth for "is the cost function actually helping?"
- **Production logging**: every kernel TinyGrad compiles and runs in inference → log (schedule_features, actual_runtime). Retrain residual model periodically. Cost function improves with use.

---

## Symbolic Cost Model — Build This in Parallel
While empirical benchmarking runs, build a symbolic Python model:

```python
def cost_matmul(M, N, K, tile_m, tile_n, tile_k, hw):
    flops = 2 * M * N * K
    tc_cycles = flops / (hw.tensor_core_throughput * hw.warp_size)
    
    # A matrix reuse: loaded (M/tile_m * K/tile_k) times, each tile is tile_m*tile_k
    a_loads = (M / tile_m) * (N / tile_n) * (tile_m * tile_k)
    b_loads = (M / tile_m) * (N / tile_n) * (tile_k * tile_n)
    c_loads = M * N  # output written once
    
    total_bytes = (a_loads + b_loads + c_loads) * hw.bytes_per_element
    mem_cycles = total_bytes / hw.l2_bandwidth  # optimistic (L2 hit)
    
    occupancy_penalty = hw.occupancy_penalty(tile_m, tile_n, tile_k)
    return max(tc_cycles, mem_cycles) * occupancy_penalty
```

This gives you something to test against immediately, documents your assumptions, and reveals where the model breaks down (the gaps between symbolic prediction and measurement = what the residual model needs to learn).

---

## Agent Work Breakdown

All four agents can run in parallel once the `orin_hw_model.toml` interface is defined (Day 1 task):

**Agent 1 — Measurement suite** (2 weeks): CUDA microbenchmarks, `ncu` parsing, populate `orin_hw_model.toml`. Gate all measurements on thermal stability via `tegrastats`. Deliver the parameter file plus the benchmark suite that generated it.

**Agent 2 — Analytical + symbolic model** (parallel): Build ECM model and symbolic Python cost functions using placeholder values from the Orin spec sheet. Swap in real measurements when Agent 1 delivers. Interface: `cost(schedule_features, hw_params) -> cycles_estimate`.

**Agent 3 — Beam search instrumentation** (2-3 days, first): Wrap beam search to log candidate counts, legality status, timing, and variance across top-k. This data tells you which downstream phase has the most impact for your specific workloads. Do this before committing to Phase 1 priorities.

**Agent 4 — Validation harness** (parallel): Build the accuracy tracking infrastructure, profiling comparison against `ncu` ground truth, and production logging pipeline. This has no dependencies — build it against the interface, not the implementation.

**You**: Validate that `orin_hw_model.toml` numbers match known Orin specs. Sanity-check the symbolic model against a few manually-timed kernels. Confirm thermal stability of the benchmark environment.

---

## The Orin-Specific Edge

TensorRT's cost model was designed for discrete GPUs (PCIe boundary, separate VRAM) and ported to Orin as an afterthought. It does not correctly model:

- Unified memory (no PCIe boundary means "host→device copy" cost is near-zero if data is L2-resident)
- Inter-engine bandwidth sharing (GPU + DLA + ISP competing for the same DRAM controller)
- `IO_COHERENCE` cost as a function of access pattern and CPU concurrency
- Multi-stream interference (two async streams sharing L2 and DRAM)

A cost model built natively for Orin, even at 80% accuracy, will outperform TensorRT's adapted model on Orin specifically. The multi-stream interference model is the highest-value target — this is exactly your production configuration (async D2D multi-stream) and TensorRT has no model for it.

---

## Definition of Done for Phase 0

- [ ] `orin_hw_model.toml` populated with all Layer 1 parameters including Orin-specific ones
- [ ] Symbolic analytical model (Layer 2) with ECM structure, validated against ≥10 hand-timed kernels
- [ ] Residual model (Layer 3) trained on ≥500 benchmarks with active learning collection loop
- [ ] Validation harness (Layer 4) showing per-op accuracy ≥80% ranking accuracy on held-out kernels
- [ ] Beam search instrumentation showing candidate count, legality rate, variance for your YOLO workload
- [ ] Cost function correctly ranks TensorRT's known-good schedules above TinyGrad's current schedules for conv2d and matmul

When all six boxes are checked, Phase 1 (e-graphs, abstract interpretation, polyhedral) can start in parallel with confidence.