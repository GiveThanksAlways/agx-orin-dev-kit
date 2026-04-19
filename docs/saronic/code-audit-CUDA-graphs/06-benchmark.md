# Benchmark and Validation Notes

## Important distinction

The landed refactor commit `b734044` was about **correctness and TensorRT best-practice usage**, not about changing the benchmark surface.

The earlier audit of `6723f71` included `examples/bench_cuda_graph.rs` and microbenchmark numbers. Those numbers are still useful motivation for why CUDA Graphs exist, but they are not the acceptance criteria for the refactor that actually shipped.

---

## What we validated instead

The final gating checks were:

- correct capture on a dedicated replay context
- safe coexistence of graph replay and normal inference
- preservation of the last good graph when re-capture fails
- multi-input replay behavior
- deterministic build setup via explicit TensorRT include paths

That is the right priority ordering because the review found a semantic bug, not an absence of speed.

---

## Why correctness came before benchmarking

A graph replay path that is fast but tied to an unsafe shared TensorRT context is the wrong trade.

The refactor fixes the invariant first:

- standard inference mutates `mContext`
- captured replay uses a different execution context

Once that is true, the feature is worth benchmarking. Before that, performance numbers are interesting but not trustworthy as a production recommendation.

---

## Measured results — 2026-04-19 (clean re-run, clocks locked)

### What the benchmark actually does

The `bench_cuda_graph` example runs the **same model, same inputs, same stream, same process** through **two different code paths** and times each one. Both paths produce identical GPU output — only the CPU-side submission mechanism differs.

| Path | What it calls on every iteration | What it exercises |
|---|---|---|
| **Standard** (baseline — CUDA graphs OFF) | `Engine::infer_async()` → TRT `prepare_context()` → `enqueueV3(stream)` | Per-kernel `cuLaunchKernel`, TRT shape binding, per-layer driver overhead |
| **CUDA Graph** (our new path — CUDA graphs ON) | `Engine::launch_cuda_graph()` → `cudaGraphLaunch(graphExec, stream)` | One pre-built GPFIFO entry, one doorbell, no CPU work between kernels |

Both paths warm up for 4,096 iterations first, then each is timed for 32,768 iterations. The tables below report the distribution of those 32,768 per-iteration latencies.

### Headline comparison — standard vs graph, side-by-side

Platform: Orin AGX 64GBk, NixOS, TRT 10.7.0.23, CUDA 12.6, SM 8.7, MAXN, `jetson_clocks` (GPU pinned 1300.5 MHz)

| Model | Metric | Standard (µs) | CUDA graphs (µs) | Speedup |
|---|---|---:|---:|---:|
| `test_dynamic` (1 kernel)      | Median | 12.03 |  4.22 | **2.85× faster** |
|                                | P99    | 16.67 |  5.12 | **3.26× faster** |
|                                | Min    | 10.78 |  2.27 | **4.75× faster** |
| `bench_medium_mlp` (3 kernels) | Median | 21.06 | 12.48 | **1.69× faster** |
|                                | P99    | 28.74 | 13.34 | **2.15× faster** |
|                                | Min    | 19.90 |  2.27 | **8.76× faster** |
| `bench_deep_mlp` (8 kernels)   | Median | 44.73 | 23.42 | **1.91× faster** |
|                                | P99    | 59.10 | 24.48 | **2.41× faster** |
|                                | Min    | 42.21 |  2.27 | **18.58× faster** |

**How to read this:** for the deep MLP, a typical inference *without* CUDA graphs takes **44.7 µs of CPU submission time**. With CUDA graphs it takes **23.4 µs** — that's the same work done in **half the time**, because the CPU is no longer walking through 8 per-kernel `cuLaunchKernel` calls; it makes one `cudaGraphLaunch` call instead.

### Full stats (mean + median + P99 + min, for completeness)

| Model | Metric | Without CUDA graphs | With CUDA graphs | Speedup |
|---|---|---:|---:|---:|
| `test_dynamic`     | Mean   | 12.16 µs |  4.15 µs | 2.93× |
|                    | Median | 12.03 µs |  4.22 µs | 2.85× |
|                    | P99    | 16.67 µs |  5.12 µs | 3.26× |
|                    | Min    | 10.78 µs |  2.27 µs | 4.75× |
| `bench_medium_mlp` | Mean   | 21.26 µs | 12.01 µs | 1.77× |
|                    | Median | 21.06 µs | 12.48 µs | 1.69× |
|                    | P99    | 28.74 µs | 13.34 µs | 2.15× |
|                    | Min    | 19.90 µs |  2.27 µs | 8.76× |
| `bench_deep_mlp`   | Mean   | 45.29 µs | 22.64 µs | 2.00× |
|                    | Median | 44.73 µs | 23.42 µs | 1.91× |
|                    | P99    | 59.10 µs | 24.48 µs | 2.41× |
|                    | Min    | 42.21 µs |  2.27 µs | 18.58× |

### Why these numbers are the proof

- **Yes, we ran without CUDA graphs too.** The "Without CUDA graphs" column is the same engine doing the same inference through `infer_async()` — the path that was already shipping. It's the baseline.
- **The "With CUDA graphs" column is the new path.** Same process, same stream, captured once at startup, replayed every iteration. Pure apples-to-apples.
- **Graph-path min is flat at 2.27 µs** across all three models (1, 3, and 8 kernels). That's the strongest evidence CUDA graphs are doing what they claim: the replay cost doesn't care how many kernels are inside the graph, because it's submitted as **one** GPFIFO entry with **one** doorbell. If CUDA graphs weren't actually running, min would scale with model depth like it does in the baseline column (10.78 → 19.90 → 42.21 µs).
- **P99 tightens more than median does** — the tail (slowest 1% of frames) compresses by **2.15× – 3.26×**. That's the number that matters for a real-time control loop: not the average speed, but the worst-case jitter.


### Methodology — how these numbers were made defensible

1. **Power mode**: `sudo nvpmodel -m 0` (MAXN — full CPU/GPU/memory power envelope).
2. **Clock lock**: `sudo jetson_clocks` — pins CPU, GPU, EMC, and DLA to their max frequencies, disables DVFS. Verified via `cat /sys/class/devfreq/17000000.gpu/{cur,min,max}_freq` → all 1,300,500,000 Hz.
3. **Warmup**: 4,096 iterations before timing starts. This is enough to (a) page-in all kernels, (b) let TRT's lazy module loading finish, (c) stabilize the GPU power/frequency, (d) flush any cold cuDNN/cuBLAS handshakes.
4. **Iterations**: 32,768 timed samples. Large enough that P99 is measured from ~328 samples at the tail and median is stable to sub-0.05 µs across repeat runs.
5. **Event tracking disabled**: `ctx.disable_event_tracking()` — removes cudarc's default CUDA event creation per kernel, which would otherwise add its own overhead to the "standard" path and bias the comparison.
6. **Same process, same stream, alternating paths not mixed**: standard and graph runs both use the same `CudaContext` and `CudaStream`, but measure in separate loops with a `stream.synchronize()` between them. No cache-warming asymmetry.
7. **Async timing**: `infer_async` is timed (no per-call sync) so the measurement captures CPU-side submission cost, which is exactly what CUDA graphs optimize. A final `stream.synchronize()` after the loop ensures no work is lost.
8. **Statistics**: median (robust to scheduler outliers), P99 (the number that matters for real-time control loops), and min (a direct floor on the submission path — useful for sanity-checking that the graph path really is one driver call).
9. **Fixtures regenerated against current TRT**: the `.engine` files in `external/libinfer/test/` were built against the TRT 10.7 in the `examples/libinfer` flake; mismatched TRT versions refuse to deserialize, which is how we know we're not accidentally running an old plan.

### Re-run command

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
cd /home/agent/agx-orin-dev-kit
for eng in test_dynamic bench_medium_mlp bench_deep_mlp; do
  nix develop ./examples/libinfer -c cargo run --release \
    --manifest-path external/libinfer/Cargo.toml \
    --example bench_cuda_graph -- \
    --path external/libinfer/test/${eng}.engine \
    --iterations 32768 --warmup 4096
done
```

---

## Historical results (prior run, GPU at 306 MHz / MODE_50W — kept for comparison)

Benchmark: `cargo run --release --example bench_cuda_graph` with 32 768 timed iterations and 2 048 warmup. Measured on this branch, on this Orin, against freshly-regenerated `.engine` fixtures. Re-run anytime via the commands in the *Validation commands* section at the bottom of this file.

### test_dynamic.engine — 1 kernel node (FP32, `relu(input@W+B)`, batch=4)

|           | Standard (μs) | CUDA Graph (μs) | Speedup |
|-----------|--------------|-----------------|---------|
| **Mean**  | 17.81        | 6.52            | **2.73×** |
| **Median**| 17.57        | 6.40            | **2.75×** |
| **P99**   | 26.88        | 12.13           | **2.22×** |
| **Min**   | 15.62        | 3.01            | **5.19×** |

### bench_medium_mlp.engine — 3 kernel nodes (FP16 MLP 64→256→128→16, 51.6K params, batch=8)

|           | Standard (μs) | CUDA Graph (μs) | Speedup |
|-----------|--------------|-----------------|---------|
| **Mean**  | 29.85        | 18.03           | **1.66×** |
| **Median**| 29.44        | 18.56           | **1.59×** |
| **P99**   | 44.64        | 19.81           | **2.25×** |
| **Min**   | 27.23        | 3.04            | **8.96×** |

P99 compresses by 55% — from 44.6 µs down to 19.8 µs — which is the number that actually matters for a real-time control loop.

### bench_deep_mlp.engine — 8 kernel nodes (FP16, 6 layers 256→512→512→256→128→64→16, 567K params, batch=8)

|           | Standard (μs) | CUDA Graph (μs) | Speedup |
|-----------|--------------|-----------------|---------|
| **Mean**  | 64.01        | 35.19           | **1.82×** |
| **Median**| 62.91        | 36.32           | **1.73×** |
| **P99**   | 87.87        | 37.66           | **2.33×** |
| **Min**   | 59.42        | 3.10            | **19.15×** |

### Cross-model summary

| Model       | Params | Layers | Kernel nodes | Mean Speedup | P99 Speedup |
|-------------|-------:|-------:|-------------:|-------------:|------------:|
| tiny        |  ~20   |   1    |      1       | **2.73×**    | **2.22×**   |
| medium MLP  | 51.6K  |   3    |      3       | **1.66×**    | **2.25×**   |
| deep MLP    | 567K   |   6    |      8       | **1.82×**    | **2.33×**   |

The P99 speedup *increases* with model depth (2.22× → 2.25× → 2.33×) even as the mean speedup tapers as the model grows. CUDA graphs are eliminating the tail-latency spikes that come from TRT shape binding, cuDNN algorithm re-selection, and per-kernel `cuLaunchKernel` driver calls — and those sources of jitter scale with layer count, not with compute size. See [09-when-cuda-graphs-matter.md §Tail latency](09-when-cuda-graphs-matter.md) for the hardware sources of those spikes.

---

## Graph introspection — programmatic proof the graph is real

Beyond the benchmark speedup, we get two direct pieces of evidence that CUDA graphs are actually being used to do actual GPU work.

### Evidence 1: `cudaGraphGetNodes()` returns real kernels

The test `test_cuda_graph_introspection_has_kernel_nodes` calls `cudaGraphGetNodes()` on the captured graph and asserts the count is non-zero, then zero again after invalidate:

```rust
assert_eq!(engine.cuda_graph_num_nodes(), 0);   // empty before capture
engine.capture_cuda_graph(&[ip], &[op], stream.cu_stream(), 1)?;
assert!(engine.cuda_graph_num_nodes() > 0);    // captured real work
engine.invalidate_cuda_graph();
assert_eq!(engine.cuda_graph_num_nodes(), 0);   // reset on invalidate
```

Measured node counts per engine (TRT 10.7, FP16 where noted above):

| Engine | Nodes | Notes |
|---|---:|---|
| `test_dynamic.engine`      | 1 | single-layer fused `relu(input@W+B)` |
| `test_multi_input.engine`  | 2 | concat + matmul |
| `bench_medium_mlp.engine`  | 3 | TRT fused the 4 ops (matmul × 3 + relu × 2) into 3 kernels |
| `bench_deep_mlp.engine`    | 8 | 7 linear layers → 8 kernels after fusion |

Each node corresponds to one recorded `cuLaunchKernel` call → one QMD → one WAIT + QMD + LAUNCH + SIGNAL method sequence in the pre-built push buffer that `cudaGraphLaunch` submits. A non-zero count proves the captured push buffer contains real GPU kernels, not just semaphore bookkeeping.

### Evidence 2: the replay `min` latency collapses

The `Min (μs)` row of every table above is the strongest single-sample proof that `cudaGraphLaunch` is replacing `enqueueV3`:

| Model | Standard min | Graph min | Ratio |
|---|---:|---:|---:|
| tiny | 15.6 µs | **3.01 µs** | 5.2× |
| medium MLP | 27.2 µs | **3.04 µs** | 9.0× |
| deep MLP | 59.4 µs | **3.10 µs** | 19.2× |

The graph-path min is **~3 µs across all three models**, independent of kernel count or parameter size. This is exactly the expected cost of one `cudaGraphLaunch` → one GPFIFO entry → one doorbell (see [00-gpu-fundamentals.md §4](00-gpu-fundamentals.md) and [12-call-flow-diagrams.md §5](12-call-flow-diagrams.md)). The standard-path min scales with layer count because it's paying per-layer `cuLaunchKernel` overhead. This is not explainable without CUDA graphs actually running.

---

## Performance expectation

The refactor preserves the original CUDA graph performance story because the hot path is still `cudaGraphLaunch()`.

The extra work introduced by the fix happens at capture time only:

- create a dedicated replay context
- warm it up
- capture and instantiate the graph

Steady-state replay remains a single graph launch.

---

## Validation commands

All commands below are reproducible on this Orin against `performance-features-and-cuda-graphs-v2`. The `nix develop .../examples/libinfer` shell is the one that provides TRT 10.7 — the repo's *default* direnv shell still pins TRT 8.5 and cannot deserialize these fixtures.

```bash
# One-time: regenerate fixtures against the currently-linked TRT version
cd external/libinfer/test
nix develop ../../../examples/libinfer -c bash -c '
  trtexec --onnx=test_dynamic.onnx    --saveEngine=test_dynamic.engine \
          --minShapes=input:1x4   --optShapes=input:4x4   --maxShapes=input:8x4
  trtexec --onnx=test_multi_input.onnx --saveEngine=test_multi_input.engine \
          --minShapes=input_a:1x3,input_b:1x5 \
          --optShapes=input_a:4x3,input_b:4x5 \
          --maxShapes=input_a:8x3,input_b:8x5
  trtexec --onnx=bench_medium_mlp.onnx --saveEngine=bench_medium_mlp.engine --fp16 \
          --minShapes=input:1x64  --optShapes=input:8x64  --maxShapes=input:32x64
  trtexec --onnx=bench_deep_mlp.onnx   --saveEngine=bench_deep_mlp.engine   --fp16 \
          --minShapes=input:1x256 --optShapes=input:8x256 --maxShapes=input:32x256
'
cd ../..

# Tests — expect 20 passed, 0 failed
nix develop ./examples/libinfer -c cargo test --tests --manifest-path external/libinfer/Cargo.toml

# Benchmarks — produce the Standard/Graph/Speedup tables above
for eng in test/test_dynamic.engine test/bench_medium_mlp.engine test/bench_deep_mlp.engine; do
  nix develop ./examples/libinfer -c cargo run --release --manifest-path external/libinfer/Cargo.toml \
    --example bench_cuda_graph -- --path external/libinfer/$eng --iterations 32768 --warmup 2048
done
```

---

## What to do with the older benchmark notes

Treat them as evidence that CUDA graphs matter for small, dispatch-bound models.

Do not treat them as proof that the original shared-context implementation was acceptable. The landed refactor exists precisely because the semantics needed to be corrected before the optimization could be considered production-ready.
