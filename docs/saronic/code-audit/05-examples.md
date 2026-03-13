# Examples — Annotated Code Review

Three new example files. All are `[[example]]` binaries in Cargo.toml.

---

## 1. bench_regression.rs (266 lines)

**Purpose:** Single-model regression benchmark. Tests 5 inference modes on one
TensorRT engine and reports latency statistics.

Open this file: `examples/bench_regression.rs`

### Architecture

```
Args (clap CLI)
    ↓
Mode 1: stock infer()
Mode 2: infer_cuda_graph()
Mode 3: Direct I/O + Graph (device memory)
Mode 4: Pinned + Direct I/O + Graph
Mode 5: Managed + Direct I/O + Graph ← production hot path
    ↓
Report (median, p99, mean, Hz, speedup)
    ↓
Optional baseline assertion (exit 1 if regression)
```

### Key Code Patterns

**Stats struct (line 66-76):**
```rust
struct Stats {
    label: String,
    sorted_us: Vec<f64>,
}
```
Sorts latencies for percentile computation. `median()`, `p99()`, `mean()`, `hz()`
are all derived from the sorted array.

**make_inputs (line 86):**
```rust
fn make_inputs(engine: &UniquePtr<Engine>) -> Vec<InputTensor> {
    let dims = engine.get_input_dims();
    (0..dims.len()).map(|i| {
        let size = engine.get_input_buffer_size(i).unwrap();
        InputTensor {
            name: dims[i].name.clone(),
            data: vec![0u8; size],
            dtype: dims[i].dtype.clone(),
        }
    }).collect()
}
```

Uses `get_input_buffer_size()` to get the max buffer size, then creates
zero-filled input tensors. The data doesn't need to be valid — we're measuring
latency, not accuracy.

**bench (line 97):**
```rust
fn bench<F: FnMut()>(label: &str, iterations: usize, mut f: F) -> Stats {
    warmup(&mut f, 512);  // 512 warmup iterations
    let mut latencies = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        f();
        latencies.push(t0.elapsed());
    }
    Stats::from_durations(label, &latencies)
}
```

512 warmup iterations to stabilize GPU clocks (DVFS ramp-up) and prime TRT
caches. Then `iterations` timed iterations. Each iteration measures wall-clock
time including all synchronization.

**Mode 3: Direct I/O + Graph (line 155-183):**
```rust
let mut engine = Engine::new(&opts).expect("Failed");
let batch = engine.get_batch_dims().opt as i32;
engine.pin_mut().capture_cuda_graph(batch).expect("Capture failed");

let num_in = engine.get_num_inputs();
let num_out = engine.get_num_outputs();
let in_sizes: Vec<usize> = (0..num_in).map(|i| engine.get_input_buffer_size(i).unwrap()).collect();
let out_sizes: Vec<usize> = (0..num_out).map(|i| engine.get_output_buffer_size(i).unwrap()).collect();
let mut out_bufs: Vec<Vec<u8>> = out_sizes.iter().map(|&s| vec![0u8; s]).collect();

// Hot path:
for i in 0..num_in {
    engine.pin_mut().write_input_buffer(i, &inputs[i].data[..data_len]).unwrap();
}
engine.pin_mut().run_cuda_graph().unwrap();
for i in 0..num_out {
    engine.pin_mut().read_output_buffer(i, &mut out_bufs[i]).unwrap();
}
```

This is the Direct I/O pattern: pre-allocate everything, then the hot path is
write→run→read with no allocation. The `[..data_len]` slice ensures we don't
write more than the buffer can hold.

**Baseline assertion (line 249-266):**
```rust
if let Some(baseline) = args.baseline_us {
    let threshold = baseline * (1.0 + args.tolerance_pct / 100.0);
    if best_med > threshold {
        error!("REGRESSION: best median {:.1} exceeds baseline {:.1} + {:.0}%",
               best_med, baseline, args.tolerance_pct);
        std::process::exit(1);
    }
}
```

CI-friendly: pass `--baseline-us 4000 --tolerance-pct 20` and the benchmark
exits non-zero if the best mode's median exceeds 4800 µs.

### Review Notes

**✅ No unsafe code.** All buffer access is through the safe Rust API.

**✅ Proper error handling.** All `.unwrap()` calls are on infallible paths
(the engine is already loaded and buffers are pre-sized).

**🔧 IMPROVEMENT:** The `[..data_len]` slice uses `std::cmp::min(inputs[i].data.len(), in_sizes[i])`.
This truncation is correct for the benchmark (zero-fill data has no meaningful
content) but could silently drop data in production. Consider asserting equality
instead for a production-use version.

---

## 2. saronic_demo_pipeline.rs (593 lines)

**Purpose:** Full 3-model pipeline benchmark. Tests 6 modes and reports per-model,
pipeline, and sustained throughput statistics. This is the primary evidence for
the PR's performance claims.

Open this file: `examples/saronic_demo_pipeline.rs`

### Architecture

```
Args (clap: --det, --seg, --pose, --iterations, --sustained-secs)
    ↓
Load 18 engines (6 modes × 3 models)
    ↓
Part 1: Per-model latency (5000 iters × 3 models × 5 modes)
Part 2: Full pipeline (5000 iters × 6 modes)
Part 3: Sustained throughput (30s × 6 modes, with 5s cooldown between)
    ↓
Summary (additive breakdown, per-model speedup, jitter analysis)
```

### Six Modes Explained

| Mode | Constructor | Hot Path | What It Measures |
|------|-------------|----------|------------------|
| 1. Stock | `Engine::new()` | `infer()` | Baseline |
| 2. CUDA Graph | `Engine::new()` | `infer_cuda_graph()` | Graph dispatch savings |
| 3. Managed | `Engine::new_managed()` | `infer_zerocopy()` | IO_COHERENCE savings |
| 4. Managed+Graph | `Engine::new_managed()` | `infer_cuda_graph()` | Both together |
| 5. Direct I/O | `Engine::new_managed()` | `write→run→read` | Buffer pre-alloc |
| 6. D2D Chain | `Engine::new_managed()` | `write(0)→d2d(1,2)→run(all)→read(all)` | D2D copy |

### Key Code: DirectBufs struct (line 107-138)

```rust
struct DirectBufs {
    inputs: Vec<Vec<u8>>,
    outputs: Vec<Vec<u8>>,
}

impl DirectBufs {
    fn new(engine: &UniquePtr<Engine>) -> Self { ... }

    #[inline(always)]
    fn run_frame(&mut self, engine: &mut UniquePtr<Engine>) {
        for (i, buf) in self.inputs.iter().enumerate() {
            engine.pin_mut().write_input_buffer(i, buf).unwrap();
        }
        engine.pin_mut().run_cuda_graph().unwrap();
        for (i, buf) in self.outputs.iter_mut().enumerate() {
            engine.pin_mut().read_output_buffer(i, buf).unwrap();
        }
    }
}
```

**Safe abstraction** over the Direct I/O pattern. `#[inline(always)]` ensures
no function call overhead in the benchmark loop.

### Key Code: D2D Chain (line 430-450)

```rust
// Mode 6: D2D Chain pipeline
bench(n, || {
    // Write frame to model 0 from host (once)
    for (j, buf) in bufs6[0].inputs.iter().enumerate() {
        m6[0].pin_mut().write_input_buffer(j, buf).unwrap();
    }

    // D2D: replicate model 0's inputs to models 1 and 2
    for model in 1..3 {
        for j in 0..d2d_input_sizes[model].len() {
            let src_ptr = m6[0].get_input_device_ptr(j).unwrap();
            let size = d2d_input_sizes[model][j];
            m6[model].pin_mut().write_input_from_device(j, src_ptr, size).unwrap();
        }
    }

    // Run all 3 graphs
    for i in 0..3 { m6[i].pin_mut().run_cuda_graph().unwrap(); }

    // Read all outputs to host
    for i in 0..3 {
        for (j, buf) in bufs6[i].outputs.iter_mut().enumerate() {
            m6[i].pin_mut().read_output_buffer(j, buf).unwrap();
        }
    }
})
```

**This is the full D2D pipeline in action:**
1. `write_input_buffer(j, buf)` — Host→GPU copy for model 0 only (once per frame)
2. `get_input_device_ptr(j)` — Get GPU pointer from model 0's input buffer
3. `write_input_from_device(j, src_ptr, size)` — D2D copy to models 1,2
4. `run_cuda_graph()` — Execute each model's graph
5. `read_output_buffer(j, buf)` — GPU→Host copy for all outputs

Steps 2-3 are the D2D chain. The frame data never goes back to the host between
models. On Tegra, steps 2-3 are ~100 µs total vs ~600 µs for 2 additional H2D copies.

### Key Code: Sustained Throughput (line 470-530)

```rust
fn run_sustained<F: FnMut()>(
    label: &str, deadline: Duration, warmup_iters: usize, mut f: F
) -> (u64, Stats) {
    for _ in 0..warmup_iters { f(); }  // DVFS ramp-up
    let start = Instant::now();
    while start.elapsed() < deadline {
        let t = Instant::now();
        f();
        lats.push(t.elapsed());
        frames += 1;
        // Progress report every 5 seconds
    }
    (frames, Stats::new(...))
}
```

Runs for a fixed duration (30s default) instead of fixed iterations. This
measures sustained throughput under thermal throttling — the GPU may downclock
after 10-15 seconds of continuous load.

**5-second cooldown** between modes prevents thermal carryover:
```rust
thread::sleep(Duration::from_secs(5));
```

### Key Code: Additive Breakdown (line 490-515)

```rust
info!("Additive contribution:");
info!("  CUDA graph:    {:>+6.0} µs  (mode 2 vs 1)", -(p1 - p2));
info!("  IO_COHERENCE:  {:>+6.0} µs  (mode 4 vs 2)", -(p2 - p4));
info!("  Direct I/O:    {:>+6.0} µs  (mode 5 vs 4)", -(p4 - p5));
info!("  D2D sharing:   {:>+6.0} µs  (mode 6 vs 5)", -(p5 - p6));
info!("  Total:         {:>+6.0} µs  ({:.2}×)", -(p1 - p6), p1/p6);
```

Each line measures one optimization layer by comparing adjacent modes. This is
the cleanest way to attribute savings — each mode adds exactly one optimization.

### Review Notes

**✅ No unsafe code.** All 593 lines are safe Rust.

**✅ Proper warmup.** 256 iterations for all modes, 100 iterations for sustained.

**🔧 IMPROVEMENT:** The sustained test runs modes sequentially (stock, graph,
managed, ...) with cooldown between. This means earlier modes run at lower
thermal baseline than later ones. Could add a random mode order or run
stock↔d2d interleaved for fairer comparison.

**🔧 IMPROVEMENT:** The 18-engine load (6 modes × 3 models) uses ~10 GB GPU
memory. On smaller Jetson boards (8GB Orin Nano), this would OOM. Could make
modes selectable via CLI flags.

**🔧 IMPROVEMENT:** `black_box(())` on line 369 — the `black_box` is on `()`
(unit type), not on the actual computation. It should wrap the function call
result to prevent the compiler from optimizing away the inference. Currently
harmless because `run_cuda_graph()` has side effects (GPU state changes), but
technically imprecise.

---

## 3. test_cuda_graph_correctness.rs (292 lines)

**Purpose:** Validates CUDA Graph replay produces identical outputs to standard
inference. Catches graph capture bugs (stale shapes, wrong tensor addresses, etc.)

Open this file: `examples/test_cuda_graph_correctness.rs`

### Tests

| Test | What | How |
|------|------|-----|
| Test 1 | `infer()` vs `infer_cuda_graph()` | Auto-capture path correctness |
| Test 2 | `infer()` vs `capture_cuda_graph()` + Direct I/O | Manual capture + managed memory |
| Test 3 | `infer()` vs `infer_zerocopy()` | Managed memory numerical correctness |
| Test 4 | `invalidate_cuda_graph()` + re-capture | Graph state reset correctness |

### Key Code: Deterministic Inputs (line 48-66)

```rust
fn make_deterministic_inputs(engine: &UniquePtr<Engine>, seed: u64) -> Vec<InputTensor> {
    let data: Vec<u8> = (0..bytes)
        .map(|i| ((i as u64).wrapping_mul(seed.wrapping_add(7)) % 256) as u8)
        .collect();
```

**Not random** — purely deterministic from the seed. Same seed always produces
same bytes. This makes tests reproducible. Values are small (0-255 as bytes) to
avoid blowing up model numerics with large floats.

### Key Code: FP32 Comparison (line 68-105)

```rust
fn outputs_match(a: &[u8], b: &[u8], atol: f64, rtol: f64) -> Result<(), String> {
    let fa: &[f32] = bytemuck_cast_slice(a);
    let fb: &[f32] = bytemuck_cast_slice(b);
    for (i, (&va, &vb)) in fa.iter().zip(fb.iter()).enumerate() {
        let diff = (va as f64 - vb as f64).abs();
        let mag = (va as f64).abs().max((vb as f64).abs()).max(1e-12);
        let rel = diff / mag;
        if diff > atol && rel > rtol {
            mismatch_count += 1;
        }
    }
}
```

NumPy-style tolerance: a value passes if EITHER `abs_diff ≤ atol` OR
`rel_diff ≤ rtol`. Default: `atol=1e-5, rtol=1e-4`. This accommodates float
non-determinism from GPU parallel reduction ordering.

### Key Code: bytemuck_cast_slice (line 113)

```rust
fn bytemuck_cast_slice(bytes: &[u8]) -> &[f32] {
    assert!(bytes.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}
```

**This is the only `unsafe` code in all three examples.** It reinterprets a byte
buffer as f32 slice for numerical comparison.

**Safety argument:**
- `Vec<u8>` from `new_output_buffer()` is heap-allocated → aligned ≥ 8 bytes
- Length is verified to be divisible by 4
- The lifetime of the returned slice is bounded by the input slice

**🔧 IMPROVEMENT:** Could use the `bytemuck` crate instead of hand-rolling this.
However, adding a dev-dependency for one 3-line function seems excessive.
Alternatively, could use `f32::from_le_bytes()` in a loop (safe, no `unsafe`),
but that's ~4× slower for large output buffers.

### Review Notes

**✅ Tests all 4 inference paths.** Good coverage.

**✅ Reports first 5 mismatches.** Helps debugging without flooding output.

**✅ Exits non-zero on failure.** CI-friendly.

**🔧 IMPROVEMENT:** Test 2 creates a second engine with `Engine::new_managed()`
while Test 1 uses `Engine::new()`. There's no test combining
`Engine::new_pinned()` with CUDA Graph. Low priority but could add for
completeness.

**🔧 IMPROVEMENT:** The deterministic input generation doesn't produce valid FP16
data (it's just raw bytes). For FP16 engines, the "input" may contain denormals
or NaN patterns. The tolerance should catch this, but arguably the test should
generate valid float patterns for each dtype.
