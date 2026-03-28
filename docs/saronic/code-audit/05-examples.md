# Examples — Code Review

Four example binaries, registered in `Cargo.toml` as `[[example]]` entries.

---

## bench_regression.rs

Single-model benchmark. Tests 3 inference modes, reports latency stats, optionally asserts against a baseline for CI.

```
CLI: --path, --iterations, --baseline-us, --tolerance-pct
         ↓
Mode 1: stock infer()
Mode 2: infer_cuda_graph()
Mode 3: Direct I/O + Graph (zero-alloc hot path)
         ↓
Report: median, p99, mean, Hz, speedup vs stock
         ↓
Optional: exit(1) if median > baseline * (1 + tolerance)
```

**Stats:** Sorts latencies for percentile computation. No external crate.

**make_inputs:** Uses `get_input_buffer_size()` for max buffer size, creates zero-filled tensors. Data validity doesn't matter — measuring latency, not accuracy.

**Warmup:** 512 iterations to stabilize GPU clocks (DVFS ramp-up on Orin takes ~100 iterations) and prime TRT caches.

**Mode 3 hot path:**
```rust
// Setup (once)
engine.pin_mut().capture_cuda_graph(batch).expect("Capture failed");

// Hot loop (zero allocation)
for i in 0..num_in {
    engine.pin_mut().write_input_buffer(i, &inputs[i].data[..data_len]).unwrap();
}
engine.pin_mut().run_cuda_graph().unwrap();
for i in 0..num_out {
    engine.pin_mut().read_output_buffer(i, &mut out_bufs[i]).unwrap();
}
```

**Baseline assertion:** CI-friendly — `--baseline-us 4000 --tolerance-pct 20` fails if median > 4800 µs.

No unsafe code. All `.unwrap()` on infallible paths (engine loaded, buffers pre-sized).

---

## saronic_demo_pipeline.rs

The primary evidence for the PR's performance claims. Full 3-model pipeline benchmark with 5 optimization modes, per-model and pipeline measurements, plus sustained throughput.

```
CLI: --det, --seg, --pose, --iterations, --sustained-secs
         ↓
Load 15 engines (5 modes × 3 models)
         ↓
Part 1: Per-model latency (N iters × 3 models × 3 modes)
Part 2: Full pipeline (N iters × 5 modes)
Part 3: Sustained throughput (30s × 5 modes, 5s cooldown between)
         ↓
Summary: additive breakdown, per-model speedup, jitter
```

### Five Modes

| Mode | Hot Path | What It Isolates |
|------|----------|------------------|
| 1. Stock | `infer()` | Baseline |
| 2. CUDA Graph | `infer_cuda_graph()` | Graph dispatch savings |
| 3. Direct I/O | `write → run_cuda_graph → read` | Per-call overhead elimination |
| 4. D2D Chain | D2D replication + `run_cuda_graph` | D2D input sharing |
| 5. Async D2D | D2D + `run_cuda_graph_async` + single sync | Multi-stream overlap |

Each mode adds one optimization on top of the previous, so comparing adjacent modes cleanly attributes savings.

### DirectBufs

```rust
struct DirectBufs {
    inputs: Vec<Vec<u8>>,
    outputs: Vec<Vec<u8>>,
}
```

Safe wrapper over Direct I/O. Pre-allocates correct-sized buffers from `get_input_buffer_size()` / `get_output_buffer_size()`. `#[inline(always)]` on `run_frame()` eliminates function call overhead in the benchmark loop.

### D2D Chain (Mode 4)

```rust
// 1. H2D: write frame to model 0
for (j, buf) in bufs4[0].inputs.iter().enumerate() {
    m4[0].pin_mut().write_input_buffer(j, buf).unwrap();
}

// 2. D2D: replicate model 0's inputs to models 1 and 2 (on-GPU)
for model in 1..3 {
    for j in 0..d2d_input_sizes[model].len() {
        let src_ptr = m4[0].get_input_device_ptr(j).unwrap();
        let size = d2d_input_sizes[model][j];
        m4[model].pin_mut().write_input_from_device(j, src_ptr, size).unwrap();
    }
}

// 3. Run graphs, 4. Read outputs
```

`get_input_device_ptr(j)` returns model 0's GPU buffer address as `usize`, passed to `write_input_from_device()` on models 1/2 for `cudaMemcpyDeviceToDevice`. Frame data never touches host between models.

### Async D2D (Mode 5)

```rust
for i in 0..3 { m5[i].pin_mut().run_cuda_graph_async().unwrap(); }
for i in 0..3 { m5[i].pin_mut().sync_inference_stream().unwrap(); }
```

Each engine has its own CUDA stream. `run_cuda_graph_async()` launches without blocking, allowing the GPU scheduler to overlap kernel execution across models. Single sync barrier at the end.

### Sustained Throughput

Runs for a fixed duration (30s default) instead of fixed iterations. Captures thermal throttling — Orin GPU may downclock after 10–15s sustained load. 5-second cooldown between modes prevents thermal carryover.

### Additive Breakdown

```rust
info!("  ┌─ CUDA graph dispatch:  {:>+6.0} µs", -(p1.median() - p2.median()));
info!("  ├─ Direct I/O buffers:   {:>+6.0} µs", -(p2.median() - p3.median()));
info!("  ├─ D2D input sharing:    {:>+6.0} µs", -(p3.median() - p4.median()));
info!("  ├─ Async multi-stream:   {:>+6.0} µs", -(p4.median() - p5.median()));
```

Each line = one optimization layer, measured by comparing adjacent modes.

### Notes

No unsafe code in all ~590 lines. 15 engines uses significant GPU memory (~5 engines × 3 models × ~30 MB). Fine on 64 GB AGX Orin; could OOM on 8 GB Orin Nano.

---

## test_cuda_graph_correctness.rs

Validates that CUDA graph replay produces numerically identical results to `infer()`.

### Test Matrix

| Test | Reference | Test Path | Catches |
|------|-----------|-----------|---------|
| 1 | `infer()` | `infer_cuda_graph()` | Auto-capture correctness |
| 2 | `infer()` | `capture_cuda_graph()` + Direct I/O | Manual capture + Direct I/O |
| 3 | invalidate + re-capture | `infer_cuda_graph()` | Graph state reset |

### Deterministic Inputs

```rust
let data: Vec<u8> = (0..bytes)
    .map(|i| ((i as u64).wrapping_mul(seed.wrapping_add(7)) % 256) as u8)
    .collect();
```

Not random — fully deterministic from seed. Reproducible across runs.

### FP32 Comparison

NumPy-style tolerance: passes if EITHER `abs_diff ≤ atol` OR `rel_diff ≤ rtol`. Defaults: `atol=1e-5, rtol=1e-4`. Accommodates GPU float non-determinism from parallel reduction ordering.

### bytemuck_cast_slice

```rust
fn bytemuck_cast_slice(bytes: &[u8]) -> &[f32] {
    assert!(bytes.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}
```

Only `unsafe` in all three examples. Safe because: `Vec<u8>` from `new_output_buffer()` is heap-allocated (≥8-byte alignment), length verified divisible by 4, lifetime bounded by input slice.

### Test Flow

Each test creates two engines: reference (`infer()`) and test (graph API). Same deterministic inputs, element-wise output comparison.

Test 2 validates Direct I/O path produces same outputs as high-level API. Test 3 exercises `invalidate_cuda_graph()` → re-capture cycle.

Each repeat uses a different seed for input variety. Reports first 5 mismatches without flooding output. Exits non-zero on failure (CI-friendly).

---

## test_d2d_and_direct_io.rs

**Purpose:** Validates the Direct I/O buffer path and the device-to-device pipeline against a stock `infer()` golden reference. Added in `5d62197` alongside the input validation and stream sync fixes.

CLI: `--path <engine> --atol --rtol --repeats`

### Test 1: Direct I/O round-trip

Two engines: one runs `infer()` as the golden reference, the other uses `write_input_buffer` → `run_cuda_graph` → `read_output_buffer`. Same deterministic inputs, output comparison with `atol=1e-5, rtol=1e-4`.

The interesting line here:

```rust
// Buffer may be max-shape sized; golden is actual output size
actual.truncate(expected.len());
```

`get_output_buffer_size()` returns the max-profile allocation, but the actual inference output may be smaller if batch < max. `infer()` returns the correctly-sized buffer; Direct I/O returns the full allocation. Truncating before comparison is the right move.

### Test 2: D2D chain

Two engines (A and B) for the same model.

1. Run engine A with `infer()` to populate A's input buffers and get golden output
2. `get_input_device_ptr()` on A, `write_input_from_device()` on B — D2D copy A’s inputs to B's buffers
3. `sync_inference_stream()` on A first — `infer()` launched on A's stream; the D2D copy runs on B's stream and must not start reading A's buffer before A is done writing it
4. Run B's captured graph, compare outputs

The stream sync on A (step 3) is subtle and correct. Without it, the D2D copy on B's stream could race with A's inference stream still writing the input buffer.

### Test 3: Buffer size queries

Verifies `get_input_buffer_size()` and `get_output_buffer_size()` return non-zero values for every tensor, and that all device pointers from `get_input_device_ptr()` / `get_output_device_ptr()` are non-null and distinct. The distinctness check catches bugs where two indices map to the same buffer.

### Test 4: Bounds rejection

Calls `write_input_buffer(num_inputs + 10, ...)`, `read_output_buffer(num_outputs + 10, ...)`, and both device pointer getters with out-of-range indices. Expects all four to return `Err`. Verifies the error paths gate on correct bound checks, not on accidental CUDA errors downstream.

### bytemuck_cast_slice

Same `unsafe` byte-to-f32 reinterpretation used in `test_cuda_graph_correctness.rs`, with an explicit SAFETY comment this time:

```rust
/// SAFETY: TensorRT output buffers are 256-byte aligned from cudaMalloc,
/// and Vec<u8> from new_output_buffer is heap-allocated (aligned).
fn bytemuck_cast_slice(bytes: &[u8]) -> &[f32] { ... }
```

Documenting the invariant that justifies the cast.
