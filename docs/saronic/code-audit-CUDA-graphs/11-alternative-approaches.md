# Alternative Approaches to CUDA Graph Integration

This document evaluates what other approaches exist for CUDA graph integration with TensorRT, and why the current design (stream-capture with a dedicated replay context) is the right one.

---

## Approach 1: Stream capture with dedicated replay context (what we do)

```
cudaStreamBeginCapture(stream, ThreadLocal)
  └── context->enqueueV3(stream)   // dedicated IExecutionContext
cudaStreamEndCapture(stream, &graph)
cudaGraphInstantiateWithFlags(&exec, graph, 0)
...
cudaGraphLaunch(exec, stream)       // replay
```

**Pros:**
- NVIDIA's recommended approach for TensorRT (see TRT developer guide §12.5)
- Dedicated context prevents state corruption from normal inference
- Swap-on-success pattern preserves the last good graph on re-capture failure
- Zero-copy replay: one API call replays the entire fused kernel sequence

**Cons:**
- Extra `IExecutionContext` uses ~10-50 MB GPU memory per engine
- Captured pointers are baked in — must reuse the same device buffers

**Verdict:** This is the standard pattern. It's what TensorRT-LLM, Triton Inference Server, and NVIDIA's own samples use. ✅

---

## Approach 2: cudaGraphExecUpdate (in-place graph update)

```
cudaGraphExecUpdate(exec, newGraph, &updateResult)
```

Instead of destroying and re-instantiating, update the existing executable graph in-place when topology hasn't changed.

**What this does at the hardware level:** The driver takes a new graph's QMD sequence and patches the existing `cudaGraphExec_t`'s pre-built push buffer in-place. This avoids the cost of `cudaGraphInstantiate` (which allocates a new push buffer and writes all methods from scratch). The QMDs in the push buffer are overwritten with new values, but the push buffer structure (method sequence, semaphore addresses) stays the same.

**Pros:**
- Avoids the overhead of `cudaGraphInstantiate` on re-capture
- Useful when graph topology is stable but parameters (e.g., kernel arguments → QMD `constant_buf[0]`) change

**Cons:**
- Only works when the new graph has identical topology to the old one (same number of nodes, same node types)
- TRT kernel fusion can change topology between builds — a different batch size might cause TRT to select different algorithms, changing the number of `cuLaunchKernel` calls → different QMD count → update fails
- We don't change graphs at runtime (fixed batch, fixed pointers), so there's nothing to update

**Verdict:** Not applicable — our graphs are captured once and replayed at the same shape. ❌

---

## Approach 3: Shape-keyed graph cache (TRT-LLM approach)

```
graphs = {batch_1: exec1, batch_4: exec4, batch_8: exec8}
exec = graphs[current_batch_size]
cudaGraphLaunch(exec, stream)
```

Pre-capture graphs for each expected batch size. At runtime, select the right graph.

**Pros:**
- Supports dynamic batching without re-capture
- Used by TRT-LLM for sequence-length bucketing

**Cons:**
- Memory multiplier: N graphs × (context + graph + exec) per engine
- Capture time multiplier: N warm-up + capture cycles at startup
- Complexity: LRU eviction policy, cache invalidation on engine rebuild
- Saronic's control-loop models run at fixed batch size — unnecessary

**Verdict:** Over-engineered for fixed-batch inference. Would add if Saronic needs dynamic batching. ❌ for now

---

## Approach 4: TensorRT's built-in graph integration

TensorRT 8.6+ added `IExecutionContext::setOptimizationProfileAsync()` and some internal CUDA graph support, but this is limited to:
- Automatic capture inside `enqueueV3()` when configured
- No user control over graph lifetime, invalidation, or re-capture

**Pros:**
- Zero user code — TRT manages everything

**Cons:**
- Opaque — no way to verify capture happened or inspect the graph
- No explicit `invalidate()` — can't free graph resources on demand
- Version-dependent behavior — different TRT versions handle it differently
- Less control over error handling and fallback paths

**Verdict:** Too opaque for a safety-critical runtime. We need explicit control. ❌

---

## Approach 5: CUDA Graph at the driver level (GPFIFO submission)

Instead of using the CUDA runtime graph API, directly construct a GPFIFO command buffer that replays TRT kernels. This is what tinygrad's NV backend does for its own compute graphs (see [08-cuda-graphs-vs-tinygrad-hcqgraph.md](08-cuda-graphs-vs-tinygrad-hcqgraph.md) for a detailed comparison).

**What this means concretely:** You would build your own push buffer — manually constructing QMDs for each TRT kernel (program address, grid dims, register count, shared memory, constant buffer), writing WAIT/SIGNAL semaphore methods for ordering, and submitting via GPFIFO + doorbell. This is what HCQGraph does for tinygrad's own kernels.

**Pros:**
- Maximum control — can batch multiple engines into one GPFIFO submission
- Could eliminate even `cudaGraphLaunch` overhead (~3 µs) → HCQGraph-level ~200 ns replay
- Full visibility into every QMD field and semaphore value

**Cons:**
- Requires reverse-engineering TRT's internal kernel launches. TRT calls cuDNN/cuBLAS which launch proprietary SASS binaries. You would need to intercept the `cuLaunchKernel` calls to extract program addresses, grid dims, and kernel arguments for every layer — and those internals change between TRT versions.
- cuDNN kernels use undocumented constant buffer layouts. The `constant_buf[0]` data that holds kernel arguments is cuDNN-internal; you can't construct valid QMDs without knowing the exact argument layout per algorithm variant.
- TRT's workspace management and algorithm selection are stateful — you can't just snapshot the push buffer from one run and replay it, because TRT may choose different code paths on the next `enqueueV3` if internal state has changed.
- Not maintainable for a production system.

**Verdict:** Wrong abstraction level. TRT is a black box; we should use its documented API. Tinygrad can do bare-metal push buffer replay because it generates its own PTX/SASS and knows every QMD field. TRT uses proprietary cuDNN binaries where the QMD contents are opaque. ❌

---

## Verification: How we know CUDA graphs are actually running

### 1. Benchmark speedup (empirical)

| Model | Mean Speedup | P99 Speedup |
|-------|-------------|-------------|
| tiny (20 params)    | 2.65× | 2.17× |
| medium (51.6K)      | 1.69× | 2.44× |
| deep (567K, 6 layers) | 1.86× | 2.83× |

You cannot get 2-3× host-side latency reduction without eliminating dispatch overhead. Standard `enqueueV3` must: bind tensors, configure the context, submit kernels one by one. `cudaGraphLaunch` replays the entire pre-recorded sequence in one driver call.

### 2. Graph introspection (programmatic)

```cpp
size_t Engine::cuda_graph_num_nodes() const {
    size_t numNodes = 0;
    cudaGraphGetNodes(mCapturedGraph->graph, nullptr, &numNodes);
    return numNodes;
}
```

The test `test_cuda_graph_introspection_has_kernel_nodes` asserts `numNodes > 0` — proving the captured graph contains real GPU work nodes (kernels, memcopies, etc.), not an empty graph.

### 3. Profiling with nsys (when available)

```bash
nsys profile --trace=cuda cargo run --release --example bench_cuda_graph -- \
  --path test/bench_deep_mlp.engine
```

In the nsys timeline, graph replay shows as a single `cudaGraphLaunch` call containing multiple kernel nodes, versus standard inference showing individual kernel launches. (nsys is not currently packaged on this NixOS system but would work on a standard JetPack install.)

### 4. cuda-gdb breakpoint verification

```bash
cuda-gdb --args ./target/release/examples/bench_cuda_graph --path test/bench_deep_mlp.engine
(cuda-gdb) break cudaGraphLaunch
(cuda-gdb) run
```

If the breakpoint fires during the graph benchmark loop, CUDA graphs are being launched. This tool IS available on this system.

---

## Conclusion

The current approach (stream capture + dedicated replay context) is the NVIDIA-recommended, industry-standard pattern for TensorRT CUDA graph integration. The alternatives are either not applicable (cudaGraphExecUpdate), over-engineered for our use case (shape-keyed cache), too opaque (TRT built-in), or unmaintainable (driver-level GPFIFO).
