# CUDA Graphs vs TinyGrad HCQGraph — Same Idea, Different Layers

> **Prerequisite:** [00-gpu-fundamentals.md](00-gpu-fundamentals.md) covers QMDs, GPFIFO, push buffers, semaphores, and the memory hierarchy. This document builds on those primitives.

Both CUDA Graphs (what libinfer uses) and TinyGrad's `@TinyJit` + `HCQGraph` (what our `NV=1` backend uses) solve the same problem: **eliminate per-iteration CPU dispatch overhead by pre-building the GPU command stream once and replaying it.**

The difference is what layer of the stack they operate at — and understanding that requires knowing exactly what a "GPU command" is at the hardware level.

---

## Recap: the hardware command path

From [00-gpu-fundamentals.md](00-gpu-fundamentals.md), the CPU-to-GPU path for launching one kernel is:

```
CPU: build QMD → write methods into push buffer → write GPFIFO entry → doorbell
GPU: Host Interface → PBDMA reads methods → Compute Engine processes QMD → SMs execute kernel
```

A push buffer for a single kernel contains (in method form):

```
┌──────────────────────────────────────────────────────────────────────┐
│ SEMAPHORE_A_WAIT   addr=0x1000  value=N  op=GEQ                    │  ← wait for dependency
│ INVALIDATE_SHADER_CACHES                                            │  ← ensure fresh icache
│ SET_SHADER_LOCAL_MEMORY_WINDOW                                       │  ← local mem base
│ LOAD_INLINE_QMD_DATA  (64 bytes of QMD follow)                      │  ← the kernel descriptor
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │ QMD:                                                         │   │
│   │   program_address:    0x7F00_0400_0000  (SASS binary)       │   │
│   │   grid:               (128, 1, 1)                            │   │
│   │   block:              (256, 1, 1)                            │   │
│   │   shared_mem:         4096 bytes                             │   │
│   │   register_count:     32                                     │   │
│   │   constant_buf[0]:    0x7F00_0800_0000  (kernel args)       │   │
│   │   barrier_count:      1                                      │   │
│   └─────────────────────────────────────────────────────────────┘   │
│ LAUNCH_DMA                                                          │  ← submit QMD to CE
│ SEMAPHORE_A_RELEASE  addr=0x1000  value=N+1  op=WRITE               │  ← signal completion
└──────────────────────────────────────────────────────────────────────┘
```

Every line is a **GPU method** — a (register_address, data) pair that the PBDMA writes into the target engine's register space. The QMD shown above is the exact 64-byte descriptor that the Compute Engine reads to configure its SM scheduler.

This hardware-level view is the foundation for understanding both CUDA Graphs and HCQGraph.

---

## TinyGrad HCQGraph: bare-metal push buffer replay

With `NV=1`, tinygrad talks to the GPU at the push buffer level. It writes QMDs and semaphore methods directly, manages the GPFIFO ring, and pokes the doorbell itself. No CUDA runtime. No CUDA driver (for dispatch — it still uses the kernel-mode driver for memory allocation and channel setup).

### Without graph (per-kernel dispatch)

```
Python realize() loop iteration:
  for each kernel k in [k0, k1, k2, ... kN]:
    1. Python: compute kernel args, build QMD fields            (~10-50 µs Python overhead)
    2. Python: write WAIT + QMD + LAUNCH + SIGNAL methods       (~1-5 µs memcpy)
       into push buffer in GPU-visible memory
    3. Python: write 8-byte GPFIFO[put] entry                   (~10 ns)
    4. Python: update GPPut, dmb sy, write doorbell @ 0x90      (~200 ns)

Total CPU cost per iteration: N × (Python overhead + push buffer construction + GPFIFO + doorbell)
```

The Python overhead per kernel is the bottleneck — not the GPFIFO writes. For 254 kernels (GPT-2 on Orin), the Python loop alone costs ~5-10 ms.

### With HCQGraph (graph replay)

After `@TinyJit` warmup (2 iterations to capture the graph), `HCQGraph.__init__()` does:

```python
# Pseudocode of what HCQGraph.__init__ builds:

# 1. Concatenate ALL kernels' push buffer methods into one buffer
combined_pushbuf = b""
for kernel in captured_kernels:
    combined_pushbuf += kernel.wait_method      # SEMAPHORE_A_WAIT
    combined_pushbuf += kernel.qmd_methods      # INVALIDATE + SET_SHADER + LOAD_INLINE_QMD
    combined_pushbuf += kernel.launch_method     # LAUNCH_DMA
    combined_pushbuf += kernel.signal_method     # SEMAPHORE_A_RELEASE

# 2. Identify the 3 symbolic values that change per-iteration:
#    - kickoff_value:   signals "new graph submission started"
#    - timeline_wait:   the timeline point to wait for (previous iteration's completion)
#    - timeline_signal: the timeline point to signal (this iteration's completion)
#    These are at known byte offsets within the combined push buffer.

# 3. Copy to a GPU hardware page
hw_page.write(combined_pushbuf)
```

On every subsequent iteration, replay is:

```python
# Replay: ~200 ns of CPU work total
hw_page[kickoff_offset]       = next_kickoff_value      # patch 1 word
hw_page[timeline_wait_offset] = dev.timeline_value - 1  # patch 1 word
hw_page[timeline_signal_offset] = dev.timeline_value    # patch 1 word
gpfifo_ring[put] = hw_page.gpu_addr | (len_dwords << 42)  # 1 GPFIFO entry
GPPut = (put + 1) % ring_size                             # advance ring pointer
dmb_sy()                                                   # memory barrier
mmio_write(gpu_base + 0x90, token)                         # doorbell
```

The GPU's PBDMA reads the entire combined push buffer sequentially:
```
hw_page contents (N=3 kernels shown):
┌───────────────────────────────────────┐
│ WAIT semaphore >= timeline_wait       │  ← patched each iteration
│ QMD for kernel 0                      │
│ LAUNCH kernel 0                       │
│ SIGNAL semaphore := timeline_wait+1   │
│                                       │
│ WAIT semaphore >= timeline_wait+1     │  ← internal dependency
│ QMD for kernel 1                      │
│ LAUNCH kernel 1                       │
│ SIGNAL semaphore := timeline_wait+2   │
│                                       │
│ WAIT semaphore >= timeline_wait+2     │
│ QMD for kernel 2                      │
│ LAUNCH kernel 2                       │
│ SIGNAL semaphore := timeline_signal   │  ← patched each iteration
└───────────────────────────────────────┘
```

One GPFIFO entry. One doorbell. All N kernels' QMDs and semaphore methods are pre-built in the push buffer. The GPU hardware sequences them via the WAIT/SIGNAL pairs — no CPU involvement after the doorbell.

Real example: GPT-2 on Orin has 254 kernels in 4 graph batches → **4 GPFIFO entries + 4 doorbells** instead of 254 + 254.

---

## CUDA Graphs (TensorRT): same idea, through the CUDA driver

With TensorRT's `enqueueV3()`, the software stack is much deeper. The CPU work per inference call goes through four layers before anything reaches the GPFIFO:

```
enqueueV3(stream)
  │
  ├── TensorRT runtime:
  │     for each layer in the network:
  │       1. resolve output tensor shapes from input shapes
  │       2. select cuDNN/cuBLAS algorithm (heuristic cache lookup)
  │       3. bind workspace memory
  │       4. call cuDNN/cuBLAS API (or custom kernel)
  │
  ├── cuDNN / cuBLAS:
  │     for each selected algorithm:
  │       call cuLaunchKernel(kernel, grid, block, args, smem, stream)
  │
  ├── CUDA Driver:
  │     for each cuLaunchKernel:
  │       1. validate kernel handle and arguments
  │       2. construct QMD (64 bytes)
  │       3. write WAIT + QMD + LAUNCH + SIGNAL methods into push buffer
  │       4. append GPFIFO entry (driver batches intelligently)
  │
  └── GPFIFO + doorbell (driver decides when to flush)
```

The driver is smarter than one-GPFIFO-entry-per-kernel — it batches multiple kernel launches into a single push buffer before flushing. But you still pay:
- TRT shape resolution + algorithm selection on **every** `enqueueV3()` call
- N `cuLaunchKernel()` driver calls with argument validation + QMD construction
- Driver-internal push buffer management and GPFIFO bookkeeping

### With `cudaGraphLaunch()`

```
cudaGraphLaunch(exec, stream)
  │
  └── CUDA Driver:
        1. Look up pre-built command buffer from cudaGraphExec_t
        2. Write GPFIFO entry(s) pointing to pre-built push buffer
        3. Doorbell

        Total: ~2-5 µs
```

The driver already has the complete push buffer — with all N kernels' QMDs, WAIT/SIGNAL methods, and LAUNCH commands — from when `cudaGraphInstantiate()` processed the captured graph. There is no TRT shape binding, no algorithm selection, no per-kernel driver calls.

### What gets eliminated on each replay — mapped to hardware

| Layer | What it does at hardware level | Standard path | CUDA Graph replay |
|-------|-------------------------------|--------------|-------------------|
| **TRT shape binding** | Computes input tensor dimensions that become QMD grid_dim fields | Every call | Frozen in QMDs at capture |
| **TRT algorithm selection** | Picks which SASS binary to load (QMD program_address field) | Every call | Frozen in QMDs at capture |
| **TRT workspace binding** | Sets constant_buf addresses in QMDs for workspace pointers | Every call | Frozen in QMDs at capture |
| **N × cuLaunchKernel** | Constructs N QMDs + writes N × (WAIT+QMD+LAUNCH+SIGNAL) method sequences | N constructions | Pre-built in push buffer |
| **Driver GPFIFO management** | Writes GPFIFO entries, tracks ring state | Multiple entries | One entry |
| **Doorbell** | MMIO write at offset 0x90 | Multiple (driver batches) | One |

The GPFIFO consolidation is real but minor (~100 ns saved per eliminated doorbell). The big wins are higher up the stack: TRT dispatch (~10 µs) and N × QMD construction (~1-3 µs × N).

---

## Side-by-side: what's in the push buffer

Both systems end up with the same thing: a pre-built push buffer containing GPU methods. Let's compare what a 3-kernel graph looks like at the hardware level:

### TinyGrad HCQGraph push buffer (inspectable, you own it)

```
Offset 0x000: NV_METHOD  SEMAPHORE_A_ADDR_LO  = 0x1000     ← timeline semaphore address
Offset 0x004: NV_METHOD  SEMAPHORE_A_ADDR_HI  = 0x0000
Offset 0x008: NV_METHOD  SEMAPHORE_A_PAYLOAD  = wait_val    ← PATCHED each iteration
Offset 0x00C: NV_METHOD  SEMAPHORE_A_EXECUTE  = ACQUIRE_GEQ
Offset 0x010: NV_METHOD  INVALIDATE_SHADER_CACHES_INST
Offset 0x014: NV_METHOD  SET_SHADER_LOCAL_MEM  = 0x...
Offset 0x040: NV_METHOD  LOAD_INLINE_QMD_DATA[0..15]       ← 64 bytes of QMD for kernel 0
  ...
Offset 0x080: NV_METHOD  LAUNCH_DMA
Offset 0x084: NV_METHOD  SEMAPHORE_A_PAYLOAD  = wait_val+1
Offset 0x088: NV_METHOD  SEMAPHORE_A_EXECUTE  = RELEASE_WR  ← signal kernel 0 done

Offset 0x090: ... (repeat: WAIT + QMD + LAUNCH + SIGNAL for kernel 1)
Offset 0x120: ... (repeat: WAIT + QMD + LAUNCH + SIGNAL for kernel 2)
              NV_METHOD  SEMAPHORE_A_PAYLOAD  = signal_val   ← PATCHED each iteration
```

You can read every byte. The QMD fields (program address, grid, block, registers) are visible. The semaphore addresses and values are explicit.

### CUDA Graph push buffer (opaque, driver owns it)

```
[cudaGraphExec_t internal state]
  → driver-managed push buffer at some GPU VA
  → contains the same structure:
       WAIT + QMD + LAUNCH + SIGNAL  for TRT kernel 0
       WAIT + QMD + LAUNCH + SIGNAL  for TRT kernel 1
       WAIT + QMD + LAUNCH + SIGNAL  for TRT kernel 2
  → QMDs reference cuDNN/cuBLAS SASS binaries
  → semaphore values managed by driver's stream timeline
  → NOT inspectable (driver-private memory)
```

Same hardware-level structure. Different visibility. With tinygrad you can hexdump the push buffer and see every QMD field. With CUDA Graphs the driver owns the buffer and you get `cudaGraphGetNodes()` for coarse inspection only.

---

## Comparing the replay costs — quantified

| Cost component | TinyGrad HCQGraph | CUDA Graph `cudaGraphLaunch` |
|---------------|-------------------|------------------------------|
| Semantic analysis (shape/algo) | N/A (tinygrad compiles kernels ahead of time) | N/A (frozen at capture) |
| Push buffer construction | N/A (pre-built in hw_page) | N/A (pre-built at instantiate) |
| Memory patching | 3 word stores (~50 ns) | None (driver pre-linked) |
| GPFIFO entry write | 1 entry (~10 ns) | 1+ entries (~10-50 ns) |
| Driver API overhead | None (direct MMIO) | `cudaGraphLaunch` function call + driver bookkeeping (~2-4 µs) |
| Memory barrier | 1 × `dmb sy` (~10 ns) | Internal to driver |
| Doorbell | 1 × MMIO write (~100 ns) | 1+ MMIO writes (~100-200 ns) |
| **Total CPU cost** | **~200 ns** | **~2-5 µs** |

The 10-25× difference in replay cost comes entirely from the driver layer. HCQGraph bypasses it; CUDA Graphs go through it. For most workloads this difference doesn't matter — ~3 µs per frame is negligible. It matters when you're launching thousands of graphs per second (e.g., RL environments) or when CPU time is extremely constrained.

---

## The three-phase pattern

Both systems implement the same three phases:

### Phase 1: Capture — record the computation as GPU methods

| | TinyGrad | CUDA Graphs |
|---|---------|-------------|
| **Trigger** | `@TinyJit` warmup (2 iterations) | `cudaStreamBeginCapture()` → `enqueueV3()` → `cudaStreamEndCapture()` |
| **What's recorded** | Raw push buffer bytes (QMDs + methods) | Driver-level graph of `cuLaunchKernel` calls |
| **QMD construction** | Tinygrad builds QMDs directly | CUDA driver builds QMDs during capture |

### Phase 2: Freeze — make the command stream replayable

| | TinyGrad | CUDA Graphs |
|---|---------|-------------|
| **Action** | `bind()` copies push buffer to hw_page, identifies 3 symbolic offsets | `cudaGraphInstantiate()` creates `cudaGraphExec_t` |
| **Result** | One contiguous push buffer in GPU-pinned memory | Driver-internal pre-built command buffer |
| **What's mutable** | 3 words: kickoff, timeline_wait, timeline_signal | Nothing (opaque to user) |

### Phase 3: Replay — kick the frozen commands with minimal CPU work

| | TinyGrad | CUDA Graphs |
|---|---------|-------------|
| **CPU work** | Patch 3 words → GPFIFO entry → doorbell | `cudaGraphLaunch(exec, stream)` |
| **Cost** | ~200 ns | ~2-5 µs |
| **GPU work** | PBDMA reads hw_page, processes all methods | Same PBDMA path through driver-owned buffer |

### The fundamental insight

> **If the computation graph is static, pre-build the push buffer (QMDs + semaphore methods) once. On each iteration, submit the pre-built buffer through the GPFIFO with minimal CPU patches. The GPU hardware sequences kernels via semaphore WAIT/SIGNAL — no CPU involvement after the doorbell.**

Both systems trade flexibility (no dynamic shapes, no conditional execution within the graph) for deterministic, minimal-overhead replay. The constraint is the same: **every QMD field must be identical between iterations** — same SASS binary, same grid dimensions, same tensor addresses, same shared/register allocation. If any of those change, you need a new graph.

---

## Why the dedicated replay context matters (connecting to libinfer)

The hardware insight above explains why libinfer's refactor (separate `IExecutionContext` for replay) was critical:

TensorRT's `IExecutionContext` holds the mutable state that becomes QMD fields at launch time:
- Tensor addresses → QMD `constant_buf[0]` (kernel argument pointer)
- Batch size → QMD `grid_dim_x` (number of thread blocks)
- Optimization profile → selects which SASS binary → QMD `program_address`

When `capture_cuda_graph()` captures the stream, the CUDA driver records QMDs with those specific values baked in from the context. If you then call `infer()` on the same context (changing batch size or tensor addresses), you've mutated state that was frozen into the captured graph's QMDs.

The fix: **replay uses a dedicated `IExecutionContext` whose state is never mutated after capture.** Normal inference uses `mContext` (a different object). The QMDs in the captured graph remain valid because the context they were built from is untouched.

```
mContext (normal inference):        mCapturedGraph->context (replay):
  setInputShape(batch=3)              setInputShape(batch=1)  ← frozen at capture
  setTensorAddress(new_ptr)           setTensorAddress(orig_ptr)  ← frozen
  enqueueV3(stream)                   [graph replay uses pre-built QMDs
    → driver builds fresh QMDs           that reference these frozen values]
    → submits to GPFIFO
```

The two contexts produce **different QMDs** — and that's exactly right. The pre-built graph replays the frozen QMDs. Normal inference builds fresh QMDs from the mutable context.
