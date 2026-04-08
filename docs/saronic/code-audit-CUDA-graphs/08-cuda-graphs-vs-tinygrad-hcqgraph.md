# CUDA Graphs vs TinyGrad HCQGraph — Same Idea, Different Layers

Both CUDA Graphs (what libinfer uses) and TinyGrad's `@TinyJit` + `HCQGraph` (what our `NV=1` backend uses) solve the same problem: **eliminate per-iteration CPU dispatch overhead by pre-building the GPU command stream once and replaying it.**

The difference is what layer of the stack they operate at.

---

## The GPFIFO mental model

On NVIDIA GPUs, the CPU talks to the GPU through a ring buffer called the **GPFIFO** (General Purpose FIFO). Each ring entry is one 8-byte pointer:

```
GPFIFO ring (in GPU-visible memory)
┌──────────┬──────────┬──────────┬───┐
│ entry[0] │ entry[1] │ entry[2] │...│
└──────────┴──────────┴──────────┴───┘
     │           │
     ▼           ▼
  push buf 0  push buf 1     ← each points to a "push buffer" = GPU method stream
  (WAIT+EXEC   (WAIT+EXEC       containing the actual commands
   +SIGNAL)     +SIGNAL)
```

The CPU writes a GPFIFO entry, updates the GPPut register, does a memory barrier, then writes the **doorbell** (MMIO at offset `0x90`). The doorbell wakes the GPU's Host interface, which reads the new ring entries and feeds the push buffer methods into the PBDMA engine.

---

## TinyGrad HCQGraph: bare-metal, one GPFIFO entry for N kernels

With `@TinyJit` + `NV=1`, TinyGrad operates at the bare-metal level — it writes GPU methods (QMD descriptors, semaphore waits/signals) directly into push buffers and manages the GPFIFO ring itself.

**Without graph (per-kernel dispatch):**
```
Python realize() loop:
  kernel 0 → build push buf → write GPFIFO[0] → doorbell
  kernel 1 → build push buf → write GPFIFO[1] → doorbell
  kernel 2 → build push buf → write GPFIFO[2] → doorbell
  ...
  kernel N → build push buf → write GPFIFO[N] → doorbell

Cost: N push buffer constructions + N GPFIFO writes + N doorbells + full Python overhead per kernel
```

**With HCQGraph (graph replay):**
```
Once (capture):
  Concatenate all N kernels' WAIT+EXEC+SIGNAL into ONE push buffer
  bind() copies it to a GPU hw_page

Every iteration (replay):
  Patch 3 words (kickoff, timeline_wait, timeline_signal) in the hw_page
  Write GPFIFO[put] → single 8-byte ptr to the entire push buffer
  Write GPPut
  dmb sy
  Doorbell

Cost: 3 word patches + 1 GPFIFO write + 1 doorbell
```

The push buffer itself has all N kernels' worth of GPU methods. The GPFIFO entry just says "start here, run this many dwords." The GPU's Host reads through the entire push buffer sequentially — WAIT, EXEC, SIGNAL, WAIT, EXEC, SIGNAL, ... — processing all N kernels from that one ring entry.

Real example: GPT-2 on Orin has 254 kernels in 4 graph batches → **4 GPFIFO entries + 4 doorbells** instead of 254 + 254.

---

## CUDA Graphs (TensorRT): same idea, through the CUDA runtime

With TensorRT's `enqueueV3()`, you don't touch the GPFIFO yourself. The call goes:

```
enqueueV3()
  → TRT internal: bind shapes, select algorithms, resolve workspaces
  → TRT calls cuLaunchKernel() N times (one per internal op)
    → CUDA driver: build push buffer method headers, write GPFIFO entries
    → CUDA driver: doorbell (batched, but still multiple entries)
```

Each `enqueueV3()` invocation does significant CPU work before anything reaches the GPFIFO. The CUDA driver is smarter than one-entry-per-kernel (it batches), but you still get:
- TRT shape binding + algorithm selection on each call
- N `cuLaunchKernel` driver calls
- Driver-level GPFIFO management overhead

With `cudaGraphLaunch()`:

```
cudaGraphLaunch(exec, stream)
  → CUDA driver: submit pre-built command buffer
  → (effectively) one GPFIFO submission for the entire captured graph
  → doorbell
```

The driver already has the complete command stream from capture. There is no shape binding, no algorithm selection, no per-kernel driver calls. The work that used to happen on every enqueue was done once during `cudaGraphInstantiate()`.

---

## Your question: does it only save the GPFIFO pointer step?

No. The GPFIFO consolidation (one entry instead of many) is real, but it's the *least* of the savings. Here's the full stack of what gets eliminated:

### What CUDA Graphs skip on each iteration

| Layer | Standard `enqueueV3()` | `cudaGraphLaunch()` | Saved? |
|-------|----------------------|---------------------|--------|
| **TRT shape binding** | Resolves tensor shapes, selects execution path | Skipped — shapes frozen at capture | ✅ biggest win for small models |
| **TRT algorithm dispatch** | cuDNN heuristic/workspace selection per layer | Skipped — algorithms frozen | ✅ |
| **TRT workspace management** | Internal memory pool bookkeeping | Skipped | ✅ |
| **N × cuLaunchKernel** | N driver calls, each validates args + builds methods | Skipped — methods pre-built | ✅ |
| **Driver GPFIFO writes** | Multiple ring entries (batched, but still multiple) | One entry for entire graph | ✅ |
| **Doorbell MMIO writes** | Multiple (driver batches, but >1) | One | ✅ minor |

For a **tiny model** (like the benchmark's 3-layer network, 18µs standard), the TRT overhead per-enqueue completely dominates GPU compute time. The 2.69x speedup (18µs → 6.8µs) comes primarily from skipping TRT's internal dispatch logic, not from saving GPFIFO entries.

For a **large model** (say, 10ms of GPU compute), both paths spend ~the same time on actual GPU work. The CPU dispatch overhead (even without graphs) is a small fraction of total time. The speedup approaches 1.0x.

### What TinyGrad HCQGraph skips (for comparison)

| Layer | Per-kernel dispatch | HCQGraph replay | Saved? |
|-------|-------------------|-----------------|--------|
| **Python schedule + realize** | Full Python interpreter overhead per kernel | Skipped entirely | ✅ biggest win |
| **Push buffer construction** | Build method headers (WAIT+EXEC+SIGNAL) per kernel | Skipped — pre-built in hw_page | ✅ |
| **N × GPFIFO writes** | One ring entry per kernel | One ring entry for all N kernels | ✅ |
| **N × doorbells** | One MMIO write per kernel | One MMIO write total | ✅ |
| **Variable patching** | N/A (rebuilt from scratch) | 3 words patched in pre-built buffer | ✅ |

Same pattern: the lowest-level savings (GPFIFO consolidation) are real but dwarfed by the higher-level savings (Python overhead, push buffer construction).

---

## The deeper parallel

Both systems do the same three things:

1. **Capture:** Record the entire computation graph as a fixed sequence of GPU commands  
   - TinyGrad: `@TinyJit` warmup → `HCQGraph.__init__()` builds the push buffer  
   - CUDA Graphs: `cudaStreamBeginCapture` → `enqueueV3` → `EndCapture` → `Instantiate`

2. **Freeze:** The command stream becomes a read-only blob in GPU-visible memory  
   - TinyGrad: `bind()` copies push buffer to `hw_page`; only 3 symbolic values are mutable  
   - CUDA Graphs: `cudaGraphExec_t` is an opaque driver-side command buffer

3. **Replay:** Kick the frozen blob with minimal CPU work  
   - TinyGrad: patch 3 words → 1 GPFIFO entry → 1 doorbell  
   - CUDA Graphs: `cudaGraphLaunch()` → driver submits pre-built commands → doorbell

The fundamental insight is identical: **if the shape of computation doesn't change between iterations, don't rebuild the commands.** Both systems trade flexibility (no dynamic shapes, no conditional execution within the graph) for deterministic, minimal-overhead replay.

TinyGrad does it at the push buffer level because it owns the entire GPU interface. CUDA Graphs does it at the driver API level because TensorRT doesn't own the GPFIFO. Same optimization, different abstraction layers.
