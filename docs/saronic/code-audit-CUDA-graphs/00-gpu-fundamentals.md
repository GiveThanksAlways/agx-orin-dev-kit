# GPU Architecture from First Principles

This document explains what happens between writing `engine.infer()` in Rust and actual multiply-accumulate instructions firing on the GPU. It covers the hardware primitives that CUDA Graphs and tinygrad's HCQGraph both optimize over.

---

## Part 1: The CPU-GPU split

A GPU is not a "faster CPU." It is a separate processor with its own instruction set, its own memory, and its own execution model. The CPU cannot call a GPU function the way it calls a C function. Instead, it must:

1. Write a description of the work into memory the GPU can see.
2. Tell the GPU "there is new work to read."
3. Wait for the GPU to signal completion.

Every layer of GPU software — from raw register pokes to `enqueueV3()` to `model.forward()` — exists to make step 1 easier for programmers while doing it efficiently in hardware. Understanding this three-step structure is the key to understanding dispatch overhead and why CUDA Graphs exist.

---

## Part 2: GPU hardware — Streaming Multiprocessors

### The execution unit: SM

An NVIDIA GPU is built from **Streaming Multiprocessors (SMs)**. The Orin's GA10B GPU has **16 SMs** (Ampere architecture, SM 8.7). Each SM contains:

- **128 CUDA cores** (FP32 ALUs) — these do the actual arithmetic
- **4 Tensor Cores** — specialized matrix multiply-accumulate units (16×16 FP16 → FP32)
- **A register file** — 256 KB, shared among all threads on that SM
- **Shared memory / L1 cache** — 128 KB configurable split between shared memory and L1
- **Warp schedulers** — hardware units that pick which group of 32 threads runs next

### The execution model: warps

Threads on a GPU execute in groups of 32 called **warps**. All 32 threads in a warp execute the same instruction at the same time (SIMT — Single Instruction, Multiple Threads). An SM can hold multiple warps resident simultaneously (up to 48 on Ampere) and switch between them every cycle with zero overhead — this hides memory latency.

A **thread block** (CUDA's name) or **CTA** (Cooperative Thread Array, NVIDIA's hardware name) is a group of warps that share the SM's shared memory and can synchronize with `__syncthreads()`. A kernel launch specifies a **grid** of thread blocks; the GPU's GPC (Graphics Processing Cluster) distributes blocks across SMs.

### Why this matters for dispatch

Each kernel launch requires the GPU hardware to:
- Allocate register file space on target SMs for the kernel's thread blocks
- Configure shared memory partitioning
- Load the kernel's instructions (SASS binary) into the SM instruction cache
- Set up the grid of CTAs and begin scheduling warps

This setup is driven by a data structure called the **QMD**.

---

## Part 3: Queue Meta Descriptor (QMD)

The QMD is the fundamental unit of GPU work submission. It is a **64-byte (Volta+) or 256-byte hardware data structure** that tells the GPU everything it needs to launch one kernel:

```
QMD (Queue Meta Descriptor)
┌─────────────────────────────────────────────────┐
│ Program address         — where the SASS binary lives in GPU memory       │
│ Grid dimensions         — (gridDimX, gridDimY, gridDimZ) thread blocks    │
│ Block dimensions        — (blockDimX, blockDimY, blockDimZ) threads/block │
│ Shared memory size      — bytes of shared memory per block                │
│ Register count          — registers per thread                            │
│ Constant buffer address — pointer to kernel arguments (cbuf0)             │
│ Barrier count           — number of named barriers for __syncthreads      │
│ SM priority, QOS class  — scheduling hints                                │
│ ...                                                                       │
└─────────────────────────────────────────────────┘
```

When you call `cuLaunchKernel()` in the CUDA driver, the driver:
1. Fills in a QMD with the kernel's parameters
2. Writes the QMD into a **push buffer** (described below)
3. Submits the push buffer to the GPU via the GPFIFO

When tinygrad's NV backend launches a kernel, it does the same thing — but writes the QMD directly into its own push buffer, bypassing the CUDA driver entirely.

The QMD is the "contract" between CPU and GPU. The CPU says "here is what I want you to compute." The GPU's Copy Engine or Compute Engine reads the QMD and sets up the SM accordingly.

---

## Part 4: The command submission path — GPFIFO and push buffers

### The GPFIFO ring buffer

The GPU has a hardware unit called the **Host Interface** that reads commands from the CPU. The CPU communicates with this unit through a ring buffer in GPU-visible memory called the **GPFIFO** (General Purpose FIFO):

```
              CPU side                                  GPU side
         ┌──────────────┐                         ┌──────────────┐
         │ Application  │                         │ Host         │
         │   (Rust/C++) │                         │ Interface    │
         │              │                         │              │
         │  writes to   │                         │  reads from  │
         │  GPFIFO ring │     shared memory       │  GPFIFO ring │
         │  ──────────► │ ◄─────────────────────► │ ◄─────────── │
         │              │                         │              │
         │  writes      │                         │  feeds into  │
         │  doorbell    │ ─────── MMIO ─────────► │  PBDMA       │
         └──────────────┘                         └──────────────┘
```

The GPFIFO is an array of 8-byte entries. Each entry is a pointer to a **push buffer** plus a length field:

```
GPFIFO entry (8 bytes):
┌────────────────────────────────────────────────┐
│ [63:40] GPU virtual address of push buffer     │
│ [39:32] reserved                               │
│ [31:0]  length in dwords (4-byte units)        │
└────────────────────────────────────────────────┘

GPFIFO ring (Orin: 0x400 entries = 1024 slots, in 0x10000 bytes of GPU memory):
┌────────┬────────┬────────┬────────┬─────┬────────┐
│ GP[0]  │ GP[1]  │ GP[2]  │ GP[3]  │ ... │GP[3FF] │
└────────┴────────┴────────┴────────┴─────┴────────┘
  ▲ GPGet                     ▲ GPPut
  (GPU reads here)            (CPU writes here)
```

The CPU maintains a **GPPut** pointer (which slot to write next). The GPU maintains a **GPGet** pointer (which slot to read next). They form a classic producer-consumer ring.

### Push buffers — the actual command stream

Each GPFIFO entry points to a **push buffer**: a contiguous block of GPU-visible memory containing **methods** — 32-bit command words that the GPU's PBDMA (Push Buffer DMA) engine interprets. Methods are (address, data) pairs that write to GPU engine registers:

```
Push buffer structure:
┌──────────────────────────────────────┐
│ METHOD: WAIT semaphore (timeline)    │  ← wait for previous work to finish
│ METHOD: SET_QMD (kernel descriptor)  │  ← the QMD for kernel 0
│ METHOD: LAUNCH (execute the QMD)     │  ← tell the compute engine to run it
│ METHOD: SIGNAL semaphore (timeline)  │  ← notify: kernel 0 is done
│                                      │
│ METHOD: WAIT semaphore (timeline)    │  ← wait for kernel 0 to finish
│ METHOD: SET_QMD (kernel descriptor)  │  ← the QMD for kernel 1
│ METHOD: LAUNCH                       │  ← tell the compute engine to run it
│ METHOD: SIGNAL semaphore (timeline)  │  ← notify: kernel 1 is done
│ ...                                  │
└──────────────────────────────────────┘
```

Each entry in the push buffer is a **GPU method** — a write to a specific register address on the GPU engine. The PBDMA reads these sequentially and executes them. The WAIT/SIGNAL pattern using methods is how the GPU orders dependent kernel launches without CPU involvement.

### The doorbell — waking the GPU

After writing a GPFIFO entry and updating GPPut, the CPU must notify the GPU. This happens via an **MMIO write** to the **doorbell register** at offset `0x90` in the GPU's BAR0 (or the Tegra GPU MMIO region on Orin):

```c
// Tinygrad NV backend (ops_nv.py line ~127):
dev.gpu_mmio[0x90 // 4] = gpfifo_token  // MMIO doorbell write

// This is a store to a memory-mapped GPU register.
// The GPU's Host Interface sees this write and begins
// reading new GPFIFO entries starting from the old GPGet.
```

On Orin (Tegra / unified memory), the GPFIFO and push buffers are in **system memory** that both CPU and GPU can access directly (no PCIe). The doorbell is still MMIO because it's a GPU control register, not data memory.

On discrete GPUs, the GPFIFO and push buffers can be in GPU VRAM or in system memory mapped through PCIe BAR regions.

### The complete launch sequence

To launch one kernel, the full hardware path is:

```
1. CPU: Write QMD + methods into push buffer         (~100-500 ns)
2. CPU: Write 8-byte GPFIFO entry pointing to push buf (~10 ns)
3. CPU: Update GPPut                                    (~10 ns)
4. CPU: Memory barrier (dmb sy on ARM / mfence on x86)  (~10 ns)
5. CPU: Write doorbell MMIO register at offset 0x90     (~100-200 ns)
6. GPU: Host Interface wakes, reads GPFIFO[GPGet...]    (~200-500 ns)
7. GPU: PBDMA reads push buffer, processes methods       (~100-300 ns)
8. GPU: Compute engine processes QMD, dispatches CTAs    (~1-5 µs)
9. GPU: SMs execute the kernel                          (varies)
```

Steps 1-5 happen on the CPU. Steps 6-9 happen on the GPU. The gap between step 5 and step 9 is the **kernel launch latency** — typically 3-10 µs on Orin for a warm kernel.

---

## Part 5: Semaphores and timeline synchronization

### GPU semaphores

A **semaphore** on the GPU is a 64-bit value in GPU-visible memory. The GPU hardware can atomically:
- **Wait** on a semaphore: stall the engine until `mem[addr] >= expected_value`
- **Signal** a semaphore: write a new value to `mem[addr]`

These are hardware operations — no CPU involvement. They are encoded as methods in push buffers.

### Timeline semaphores

A **timeline semaphore** is a monotonically increasing 64-bit counter used to order work across kernel launches. Each kernel launch gets a timeline value:

```
Timeline semaphore at GPU virtual address 0x1000:

Time ──────────────────────────────────────────────►

          kernel 0           kernel 1           kernel 2
       ┌───────────┐     ┌───────────┐     ┌───────────┐
WAIT:  │ sem >= 0   │     │ sem >= 1   │     │ sem >= 2   │
EXEC:  │ (compute)  │     │ (compute)  │     │ (compute)  │
SIGNAL:│ sem := 1   │     │ sem := 2   │     │ sem := 3   │
       └───────────┘     └───────────┘     └───────────┘
```

Kernel 1 won't start until kernel 0 signals `sem := 1`. This creates a strict ordering without CPU intervention — the GPU hardware evaluates the WAIT condition by polling the memory location.

### Cross-engine synchronization

NVIDIA GPUs have multiple engines that operate in parallel:
- **Compute engines** (CE) — run CUDA kernels
- **Copy engines** (DMA) — run memory copies (cudaMemcpyAsync)
- **Graphics engine** — runs rendering pipelines

Semaphores allow ordering across engines. For example, "copy engine must finish uploading input data before compute engine runs the kernel" — the copy engine signals a semaphore, and the compute engine's push buffer contains a WAIT on that same semaphore.

### How CUDA streams map to this

A CUDA **stream** is a software abstraction over one or more hardware engines. Work within a stream is ordered (serialized). Work across streams can execute concurrently. Under the hood, the CUDA driver uses timeline semaphores to enforce intra-stream ordering and inter-stream dependencies:

```
CUDA Stream A:  cuLaunchKernel(k1) → cuLaunchKernel(k2)

Driver generates push buffer:
  WAIT  timeline_A >= 4     ← k1 waits for previous work on stream A
  QMD   k1
  LAUNCH
  SIGNAL timeline_A := 5    ← k1 done

  WAIT  timeline_A >= 5     ← k2 waits for k1
  QMD   k2
  LAUNCH
  SIGNAL timeline_A := 6    ← k2 done
```

The CPU never has to check whether k1 finished before launching k2. The GPU's own semaphore mechanism handles it.

---

## Part 6: Memory hierarchy

### Orin's unified memory architecture

The Jetson AGX Orin is a **SoC (System on Chip)**. Unlike discrete GPUs connected via PCIe, the CPU and GPU share the same physical DRAM:

```
┌─────────────────────────────────────────────────────────┐
│                    LPDDR5 (64 GB)                       │
│                                                         │
│          Shared physical memory                         │
│                                                         │
├──────────────────────┬──────────────────────────────────┤
│    CPU view          │        GPU view                  │
│                      │                                  │
│  Cortex-A78AE ×12   │   GA10B (16 SMs)                 │
│  L1: 64KB/core      │   L1/SMEM: 128KB/SM              │
│  L2: 2 MB (shared)  │   L2: 4 MB (shared across SMs)   │
│  via SMMU            │   via GPU MMU                     │
│                      │                                  │
│  Virtual addr space  │   Virtual addr space             │
│  (mapped to DRAM)    │   (mapped to same DRAM)          │
└──────────────────────┴──────────────────────────────────┘
```

This means:
- **No PCIe copies needed.** A CPU pointer and GPU pointer can refer to the same physical page.
- **The GPFIFO, push buffers, and semaphores all live in shared DRAM.** No DMA transfer needed to send commands.
- **Cache coherence is partial.** CPU and GPU have separate cache hierarchies. The `dmb sy` (data memory barrier) on the CPU side ensures stores are visible before the doorbell poke. The GPU's L2 can snoop CPU-written data, but there may be coherence penalties.

### GPU memory hierarchy per-SM

```
Register file (256 KB per SM)           ← fastest: 0 cycle latency
        │
    Shared memory / L1 cache (128 KB)   ← ~20 cycle latency
        │
    L2 cache (4 MB total, shared)       ← ~200 cycle latency
        │
    DRAM (LPDDR5, 204.8 GB/s peak)     ← ~500+ cycle latency
```

Kernel performance depends on keeping data in the fastest level. QMD fields like `SharedMemorySize` and `RegisterCount` directly control how the hardware partitions these resources per thread block.

---

## Part 7: What CUDA runtime and driver abstract

### Layer 1: CUDA Driver API (`cuLaunchKernel`)

The driver takes a kernel function handle, grid/block dimensions, shared memory size, stream, and kernel arguments. It:

1. Looks up the kernel's SASS binary address in GPU memory
2. Fills in a QMD with those parameters
3. Writes WAIT + QMD + LAUNCH + SIGNAL methods into a push buffer
4. Submits the push buffer via GPFIFO + doorbell

The driver also manages:
- **Memory allocation** (`cuMemAlloc` → GPU page table updates)
- **Context state** (which GPU, which address space, which timeline)
- **Module loading** (uploading SASS binaries → mapping in GPU virtual memory)
- **Stream synchronization** (tracking timeline values, generating WAIT/SIGNAL)

### Layer 2: CUDA Runtime API (`cudaLaunchKernel`, `<<<>>>`)

A thin wrapper over the driver API that adds:
- Automatic context management (implicit primary context per GPU)
- Lazy initialization
- Texture/surface binding
- The `<<<grid, block, smem, stream>>>` syntax sugar

### Layer 3: cuDNN / cuBLAS

Libraries that select the best kernel implementation for a given operation:
- cuDNN: convolution, normalization, activation, pooling
- cuBLAS: matrix multiply (GEMM), triangular solve, etc.

These libraries maintain internal workspaces, heuristic tables, and algorithm caches. When you call `cudnnConvolutionForward()`, it:
1. Looks up the best algorithm for your tensor shapes
2. Allocates workspace memory if needed
3. Calls `cuLaunchKernel()` one or more times with the selected kernels

### Layer 4: TensorRT

TensorRT is an **inference optimizer and runtime**. It takes a neural network graph and produces a serialized "engine" that maps the network to an optimized sequence of GPU kernels. At runtime:

1. `enqueueV3(stream)` binds tensor shapes, selects execution paths, configures workspaces
2. Internally calls cuDNN/cuBLAS/custom kernels via `cuLaunchKernel()`
3. Each layer in the network may produce 1-3 kernel launches

For a 6-layer MLP, a single `enqueueV3()` call produces ~6-12 `cuLaunchKernel()` calls internally. Each of those goes through the full driver → QMD → GPFIFO → push buffer → doorbell path.

---

## Part 8: Where dispatch overhead lives

Now we can map "dispatch overhead" to specific hardware layers:

```
engine.infer() call
│
├─ [Rust FFI]          ~0.1 µs   CXX bridge, pointer marshalling
│
├─ [TensorRT]          ~5-15 µs  Shape binding, algorithm selection,
│                                 workspace management, tensor address
│                                 binding via setTensorAddress()
│
├─ [enqueueV3]         ~2-5 µs   TRT internal dispatch: iterate layers,
│                                 call cuDNN/cuBLAS for each one
│
├─ [cuLaunchKernel]    ~1-3 µs   Per kernel: QMD construction,
│   × N kernels        × N       push buffer writes, GPFIFO submission
│
├─ [GPU launch]        ~3-5 µs   Host Interface → PBDMA → QMD parse →
│                                 CTA dispatch → SM scheduling
│
└─ [GPU compute]       varies     Actual matrix multiply / convolution
                                  (the only part that does useful work)
```

For a tiny model (3-layer MLP, ~20 params), GPU compute takes ~2-3 µs. Everything above it takes ~15-25 µs. **The useful work is 10% of the total wall time.**

For the Cioffi TCN (250K params, 7 layers), GPU compute takes ~300 µs and dispatch takes ~300 µs. **Half the time is overhead.**

For YOLOv8-s at 640² (many layers, large tensors), GPU compute takes ~5 ms and dispatch takes ~0.5 ms. **Overhead is ~10%.**

The pattern: **smaller models have proportionally more dispatch overhead**, because the fixed per-launch costs are the same regardless of how much compute the kernel does.

---

## Part 9: How CUDA Graphs collapse this stack

CUDA Graph capture records the entire sequence of driver calls that happen during one `enqueueV3()`, then plays them back with a single `cudaGraphLaunch()`:

```
Capture phase (once):
  cudaStreamBeginCapture(stream)
    enqueueV3(stream)               ← TRT does all N kernel launches
      cuLaunchKernel(k1, ...)       ╮
      cuLaunchKernel(k2, ...)       │ driver records QMDs + methods
      ...                           │ into graph structure instead
      cuLaunchKernel(kN, ...)       ╯ of submitting to GPFIFO
  cudaStreamEndCapture(stream)      ← driver has the complete command stream
  cudaGraphInstantiate(&exec)       ← driver pre-builds the push buffer

Replay phase (every iteration):
  cudaGraphLaunch(exec, stream)     ← driver submits pre-built push buffer
                                       via GPFIFO + doorbell
```

What gets eliminated on each replay:

| Layer | Standard path | With CUDA Graphs |
|-------|--------------|-----------------|
| TRT shape binding + algorithm selection | ~5-15 µs every call | Done once at capture |
| N × cuLaunchKernel (QMD construction) | ~1-3 µs × N | Done once at capture |
| N × push buffer writes | N submissions | One pre-built submission |
| N × GPFIFO entries | Multiple ring entries | One (or few) entries |
| N × doorbell writes | Multiple MMIO | One MMIO |

The pre-built push buffer already contains all N kernels' QMDs, WAIT/SIGNAL semaphore methods, and launch commands. The GPU's PBDMA reads through it sequentially, processing all kernels from a single GPFIFO submission.

### What remains on each replay

- `cudaGraphLaunch()` itself: ~2-5 µs (driver submits the pre-built buffer)
- GPU launch latency for the first kernel: ~3-5 µs
- GPU compute: same as always

Everything else is gone. This is why the benchmark shows 2.65× speedup on small models — the dispatch overhead that used to dominate is eliminated.

---

## Part 10: How tinygrad HCQGraph does the same thing differently

Tinygrad's `NV=1` backend doesn't use the CUDA runtime at all. It talks to the GPU hardware directly:

1. Maps the GPU's MMIO registers into userspace
2. Allocates GPU memory through the kernel driver (Tegra DRM or NVIDIA UVM)
3. Writes QMDs and methods directly into push buffers
4. Manages the GPFIFO ring and doorbell itself

With `@TinyJit`, tinygrad's HCQGraph does capture/replay at the push buffer level:

```
Capture (first two iterations):
  Python runs the computation graph
  For each kernel:
    Build QMD + WAIT + LAUNCH + SIGNAL methods
    Write to push buffer
    Submit via GPFIFO + doorbell

After capture (HCQGraph.__init__):
  Concatenate ALL kernels' methods into ONE push buffer
  Identify 3 symbolic values that change per-iteration:
    - kickoff_value (signals "new graph started")
    - timeline_wait (which timeline point to wait for)
    - timeline_signal (which timeline point to signal)
  Copy the push buffer to a hardware page (hw_page)

Replay (every subsequent iteration):
  Patch 3 words in hw_page (the symbolic values)     ← ~50 ns
  Write 1 GPFIFO entry pointing to the hw_page       ← ~10 ns
  Update GPPut                                        ← ~10 ns
  dmb sy                                              ← ~10 ns
  Write doorbell                                      ← ~100 ns
  Total CPU work: ~200 ns
```

The replay cost is essentially zero CPU work — three memory stores, one GPFIFO entry, one doorbell. Everything else was pre-built during capture.

### The fundamental optimization is identical

Both CUDA Graphs and HCQGraph implement the same insight:

> **If the computation doesn't change between iterations, don't rebuild the command stream. Build it once, replay it forever.**

The difference is abstraction level:
- **CUDA Graphs** operate at the driver API level. The driver records and replays `cuLaunchKernel` calls.
- **HCQGraph** operates at the push buffer level. Tinygrad records and replays raw GPU methods.

HCQGraph has lower replay overhead (~200 ns vs ~2-5 µs) because it skips the driver entirely. But it requires tinygrad to manage QMDs, semaphores, GPFIFO, and memory allocation — all things the CUDA driver normally handles.

CUDA Graphs have higher replay overhead but work with any CUDA library (TensorRT, cuDNN, PyTorch) without requiring knowledge of their internal kernel launches.

---

## Glossary

| Term | Definition |
|------|-----------|
| **SM** | Streaming Multiprocessor — the basic compute unit containing CUDA cores, tensor cores, register file, shared memory, and warp schedulers |
| **Warp** | Group of 32 threads that execute in lockstep (SIMT) |
| **CTA** | Cooperative Thread Array — CUDA's "thread block." A group of warps sharing an SM's shared memory |
| **QMD** | Queue Meta Descriptor — hardware data structure describing one kernel launch (program address, grid dims, registers, shared memory, etc.) |
| **GPFIFO** | General Purpose FIFO — ring buffer of pointers to push buffers; the CPU-to-GPU command interface |
| **Push buffer** | Contiguous GPU-visible memory containing GPU methods (register writes) that the PBDMA engine processes sequentially |
| **PBDMA** | Push Buffer DMA — GPU hardware that reads push buffers and feeds methods to compute/copy engines |
| **Doorbell** | MMIO register write that wakes the GPU's Host Interface to read new GPFIFO entries |
| **Timeline semaphore** | Monotonically increasing 64-bit counter in GPU memory used to order kernel launches without CPU involvement |
| **MMIO** | Memory-Mapped I/O — accessing hardware registers by reading/writing special memory addresses (e.g., doorbell at offset 0x90) |
| **SASS** | Shader Assembly — NVIDIA's native GPU instruction set. PTX compiles to SASS. |
| **Host Interface** | GPU hardware unit that receives doorbell interrupts and reads GPFIFO entries |
| **IExecutionContext** | TensorRT object holding mutable state (shape bindings, tensor addresses) for one inference pass. The key insight of the libinfer refactor: capture and inference must use separate contexts |
