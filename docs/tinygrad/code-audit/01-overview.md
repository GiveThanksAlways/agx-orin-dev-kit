# How We Got Tegra Running in Tinygrad

**Branch:** `agx-orin-tegra-nv` at `859575081`
**Base:** `upstream/master` at `713b322e7`

---

## The Problem

Tinygrad's NV backend has two interfaces for talking to NVIDIA GPUs:
- **NVKIface** — talks to the RM (Resource Manager) kernel driver via `/dev/nvidiactl`
- **PCIIface** — talks to PCI BARs directly via `/dev/nvidia0`

Both assume the GPU is a discrete PCIe card managed by `nvidia.ko`. On the Jetson Orin, the GPU is an integrated part of the SoC (ga10b, Ampere SM 8.7) managed by completely different kernel drivers: `nvgpu.ko` for GPU control and `nvmap.ko` for memory allocation. Different device files, different ioctls, different object model. Neither existing interface can initialize.

The rest of the NV backend — QMD construction, GPFIFO command submission, HCQ graph replay, shader compilation — is GPU-generation-specific, not driver-specific. It all works fine on Orin's Ampere cores once you can actually allocate memory and set up channels. The gap is purely at the kernel interface layer.

## The Solution

Add a third interface, `NVGPUIface`, that translates tinygrad's RM-style API calls into nvgpu/nvmap equivalents. Put it in `tinygrad/runtime/support/nv/nvgpudev.py`, matching the existing `nvdev.py` pattern. The selection logic in `ops_nv.py` tries `NVGPUIface` → `NVKIface` → `PCIIface` in order; on a Jetson, NVGPUIface succeeds (finds `/dev/nvgpu/igpu0/ctrl`), on desktop it fails instantly and falls through.

## Background: How the Desktop NV Backend Works

Tinygrad's NV backend uses NVIDIA's RM object model. `NVDevice.__init__` creates a tree of objects:

```
root (NV01_ROOT_CLIENT)
  └── device (NV01_DEVICE_0)
        ├── subdevice (NV20_SUBDEVICE_0) — for control commands
        ├── virtmem (NV01_MEMORY_VIRTUAL) — virtual address space
        ├── vaspace (FERMI_VASPACE_A) — page tables
        └── channel_group (KEPLER_CHANNEL_GROUP_A)
              ├── ctxshare (FERMI_CONTEXT_SHARE_A)
              ├── compute_gpfifo (AMPERE_CHANNEL_GPFIFO_A)
              │     └── compute_obj (AMPERE_COMPUTE_B)
              └── dma_gpfifo (AMPERE_CHANNEL_GPFIFO_A)
                    └── dma_obj (AMPERE_DMA_COPY_B)
```

Each `rm_alloc(parent, class, params)` returns an integer handle. `rm_control(handle, cmd, params)` sends control commands. On desktop, these map 1:1 to RM ioctls. On Tegra, NVGPUIface intercepts every `rm_alloc` and `rm_control` call and translates it to the nvgpu equivalent (or returns a synthetic handle for RM concepts that don't exist in nvgpu).

## Background: How nvgpu Differs from RM

RM is a monolithic object manager, everything goes through `NV_ESC_RM_ALLOC` and `NV_ESC_RM_CONTROL` on a single fd. nvgpu exposes separate device files with specialized ioctls:

| Concept | RM (desktop) | nvgpu (Tegra) |
|---------|-------------|---------------|
| Control | `/dev/nvidiactl` → `NV_ESC_RM_ALLOC` | `/dev/nvgpu/igpu0/ctrl` → `ALLOC_AS`, `OPEN_TSG`, `OPEN_CHANNEL` |
| Memory | nvidia-uvm.ko or RM alloc | `/dev/nvmap` → `CREATE` → `ALLOC` → `GET_FD` → mmap |
| Address space | RM handle | AS fd from `ALLOC_AS` |
| Channel group | RM handle (TSG) | TSG fd from `OPEN_TSG` |
| Channel | RM handle | Channel fd from `OPEN_CHANNEL`, then `SETUP_BIND` |
| Engine binding | RM alloc of compute/DMA class | `ALLOC_OBJ_CTX` on channel fd |
| GPU VA mapping | RM `MAP_MEMORY` | `MAP_BUFFER_EX` on AS fd |
| Doorbell | PCI BAR MMIO at BAR0 + offset | mmap ctrl fd → write `work_submit_token` to offset 0x90 |

nvgpu uses 5 ioctl magic bytes: `'G'` (ctrl), `'A'` (address space), `'T'` (TSG), `'H'` (channel), `'N'` (nvmap), each on its own fd.

## The Three Bugs

### 1. GPFIFO Buffer Sizing

Desktop allocates a single 3MB `gpfifo_area` buffer and puts both channels' rings + USERD pages inside it at different offsets. nvgpu's `SETUP_BIND` maps the **entire** dmabuf into the channel's internal GPU VA. With 3MB, this consumed enough channel VA that the GR context allocation (`ALLOC_OBJ_CTX`) had no room → kernel WARNING → CE halt → system freeze.

Fix: allocate 64KB for `gpfifo_area` (just enough for the CPU-side view), then create per-channel small nvmap dmabufs for the GPFIFO (entries × 8 bytes) and USERD (4KB). `MAP_FIXED` overlays them at the correct offsets within the gpfifo_area's CPU mmap. nvgpu sees small dmabufs, tinygrad sees the same contiguous layout it expects.

`ops_nv.py` hands us fixed offsets it picked for this channel: `params.gpFifoOffset` (GPFIFO) and `params.userdOffset[0]` (USERD), both relative to `gpfifo_area`'s base. Our job is to make sure a CPU read/write at those exact addresses hits the per-channel dmabuf pages the GPU is bound to.

**BEFORE — Desktop (discrete GPU, RM): one buffer, GPU sees all of it.**

```text
gpfifo_area — single ~3 MB allocation
cpu_base -->┌─────────────────────────────────────────────────┐
            │                                                 │
            │  ┌──────────────┐      ┌────────────┐           │
            │  │    GPFIFO    │      │   USERD    │           │
            │  └──────────────┘      └────────────┘           │
            │  ^                     ^                        │
            │  gpfifo_offset         userd_offset             │
            │                                                 │
            └─────────────────────────────────────────────────┘
```

**AFTER — Dev kit (Orin, nvgpu): same offsets, GPFIFO & USERD are per-channel dmabufs.**

```text
gpfifo_area — 64 KB CPU mmap (virtual addresses in our process)
cpu_base -->┌─────────────────────────────────────────────────┐
            │                                                 │
            │  ╔══════════════╗      ╔════════════╗           │
            │  ║    GPFIFO    ║      ║   USERD    ║           │  PTEs here
            │  ║ (gpfifo_fd)  ║      ║ (userd_fd) ║           │  were rewritten
            │  ╚══════════════╝      ╚════════════╝           │  by MAP_FIXED
            │  ^                     ^                        │  to point at
            │  gpfifo_offset         userd_offset             │  the per-channel
            │  (same VA as before)   (same VA as before)      │  dmabuf pages
            │                                                 │
            └─────────────────────────────────────────────────┘

SETUP_BIND tells the GPU:
  "this channel's GPFIFO lives in gpfifo_fd, USERD lives in userd_fd."
```

`ops_nv.py` never changes — it writes GPFIFO entries at `cpu_base + gpfifo_off` and GP_PUT at `cpu_base + userd_off`. Those are just virtual addresses; `MAP_FIXED` rewired their PTEs so the DRAM underneath is now the dmabuf pages `SETUP_BIND` also gave the GPU.

Layered view (Desktop / RM) — one allocation, both page tables wired up by RM:

```text
   ops_nv.py writes to VA (cpu_base + gpfifo_off)
   |
   v
   +---------------------------------------------------+
   |  CPU page table                                   |
   |    VA (gpfifo_off)  -->  page Pa                  |   <- PTE from RM_ALLOC(gpfifo_area)
   +---------------------------------------------------+
                              |
                              v
   +---------------------------------------------------+
   |  DRAM                                             |
   |    page Pa   [ GPFIFO entries ]                   |   (one physical page, shared between CPU and GPU)
   +---------------------------------------------------+
                              ^
                              |
   +---------------------------------------------------+
   |  GPU page table                                   |
   |    GPU_VA_gpfifo  -->  page Pa                    |   <- PTE from RM_ALLOC(gpfifo_area)
   +---------------------------------------------------+
                              ^
                              |
   GPU engine reads from GPU_VA_gpfifo
```

One RM call produced both PTEs for the same physical page. No stitching, no MAP_FIXED — the kernel did it all in one shot.

Layered view (Orin / nvgpu) — same shape, but we had to stitch it ourselves:

```text
   ops_nv.py writes to VA (cpu_base + gpfifo_off)
   |
   v
   +---------------------------------------------------+
   |  CPU page table                                   |
   |    VA (gpfifo_off)  -->  page Pb                  |   <- PTE from MAP_FIXED(gpfifo_fd)
   +---------------------------------------------------+
                              |
                              v
   +---------------------------------------------------+
   |  DRAM                                             |
   |    page Pb   [ GPFIFO entries ]                   |   (one physical page, shared between CPU and GPU)
   +---------------------------------------------------+
                              ^
                              |
   +---------------------------------------------------+
   |  GPU page table                                   |
   |    GPU_VA_gpfifo  -->  page Pb                    |   <- PTE from SETUP_BIND(gpfifo_fd)
   +---------------------------------------------------+
                              ^
                              |
   GPU engine reads from GPU_VA_gpfifo
```

Both PTEs were programmed from the same `gpfifo_fd`, so they land on the same physical page. The CPU store is immediately visible to the GPU. Same end-state as the desktop layered view — just reached by two separate ioctls (`MAP_FIXED` for CPU, `SETUP_BIND` for GPU) instead of one `RM_ALLOC`.

Submit hot path — two writes into two different mappings:

```text
   CPU                                          GPU
   ---                                          ---
   1. append entries at cpu_base+gpfifo_off     |
   2. bump GP_PUT   at cpu_base+userd_off       |   (GPU doesn't know yet)
                                                |
   3. write token -> BAR[0x90] -----------------+--> "go read GP_PUT"
                                                |
                                                v
                                      GPU reads USERD.GP_PUT,
                                      then fetches GPFIFO entries
```

**Explain like I'm five.** Imagine `gpfifo_area` is a big empty coloring book (64 KB). `ops_nv.py` has a dumb rule: "I will always write my to-do list at page 3, and my 'new stuff ready!' flag at page 7." It doesn't know or care what kind of paper is in the book.

On desktop, all the pages are the same paper, so that works fine. On Tegra, the GPU kernel (`nvgpu`) only accepts its own special per-channel paper (dmabufs), and if you hand it the *whole* coloring book it burns up all the channel's memory space and crashes.

So we do a sleight of hand: keep the coloring book, but use `MAP_FIXED` to swap out just pages 3 and 7 with the real GPU-approved paper. Now:
- `ops_nv.py` still writes to "page 3" and "page 7" — same code, same pointer math, nothing to change.
- The GPU reads from the two small dmabufs, which are exactly the pages the CPU just wrote to.
- The doorbell ("go look!") is a totally separate thing — a button on a different board (the usermode BAR), not a page in the coloring book. You press it once after writing, and the GPU wakes up.

### 2. CWD Race (QMD Signal Path)

On desktop, signals can be embedded in the QMD as "release semaphores" — the GPU's CWD (Compute Work Distributor) writes the signal value after the kernel completes. In graph replay, `HCQGraph._apply_var_vals` patches the release payload in the QMD before each submission, then writes the doorbell.

On desktop, the doorbell goes through PCIe BAR0 (~1-2µs round-trip), giving the CWD time to finish processing the previous submission's QMD releases. On Tegra, the MMIO doorbell is nanosecond-latency (SoC fabric, no PCIe), so the GPU can start reading the next QMD before the CWD finishes the previous release — a TOCTOU race on the payload field. Observed as `val=198 instead of 200` in test_exec_2_kernels_100_times.

Fix: `_nvgpu_signal = True` forces the signal through the GPFIFO pushbuffer path (`NVC56F_SEM_ADDR_LO` + `SEM_EXECUTE`), which serializes correctly via the Host. The `dependent_qmd0` kernel chaining that makes graph replay fast is completely unaffected — only the final timeline signal per graph execution changes path.

### 3. 40-bit VA Windows

Desktop GPUs have 48-bit GPU virtual address spaces. Tinygrad places shared-memory and local-memory windows at `0x729400000000` / `0x729300000000`. Orin has a 40-bit GPU VA space (1TB), so those addresses are out of range.

Fix: use `0xFE00000000` / `0xFD00000000` — near the top of 40-bit range, above normal allocations.

## What Changed (Files)

| File | Lines | What |
|------|-------|------|
| `tinygrad/runtime/support/nv/nvgpudev.py` | +236 (new) | NVGPUIface: rm_alloc, rm_control, alloc, free, device_fini |
| `tinygrad/runtime/autogen/tegra_36.py` | +1798 (new, autogen) | Fully autogenerated structs + ioctl callables from L4T r36.4.4 UAPI headers |
| `tinygrad/runtime/autogen/__init__.py` | +5 | Autogen recipe: local headers from `extra/tegra_gpu_driver/` |
| `tinygrad/runtime/ops_nv.py` | +17/−8 (net +9) | NVGPUIface in _select_iface, signal guard, VA windows, gpfifo sizing |
| `.github/workflows/autogen.yml` | +1/−1 | Add `tegra_36` to CI autogen regeneration line |
| `extra/tegra_gpu_driver/` | +4333 (8 files, new) | L4T r36 UAPI headers: nvgpu, nvmap (matches `extra/hip_gpu_driver/` pattern) |

Total counted lines (sz.py): +188 token-lines (nvgpudev.py = 181). Autogen and vendored headers excluded by convention. Upstream master is already at 24,270 / 24,000 budget.

## Development History

### Phase 1 — Reverse-Engineering the ioctl Interface

No public documentation exists for driving ga10b compute from userspace without CUDA. Starting from zero:

1. Downloaded L4T r36.4.4 BSP source (`public_sources.tbz2`)
2. Read kernel source for nvgpu and nvmap to understand the ioctl interface
3. Identified UAPI headers: `nvgpu.h`, `nvgpu-ctrl.h`, `nvgpu-as.h`, `nvgpu-event.h`, `nvgpu-nvs.h`, `nvgpu-uapi-common.h`, `nvmap.h`
4. Checked headers into `extra/tegra_gpu_driver/` (matching the `extra/hip_gpu_driver/` and `extra/qcom_gpu_driver/` pattern) plus a `nvmap_extras.h` stub for kernel-internal constants (`NVMAP_HEAP_IOVMM`, cache flags) not exposed in the uapi header
5. Decoded ioctl magic bytes by reading the kernel's `_IOC` encoding — strace only shows raw 32-bit ioctl numbers, not the decomposed magic/nr/dir/size
6. Wrote standalone Python tests calling each ioctl in isolation
7. Discovered the channel pipeline: ALLOC_AS → OPEN_TSG → CREATE_SUBCONTEXT → OPEN_CHANNEL → AS_BIND → TSG_BIND → WDT → SETUP_BIND → ALLOC_OBJ_CTX

### Phase 2 — Memory Coherence

1. Proved CPU↔GPU memory coherence via dual-mmap test (write from CPU at ptr A, read from CPU at ptr B backed by the same physical page)
2. Discovered `NVMAP_HANDLE_INNER_CACHEABLE` is 17× faster than `WRITE_COMBINE` for CPU-read buffers — ARM IO coherency on Orin (AMBA CHI) lets the GPU snoop the CPU L2 cache
3. Built the `_nvmap_buf()` helper: CREATE → ALLOC → GET_FD pipeline

### Phase 3 — Command Submission

1. Mapped USERD and GPFIFO ring to CPU via dmabuf mmap
2. Discovered doorbell: write `work_submit_token` to offset 0x90 in the ctrl fd's mmap
3. Built push buffer + QMD V03, dispatched a compute kernel from userspace
4. Confirmed execution by polling a semaphore release from CPU

### Phase 4 — NVGPUIface Integration

1. Mapped every RM class to its nvgpu equivalent
2. Found and root-caused the GPFIFO buffer sizing bug (kernel source audit of `nvgpu_gmmu_map()`)
3. Implemented the MAP_FIXED overlay technique
4. Discovered the CWD race, confirmed with timing instrumentation, implemented GPFIFO signal path
5. Set 40-bit VA windows

### Phase 5 — Autogen Migration

1. Replaced hand-rolled ioctl structs with autogenerated `tegra_36.py` (libclang, matching tinygrad's existing autogen pattern for `nv_570.py` / `nv_580.py`)
2. Caught two silent regressions caused by ctypes ignoring unknown kwargs in struct constructors:
   - `NVGPU_GPU_IOCTL_GET_CHARACTERISTICS`: autogen field names are `gpu_characteristics_buf_size` / `gpu_characteristics_buf_addr` (not `buf_size` / `buf_addr`). Old names silently dropped → kernel got zeros → GPU characteristics struct never populated.
   - `NVGPU_AS_IOCTL_ALLOC_SPACE`: `offset` lives inside a union (`o_a`). Passing `offset=` as a kwarg is silently ignored. Fixed via `__payload` pattern — construct struct, set `rsv.o_a.offset` explicitly, then pass to the ioctl callable.
3. Verified autogen determinism: delete `tegra_36.py` → regenerate → md5 matches (`2f0a4f64`).

## Reading Order

1. **04-tldr.md** — one-page summary (good for PR description)
2. **01-overview.md** — this file
3. **02-full-audit-line-by-line.md** — every line of every changed file, annotated
4. **03-PR-extra-notes.md** — PR description, test results, reviewer concerns, risk assessment
4. **PR-handmade-only.md** — handwritten development notes
