# tegradev.py — Line-by-Line Code Review

Every line of `tinygrad/runtime/support/nv/tegradev.py` (292 lines) annotated.
This is the **only new file** in the PR.

---

## Lines 1-8: Imports

```python
from __future__ import annotations
import os, ctypes, contextlib, fcntl, mmap
from dataclasses import dataclass
from tinygrad.runtime.autogen import nv_570 as nv_gpu
from tinygrad.runtime.support.c import _IOW, _IOWR
from tinygrad.runtime.support.hcq import HCQBuffer, MMIOInterface, FileIOInterface
from tinygrad.runtime.support.system import MAP_FIXED
from tinygrad.helpers import round_up, to_mv
```

**Why each import:**
- `os` — `open()` for device files, `close()` for cleanup
- `ctypes` — struct definitions for kernel ioctl data
- `contextlib` — `suppress()` in cleanup paths
- `fcntl` — raw `ioctl()` call for `NVMAP_IOC_FREE` (the one ioctl that doesn't use `_IOWR`)
- `mmap` — `PAGESIZE`, `PROT_*`, `MAP_SHARED` constants
- `dataclass` — `TegraMem` metadata
- `nv_570 as nv_gpu` — RM class constants (NV01_DEVICE_0, AMPERE_COMPUTE_B, etc.)
- `_IOW, _IOWR` — tinygrad's ioctl callable builders from `c.py`
- `HCQBuffer, MMIOInterface, FileIOInterface` — HCQ buffer/MMIO types
- `MAP_FIXED` — platform-specific mmap constant
- `round_up, to_mv` — utility helpers

**REVIEW NOTE:** All imports are used. No dead imports. `fcntl` is needed only
for the `_NVMAP_FREE` ioctl (line 280) which passes the handle as an integer
value, not a struct — doesn't fit the `_IOW` pattern.

**🔧 POTENTIAL IMPROVEMENT:** Could `_NVMAP_FREE` use `_IO` from `c.py` instead?
The `_IO` function exists in `c.py` but passes `None` as struct type. Would need
testing — `NVMAP_IOC_FREE` passes the handle as the ioctl arg (third parameter
to `fcntl.ioctl`), not in a struct buffer. The current approach works but is the
one place we bypass tinygrad's ioctl abstraction.

---

## Lines 10-11: Struct Factory

```python
def _ct(fields):
  return type("_s", (ctypes.Structure,), {"_fields_": fields})
```

**Why:** Creates anonymous ctypes Structure classes from field lists. Avoids
defining 16 named classes. Every struct in this file is used exactly once by
one ioctl callable.

**Style:** Matches tinygrad convention — compact, no docstrings on internal
helpers. The name `_ct` follows their pattern of short private helpers.

---

## Lines 13-57: nvgpu_gpu_characteristics (BIG struct)

```python
_nvgpu_gpu_characteristics = _ct([
  ("arch", ctypes.c_uint32), ("impl", ctypes.c_uint32), ...
  # 60+ fields, ~230 bytes
])
```

**Why a full struct?** The kernel's `GET_CHARACTERISTICS` ioctl writes the
**entire** struct to userspace. If we truncated it, the kernel would write past
our buffer boundary → memory corruption. The struct must match the kernel's
`sizeof(struct nvgpu_gpu_characteristics)` exactly.

**Fields we actually READ (7 used, rest are for layout):**

| Field | Where Used | Purpose |
|---|---|---|
| `compute_class` | `__init__` L130 | 0xc7c0 = AMPERE_COMPUTE_B |
| `gpfifo_class` | `__init__` L130 | 0xc76f |
| `dma_copy_class` | `__init__` L130 | 0xc7b5 = AMPERE_DMA_COPY_B |
| `num_gpc` | `rm_control` L218 | GPC count for topology |
| `num_tpc_per_gpc` | `rm_control` L219 | TPC count per GPC |
| `sm_arch_warp_count` | `rm_control` L221 | Warps per SM |
| `sm_arch_sm_version` | `rm_control` L222 | 0x807 = SM 8.7 |

**🔧 POTENTIAL IMPROVEMENT:** This struct is 57 lines and most fields exist
only for layout correctness. Options:
1. **Keep as-is** — correct, matches kernel header, easy to verify.
2. **Use `ctypes.c_byte * sizeof_total`** — shorter but lose field names.
3. **Trim to just used fields with padding** — error-prone if kernel changes.

**RECOMMENDATION:** Keep as-is. The struct was verified against the L4T r36.4.4
kernel header (`include/uapi/linux/nvgpu-ctrl.h`). A reviewer can verify any
field against that header. Trimming risks getting offsets wrong.

---

## Lines 58-97: Small Structs + Ioctl Callables

### Structs (lines 58-88)

Each struct maps to one kernel ioctl:

| Struct | Size | Ioctl | Magic |
|---|---|---|---|
| `_nvgpu_gpu_get_characteristics` | 16B | G:5 | GET_CHARACTERISTICS wrapper |
| `_nvmap_handle` | 8B | N:0, N:15 | CREATE / GET_FD (union) |
| `_nvmap_alloc` | 20B | N:3 | ALLOC (physical backing) |
| `_nvgpu_alloc_as` | 56B | G:8 | Address space creation |
| `_nvgpu_as_bind_channel` | 4B | A:1 | Bind channel to AS |
| `_nvgpu_as_alloc_space` | 24B | A:6 | Reserve VA range |
| `_nvgpu_as_map_buffer_ex` | 40B | A:7 | Map dmabuf → GPU VA |
| `_nvgpu_as_unmap_buffer` | 8B | A:5 | Unmap GPU VA |
| `_nvgpu_open_tsg` | 24B | G:9 | Open TSG (scheduling group) |
| `_nvgpu_tsg_bind_channel_ex` | 24B | T:11 | Bind channel to TSG |
| `_nvgpu_tsg_create_subctx` | 16B | T:18 | Create subcontext |
| `_nvgpu_open_channel` | 4B | G:11 | Open channel |
| `_nvgpu_alloc_obj_ctx` | 16B | H:108 | Allocate engine context |
| `_nvgpu_setup_bind` | 104B | H:128 | Setup GPFIFO + userd + doorbell |
| `_nvgpu_channel_wdt` | 8B | H:119 | Watchdog timer control |

**All 15 structs are used.** There are no unused structs.

**REVIEW NOTE:** These are the kernel structs we actually need from the 39 ioctls
we reverse-engineered. The other 24 ioctls (e.g., ZCULL, GET_TPC_MASKS,
CLK_GET_RANGE, REGISTER_BUFFER, etc.) are not needed by tinygrad.

### Ioctl Callables (lines 90-97)

```python
NVGPU_GET_CHARS    = _IOWR('G', 5,   _nvgpu_gpu_get_characteristics)
NVGPU_ALLOC_AS     = _IOWR('G', 8,   _nvgpu_alloc_as)
...
```

**Why callable ioctls?** `_IOWR('G', 5, struct)` returns a `functools.partial`
that, when called as `NVGPU_GET_CHARS(fd, **kwargs)`, constructs the struct,
calls `fcntl.ioctl`, and returns the struct. This is tinygrad's standard pattern
from `c.py`.

**16 ioctl callables** — matches the 15 structs plus `_NVMAP_FREE` which is
a special case (line 97: raw ioctl number, no struct).

```python
_NVMAP_FREE = (ord('N') << 8) | 4  # _IO('N', 4): handle as integer value
```

**Why special?** `NVMAP_IOC_FREE` is `_IO('N', 4)` with direction=NONE, size=0.
The nvmap handle is passed directly as the ioctl argument — not in a struct
buffer. This doesn't fit `_IOW`/`_IOWR` which expect a struct.

---

## Lines 98-103: Constants + _nvmap_buf Helper

```python
_NVMAP_HEAP_IOVMM, _NVMAP_WC, _NVMAP_CACHED, _NVMAP_TAG = (1 << 30), 1, 2, 0x0900
```

- `_NVMAP_HEAP_IOVMM` — SMMU-managed heap (the only heap type we use)
- `_NVMAP_WC` — write-combine caching (for uncached/GPFIFO buffers)
- `_NVMAP_CACHED` — inner-cacheable (for compute buffers; 17x faster reads)
- `_NVMAP_TAG` — 0x0900 subsystem tag in bits [31:16] of alloc flags. Silences
  a kernel warning if tag is zero. Value is arbitrary (matches CUDA's usage).

```python
def _nvmap_buf(nvmap_fd, size, cache_flags, align=4096):
  c = NVMAP_CREATE(nvmap_fd, size=size)
  NVMAP_ALLOC(nvmap_fd, handle=c.handle, heap_mask=_NVMAP_HEAP_IOVMM,
              flags=(_NVMAP_TAG << 16) | cache_flags, align=align)
  return c.handle, NVMAP_GET_FD(nvmap_fd, handle=c.handle).size
```

**Three ioctls in sequence:** CREATE (handle) → ALLOC (physical pages) → GET_FD (dmabuf fd).

**Return:** `(handle, dmabuf_fd)`. The `.size` field of GET_FD's return struct
is actually the dmabuf fd — the kernel reuses the `_nvmap_handle` struct as a
union: `size` on input becomes `fd` on output from GET_FD.

**Why this helper?** Called 3 times: once in `alloc()`, twice in `rm_alloc()`
(for per-channel ring + userd buffers). Avoids repeating the 3-step pipeline.

---

## Lines 105-113: TegraMem Dataclass

```python
@dataclass(eq=False)
class TegraMem:
  handle: int = 0        # nvmap handle (kernel tracking)
  dmabuf_fd: int = -1    # dmabuf file descriptor (for mmap + GPU map)
  gpu_va: int = 0        # GPU virtual address (from MAP_BUFFER_EX)
  size: int = 0          # allocation size
  cpu_addr: int = 0      # CPU virtual address (from mmap)
  hMemory: int = 0       # synthetic RM handle (for gpfifo_area lookup)
```

**Why `eq=False`?** Default dataclass `__eq__` compares all fields. We use
`meta in self._allocs` (identity, not value), so default `object.__eq__`
(identity comparison) is correct.

**`hMemory`:** Maps TegraMem to tinygrad's RM handle namespace. When
`rm_alloc(AMPERE_CHANNEL_GPFIFO_A)` is called, it needs to find the gpfifo_area
buffer by its hObjectBuffer handle. `hMemory` is assigned in `alloc()` and
looked up in `rm_alloc()`.

---

## Lines 115-140: TegraIface.__init__

```python
class TegraIface:
  _nvmap_fd, _ctrl_fd, _chars = -1, -1, None   # class-level singletons
```

**Class-level state:** nvmap_fd, ctrl_fd, and GPU characteristics are shared
across all TegraIface instances (there's only one iGPU). This matches nvgpu's
single-device model.

```python
  def __init__(self, dev, device_id):
    if device_id != 0: raise RuntimeError(...)
    if TegraIface._chars is None:
      if not os.path.exists("/dev/nvgpu/igpu0/ctrl"):
        raise FileNotFoundError("/dev/nvgpu/igpu0/ctrl")  # ← makes _select_iface skip us
      TegraIface._nvmap_fd = os.open("/dev/nvmap", os.O_RDWR | os.O_SYNC)
      TegraIface._ctrl_fd = os.open("/dev/nvgpu/igpu0/ctrl", os.O_RDWR)
      chars = _nvgpu_gpu_characteristics()
      NVGPU_GET_CHARS(TegraIface._ctrl_fd, buf_size=ctypes.sizeof(chars),
                      buf_addr=ctypes.addressof(chars))
      TegraIface._chars = chars
```

**Flow:** On first init, open device files + query GPU characteristics. On
subsequent inits (second device init), reuse cached data.

**`O_SYNC` on nvmap:** Ensures write ordering to nvmap device. Standard
for memory allocator device files.

**FileNotFoundError:** This is what makes `_select_iface` skip TegraIface on
desktop — the `/dev/nvgpu/igpu0/ctrl` file doesn't exist there.

```python
    self.dev, self.device_id = dev, device_id
    chars = TegraIface._chars
    self.compute_class = chars.compute_class    # 0xc7c0
    self.gpfifo_class = chars.gpfifo_class      # 0xc76f
    self.dma_class = chars.dma_copy_class       # 0xc7b5
    self.viddec_class = None                    # no video decoder on Tegra
    self._hcnt = 0x10000                        # synthetic handle counter
    self._as_fd, self._tsg_fd, self._subctx_veid = -1, -1, 0
    self._ch_fds: dict[int, int] = {}           # handle → channel fd
    self._ws_tokens: dict[int, int] = {}        # handle → work_submit_token
    self.root, self.gpu_instance = self._nh(), 0
    self._allocs: list[TegraMem] = []
```

**`_hcnt`:** Synthetic RM handle counter starting at 0x10000. Every `rm_alloc`
returns a unique handle. These handles are only used for tinygrad's internal
bookkeeping (parent references, channel lookups).

**`_ch_fds` / `_ws_tokens`:** Maps from synthetic channel handle to the real
kernel fd and doorbell token. Needed because tinygrad calls `rm_control(channel,
GET_WORK_SUBMIT_TOKEN)` later.

---

## Lines 142-145: _nh (Handle Generator)

```python
  def _nh(self) -> int:
    self._hcnt += 1
    return self._hcnt
```

Monotonic counter. Simple, no collision risk.

---

## Lines 147-196: rm_alloc (Resource Manager Translation)

This is the core translation layer. Tinygrad calls `rm_alloc(parent, class, params)`
for every RM resource. TegraIface maps each class to nvgpu equivalents:

### Stub classes (line 150-152)

```python
if clss in (nv_gpu.NV01_DEVICE_0, nv_gpu.NV20_SUBDEVICE_0, ...):
  return handle  # no-op, just return a handle
```

**8 classes stubbed:** Device hierarchy containers, memory descriptors, root
client. These exist in the RM object model but have no nvgpu equivalent — the
nvgpu driver doesn't have an object hierarchy.

### NV01_MEMORY_VIRTUAL → ALLOC_AS (lines 154-158)

```python
if clss == nv_gpu.NV01_MEMORY_VIRTUAL:
  self._as_fd = NVGPU_ALLOC_AS(self._ctrl_fd, flags=2,
    va_range_start=(1 << 21), va_range_end=(1 << 40) - (1 << 21)).as_fd
  for wva in [0xFD00000000, 0xFE00000000]:
    NVGPU_AS_ALLOC_SP(self._as_fd, pages=0x40000000 // mmap.PAGESIZE,
                      page_size=mmap.PAGESIZE, flags=1, offset=wva)
  return handle
```

**`flags=2`:** UNIFIED_VA mode (single 40-bit address space for GPU+CPU).

**VA range:** `0x200000` to `0xFFFFE00000` (2MB to ~1TB minus 2MB). PDE-aligned.

**Window reservations:** Reserves 1GB at `0xFD00000000` (local memory window)
and `0xFE00000000` (shared memory window). `flags=1` = FIXED offset. These are
GPU-internal address ranges for shared/local memory — if user allocations land
here, the GPU faults.

**Why 40-bit?** The ga10b has a 40-bit GPU VA space (`gpu_va_bit_count=40`),
unlike desktop GPUs which use 48 or 56 bits. The window addresses `0xFD/FE...`
fit within 40 bits.

### KEPLER_CHANNEL_GROUP_A → OPEN_TSG (lines 160-162)

```python
if clss == nv_gpu.KEPLER_CHANNEL_GROUP_A:
  self._tsg_fd = NVGPU_OPEN_TSG(self._ctrl_fd).tsg_fd
  return handle
```

TSG (Timeslice Group) = scheduling entity. One TSG per device.

### FERMI_CONTEXT_SHARE_A → CREATE_SUBCONTEXT (lines 164-166)

```python
if clss == nv_gpu.FERMI_CONTEXT_SHARE_A:
  self._subctx_veid = NVGPU_TSG_SUBCTX(self._tsg_fd, type=1,
                                         as_fd=self._as_fd).veid
  return handle
```

`type=1` = ASYNC subcontext. Returns a VEID (Virtual Engine ID).

### gpfifo_class → Channel Pipeline (lines 168-196)

This is the most complex part — 6 ioctls in exact order:

```python
# 1. Open channel
ch_fd = NVGPU_OPEN_CH(self._ctrl_fd, channel_fd=-1).channel_fd

# 2. Bind channel to address space
NVGPU_AS_BIND_CH(self._as_fd, channel_fd=ch_fd)

# 3. Bind channel to TSG
NVGPU_TSG_BIND_CH(self._tsg_fd, channel_fd=ch_fd,
                  subcontext_id=self._subctx_veid)

# 4. Disable watchdog timer
NVGPU_CH_WDT(ch_fd, wdt_status=1)  # 1 = disable
```

**Order matters.** CUDA does it this way: AS bind before TSG bind. Reversing
causes EINVAL.

```python
# 5. Extract params from tinygrad's gpfifo allocation
gpfifo_entries, gpfifo_buf_handle, gpfifo_va, userd_off = ...
if params is not None:
  gpfifo_va = params.gpFifoOffset
  gpfifo_entries = params.gpFifoEntries
  gpfifo_buf_handle = params.hObjectBuffer
  userd_off = params.userdOffset[0]
```

**Params bridge:** Tinygrad passes RM-style `AMPERE_CHANNEL_GPFIFO_A` params.
We extract what we need: ring buffer location, entry count, backing buffer handle.

```python
# Find the gpfifo_area allocation by its RM handle
gpfifo_area_mem = next((m for m in self._allocs if m.hMemory == gpfifo_buf_handle), None)
```

**`hMemory` lookup:** This connects the channel setup to the gpfifo_area buffer
allocated earlier in `NVDevice.__init__`.

```python
# 6. Create per-channel small buffers (CRITICAL — see Phase 4 learning doc)
ring_sz = gpfifo_entries * 8
_, ring_fd = _nvmap_buf(self._nvmap_fd, ring_sz, _NVMAP_WC)
_, userd_fd = _nvmap_buf(self._nvmap_fd, 4096, _NVMAP_WC)

setup = NVGPU_CH_SETUP_BIND(ch_fd,
  num_gpfifo_entries=gpfifo_entries,
  gpfifo_dmabuf_fd=ring_fd,
  userd_dmabuf_fd=userd_fd,
  flags=(1 << 3) | (1 << 1))   # USERMODE_SUPPORT | DETERMINISTIC
```

**Why separate small buffers?** The nvgpu kernel maps the ENTIRE dmabuf into
GPU VA space. If we pass tinygrad's 64KB gpfifo_area, the kernel maps all 64KB,
consuming GPU VA space and causing the GR context allocation to fail (system
freeze). Per-channel small buffers (ring: entries×8 bytes, userd: 4KB) avoid this.

**FLAGS:** `(1 << 3) | (1 << 1)` = 0x0A = USERMODE_SUPPORT | DETERMINISTIC.
Both are REQUIRED — kernel returns EINVAL without DETERMINISTIC when USERMODE is set.

```python
# MAP_FIXED overlays — make tinygrad's cpu_view() work
cpu_base = gpfifo_area_mem.cpu_addr
FileIOInterface._mmap(cpu_base + (gpfifo_va - gpfifo_area_mem.gpu_va), ring_sz,
                      mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED | MAP_FIXED, ring_fd, 0)
FileIOInterface._mmap(cpu_base + userd_off, 4096,
                      mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED | MAP_FIXED, userd_fd, 0)
```

**MAP_FIXED overlays:** Tinygrad expects a single contiguous gpfifo_area buffer.
MAP_FIXED replaces specific pages within that mmap with the per-channel dmabuf
pages. Now CPU reads/writes go to the same physical pages the GPU sees.

```python
self._ch_fds[handle] = ch_fd
self._ws_tokens[handle] = setup.work_submit_token
```

Saves the channel fd and doorbell token for later use.

### compute_class / dma_class → ALLOC_OBJ_CTX (lines 192-196)

```python
if clss in (self.compute_class, nv_gpu.AMPERE_COMPUTE_B,
            self.dma_class, nv_gpu.AMPERE_DMA_COPY_B):
  ch_fd = self._ch_fds.get(parent, -1)
  NVGPU_CH_ALLOC_OBJ(ch_fd, class_num=<compute or dma class>)
  return handle
```

Binds the GR (compute) or CE (copy) engine to the channel. `parent` is the
channel handle returned from the gpfifo alloc above.

---

## Lines 200-247: rm_control (RM Control Translation)

Maps RM control commands to Tegra equivalents or stubs:

### PERF_BOOST → sysfs devfreq (lines 201-206)

```python
if cmd == nv_gpu.NV2080_CTRL_CMD_PERF_BOOST:
  try:
    with open(".../max_freq") as f: mx = f.read().strip()
    with open(".../min_freq", "w") as f: f.write(mx)
  except OSError: pass
  return params
```

Sets GPU to max frequency via sysfs. `try/except` because sysfs may not be
writable (permissions). Best-effort.

### GET_WORK_SUBMIT_TOKEN → cached token (lines 208-210)

```python
if cmd == nv_gpu.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN:
  params.workSubmitToken = self._ws_tokens.get(obj, 0)
  return params
```

Returns the doorbell token from SETUP_BIND (saved earlier).

### GR_GET_INFO → characteristics fields (lines 212-226)

```python
info_map = {
  NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS: chars.num_gpc,
  NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC: chars.num_tpc_per_gpc,
  NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC: 2,   # hardcoded
  NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM: chars.sm_arch_warp_count,
  NV2080_CTRL_GR_INFO_INDEX_SM_VERSION: chars.sm_arch_sm_version,
}
```

Translates GR topology queries to values from GET_CHARACTERISTICS.

**`NUM_SM_PER_TPC: 2`** — hardcoded. ga10b has 2 SMs per TPC (verified from
hardware). This isn't in the characteristics struct.

**🔧 NOTE:** If this ever needs to support a different Tegra GPU (e.g., Thor),
this value would need to change. For Orin-only, it's correct.

### GPU_GET_CLASSLIST → known classes (lines 228-235)

```python
known = [self.compute_class, self.gpfifo_class, self.dma_class, nv_gpu.TURING_USERMODE_A]
```

Returns the 4 classes we support. `TURING_USERMODE_A` enables tinygrad's
usermode submit detection.

### GPU_GET_GID_INFO → synthetic GID (lines 237-241)

```python
params.length = 16
for i in range(16): params.data[i] = (0x4A + i) & 0xFF
```

Returns a synthetic 16-byte GPU ID. Tinygrad uses this for peer identification.
The bytes 0x4A..0x59 are arbitrary but deterministic.

**🔧 POTENTIAL IMPROVEMENT:** Could return a real identifier (e.g., hash of
chipname from characteristics). Low priority — only matters for multi-GPU
which Tegra doesn't have.

### Implicit stubs (line 247)

```python
return params   # everything else: no-op
```

All unhandled commands (GPFIFO_SCHEDULE, FB_FLUSH_GPU_CACHE, SM errors, etc.)
return params unchanged. This is correct because:
- GPFIFO_SCHEDULE: auto-scheduled on nvgpu
- FB_FLUSH_GPU_CACHE: IO-coherent on Orin (no flush needed)
- SM error states: no RM debugger on Tegra

---

## Lines 249-252: setup_usermode

```python
def setup_usermode(self):
  addr = FileIOInterface._mmap(0, 0x10000, mmap.PROT_READ | mmap.PROT_WRITE,
                               mmap.MAP_SHARED, self._ctrl_fd, 0)
  return 0, MMIOInterface(addr, 0x10000, fmt='I')
```

Maps the ctrl fd's usermode register page. The kernel's `gk20a_ctrl_dev_mmap()`
maps `g->usermode_regs_bus_addr` — physical MMIO registers including the
doorbell at offset 0x90.

Returns `(handle=0, mmio)`. The handle isn't used; the MMIOInterface is stored
as `NVDevice.gpu_mmio` and indexed as `gpu_mmio[0x90 // 4]` for doorbell writes.

---

## Lines 254-255: setup_vm / setup_gpfifo_vm (No-ops)

```python
def setup_vm(self, vaspace): pass
def setup_gpfifo_vm(self, gpfifo): pass
```

On desktop, these register buffers with UVM. On Tegra, the unified memory
model means no separate UVM registration is needed. The GPU AS was already
set up in `rm_alloc(NV01_MEMORY_VIRTUAL)`.

---

## Lines 257-272: alloc (Memory Allocation)

```python
def alloc(self, size:int, host=False, uncached=False, cpu_access=False, **kwargs) -> HCQBuffer:
  alloc_align = mmap.PAGESIZE if (uncached or host) else ((2 << 20) if size >= (8 << 20) else mmap.PAGESIZE)
  size = round_up(size, alloc_align)
  cache = _NVMAP_WC if (uncached or host) else _NVMAP_CACHED
```

**Alignment logic:** Small buffers get 4KB alignment. Large buffers (≥8MB) get
2MB alignment for huge page mapping. Write-combine for uncached/host buffers,
inner-cacheable for compute buffers.

**Why CACHED for compute?** Phase 2 benchmarking showed INNER_CACHEABLE gives
17x faster CPU reads (11.8 GB/s vs 691 MB/s) with identical write perf. IO
coherence on Orin means no explicit cache flushes needed.

```python
  handle, dmabuf_fd = _nvmap_buf(self._nvmap_fd, size, cache, alloc_align)

  gpu_va = 0
  if self._as_fd >= 0:
    gpu_va = NVGPU_AS_MAP_BUF(self._as_fd, compr_kind=-1,
                               dmabuf_fd=dmabuf_fd, page_size=mmap.PAGESIZE).offset
```

**GPU mapping:** Maps the dmabuf into the GPU's address space. `compr_kind=-1`
= no compression. Returns the GPU VA (allocated top-down by the kernel).

```python
  addr = FileIOInterface._mmap(gpu_va or 0, size, mmap.PROT_READ | mmap.PROT_WRITE,
                               mmap.MAP_SHARED | (MAP_FIXED if gpu_va else 0), dmabuf_fd, 0)
  if gpu_va and addr != gpu_va:
    addr = FileIOInterface._mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE,
                                 mmap.MAP_SHARED, dmabuf_fd, 0)
```

**CPU mapping strategy:** Try MAP_FIXED at the GPU VA first (so CPU VA = GPU VA,
simplifying debugging). If that fails (address already taken), fall back to
kernel-chosen address.

**Why try MAP_FIXED?** Tinygrad's PCIIface does the same thing — it tries to
make CPU and GPU addresses match. This isn't required for correctness but helps
with debugging and profiling.

```python
  meta = TegraMem(handle=handle, dmabuf_fd=dmabuf_fd, gpu_va=gpu_va, size=size,
                  cpu_addr=addr, hMemory=self._nh())
  self._allocs.append(meta)
  return HCQBuffer(va_addr=gpu_va, size=size, meta=meta,
                   view=MMIOInterface(addr, size, fmt='B'), owner=self.dev)
```

**`hMemory=self._nh()`:** Assigns an RM handle to this allocation so it can be
found later by `rm_alloc` when setting up channels.

---

## Lines 274-285: free (Memory Cleanup)

```python
def free(self, mem:HCQBuffer):
  meta = mem.meta
  if meta.gpu_va and self._as_fd >= 0:
    with contextlib.suppress(OSError): NVGPU_AS_UNMAP_BUF(...)
  if meta.cpu_addr:
    with contextlib.suppress(Exception): FileIOInterface.munmap(...)
  if meta.dmabuf_fd >= 0:
    with contextlib.suppress(OSError): os.close(meta.dmabuf_fd)
  if meta.handle and self._nvmap_fd >= 0:
    h = meta.handle if meta.handle < 0x80000000 else meta.handle - 0x100000000
    with contextlib.suppress(OSError): fcntl.ioctl(self._nvmap_fd, _NVMAP_FREE, h)
  if meta in self._allocs: self._allocs.remove(meta)
```

**Cleanup order:** GPU unmap → CPU unmap → close dmabuf fd → free nvmap handle.
Reverse of allocation order.

**`suppress(OSError)`:** During shutdown, resources may already be cleaned up
by the kernel. Suppressing errors prevents crash-on-exit.

**Handle sign conversion (line 280):** nvmap handles can have bit 31 set (e.g.,
`0x80000d4c`). Python's `fcntl.ioctl` expects a signed int. Convert u32→s32.

---

## Lines 287-288: map / sleep (No-ops)

```python
def map(self, mem:HCQBuffer): pass    # peer mapping — single GPU, no-op
def sleep(self, tm:int): pass          # signal polling sleep — no-op
```

`map` is for multi-GPU peer access. Tegra has one GPU.
`sleep` is called during signal wait loops. No-op is valid; NVKIface also does nothing.

---

## Lines 290-292: device_fini (Shutdown)

```python
def device_fini(self):
  if TegraIface._ctrl_fd >= 0: os.close(TegraIface._ctrl_fd)
  if TegraIface._nvmap_fd >= 0: os.close(TegraIface._nvmap_fd)
  TegraIface._ctrl_fd, TegraIface._nvmap_fd, TegraIface._chars = -1, -1, None
```

Closes device file descriptors and resets class state. Called during
`HCQCompiled.finalize()`.

**🔧 POTENTIAL IMPROVEMENT:** Doesn't close channel fds, TSG fd, or AS fd.
These are leaked to the kernel on process exit (which cleans them up). For
clean shutdown, could iterate `self._ch_fds` and close them. Low priority —
process exit cleanup is sufficient.
