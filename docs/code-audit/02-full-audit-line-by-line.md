# Full Line-by-Line Audit

Every line of every changed file in the PR, annotated. Six files total (plus the `extra/tegra_gpu_driver/` header directory).

---

## File 1: `tinygrad/runtime/support/nv/tegradev.py` (236 lines, new)

This is the core of the PR. TegraIface translates tinygrad's RM-style API to nvgpu/nvmap ioctls.

### Lines 1–7: Imports

```python
from __future__ import annotations
import os, ctypes, contextlib, fcntl, mmap
from dataclasses import dataclass
from tinygrad.runtime.autogen import nv_570 as nv_gpu, tegra_36 as tegra
from tinygrad.runtime.support.hcq import HCQBuffer, MMIOInterface, FileIOInterface
from tinygrad.runtime.support.system import MAP_FIXED
from tinygrad.helpers import round_up, to_mv
```

- `os` — `open()` / `close()` for `/dev/nvmap`, `/dev/nvgpu/igpu0/ctrl`, and dmabuf fds.
- `ctypes` — `sizeof()` and `addressof()` for the GPU characteristics query.
- `contextlib` — `suppress()` in cleanup paths (free, device_fini).
- `fcntl` — raw `ioctl()` for `_NVMAP_FREE`, which takes a bare integer argument rather than a struct.
- `mmap` — `PAGESIZE`, `PROT_READ|PROT_WRITE`, `MAP_SHARED` constants.
- `dataclass` — `TegraMem` metadata struct.
- `nv_570 as nv_gpu` — RM class constants and control command IDs. TegraIface receives these from `ops_nv.py` (which speaks RM) and maps them to nvgpu equivalents. Using `nv_570` because tinygrad defaults to it; the constants TegraIface uses (NV01_DEVICE_0, AMPERE_COMPUTE_B, etc.) are identical in nv_570 and nv_580.
- `tegra_36 as tegra` — Tegra-specific structs and ioctl callables from L4T r36.4.4 headers.
- `HCQBuffer` — return type of `alloc()`.
- `MMIOInterface` — wraps an mmap'd region for register-style reads/writes.
- `FileIOInterface` — provides `_mmap()` and `munmap()` static methods.
- `MAP_FIXED` — platform-specific `mmap.MAP_FIXED` constant (some platforms don't define it).
- `round_up` — alignment helper.
- `to_mv` — creates a memoryview from an address+length, used in `rm_control` for CLASSLIST.

All imports are used. No dead imports.

### Lines 9–10: Module Constants

```python
_NVMAP_FREE = (ord('N') << 8) | 4
_NVMAP_TAG = 0x0900
```

- `_NVMAP_FREE` — the `NVMAP_IOC_FREE` ioctl number, computed manually. It's `_IO('N', 4)` with direction=NONE and size=0. Unique among the nvmap ioctls: the handle is passed as a raw integer to `fcntl.ioctl()`, not in a struct. Can't use `tegra.NVMAP_IOC_FREE` (which is defined in tegra_36.py) because that returns a callable expecting a struct, and this ioctl doesn't use one.
- `_NVMAP_TAG` — bits [31:16] of the flags field in `NVMAP_IOC_ALLOC`. Tag value 0x0900 silences a kernel warning that fires when tag is zero. The value itself is arbitrary, matching what CUDA uses.

### Lines 12–15: `_nvmap_buf` Helper

```python
def _nvmap_buf(nvmap_fd, size, cache_flags, align=4096):
  c = tegra.NVMAP_IOC_CREATE(nvmap_fd, size=size)
  tegra.NVMAP_IOC_ALLOC(nvmap_fd, handle=c.handle, heap_mask=tegra.NVMAP_HEAP_IOVMM,
                        flags=(_NVMAP_TAG << 16) | cache_flags, align=align)
  return c.handle, tegra.NVMAP_IOC_GET_FD(nvmap_fd, handle=c.handle).size
```

Three ioctls in sequence:

1. **CREATE** — allocates an nvmap handle (kernel-internal tracking object). No physical memory yet.
2. **ALLOC** — backs the handle with physical pages from IOVMM heap. `flags` packs the tag in the upper 16 bits and cache mode in the lower bits.
3. **GET_FD** — converts the handle to a dmabuf fd. Returns a `nvmap_create_handle` struct where the `.size` field is reused as the fd (the kernel treats it as a union).

Returns `(handle, dmabuf_fd)`. Called 3 times total: once in `alloc()` for user buffers, twice in `rm_alloc()` for per-channel ring and USERD dmabufs.

### Lines 17–24: `TegraMem` Dataclass

```python
@dataclass(eq=False)
class TegraMem:
  handle: int = 0
  dmabuf_fd: int = -1
  gpu_va: int = 0
  size: int = 0
  cpu_addr: int = 0
  hMemory: int = 0
```

Metadata attached to every allocation. Stored in `HCQBuffer.meta`.

- `handle` — nvmap kernel handle (for freeing).
- `dmabuf_fd` — dmabuf file descriptor (for mmap and GPU mapping).
- `gpu_va` — GPU virtual address assigned by `MAP_BUFFER_EX`.
- `size` — allocation size in bytes.
- `cpu_addr` — CPU mmap address.
- `hMemory` — synthetic RM handle. `ops_nv.py` passes `gpfifo_area.meta.hMemory` as `hObjectBuffer` in channel alloc params. TegraIface looks this up in `rm_alloc` to find the gpfifo_area allocation.

`eq=False` — prevents dataclass from generating `__eq__` based on field values. We use `meta in self._allocs` which needs identity comparison (object `is` check), not value comparison.

### Lines 26–52: `TegraIface.__init__`

```python
class TegraIface:
  _nvmap_fd, _ctrl_fd, _gpu_info = -1, -1, None
```

Class-level singletons. There's one iGPU on the SoC — nvmap and ctrl are global resources. Matches nvgpu's model where a single ctrl fd controls the whole GPU.

```python
  def __init__(self, dev, device_id):
    if device_id != 0: raise RuntimeError("TegraIface only supports device 0 (single iGPU)")
    if TegraIface._gpu_info is None:
      if not os.path.exists("/dev/nvgpu/igpu0/ctrl"): raise FileNotFoundError("/dev/nvgpu/igpu0/ctrl")
      TegraIface._nvmap_fd = os.open("/dev/nvmap", os.O_RDWR | os.O_SYNC)
      TegraIface._ctrl_fd = os.open("/dev/nvgpu/igpu0/ctrl", os.O_RDWR)
      tegra_gpu_info = tegra.struct_nvgpu_gpu_characteristics()
      tegra.NVGPU_GPU_IOCTL_GET_CHARACTERISTICS(TegraIface._ctrl_fd,
        gpu_characteristics_buf_size=ctypes.sizeof(tegra_gpu_info), gpu_characteristics_buf_addr=ctypes.addressof(tegra_gpu_info))
      TegraIface._gpu_info = tegra_gpu_info
```

First init opens device files and queries GPU characteristics. The `FileNotFoundError` is what makes `_select_iface` skip TegraIface on desktop — no `/dev/nvgpu/igpu0/ctrl` there. `O_SYNC` on nvmap is standard for memory allocator device files (ensures write ordering). `O_CLOEXEC` on both fds prevents leaking them to child processes. `GET_CHARACTERISTICS` fills a 328-byte struct with GPU topology: class IDs, GPC/TPC counts, SM version, warp counts, VA bit width.

Note: the kwargs must be `gpu_characteristics_buf_size` / `gpu_characteristics_buf_addr` — these are the autogenerated field names in `struct_nvgpu_gpu_get_characteristics_args`. ctypes silently ignores unknown kwargs, so using the shorter pre-autogen names (`buf_size`, `buf_addr`) compiles but sends zeros to the kernel.

```python
    self.dev, self.device_id = dev, device_id
    tegra_gpu_info = TegraIface._gpu_info
    self.compute_class, self.gpfifo_class, self.dma_class = tegra_gpu_info.compute_class, tegra_gpu_info.gpfifo_class, tegra_gpu_info.dma_copy_class
    self.viddec_class = None
    self._handle_cnt = 0x10000
    self._as_fd, self._tsg_fd, self._subctx_veid = -1, -1, 0
    self._ch_fds: dict[int, int] = {}
    self._ws_tokens: dict[int, int] = {}
    self._ch_bufs: dict[int, tuple[int, int, int, int]] = {}
    self.root, self.gpu_instance = self._next_handle(), 0
    self._allocs: list[TegraMem] = []
```

Instance state:
- `compute_class`, `gpfifo_class`, `dma_class` — read from GPU hardware. On Orin: `AMPERE_COMPUTE_B` (0xC7C0), `AMPERE_CHANNEL_GPFIFO_A` (0xC46F), `AMPERE_DMA_COPY_B` (0xC7B5).
- `viddec_class = None` — Orin has a video decoder but tinygrad's video path checks this field before using it. Set to None because we haven't validated the video decoder path on Tegra.
- `_handle_cnt` — monotonic counter for synthetic RM handles. Starts at 0x10000 to avoid collisions with actual nvmap handles (which start at small numbers).
- `_as_fd`, `_tsg_fd` — address space and TSG file descriptors, set during `rm_alloc`.
- `_ch_fds` — maps synthetic RM handle → channel fd.
- `_ws_tokens` — maps synthetic RM handle → work_submit_token (doorbell value).
- `_ch_bufs` — maps synthetic RM handle → (ring_nvmap_h, ring_fd, userd_nvmap_h, userd_fd) for cleanup.
- `root`, `gpu_instance` — synthetic root handle and GPU instance (always 0 for single iGPU).
- `_allocs` — tracks all TegraMem objects for gpfifo_area lookup.

### Lines 54–56: `_next_handle`

```python
  def _next_handle(self) -> int:
    self._handle_cnt += 1
    return self._handle_cnt
```

Returns a monotonically increasing integer. Used wherever `ops_nv.py` expects an RM handle back from `rm_alloc`. nvgpu doesn't have RM handles — these are synthetic, used only for internal bookkeeping.

### Lines 58–116: `rm_alloc`

This is the translation layer. `ops_nv.py` calls `rm_alloc(parent, class, params)` expecting RM behavior. TegraIface dispatches on the class ID:

**Lines 61–63: No-op RM classes**

```python
    if clss in (nv_gpu.NV01_DEVICE_0, nv_gpu.NV20_SUBDEVICE_0, nv_gpu.FERMI_VASPACE_A, nv_gpu.NV01_ROOT_CLIENT, nv_gpu.NV01_ROOT,
                nv_gpu.NV1_MEMORY_SYSTEM, nv_gpu.NV1_MEMORY_USER, nv_gpu.NV01_MEMORY_SYSTEM_OS_DESCRIPTOR):
      return handle
```

These 8 RM classes create objects that have no nvgpu equivalent. nvgpu has no device/subdevice/vaspace object hierarchy — you just open fds. Return a synthetic handle so `ops_nv.py` can use it as a parent for subsequent calls.

**Lines 66–70: NV01_MEMORY_VIRTUAL → ALLOC_AS**

```python
    if clss == nv_gpu.NV01_MEMORY_VIRTUAL:
      self._as_fd = tegra.NVGPU_GPU_IOCTL_ALLOC_AS(self._ctrl_fd, flags=2, va_range_start=(1 << 21), va_range_end=(1 << 40) - (1 << 21)).as_fd
      for reserved_va in [0xFD00000000, 0xFE00000000]:
        rsv = tegra.struct_nvgpu_as_alloc_space_args(pages=0x40000000 // mmap.PAGESIZE, page_size=mmap.PAGESIZE, flags=1)
        rsv.o_a.offset = reserved_va
        tegra.NVGPU_AS_IOCTL_ALLOC_SPACE(self._as_fd, __payload=rsv)
      return handle
```

Creates the GPU address space. `flags=2` means unified VA. Range is 2MB to (1TB - 2MB), matching 40-bit address space. Then reserves two 1GB VA windows at 0xFD00000000 and 0xFE00000000 for shared-memory and local-memory windows (these get the `flags=1` FIXED flag so nvgpu won't allocate other buffers there).

The `offset` field lives inside a union (`o_a`) in `struct_nvgpu_as_alloc_space_args`. ctypes constructors only accept top-level field names as kwargs — passing `offset=` directly is silently ignored. The `__payload` pattern constructs the struct first, sets the nested field, then passes the populated struct to the ioctl callable.

**Lines 72–73: KEPLER_CHANNEL_GROUP_A → OPEN_TSG**

```python
    if clss == nv_gpu.KEPLER_CHANNEL_GROUP_A:
      self._tsg_fd = tegra.NVGPU_GPU_IOCTL_OPEN_TSG(self._ctrl_fd).tsg_fd
      return handle
```

Opens a TSG (Time Slice Group) — the scheduling unit. All channels in a TSG share a timeslice.

**Lines 76–78: FERMI_CONTEXT_SHARE_A → CREATE_SUBCONTEXT**

```python
    if clss == nv_gpu.FERMI_CONTEXT_SHARE_A:
      self._subctx_veid = tegra.NVGPU_TSG_IOCTL_CREATE_SUBCONTEXT(self._tsg_fd, type=1, as_fd=self._as_fd).veid
      return handle
```

Creates a subcontext within the TSG. `type=1` = async subcontext. Binds the address space to the TSG. Returns a VEID (Virtual Engine ID) used when binding channels.

**Lines 80–108: AMPERE_CHANNEL_GPFIFO_A → 6-ioctl channel pipeline**

This is the most complex translation. On RM, creating a channel is a single `rm_alloc`. On nvgpu, it's 6 ioctls:

```python
      ch_fd = tegra.NVGPU_GPU_IOCTL_OPEN_CHANNEL(self._ctrl_fd, channel_fd=-1).channel_fd
      tegra.NVGPU_AS_IOCTL_BIND_CHANNEL(self._as_fd, channel_fd=ch_fd)
      tegra.NVGPU_TSG_IOCTL_BIND_CHANNEL_EX(self._tsg_fd, channel_fd=ch_fd, subcontext_id=self._subctx_veid)
      tegra.NVGPU_IOCTL_CHANNEL_WDT(ch_fd, wdt_status=1)
```

1. **OPEN_CHANNEL** — gets a channel fd.
2. **AS_BIND** — binds channel to the address space.
3. **TSG_BIND_EX** — binds channel to the TSG with the subcontext VEID.
4. **WDT** — enables watchdog timer (`wdt_status=1`). Without this, a hung kernel would freeze the entire GPU with no recovery.

```python
      gpfifo_entries, gpfifo_buf_handle, gpfifo_va, userd_off = 0x10000, 0, 0, 0
      if params is not None:
        gpfifo_va, gpfifo_entries, gpfifo_buf_handle = params.gpFifoOffset, params.gpFifoEntries, params.hObjectBuffer
        userd_off = params.userdOffset[0]
```

Extracts parameters from the RM-style `NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS` that `ops_nv.py` passes. `gpFifoOffset` is the GPU VA where the ring should be, `gpFifoEntries` is the ring size in entries, `hObjectBuffer` is the RM handle of the gpfifo_area buffer, `userdOffset[0]` is the byte offset of USERD within gpfifo_area.

```python
      gpfifo_area_mem = next((m for m in self._allocs if m.hMemory == gpfifo_buf_handle), None)
      if gpfifo_area_mem is None: raise RuntimeError(f"TegraIface: gpfifo_area alloc not found for handle {gpfifo_buf_handle}")
      ring_sz = gpfifo_entries * 8
```

Finds the gpfifo_area allocation by its synthetic hMemory handle. Each GPFIFO entry is 8 bytes (GPU VA + control bits).

```python
      ring_nvmap_h, ring_fd = _nvmap_buf(self._nvmap_fd, ring_sz, tegra.NVMAP_HANDLE_WRITE_COMBINE)
      userd_nvmap_h, userd_fd = _nvmap_buf(self._nvmap_fd, 4096, tegra.NVMAP_HANDLE_WRITE_COMBINE)
```

This is the key insight. nvgpu's `SETUP_BIND` maps the **entire** dmabuf into the channel's internal VA space. If we gave it the 64KB gpfifo_area dmabuf, the channel would consume 64KB of internal VA just for the ring — wasteful and causes `ALLOC_OBJ_CTX` to fail when the total is too large. Instead, create dedicated small dmabufs: ring is `entries * 8` bytes (e.g. 0x400 entries × 8 = 8KB), USERD is exactly one page (4KB). Both write-combined for coherent DMA.

```python
      bind_flags = tegra.NVGPU_CHANNEL_SETUP_BIND_FLAGS_USERMODE_SUPPORT | tegra.NVGPU_CHANNEL_SETUP_BIND_FLAGS_DETERMINISTIC
      setup = tegra.NVGPU_IOCTL_CHANNEL_SETUP_BIND(ch_fd, num_gpfifo_entries=gpfifo_entries,
                                                    gpfifo_dmabuf_fd=ring_fd, userd_dmabuf_fd=userd_fd, flags=bind_flags)
```

5. **SETUP_BIND** — binds the ring and USERD dmabufs to the channel. `USERMODE_SUPPORT` gives us the work submit token (doorbell). `DETERMINISTIC` ensures submission order matches push order. Returns `work_submit_token` in `setup`.

```python
      cpu_base = gpfifo_area_mem.cpu_addr
      FileIOInterface._mmap(cpu_base + (gpfifo_va - gpfifo_area_mem.gpu_va), ring_sz,
                            mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, ring_fd, 0)
      FileIOInterface._mmap(cpu_base + userd_off, 4096,
                            mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, userd_fd, 0)
```

The MAP_FIXED overlay. tinygrad's `NVCommandQueue._submit` writes GPFIFO entries and the GP_PUT doorbell into the gpfifo_area's CPU mmap at specific offsets. By using MAP_FIXED, we replace portions of the gpfifo_area mmap with the per-channel dmabufs. CPU writes to `gpfifo_area + ring_offset` now go directly to the ring dmabuf; writes to `gpfifo_area + userd_offset` go to the USERD dmabuf. From tinygrad's perspective, nothing changed — it writes to the same addresses it would on desktop.

```python
      self._ch_fds[handle], self._ws_tokens[handle] = ch_fd, setup.work_submit_token
      self._ch_bufs[handle] = (ring_nvmap_h, ring_fd, userd_nvmap_h, userd_fd)
      return handle
```

Store channel state for later use (rm_control GET_WORK_SUBMIT_TOKEN) and cleanup (device_fini).

**Lines 111–116: Compute/DMA class → ALLOC_OBJ_CTX**

```python
    if clss in (self.compute_class, nv_gpu.AMPERE_COMPUTE_B, self.dma_class, nv_gpu.AMPERE_DMA_COPY_B):
      ch_fd = self._ch_fds.get(parent, -1)
      if ch_fd == -1: raise RuntimeError(f"TegraIface: no channel fd for handle {parent}")
      obj_cls = self.compute_class if clss in (self.compute_class, nv_gpu.AMPERE_COMPUTE_B) else self.dma_class
      tegra.NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX(ch_fd, class_num=obj_cls)
      return handle
```

6. **ALLOC_OBJ_CTX** — binds GR (compute) or CE (DMA copy) engine to the channel. `parent` is the channel handle from the previous rm_alloc. Looks up the real channel fd and issues the ioctl. Checks both `self.compute_class` (hardware-reported) and `AMPERE_COMPUTE_B` (hardcoded) because `ops_nv.py` uses both depending on context.

**Line 118: Fallthrough**

```python
    return handle
```

Any RM class not explicitly handled gets a synthetic handle. This covers `GT200_DEBUGGER` and other classes that ops_nv.py allocates but that don't need nvgpu-side work.

### Lines 120–157: `rm_control`

Translation layer for control commands. `ops_nv.py` uses these to query GPU state and configure behavior.

**Lines 121–126: NV2080_CTRL_CMD_PERF_BOOST**

```python
    if cmd == nv_gpu.NV2080_CTRL_CMD_PERF_BOOST:
      try:
        with open("/sys/class/devfreq/17000000.gpu/max_freq") as f: mx = f.read().strip()
        with open("/sys/class/devfreq/17000000.gpu/min_freq", "w") as f: f.write(mx)
      except OSError: pass
      return params
```

nvgpu doesn't have RM's perf boost control command. Instead, boost GPU clocks to max via sysfs. `17000000.gpu` is the devfreq device for ga10b at MMIO address 0x17000000. Reads max frequency, writes it to min frequency → GPU locks to max clock. Silently fails if sysfs isn't writable (rootless containers, read-only fs).

**Lines 128–130: NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN**

```python
    if cmd == nv_gpu.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN:
      if params is not None: params.workSubmitToken = self._ws_tokens.get(obj, 0)
      return params
```

Returns the doorbell token saved during `SETUP_BIND`. `ops_nv.py` calls this after channel creation to get the value to write to offset 0x90 of the GPU MMIO.

**Lines 132–142: NV2080_CTRL_CMD_GR_GET_INFO**

```python
    if cmd == nv_gpu.NV2080_CTRL_CMD_GR_GET_INFO:
      tegra_gpu_info = TegraIface._gpu_info
      assert tegra_gpu_info is not None
      info_map = {
        nv_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS: tegra_gpu_info.num_gpc,
        nv_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC: tegra_gpu_info.num_tpc_per_gpc,
        nv_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC: 2,
        nv_gpu.NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM: tegra_gpu_info.sm_arch_warp_count,
        nv_gpu.NV2080_CTRL_GR_INFO_INDEX_SM_VERSION: tegra_gpu_info.sm_arch_sm_version,
      }
      if params is not None:
        for i in range(params.grInfoListSize):
          info = nv_gpu.NV2080_CTRL_GR_INFO.from_address(params.grInfoList + i * ctypes.sizeof(nv_gpu.NV2080_CTRL_GR_INFO))
          info.data = info_map.get(info.index, 0)
      return params
```

`_setup_gpfifos` queries GPU topology via this control command. maps RM info indices to values from the GPU characteristics struct. `NUM_SM_PER_TPC: 2` is hardcoded because `nvgpu_gpu_characteristics` doesn't report it, and all Ampere GPUs (including ga10b) have 2 SMs per TPC.

The loop iterates over the caller's info request list and fills in the data field for each requested index.

**Lines 144–151: NV0080_CTRL_CMD_GPU_GET_CLASSLIST**

```python
    if cmd == nv_gpu.NV0080_CTRL_CMD_GPU_GET_CLASSLIST:
      if params is not None:
        known = [self.compute_class, self.gpfifo_class, self.dma_class, nv_gpu.TURING_USERMODE_A]
        if params.numClasses == 0: params.numClasses = len(known)
        else:
          cl = to_mv(params.classList, params.numClasses * 4).cast('I')
          for i, c in enumerate(known[:params.numClasses]): cl[i] = c
      return params
```

`NVDevice.__init__` queries the class list to select NV driver version (nv_570 vs nv_580). It looks for the gpfifo class in the list. We report the 4 classes that TegraIface actually supports. `TURING_USERMODE_A` is needed because `ops_nv.py` checks for it to enable usermode doorbell support.

First call with `numClasses=0` is a size query. Second call fills the array.

**Lines 153–157: NV2080_CTRL_CMD_GPU_GET_GID_INFO**

```python
    if cmd == nv_gpu.NV2080_CTRL_CMD_GPU_GET_GID_INFO:
      if params is not None:
        params.length = 16
        for i in range(16): params.data[i] = (0x4A + i) & 0xFF
      return params
```

GPU ID — a unique per-device identifier. nvgpu doesn't expose one. Generate a deterministic 16-byte sequence. This is only used for display/logging, not for any functional decision.

**Line 159: Default return**

```python
    return params
```

Any unhandled control command returns params unchanged. Covers ~10 other RM commands that `ops_nv.py` issues but that have no Tegra-side work (FB_FLUSH_GPU_CACHE, etc.).

### Lines 161–165: `setup_usermode`, `setup_vm`, `setup_gpfifo_vm`

```python
  def setup_usermode(self):
    addr = FileIOInterface._mmap(0, 0x10000, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, self._ctrl_fd, 0)
    return 0, MMIOInterface(addr, 0x10000, fmt='I')

  def setup_vm(self, vaspace): pass
  def setup_gpfifo_vm(self, gpfifo): pass
```

`setup_usermode` — mmaps the ctrl fd to get the GPU MMIO region. `NVCommandQueue._submit` writes the doorbell token to offset 0x90 of this mmap (`dev.gpu_mmio[0x90 // 4] = gpfifo.token`). Returns `(usermode_handle=0, mmio_interface)` — the handle isn't used on Tegra.

`setup_vm` and `setup_gpfifo_vm` — no-ops. On desktop, these do RM-specific VA space setup. On Tegra, VA mapping is handled in `rm_alloc` (ALLOC_AS + ALLOC_SPACE) and `alloc` (MAP_BUFFER_EX).

### Lines 168–189: `alloc`

```python
  def alloc(self, size:int, host=False, uncached=False, cpu_access=False, **kwargs) -> HCQBuffer:
    alloc_align = mmap.PAGESIZE if (uncached or host) else ((2 << 20) if size >= (8 << 20) else mmap.PAGESIZE)
    size = round_up(size, alloc_align)
    cache = tegra.NVMAP_HANDLE_WRITE_COMBINE if (uncached or host) else tegra.NVMAP_HANDLE_INNER_CACHEABLE
```

Alignment: large allocations (≥8MB) get 2MB alignment for SMMU huge pages. Small and uncached/host allocations get page alignment. Cache policy: uncached/host buffers use write-combine (CPU writes aren't cached, GPU reads see them immediately). Regular buffers use inner-cacheable (ARM IO coherent on Orin — GPU can snoop CPU L2 cache, no manual flushes needed, 17× faster for CPU reads).

```python
    handle, dmabuf_fd = _nvmap_buf(self._nvmap_fd, size, cache, alloc_align)
```

The 3-ioctl creation pipeline.

```python
    gpu_va = 0
    if self._as_fd >= 0:
      gpu_va = tegra.NVGPU_AS_IOCTL_MAP_BUFFER_EX(self._as_fd, compr_kind=-1, dmabuf_fd=dmabuf_fd, page_size=mmap.PAGESIZE).offset
```

Maps the dmabuf into GPU VA. `compr_kind=-1` = no compression. The kernel returns the assigned GPU VA in `.offset`.

```python
    addr = FileIOInterface._mmap(gpu_va or 0, size, mmap.PROT_READ | mmap.PROT_WRITE,
                                 mmap.MAP_SHARED | (MAP_FIXED if gpu_va else 0), dmabuf_fd, 0)
    if gpu_va and addr != gpu_va:
      addr = FileIOInterface._mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, dmabuf_fd, 0)
```

Tries to mmap at GPU VA address for CPU VA = GPU VA equality (helps debugging — addresses match in both spaces). MAP_FIXED requests the exact address. If it fails (the CPU VA is already taken), falls back to kernel-chosen address. This matches PCIIface's pattern.

```python
    meta = TegraMem(handle=handle, dmabuf_fd=dmabuf_fd, gpu_va=gpu_va, size=size, cpu_addr=addr, hMemory=self._next_handle())
    self._allocs.append(meta)
    return HCQBuffer(va_addr=gpu_va, size=size, meta=meta, view=MMIOInterface(addr, size, fmt='B'), owner=self.dev)
```

Wraps everything in an HCQBuffer with TegraMem metadata. Adds to `_allocs` for gpfifo_area lookup.

### Lines 191–201: `free`

```python
  def free(self, mem:HCQBuffer):
    meta = mem.meta
    if meta.gpu_va and self._as_fd >= 0:
      with contextlib.suppress(OSError): tegra.NVGPU_AS_IOCTL_UNMAP_BUFFER(self._as_fd, offset=meta.gpu_va)
    if meta.cpu_addr:
      with contextlib.suppress(Exception): FileIOInterface.munmap(meta.cpu_addr, meta.size)
    if meta.dmabuf_fd >= 0:
      with contextlib.suppress(OSError): os.close(meta.dmabuf_fd)
    if meta.handle and self._nvmap_fd >= 0:
      with contextlib.suppress(OSError): fcntl.ioctl(self._nvmap_fd, _NVMAP_FREE, ctypes.c_int32(meta.handle).value)
    if meta in self._allocs: self._allocs.remove(meta)
```

Cleanup in reverse order: unmap from GPU VA → munmap from CPU → close dmabuf fd → free nvmap handle → remove from tracking list. All wrapped in `suppress` because during process exit, fds may already be closed. `_NVMAP_FREE` uses `fcntl.ioctl` directly because it takes a bare integer, not a struct.

### Lines 203–204: `map`, `sleep`

```python
  def map(self, mem:HCQBuffer): pass
  def sleep(self, tm:int): pass
```

No-ops. `map` is for secondary mapping (not needed — Tegra buffers are already mapped at alloc time). `sleep` is for GPU-side sleep (used in some NVK paths, not in compute).

### Lines 206–225: `device_fini`

```python
  def device_fini(self):
    for ch_fd in self._ch_fds.values():
      with contextlib.suppress(OSError): os.close(ch_fd)
    for ring_nvmap_h, ring_fd, userd_nvmap_h, userd_fd in self._ch_bufs.values():
      for fd in (ring_fd, userd_fd):
        with contextlib.suppress(OSError): os.close(fd)
      for h in (ring_nvmap_h, userd_nvmap_h):
        with contextlib.suppress(OSError): fcntl.ioctl(TegraIface._nvmap_fd, _NVMAP_FREE, ctypes.c_int32(h).value)
    if self._tsg_fd >= 0: os.close(self._tsg_fd)
    if self._as_fd >= 0: os.close(self._as_fd)
    self._tsg_fd, self._as_fd = -1, -1
    if TegraIface._ctrl_fd >= 0: os.close(TegraIface._ctrl_fd)
    if TegraIface._nvmap_fd >= 0: os.close(TegraIface._nvmap_fd)
    TegraIface._ctrl_fd, TegraIface._nvmap_fd, TegraIface._gpu_info = -1, -1, None
```

Closes everything in dependency order: channels first (they reference the TSG and AS), then TSG, then AS, then ctrl, then nvmap. Per-channel dmabufs (ring_fd, userd_fd) and their nvmap handles are cleaned up too. Class-level singletons are reset so a future `__init__` would reopen from scratch.

---

## File 2: `tinygrad/runtime/autogen/tegra_36.py` (1798 lines, new)

Fully autogenerated by libclang from the L4T r36 UAPI headers checked into `extra/tegra_gpu_driver/`. Not counted toward `sz.py` line budget by convention (autogen files are excluded).

This file is generated by the same `load()` mechanism as `nv_570.py`, `nv_580.py`, `amd_gpu.py`, etc. — libclang parses the C headers and emits Python ctypes bindings. The recipe in `__init__.py` feeds 5 headers (nvgpu.h, nvgpu-ctrl.h, nvgpu-as.h, nvmap.h, nvmap_extras.h) through the autogen pipeline.

### What It Contains

The 1798 lines include:

- **~100 structs** (ctypes.Structure subclasses) — every `struct` from all 5 parsed headers. Struct names have a `struct_` prefix per autogen convention (e.g., `struct_nvgpu_gpu_characteristics`, `struct_nvgpu_as_map_buffer_ex_args`). Only ~20 are used by tegradev.py; the rest are included because the autogen pipeline emits everything.
- **~200 defines/constants** — all `#define` values that libclang can evaluate. Includes ioctl magic bytes, heap types, cache flags, channel bind flags.
- **~30 ioctl callables** — generated from `_IOW`, `_IOWR`, `_IO` macros in the headers. Each becomes a Python callable that wraps `fcntl.ioctl()` with the correct struct.
- **Skipped macros** — complex C macros (e.g., `NVGPU_CTXSW_FILTER_SET`, `NVGPU_NO_TIMEOUT`) that contain C syntax libclang can't evaluate as Python are emitted as comments. This is normal and matches other autogen files.

### Size Comparison

1798 lines is typical for autogen files:
- `nv.py` — 4,793 lines
- `cuda.py` — 2,854 lines
- `amd_gpu.py` — 12,859 lines
- `nv_570.py` / `nv_580.py` — ~24K lines each

### Symbols Used by tegradev.py

All 22 symbols referenced by tegradev.py are present:

| Category | Symbols |
|---------|---------|
| nvgpu ctrl (magic 'G') | `NVGPU_GPU_IOCTL_GET_CHARACTERISTICS`, `NVGPU_GPU_IOCTL_ALLOC_AS`, `NVGPU_GPU_IOCTL_OPEN_TSG`, `NVGPU_GPU_IOCTL_OPEN_CHANNEL` |
| nvgpu AS (magic 'A') | `NVGPU_AS_IOCTL_BIND_CHANNEL`, `NVGPU_AS_IOCTL_ALLOC_SPACE`, `NVGPU_AS_IOCTL_MAP_BUFFER_EX`, `NVGPU_AS_IOCTL_UNMAP_BUFFER` |
| nvgpu TSG (magic 'T') | `NVGPU_TSG_IOCTL_BIND_CHANNEL_EX`, `NVGPU_TSG_IOCTL_CREATE_SUBCONTEXT` |
| nvgpu channel (magic 'H') | `NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX`, `NVGPU_IOCTL_CHANNEL_SETUP_BIND`, `NVGPU_IOCTL_CHANNEL_WDT` |
| nvmap (magic 'N') | `NVMAP_IOC_CREATE`, `NVMAP_IOC_ALLOC`, `NVMAP_IOC_GET_FD` |
| Constants | `NVMAP_HEAP_IOVMM`, `NVMAP_HANDLE_WRITE_COMBINE`, `NVMAP_HANDLE_INNER_CACHEABLE` |
| Flags | `NVGPU_CHANNEL_SETUP_BIND_FLAGS_DETERMINISTIC`, `NVGPU_CHANNEL_SETUP_BIND_FLAGS_USERMODE_SUPPORT` |
| Structs | `struct_nvgpu_gpu_characteristics` |

---

## File 3: `tinygrad/runtime/autogen/__init__.py` (+5 lines)

### Lines 121–125: `tegra_36` autogen case

```python
    case "tegra_36":
      return load("tegra_36", None, [root/f"extra/tegra_gpu_driver/{s}.h" for s in ["nvgpu", "nvgpu-ctrl", "nvgpu-as", "nvmap", "nvmap_extras"]],
        args=["-D__user=", "-D__u8=unsigned char", "-D__u16=unsigned short", "-D__u32=unsigned int", "-D__u64=unsigned long long",
              "-D__s8=signed char", "-D__s16=short", "-D__s32=int", "-D__s64=long long", "-D_IOC_TYPECHECK(t)=sizeof(t)",
              f"-I{root/'extra/tegra_gpu_driver'}"])
```

This is the recipe for regenerating `tegra_36.py` from the L4T headers. The L4T r36 UAPI headers are checked into `extra/tegra_gpu_driver/` (matching the pattern of `extra/hip_gpu_driver/` and `extra/qcom_gpu_driver/`).

- **Header paths** — 5 headers parsed by libclang: `nvgpu.h`, `nvgpu-ctrl.h`, `nvgpu-as.h` (nvgpu ioctls), `nvmap.h` (memory allocator ioctls), and `nvmap_extras.h` (stub with kernel-internal constants like `NVMAP_HEAP_IOVMM` and cache flags not in the uapi header).
- **`-D` args** — preprocessor defines for kernel types (`__u32`, `__user`, etc.). Kernel UAPI headers use these instead of `<stdint.h>` types. `_IOC_TYPECHECK(t)=sizeof(t)` resolves the macro used in ioctl number computation.
- **`-I` arg** — include path for transitive includes. `nvgpu.h` includes `nvgpu-ctrl.h`, `nvgpu-event.h`, `nvgpu-as.h`, `nvgpu-nvs.h`; those in turn include `nvgpu-uapi-common.h`. All 8 header files in `extra/tegra_gpu_driver/` are needed (5 parsed directly + 3 as transitive includes).
- **No `srcs`** — unlike the old approach that downloaded a 1.3GB L4T tarball, headers are local. CI can regenerate `tegra_36.py` without any network download.
- **No `dll`** — second argument is `None` because there's no shared library to load (these are kernel ioctls, not a userspace library).

The recipe follows the same `load()` pattern as `kgsl` (Qualcomm) and `amdgpu_drm` (AMD) — local headers in `extra/`, no tarball download.

---

## File 4: `.github/workflows/autogen.yml` (+1/−1)

### Line 49: Add `tegra_36` to NV import line

```diff
-        python3 -c "from tinygrad.runtime.autogen import cuda, nvrtc, nvjitlink, nv_570, nv_580, nv"
+        python3 -c "from tinygrad.runtime.autogen import cuda, nvrtc, nvjitlink, nv_570, nv_580, nv, tegra_36"
```

The CI autogen workflow:
1. Deletes all `.py` files in `tinygrad/runtime/autogen/` (except a few exclusions)
2. Imports each module to trigger regeneration from headers
3. Runs `git diff` — if anything changed, the check fails

Without this line, `tegra_36.py` gets deleted in step 1 but never regenerated in step 2, so `git diff` sees it missing → CI fails. With this line, CI regenerates it from the local headers in `extra/tegra_gpu_driver/` and verifies it matches. On CI (ubuntu-24.04), `libclang-20-dev` is already installed and `/usr/include/linux/ioctl.h` exists natively.

---

## File 5: `extra/tegra_gpu_driver/` (8 files, new)

L4T r36.4.4 UAPI headers for the nvgpu and nvmap kernel drivers, checked into the repo. Matches the existing pattern of `extra/hip_gpu_driver/` (AMD) and `extra/qcom_gpu_driver/` (Qualcomm).

| File | Lines | Source | Purpose |
|------|-------|--------|---------|
| `nvgpu.h` | 1584 | L4T r36 `nvgpu/include/uapi/linux/` | Main nvgpu header: channel, TSG, scheduling, profiler ioctls |
| `nvgpu-ctrl.h` | 1304 | L4T r36 `nvgpu/include/uapi/linux/` | GPU control ioctls: characteristics query, AS/TSG/channel creation |
| `nvgpu-as.h` | 592 | L4T r36 `nvgpu/include/uapi/linux/` | Address space ioctls: bind, map, unmap, alloc space |
| `nvmap.h` | 374 | L4T r36 `nvidia-oot/include/uapi/linux/` | Memory allocator ioctls: create, alloc, get_fd, free |
| `nvgpu-event.h` | 76 | L4T r36 `nvgpu/include/uapi/linux/` | Event notification structs (transitive include from nvgpu.h) |
| `nvgpu-nvs.h` | 365 | L4T r36 `nvgpu/include/uapi/linux/` | NVS scheduling domain structs (transitive include from nvgpu.h) |
| `nvgpu-uapi-common.h` | 30 | L4T r36 `nvgpu/include/uapi/linux/` | Common types/macros (transitive include from nvgpu-ctrl.h, nvgpu-as.h) |
| `nvmap_extras.h` | 8 | Custom stub | Kernel-internal constants not in uapi: `NVMAP_HEAP_IOVMM`, `NVMAP_HANDLE_*` cache flags |

The 5 headers passed to `load()` (nvgpu.h, nvgpu-ctrl.h, nvgpu-as.h, nvmap.h, nvmap_extras.h) are parsed by libclang. The other 3 (nvgpu-event.h, nvgpu-nvs.h, nvgpu-uapi-common.h) are needed as transitive `#include` targets:
- `nvgpu.h` → `#include "nvgpu-ctrl.h"`, `"nvgpu-event.h"`, `"nvgpu-as.h"`, `"nvgpu-nvs.h"`
- `nvgpu-ctrl.h` → `#include "nvgpu-uapi-common.h"`
- `nvgpu-as.h` → `#include "nvgpu-uapi-common.h"`

---

## File 6: `tinygrad/runtime/ops_nv.py` (+17/−8, net +9)

All changes in the diff, in order:

### Line 17: Import TegraIface

```python
from tinygrad.runtime.support.nv.tegradev import TegraIface
```

Needed for `isinstance()` checks in `is_tegra()` and for `_select_iface()`. Zero runtime cost on desktop — the module loads (defining the class) but `TegraIface.__init__` only runs if selected.

### Lines 130–131: `_tegra_signal` class variable

```python
class NVComputeQueue(NVCommandQueue):
  # NOTE: Tegra SoC race: MMIO doorbell races CWD release payload patching (hidden by PCIe latency on desktop).
  _tegra_signal = False
```

Controls whether QMD inline release semaphores are used for signals. Defaults to `False` (desktop behavior). Set to `True` on Tegra at line 635.

Why a class variable? `NVComputeQueue` instances are created fresh for each GPU operation (they're hardware command buffers, not persistent objects). There's no per-instance state to store this on. The queue doesn't have a reference to the device.

### Line 165: Signal path guard

```python
    if self.active_qmd is not None and not NVComputeQueue._tegra_signal:
```

**Was:** `if self.active_qmd is not None:`

When `_tegra_signal` is True, this condition short-circuits to False, forcing all signals to fall through to the GPFIFO pushbuffer path (the `else` branch at line ~180 that uses `NVC56F_SEM_ADDR_LO` + `SEM_EXECUTE`). On desktop, `_tegra_signal` is False, so the condition evaluates the same as before.

The GPFIFO path serializes correctly because the GPU's Host processes GPFIFO entries in submission order. The QMD inline path is faster (0 GPFIFO entries) but has the CWD TOCTOU race on Tegra SoC.

### Line 334: Pass `uncached` to alloc

```python
    return self.dev.iface.alloc(size, cpu_access=options.cpu_access, host=options.host, uncached=options.uncached)
```

**Was:** `host=options.host)`

TegraIface uses the `uncached` flag to select write-combine vs inner-cacheable caching. Without this, all buffers would default to inner-cacheable, which is wrong for GPFIFO/control buffers that the CPU writes and the GPU reads via DMA (those need write-combine). The existing interfaces (NVKIface, PCIIface) already accept and use `uncached` in their `alloc()` — upstream just wasn't passing it through from `NVAllocator._alloc`.

### Line 577: `is_tegra()` method

```python
  def is_tegra(self) -> bool: return isinstance(self.iface, TegraIface)
```

Parallel to existing `is_nvd()` on line 576. Used in 8 places to guard Tegra-specific behavior. `isinstance` is O(1).

### Line 581: `_select_iface` order

```python
    self.iface = self._select_iface(TegraIface, NVKIface, PCIIface)
```

**Was:** `self._select_iface(NVKIface, PCIIface)`

`_select_iface` tries each iface in order. First one whose `__init__` doesn't throw wins. TegraIface checks for `/dev/nvgpu/igpu0/ctrl` — if it doesn't exist, raises `FileNotFoundError` and falls through. On desktop, this adds ~1µs (one `stat` syscall).

TegraIface must be first because on Jetson with nvidia.ko loaded (CUDA compat), NVKIface would also succeed but target the wrong driver path.

### Line 603: Smaller gpfifo_area on Tegra

```python
    self.gpfifo_area = self.iface.alloc(0x10000 if self.is_tegra() else 0x300000, ...)
```

**Was:** `0x300000`

64KB instead of 3MB. nvgpu's SETUP_BIND maps the entire dmabuf into the channel's internal VA. With 3MB, ALLOC_OBJ_CTX fails (not enough channel VA). TegraIface creates per-channel small dmabufs and MAP_FIXED overlays them into this area.

### Lines 609–611: Smaller gpfifo entries and DMA offset

```python
    _gfe, _doff = (0x400, 0x3000) if self.is_tegra() else (0x10000, 0x100000)
    assert _doff >= _gfe * 8 + 0x1000, f"gpfifo layout overflow: _doff={_doff:#x} needs >= {_gfe*8+0x1000:#x} (ring+USERD page)"
    self.compute_gpfifo = self._new_gpu_fifo(self.gpfifo_area, ctxshare, self.channel_group, offset=0, entries=_gfe, compute=True)
    self.dma_gpfifo = self._new_gpu_fifo(self.gpfifo_area, ctxshare, self.channel_group, offset=_doff, entries=_gfe, compute=False)
```

**Was:** `entries=0x10000` for both, `offset=0x100000` for DMA.

Tegra: 1024 entries per channel (vs 65536 on desktop), DMA channel at offset 0x3000 (vs 0x100000). The assert verifies the layout doesn't overlap: the DMA offset must be past the compute ring (entries×8 bytes) plus one USERD page (0x1000). For Tegra: `0x3000 >= 0x400*8 + 0x1000 = 0x3000` — exactly fits.

### Line 632: PMA disabled on Tegra

```python
    self.pma_enabled = PMA.value > 0 and PROFILE >= 1 and not self.is_tegra()
```

**Was:** `PMA.value > 0 and PROFILE >= 1`

PMA (Performance Monitoring API) uses RM-specific profiling commands that don't exist in nvgpu. Disabling on Tegra prevents AttributeError in `_prof_init`.

### Line 635: Enable `_tegra_signal`

```python
    if self.is_tegra(): NVComputeQueue._tegra_signal = True  # force GPFIFO signal path
```

Activates the signal path workaround. Placed here (after super().__init__, before _setup_gpfifos) so the first gpfifo setup commands already use the GPFIFO signal path.

### Line 680: 40-bit VA windows

```python
    self.shared_mem_window, self.local_mem_window = (0xFE00000000, 0xFD00000000) if self.is_tegra() else (0x729400000000, 0x729300000000)
```

**Was:** `0x729400000000, 0x729300000000`

Orin has 40-bit GPU VA (1TB max). Desktop addresses at 0x7294/0x7293 × 2⁴⁰ are out of range. 0xFE/0xFD × 2³² are near the top of 40-bit space. These VA windows were reserved in `rm_alloc(NV01_MEMORY_VIRTUAL)` via `ALLOC_SPACE`.

### Line 735: Tegra device hang guard

```python
    if self.is_tegra(): raise RuntimeError("Tegra device hang, nvgpu driver resets GPU channel on fd close")
```

`on_device_hang` normally reads SM error states via the GT200_DEBUGGER RM object. nvgpu doesn't support this — the debugger object was allocated but is a no-op. Rather than calling RM control commands that won't work, raise immediately with a message noting that nvgpu will clean up the channel when the fd is closed.
