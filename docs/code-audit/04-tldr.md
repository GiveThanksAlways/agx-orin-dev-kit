# TL;DR — Tegra (Jetson Orin) Support for tinygrad NV Backend

## Summary

- Adds `TegraIface` — thin ioctl adapter so `NV=1` works on Jetson Orin (ga10b, SM 8.7)
- Translates tinygrad's RM-style API to `nvgpu.ko` + `nvmap.ko` ioctls (the kernel drivers on Jetson)
- Compute pipeline untouched — same QMD, GPFIFO submission, HCQ graph replay, shader compilation
- On desktop, `TegraIface` never activates — `os.path.exists("/dev/nvgpu/igpu0/ctrl")` fails, falls through

## Changed Files

| File | Delta | What |
|------|-------|------|
| `tinygrad/runtime/support/nv/tegradev.py` | **+225 new** (181 counted) | `TegraIface` — nvgpu/nvmap ioctl adapter |
| `tinygrad/runtime/autogen/tegra_36.py` | **+259 new** (autogen, excluded from sz.py) | Generated structs from L4T r36.4.4 UAPI headers |
| `tinygrad/runtime/autogen/__init__.py` | **+10** | Autogen recipe for the above |
| `tinygrad/runtime/ops_nv.py` | **+17/−8** (net +9) | Interface selection, VA windows, gpfifo sizing, signal path |

sz.py: +188 token-lines (tegradev.py = 181 counted; tegra_36.py excluded as autogen). Upstream master is already at 24,270 / 24,000.

## Bugs Fixed (ops_nv.py touchpoints)

- **GPFIFO buffer sizing** — nvgpu maps the entire dmabuf into channel VA; 3MB consumed all channel VA → CE halt. Fix: 64KB gpfifo_area + per-channel small dmabufs with `MAP_FIXED` overlays.
- **CWD signal race** — SoC MMIO doorbell is nanosecond-latency (no PCIe round-trip), causing a TOCTOU race on QMD release semaphores. Fix: `_tegra_signal` routes the final timeline signal through the GPFIFO pushbuffer path. Graph replay kernel chaining (`dependent_qmd0`) is unaffected.
- **40-bit VA windows** — Orin has a 40-bit GPU VA space (1TB). Desktop addresses (`0x7294_0000_0000`) are out of range. Fix: use `0xFE_0000_0000` / `0xFD_0000_0000`.
- **`synchronize()` before SLM realloc** — moved to separate PR (branch `nv-sync-before-slm-realloc`). General NV bug, not Tegra-specific.

## Testing

**Upstream suites** (run on Jetson Orin AGX 64GB, `NV=1`):

- `test_ops.py` — 410 pass, 7 skip (matches CUDA=1 baseline exactly)
- `test_schedule.py` — 147 pass, 12 skip (matches baseline)
- `test_tensor.py` — 64 pass, 4 skip (matches baseline)
- `test_assign.py` — 82 pass, 9 skip (matches baseline)
- `test_jit.py` — 41 pass, 9 skip (excl. 4 cross-device CPU↔NV tests that need UVM)
- `test_hcq.py` — 19 pass, 7 skip (excl. 3: 2 speed thresholds + 1 map; HCQ is NV-only, no CUDA baseline)
- `test_tiny.py`, `test_schedule_cache.py`, `test_pattern_matcher.py`, `test_helpers.py` — all pass, all match baseline

**Models:** GPT-2 medium (20 tokens, coherent), beautiful_mnist (loss decreasing)

**Custom Tegra tests (27/27 pass):** edge cases (40-bit VA, all dtypes, alloc/free leak check, GPFIFO wraparound, 1M-thread grid, 8GB memory pressure), stress (10K rapid launches, 60s sustained matmul, concurrent GR+CE), model forward passes (MLP, CNN, transformer block vs numpy reference)

**CI / lint:** ruff pass, mypy pass (our files clean; pre-existing errors in upstream files only), pylint pass, sz.py +188 token-lines (upstream already over 24K budget). Desktop + MOCKGPU paths unchanged.
