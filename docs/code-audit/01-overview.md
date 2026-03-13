# Code Audit: Tegra NV Backend for Tinygrad Upstream PR

**Branch:** `planet-nix-tinygrad` (squashed from `refactor-2`)
**Merge base:** `16ae96fa58` (tinygrad upstream)
**Date:** 2026-03-12

## Summary

This change adds **Jetson Orin iGPU support** to tinygrad's existing NV backend.
Three files are touched:

| File | Lines | What It Does |
|---|---|---|
| `tinygrad/runtime/autogen/tegra_36.py` | +259 (new, autogen) | `@c.record` structs + ioctl callables from L4T r36 headers |
| `tinygrad/runtime/support/nv/tegradev.py` | +205 (new) | TegraIface: nvgpu/nvmap ioctl backend |
| `tinygrad/runtime/autogen/__init__.py` | +10 | `tegra_36` case (L4T source URL + preprocess) |
| `tinygrad/runtime/ops_nv.py` | +19 / -8 (net +11) | Integration hooks (6 `is_tegra()` guards + import) |

**Token-counted lines (sz.py):** 168 (tegradev.py) out of 21,553 total repo.
Autogen files (tegra_36.py) are excluded from sz.py counts, matching tinygrad convention.
Under the 24,000 CI budget with 2,447 lines of headroom.

## What It Does

On desktop, tinygrad talks to NVIDIA GPUs via either:
- **NVKIface** — NVIDIA kernel driver RM ioctls (`/dev/nvidiactl`)
- **PCIIface** — bare-metal PCI BAR access (`/dev/nvidia0`)

Neither works on Jetson Orin because the iGPU uses a different kernel driver
(`nvgpu.ko` + `nvmap.ko`). **TegraIface** translates tinygrad's RM-style API
into nvgpu/nvmap equivalents so the rest of the NV backend (queues, shaders, QMD)
works unchanged.

```
tinygrad HCQ (unchanged)
    │
    ├── NVKIface  ← desktop: /dev/nvidiactl (RM ioctls)
    ├── PCIIface  ← desktop: PCI BAR0/BAR1 (bare metal)
    └── TegraIface ← NEW: /dev/nvgpu/igpu0/ctrl + /dev/nvmap
```

## CI / Linter Status

| Check | Status | Notes |
|---|---|---|
| `ruff check` | ✅ PASS | All rules pass (tegradev.py + tegra_36.py) |
| `pylint --indent/whitespace` | ✅ PASS | 10.00/10 |
| `mypy` | ✅ PASS | 0 issues on both files |
| `sz.py` (line count) | ✅ 21,553 < 24,000 | 168 token-counted lines (tegradev.py); tegra_36.py excluded as autogen |
| Struct sizes (runtime) | ✅ PASS | All 16 structs verified via `ctypes.sizeof()` |
| Hardware smoke test | ✅ PASS | `Tensor([1,2,3]) + Tensor([4,5,6]) = [5,7,9]` on Orin |
| `MOCKGPU=1` CI tests | ✅ no impact | TegraIface skipped (no `/dev/nvgpu`) |

## Reading Order

1. **[01-overview.md](01-overview.md)** — This file. Context + reading guide.
2. **[02-tegradev-line-by-line.md](02-tegradev-line-by-line.md)** — Every line of tegradev.py annotated.
3. **[03-ops-nv-changes.md](03-ops-nv-changes.md)** — Every ops_nv.py change explained.
4. **[04-minimization-notes.md](04-minimization-notes.md)** — What can be deleted/trimmed.
5. **[05-ci-and-linting.md](05-ci-and-linting.md)** — How to run their linter, tests, and CI.
6. **[06-risk-assessment.md](06-risk-assessment.md)** — Anti-slop checks, risk areas, reviewer concerns.
7. **[PR-handmade-only.md](PR-handmade-only.md)** — Handmade notes (NO AI in this file, all handmade)

## Three Old Commits Check

You asked about commits `3c1fcf134`, `8b367fd0c`, `18864c791`. All features
are present in `planet-nix-tinygrad`:

| Old Commit | Feature | Present in planet-nix-tinygrad? |
|---|---|---|
| `3c1fcf134` | Initial TegraIface (inline in ops_nv.py) | ✅ Refactored to tegradev.py |
| `8b367fd0c` | Per-channel small buffers (SETUP_BIND fix) | ✅ tegradev.py lines 165-185 |
| `18864c791` | `_tegra_signal` + `_NVMAP_TAG` | ✅ ops_nv.py:131,164,636 + tegradev.py:98 |

Nothing was lost in the refactor.

## Key Architecture

1. **Separate file** (`tegradev.py`) — matches `nvdev.py` pattern. Keeps the
   ops_nv.py diff to 11 net lines.

2. **Duck-typed interface** — no abstract base class. TegraIface provides the
   same methods as NVKIface/PCIIface: `rm_alloc`, `rm_control`, `alloc`, `free`,
   `map`, `setup_usermode`, `setup_vm`, `setup_gpfifo_vm`, `sleep`, `device_fini`.

3. **`_select_iface` ordering** — `select_first_inited` tries each in order.
   On desktop, NVKIface/PCIIface succeed first and TegraIface is never reached.
   On Orin, TegraIface's `__init__` finds `/dev/nvgpu/igpu0/ctrl` and succeeds.
   Can also force with `NV_IFACE=Tegra`.

4. **Autogen structs via `@c.record`** — `tegra_36.py` uses tinygrad's standard
   autogen pattern (`@c.record` decorator + `Annotated[type, offset]`), matching
   `nv_570.py`/`nv_580.py`. Ioctl callables use `_IOW`/`_IOWR` from `c.py`.
   Named `tegra_36` because the nvgpu/nvmap headers are pinned to **L4T r36**
   (the kernel BSP version), just like `nv_570` is pinned to driver version 570.x.
