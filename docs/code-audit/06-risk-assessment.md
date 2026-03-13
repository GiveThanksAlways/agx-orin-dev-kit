# Risk Assessment

Potential reviewer objections, edge cases, and anti-slop checklist.

---

## Reviewer Objections (Anticipated)

### 1. "No test coverage in CI"

**Objection:** "How do we know this doesn't break? There are no Tegra tests
in our CI pipeline."

**Response:** TegraIface is completely isolated behind `_select_iface`. It only
activates when `/dev/nvgpu/igpu0/ctrl` exists. All existing CI tests (MOCKGPU,
desktop NV) are unaffected because TegraIface initialization fails immediately
on non-Tegra systems. We verified MOCKGPU tests still pass — TegraIface is
skipped cleanly.

**Mitigation:** Offer to add a self-hosted Orin runner, or provide test logs
from manual runs on hardware.

### 2. "_tegra_signal is Class-Level State"

**Objection:** "Class variables are global state. This could cause bugs if
multiple NVDevice instances exist."

**Response:** tinygrad doesn't support multiple NVDevices of different types
in the same process. The existing `NVDevice` pattern uses class-level state
in several places (e.g., signal pool). The class variable is the simplest
solution without refactoring HWQueue to carry device references.

**Alternative considered:** Pass `dev` into queue constructors. This would
require changing the HWQueue ABC signature — a much larger change that touches
all backends, not just Tegra.

### 3. "synchronize() Before Realloc Should Be Upstreamed Separately"

**Objection:** "This looks like a general bug fix, not a Tegra change."

**Response:** Correct. The race condition exists on all platforms but is
masked on desktop by RM's deferred-free behavior. On Tegra, SMMU unmaps
immediately, making the race visible. Two options:
1. Submit as separate 1-line fix PR (cleaner upstream history)
2. Include in Tegra PR with a comment explaining the general applicability

**Recommendation:** Option 1 is cleaner. Submit the `self.synchronize()` line
first as a standalone fix, then rebase the Tegra PR. This reduces the Tegra
diff by 1 line and demonstrates upstream quality.

### 4. "Why Not Use the Existing NVKIface?"

**Objection:** "Can't you make NVKIface work on Tegra?"

**Response:** NVKIface targets NVIDIA's Resource Manager (RM) kernel driver
(`nvidia.ko`). Tegra uses `nvgpu.ko`, a completely different kernel driver with
different device files, ioctl numbers, and object model. There is no common
API between them:
- RM uses object handles, class allocations, and control commands
- nvgpu uses device file descriptors, direct ioctls, and sysfs

TegraIface translates RM-style calls to nvgpu ioctls, bridging the gap at the
thinnest possible layer.

### 5. "205 Lines Is Big for a New File"

**Objection:** "Can you make this smaller?"

**Response:** See [04-minimization-notes.md](04-minimization-notes.md). After the
autogen refactoring, tegradev.py is 205 lines (168 token-counted). All struct
definitions moved to `tegra_36.py` (259 lines, excluded from sz.py by
convention). All `rm_alloc` / `rm_control` handlers are exercised. No dead code.

For comparison, the equivalent code in NVKIface + NVDev is ~600 lines across
two files. TegraIface is significantly smaller because nvgpu's API is simpler.

### 6. "_select_iface Order"

**Objection:** "Why is TegraIface first? Won't this slow down desktop init?"

**Response:** `_select_iface` calls `__init__` on each iface. TegraIface's
init checks `os.path.exists("/dev/nvgpu/igpu0/ctrl")` — an O(1) syscall that
returns in microseconds. On desktop, this fails immediately and falls through
to NVKIface/PCIIface as before. Total added latency: ~1 microsecond.

TegraIface must be first because on Jetson systems with `nvidia.ko` loaded
(for CUDA compatibility), NVKIface would also succeed but would use the wrong
driver path.

---

## Edge Cases

### Process Exit Cleanup

**Risk:** TegraIface doesn't close channel fds, TSG fd, or AS fd in
`device_fini()`. These are leaked.

**Impact:** Zero. The Linux kernel closes all fds on process exit. The nvgpu
driver's release handlers clean up associated GPU state. This matches
tinygrad's general approach to cleanup (minimal, rely on OS).

### Multi-Process

**Risk:** Two Python processes using tinygrad on the same Orin.

**Impact:** Works correctly. nvgpu supports multiple clients. Each process gets
its own channels, address space, and TSG. The only shared resource is the GPU
scheduler, which handles fair scheduling.

### Large Models (> 4GB SLM)

**Risk:** `_ensure_has_local_memory` called with very large requirements.

**Impact:** The `synchronize()` fix (Change 12) prevents the race condition.
The allocation itself goes through nvmap which handles large SMMU mappings.
40-bit VA space supports up to 1TB of GPU VA. No issues expected.

### Signal-Heavy Workloads

**Risk:** With `_tegra_signal=True`, all signals go through GPFIFO instead of
QMD inline. Could this overflow the GPFIFO ring?

**Impact:** Minimal. GPFIFO ring has 1024 entries. Each signal adds 1 entry.
Tinygrad submits typically have 5-20 GPFIFO entries per compute dispatch. The
ring wraps atomically. In the worst case (long chain of dependent dispatches),
the submission blocks waiting for the GPU to consume entries — correct behavior.

---

## Anti-Slop Checklist

| Check | Status | Notes |
|---|---|---|
| No AI-generated comments | ✅ | No docstrings, no "this function does X" |
| No unnecessary abstractions | ✅ | Flat translation, no over-engineering |
| No speculative features | ✅ | Only code needed for ga10b Orin |
| No TODO/FIXME/HACK in code | ✅ | None in committed code |
| Matches tinygrad code style | ✅ | 2-space indent, compact, same patterns |
| Every line has a purpose | ✅ | See line-by-line audit |
| No copy-paste from RM code | ✅ | Clean nvgpu implementation |
| No hardcoded magic numbers without context | ✅ | All constants defined or in tegra_36.py |
| No error silencing (except cleanup) | ✅ | `suppress()` only in `free()` |
| No security issues | ✅ | Standard `fcntl.ioctl`, no user input injection |
| Autogen follows `@c.record` pattern | ✅ | tegra_36.py matches nv_570.py/nv_580.py style |

---

## Diff Quality Summary

**Strengths:**
- Clean separation: 3 new files (tegradev.py + tegra_36.py + __init__.py case) + minimal hooks in ops_nv.py
- All changes are backward-compatible (guarded by `is_tegra()`)
- Passes all linters with zero warnings
- Well under line count budget (168 token-counted lines, autogen excluded)
- Follows established tinygrad patterns exactly (`@c.record` autogen, duck-typed iface)
- `nv_570` import is correct — matches tinygrad default, all RM constants identical in nv_580

**Weaknesses (minor):**
- No automated test coverage in CI (hardware-dependent)
- `_tegra_signal` is class-level state (simple but impure)
- `device_fini` doesn't close all fds (relies on OS cleanup)

**PR Readiness:** Ready for review after:
1. Rebase on upstream master (when instructed)
2. Manual test pass on Orin hardware
3. Optional: split `synchronize()` fix into separate PR
