# Code Audit: CUDA Graph Capture/Replay for v2 API

**Branch:** `performance-features-and-cuda-graphs-v2`
**Original audited commit:** `6723f71`
**Landed refactor commit:** `b734044`
**Platform validated:** Jetson AGX Orin 64GB · CUDA 12.6 · TensorRT 10.7.0.23 · SM 8.7

---

## TL;DR

We kept the CUDA graph API, but changed the implementation so graph replay owns a dedicated TensorRT execution context instead of sharing the engine's normal mutable context.

That refactor was necessary because TensorRT graph replay is tied to execution-context state. The original implementation captured one context and then kept using that same context for ordinary `infer` and `infer_async` calls. That is the wrong invariant for a feature that is supposed to freeze replay state.

---

## Why this refactor existed

- Fix the root cause, not the symptom: separate captured replay state from ordinary `enqueueV3` state.
- Keep the public API stable so downstream code does not have to be rewritten.
- Make re-capture safe: a failed capture should not destroy the previous good graph.
- Make builds reproducible: TensorRT headers should come from an explicit include path, not ambient shell state.

---

## What changed

| Area | Landed change | Why |
| --- | --- | --- |
| Engine ownership | `Engine` now holds `std::unique_ptr<CapturedGraph>` | A captured graph is not just two CUDA handles; it is a replay context plus graph resources |
| TensorRT contexts | Replay uses its own `IExecutionContext`; normal inference keeps using `mContext` | Prevents normal inference from mutating state baked into the captured graph |
| Capture flow | Build a fresh graph first, then swap it in on success | Preserves the last good graph if re-capture fails |
| Capture mode | `cudaStreamCaptureModeThreadLocal` | Less invasive than `Global` while still correct for this usage |
| Build contract | `build.rs` now requires `TENSORRT_INCLUDE_DIRS` | Deterministic header resolution across Nix shells and ad hoc environments |
| Regression coverage | Added tests for context mutation, failed re-capture, and multi-input replay | Locks the review findings into CI-visible behavior |

---

## Why the dedicated replay context matters

The caller-managed-pointer v2 API was already a good fit for CUDA graphs because the caller controls the device allocations and can keep pointer addresses stable. The actual bug was internal: TensorRT replay state was sharing the same mutable execution context as ordinary inference.

The landed design fixes that without changing the external API. Callers still capture once and replay many times, but replay is now backed by a context whose shape bindings and tensor addresses are not reused for unrelated inference calls.

---

## Validation summary

- `cargo test --tests` passed with **19/19 integration tests** under the target TensorRT 10.7 / CUDA 12.6 environment.
- The repo's default flake still exposed TensorRT 8.5 / CUDA 11.4 during local validation. That older environment compiled after compatibility guards but could not deserialize the checked-in `.engine` fixtures. That is a fixture/runtime mismatch, not a regression introduced by the refactor.

---

## Files changed in the landed refactor

| File | Summary |
| --- | --- |
| `src/engine.h` | Replaced raw graph-handle ownership with `CapturedGraph` and split context preparation from enqueue |
| `src/engine.cpp` | Added dedicated replay-context capture path, safe swap-on-success capture, and `ThreadLocal` capture mode |
| `src/lib.rs` | Kept the API stable and updated the safety/docs contract to describe the dedicated replay context |
| `tests/integration.rs` | Added regression tests for context mutation, failed re-capture preservation, and multi-input replay |
| `build.rs` | Requires explicit TensorRT include paths and splits include/lib search env vars deterministically |
| `flake.nix` | Exports `TENSORRT_INCLUDE_DIRS` for the libinfer dev shell |
| `README.md` | Documents the updated build contract and graph constraints |

---

## Net result

The landed version keeps the fast `cudaGraphLaunch()` replay path, but fixes the TensorRT context-lifetime bug at the root instead of treating CUDA graph state as just two extra CUDA handles attached to the main engine.
