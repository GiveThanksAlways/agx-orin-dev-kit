# lib.rs — Line-by-Line Code Review

Every change in `src/lib.rs` annotated. The file grew from 227 → 324 lines
(+97 lines). This is the Rust↔C++ FFI bridge and the public Rust API.

Open this file in VS Code: `src/lib.rs`

---

## Lines 1-40: Module Doc Comment (updated)

```rust
//! # libinfer
//!
//! A Rust interface to TensorRT engines for high-performance ML inference on NVIDIA GPUs.
```

Minor update: the example code now uses `OutputTensor` (was `TensorOutput` in
upstream — upstream had a stale doc comment referencing a type that was renamed).

---

## Lines 42-103: CXX Bridge — FFI Types

### TensorDataType / TensorInfo / InputTensor / OutputTensor (unchanged)

These CXX shared types are unchanged from upstream. They map directly to C++
structs.

### InputShapeProfile (NEW, line 87-96)

```rust
#[derive(Debug, Clone)]
/// Per-input shape profile from TensorRT optimization profile.
/// For static inputs, min == opt == max.
/// For dynamic inputs, these represent the valid range.
struct InputShapeProfile {
    name: String,
    has_dynamic_shape: bool,
    min_shape: Vec<i32>,
    opt_shape: Vec<i32>,
    max_shape: Vec<i32>,
}
```

**Why `Vec<i32>` not fixed-size?** TensorRT `Dims` has variable `nbDims`.
CXX bridge doesn't support arrays in shared types, so we use `Vec<i32>`.

**Why `i32`?** TensorRT `Dims::d` is `int64_t`, but our shapes always fit in
i32 (max dim ~2^31). We cast for CXX bridge compatibility.

**This replaces upstream's approach** of returning `Vec<u32>` from
`_get_batch_dims()` (a flat `[min, opt, max]` array). Per-input profiles are
much more informative.

### Options (unchanged)

```rust
struct Options {
    path: String,
    device_index: u32,
}
```

---

## Lines 105-109: extern "Rust" Block (unchanged)

```rust
extern "Rust" {
    fn new_output_buffer(size: usize) -> Vec<u8>;
}
```

Exposes `new_output_buffer` to C++. This is how C++ allocates Rust-managed
output buffers (the `OutputTensor::data` field). C++ calls this function, gets a
`rust::Vec<u8>`, and writes into it. When returned to Rust, the Vec is owned by
Rust's allocator — no double-free.

---

## Lines 111-206: unsafe extern "C++" Block (significantly expanded)

This is where all the C++ functions are declared for Rust. Every function here
maps to a method on the `Engine` class.

### Engine Constructors (NEW: load_engine_managed, load_engine_pinned)

```rust
/// Load the TensorRT engine. Buffers are allocated in device memory.
fn load_engine(options: &Options) -> Result<UniquePtr<Engine>>;

/// Load engine with managed (unified) memory for zero-copy inference
fn load_engine_managed(options: &Options) -> Result<UniquePtr<Engine>>;

/// Load engine with pinned host staging buffers for truly async H2D/D2H.
fn load_engine_pinned(options: &Options) -> Result<UniquePtr<Engine>>;
```

**Upstream had only:** `load_engine`. We added two more constructors.

**The `Result<>` return** means C++ exceptions become `Err`. This is CXX's
exception translation — any `throw std::runtime_error(...)` in C++ becomes
`Err(cxx::Exception)` in Rust.

### Metadata Methods (modified)

```rust
fn get_input_dims(self: &Engine) -> Vec<TensorInfo>;
fn get_output_dims(self: &Engine) -> Vec<TensorInfo>;
fn _get_input_shape_profiles(self: &Engine) -> Vec<InputShapeProfile>;  // REPLACES _get_batch_dims
fn get_num_inputs(self: &Engine) -> usize;
fn get_num_outputs(self: &Engine) -> usize;
```

**Removed:** `_get_batch_dims()` and `get_output_len()`.
**Added:** `_get_input_shape_profiles()`.

`get_output_len()` was upstream-specific — it returned the first output tensor's
element count. Not useful for multi-output models (YOLOv8 has 3 outputs:
boxes, scores, keypoints).

### Inference Paths (NEW: infer_cuda_graph, infer_zerocopy)

```rust
fn infer(self: Pin<&mut Engine>, input: &Vec<InputTensor>) -> Result<Vec<OutputTensor>>;
fn infer_cuda_graph(self: Pin<&mut Engine>, input: &Vec<InputTensor>) -> Result<Vec<OutputTensor>>;
fn infer_zerocopy(self: Pin<&mut Engine>, input: &Vec<InputTensor>) -> Result<Vec<OutputTensor>>;
```

All three take `Pin<&mut Engine>` — CXX's way of expressing a mutable reference
to a C++ object. The `Pin` ensures Rust won't move the Engine while C++ holds
internal pointers to it.

### Explicit CUDA Graph API (NEW)

```rust
fn capture_cuda_graph(self: Pin<&mut Engine>, batch_size: i32) -> Result<()>;
fn run_cuda_graph(self: Pin<&mut Engine>) -> Result<()>;
fn run_cuda_graph_async(self: Pin<&mut Engine>) -> Result<()>;
fn sync_inference_stream(self: Pin<&mut Engine>) -> Result<()>;
fn invalidate_cuda_graph(self: Pin<&mut Engine>) -> Result<()>;
```

All return `Result<()>` — success or exception. These are the building blocks
for the zero-alloc production hot path.

### Direct I/O Buffer Access (NEW)

```rust
fn write_input_buffer(self: Pin<&mut Engine>, index: usize, data: &[u8]) -> Result<()>;
fn read_output_buffer(self: Pin<&mut Engine>, index: usize, dest: &mut [u8]) -> Result<()>;
fn get_input_buffer_size(self: &Engine, index: usize) -> Result<usize>;
fn get_output_buffer_size(self: &Engine, index: usize) -> Result<usize>;
```

**`data: &[u8]`** becomes `rust::Slice<const uint8_t>` in C++. Zero-copy — Rust
gives C++ a pointer+length to its own stack/heap memory. No allocation.

**`dest: &mut [u8]`** becomes `rust::Slice<uint8_t>` — C++ writes directly into
the Rust caller's buffer.

### Device Pointer Access (NEW)

```rust
fn get_input_device_ptr(self: &Engine, index: usize) -> Result<usize>;
fn get_output_device_ptr(self: &Engine, index: usize) -> Result<usize>;
fn write_input_from_device(self: Pin<&mut Engine>, index: usize,
                           src_device_ptr: usize, bytes: usize) -> Result<()>;
```

**`usize` for device pointers** — CXX maps `uintptr_t` ↔ `usize`. This is
type-safe on the Rust side (you can't accidentally dereference a `usize`).

`write_input_from_device` is the D2D copy primitive. It takes a source device
pointer (from another engine's `get_output_device_ptr()`) and copies `bytes`
bytes into this engine's input buffer.

---

## Lines 208-224: Primary Exports (expanded)

```rust
pub use crate::ffi::{
    Engine,
    TensorDataType,
    Options,
    TensorInfo,
    InputTensor,
    OutputTensor,
    InputShapeProfile,  // NEW
};
```

Added `InputShapeProfile` to public exports.

---

## Lines 226-284: Rust-side Impl Block (significantly expanded)

### ShapeProfile (NEW, line 237)

```rust
#[derive(Debug, Clone)]
pub struct ShapeProfile {
    pub name: String,
    pub has_dynamic_shape: bool,
    pub min_shape: Vec<i32>,
    pub opt_shape: Vec<i32>,
    pub max_shape: Vec<i32>,
}
```

**Wait, isn't this the same as `InputShapeProfile`?** Almost. `InputShapeProfile`
is a CXX shared type (owned by the bridge). `ShapeProfile` is a pure Rust type
(owned by Rust). The `get_input_shape_profiles()` method converts from the CXX
type to the Rust type.

**Why two types?** CXX shared types have restrictions: no `impl` blocks, limited
trait deriving, must be `repr(C)` compatible. A pure Rust type is more ergonomic
for downstream callers.

**🔧 IMPROVEMENT:** Consider whether `ShapeProfile` is actually needed. Callers
could just use `InputShapeProfile` directly since it already derives `Debug` and
`Clone`. The conversion is an unnecessary copy if callers don't need Rust-specific
functionality on the type.

### Engine::new / new_managed / new_pinned (lines 258-275)

```rust
impl Engine {
    pub fn new(options: &Options) -> Result<UniquePtr<Engine>, Exception> {
        crate::ffi::load_engine(options)
    }

    pub fn new_managed(options: &Options) -> Result<UniquePtr<Engine>, Exception> {
        crate::ffi::load_engine_managed(options)
    }

    pub fn new_pinned(options: &Options) -> Result<UniquePtr<Engine>, Exception> {
        crate::ffi::load_engine_pinned(options)
    }
```

Thin wrappers around the CXX factory functions. These provide the idiomatic
Rust API: `Engine::new(&opts)` instead of `ffi::load_engine(&opts)`.

### get_input_shape_profiles (line 277)

```rust
    pub fn get_input_shape_profiles(&self) -> Vec<ShapeProfile> {
        self._get_input_shape_profiles()
            .into_iter()
            .map(|p| ShapeProfile {
                name: p.name,
                has_dynamic_shape: p.has_dynamic_shape,
                min_shape: p.min_shape,
                opt_shape: p.opt_shape,
                max_shape: p.max_shape,
            })
            .collect()
    }
```

Converts `Vec<InputShapeProfile>` (CXX) → `Vec<ShapeProfile>` (Rust).

### get_batch_dims (line 294) — BREAKING CHANGE vs upstream

```rust
    pub fn get_batch_dims(&self) -> BatchDims {
        let profiles = self._get_input_shape_profiles();
        let first_dynamic = profiles.iter().find(|p| p.has_dynamic_shape);
        let p = first_dynamic.or_else(|| profiles.first());
        match p {
            Some(p) => BatchDims {
                min: p.min_shape.first().copied().unwrap_or(1) as u32,
                opt: p.opt_shape.first().copied().unwrap_or(1) as u32,
                max: p.max_shape.first().copied().unwrap_or(1) as u32,
            },
            None => BatchDims { min: 1, opt: 1, max: 1 },
        }
    }
```

**Upstream:**
```rust
pub fn get_batch_dims(self: &Engine) -> BatchDims {
    let vs = self._get_batch_dims();
    BatchDims { min: vs[0], opt: vs[1], max: vs[2] }
}
```

**Our approach:** Finds the first dynamic input, uses its d[0] as the batch
range. Falls back to (1,1,1) for fully-static engines.

**Why this is better:** Upstream's `_get_batch_dims()` was computed from global
`mMinBatchSize/mMaxBatchSize` which could be wrong for heterogeneous models.
Ours derives it from the actual per-input profiles.

**Compatibility:** Same return type (`BatchDims`), same semantics for single-
dynamic-input models. Only differs for multi-input heterogeneous models, which
upstream didn't support correctly anyway.

---

## Lines 306-316: BatchDims (unchanged)

```rust
#[derive(Debug, Clone)]
pub struct BatchDims {
    pub min: u32,
    pub opt: u32,
    pub max: u32,
}
```

---

## Lines 318-319: new_output_buffer (unchanged)

```rust
fn new_output_buffer(size: usize) -> Vec<u8> {
    vec![0u8; size]
}
```

Called from C++ via the CXX bridge. Allocates a zero-filled Rust Vec which C++
then writes inference outputs into.

---

## Lines 321-324: Send impl (improved comment)

```rust
// SAFETY: Engine wraps a TensorRT IExecutionContext which is single-threaded.
// Engine can be moved between threads (Send) but must not be shared (not Sync).
// Concurrent inference requires separate Engine instances.
unsafe impl Send for ffi::Engine {}
```

**Upstream:** `// Engine is not thread safe, but can be moved between threads.`

**Ours:** More detailed safety comment explaining why `Send` but not `Sync`.
`IExecutionContext` is not thread-safe — you can't call `enqueueV3` from two
threads simultaneously. But you CAN move the whole Engine to a different thread
(e.g., spawn a dedicated inference thread).

**Why `unsafe`?** Because CXX-generated types don't implement `Send` by default
(they contain raw pointers). We're asserting to the compiler that it's safe to
move this type between threads. This is correct because:
1. All pointers inside Engine are to GPU memory (thread-agnostic) or to
   TensorRT objects (single-owner semantics, movable between threads).
2. No thread-local state is stored in Engine.

**We do NOT impl `Sync`** — which is correct. Two threads cannot call methods
on the same `Engine` simultaneously.
