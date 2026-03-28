# lib.rs — Code Review

Rust↔C++ FFI bridge. 227 → 291 lines. This is the public Rust API for libinfer consumers.

---

## CXX Bridge — Shared Types (lines 42–102)

### TensorDataType

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorDataType {
    UINT8, FP32, FP16, INT64, INT32, BOOL,
}
```

Added `FP16` and `INT32` (C++ side updated to match). CXX shared enums are `repr(u8)` — discriminant order must match between Rust and C++, which CXX enforces at codegen time.

### TensorInfo / InputTensor / OutputTensor

Unchanged from upstream. `Vec<u8>` for data is raw tensor bytes; caller interprets according to `dtype`.

### InputShapeProfile — NEW

```rust
struct InputShapeProfile {
    name: String,
    has_dynamic_shape: bool,
    min_shape: Vec<i32>,
    opt_shape: Vec<i32>,
    max_shape: Vec<i32>,
}
```

Replaces upstream's flat `Vec<u32>` batch dims. Per-input min/opt/max shape profiles.

`Vec<i32>` because TRT's `Dims` has variable `nbDims` (CXX doesn't support fixed-size arrays in shared types). `i32` instead of `int64_t` because all reasonable shapes fit and CXX handles i32 better in shared types.

### Options

Unchanged.

## extern "Rust" Block (lines 104–107)

```rust
fn new_output_buffer(size: usize) -> Vec<u8>;
```

Unchanged. C++ calls into Rust's allocator to create output buffers. The returned `Vec<u8>` is Rust-owned — when it crosses back as part of an `OutputTensor`, there's no double-free since Rust's allocator created it.

## unsafe extern "C++" Block (lines 109–197)

All C++ method declarations for Rust.

### Engine Constructor

```rust
fn load_engine(options: &Options) -> Result<UniquePtr<Engine>>;
```

`Result<>` wrapping means C++ exceptions become `Err(cxx::Exception)` in Rust.

### Metadata

```rust
fn get_input_dims(self: &Engine) -> Vec<TensorInfo>;
fn get_output_dims(self: &Engine) -> Vec<TensorInfo>;
fn _get_input_shape_profiles(self: &Engine) -> Vec<InputShapeProfile>;
fn get_num_inputs(self: &Engine) -> usize;
fn get_num_outputs(self: &Engine) -> usize;
```

Removed: `_get_batch_dims()` and `get_output_len()` (assumed single-batch-dim semantics). Added: per-input profiles and O(1) counts.

### Inference Paths

```rust
fn infer(self: Pin<&mut Engine>, input: &Vec<InputTensor>) -> Result<Vec<OutputTensor>>;
fn infer_cuda_graph(self: Pin<&mut Engine>, input: &Vec<InputTensor>) -> Result<Vec<OutputTensor>>;
```

`Pin<&mut Engine>` — CXX requires `Pin` for methods on C++ objects to prevent Rust from moving the `Engine` while C++ holds internal pointers. You can still call methods, you just can't `std::mem::swap` the engine.

### Explicit Graph API

```rust
fn capture_cuda_graph(self: Pin<&mut Engine>, batch_size: i32) -> Result<()>;
fn run_cuda_graph(self: Pin<&mut Engine>) -> Result<()>;
fn run_cuda_graph_async(self: Pin<&mut Engine>) -> Result<()>;
fn sync_inference_stream(self: Pin<&mut Engine>) -> Result<()>;
fn invalidate_cuda_graph(self: Pin<&mut Engine>) -> Result<()>;
```

All `Result<()>` — success or C++ exception.

### Direct I/O

```rust
fn write_input_buffer(self: Pin<&mut Engine>, index: usize, data: &[u8]) -> Result<()>;
fn read_output_buffer(self: Pin<&mut Engine>, index: usize, dest: &mut [u8]) -> Result<()>;
fn get_input_buffer_size(self: &Engine, index: usize) -> Result<usize>;
fn get_output_buffer_size(self: &Engine, index: usize) -> Result<usize>;
```

`&[u8]` → `rust::Slice<const uint8_t>` in C++. Zero-copy: pointer+length, no allocation. `&mut [u8]` → `rust::Slice<uint8_t>` — C++ writes directly into the Rust caller's buffer.

Buffer size getters take `&Engine` (const).

### Device Pointers

```rust
fn get_input_device_ptr(self: &Engine, index: usize) -> Result<usize>;
fn get_output_device_ptr(self: &Engine, index: usize) -> Result<usize>;
fn write_input_from_device(self: Pin<&mut Engine>, index: usize,
                           src_device_ptr: usize, bytes: usize) -> Result<()>;
```

CXX maps `uintptr_t` ↔ `usize`. On the Rust side, `usize` can't be accidentally dereferenced — you'd need an explicit unsafe cast.

## Re-exports (lines 200–208)

Added `InputShapeProfile` and `Engine` to the `pub use` block. `Engine` was previously accessed via a separate `use crate::ffi::Engine` that didn't re-export it — external consumers who imported `libinfer::Engine` directly would get a compilation error. Fixed in `5d62197`. All CXX bridge types are now available as `libinfer::*`.

## Pure Rust Types (lines 212–234)

### ShapeProfile

Rust-native mirror of `InputShapeProfile`. `get_input_shape_profiles()` converts from CXX type to this one. Exists because CXX shared types have restrictions (no custom `impl` blocks, limited derives). Somewhat redundant since `InputShapeProfile` already derives `Debug + Clone`, but keeps the public API free of CXX-bridge type constraints.

### BatchDims

Unchanged. Backward-compatible batch range type.

## Engine Impl Block (lines 236–281)

### `Engine::new()`

Thin wrapper: `Engine::new(&opts)` instead of `ffi::load_engine(&opts)`.

### `get_input_shape_profiles()`

Converts `Vec<InputShapeProfile>` (CXX) → `Vec<ShapeProfile>` (Rust). Field-by-field copy.

### `get_batch_dims()`

Finds the first dynamic input, uses its d[0] as the batch range. Falls back to `(1, 1, 1)` for fully-static engines. Same return type as upstream (`BatchDims`), same semantics for single-dynamic-input models. Only differs for multi-input heterogeneous models (which upstream didn't handle correctly).

## new_output_buffer() (lines 284–286)

```rust
fn new_output_buffer(size: usize) -> Vec<u8> {
    vec![0u8; size]
}
```

Called from C++ to allocate Rust-owned output buffers. Zero-filled.

## Send impl (lines 288–291)

```rust
unsafe impl Send for ffi::Engine {}
```

Correct: all internal pointers are to GPU memory (thread-agnostic) or TRT objects (single-owner, movable). No thread-local state.

`Sync` is deliberately NOT implemented — `IExecutionContext::enqueueV3()` is not thread-safe. Concurrent inference requires separate engine instances.

---

## Changes vs Upstream

| Area | Upstream | This branch |
|------|----------|-------------|
| TensorDataType | UINT8, FP32, INT64, BOOL | + FP16, INT32 |
| Shape profiles | `_get_batch_dims()` → flat array | `_get_input_shape_profiles()` → per-input |
| Inference paths | `infer()` only | + `infer_cuda_graph()` |
| Graph control | — | capture, run, run_async, sync, invalidate |
| Direct I/O | — | write/read buffers, buffer sizes |
| D2D | — | device pointers, write_input_from_device |
| Safety | 1-line comment | Detailed Send rationale |
