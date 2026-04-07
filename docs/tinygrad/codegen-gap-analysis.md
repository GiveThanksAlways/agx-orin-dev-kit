# Tinygrad Codegen Gap Analysis — Orin AGX 64GB

*Date: 2026-04-03 (BEAM=0 baseline, 30 workloads)*

## Executive Summary

Tinygrad achieves **16.2% peak TC utilization** and **32.5% peak DRAM bandwidth** on the
Orin AGX. The two root causes are:

1. **TC kernels load directly from DRAM → registers — no shared memory staging**
2. **Conv2d doesn't use tensor cores at all** for many standard shapes

These account for the vast majority of the gap to TensorRT across all categories.

---

## 1. Benchmark Results (BEAM=0 Baseline)

### By Category

| Category     | Avg Gap | Worst Gap | Best BW% | Best TC% | TC Usage |
|-------------|---------|-----------|----------|----------|----------|
| GEMM        | 113.9×  | 613.8×    | 20.9%    | 16.2%    | 6/8      |
| Fused GEMM  | 29.4×   | 52.1×     | 3.4%     | 14.8%    | 2/2      |
| Conv2d      | **280.7×** | **1102.4×** | 8.9%  | 2.5%     | 0/6      |
| Reduce      | 31.9×   | 96.6×     | 32.5%    | —        | 0/5      |
| LayerNorm   | 11.7×   | 16.9×     | 12.6%    | —        | 0/3      |
| Elementwise | 17.2×   | 35.6×     | 14.8%    | —        | 0/3      |
| Attention   | 51.2×   | 73.8×     | 3.4%     | 2.0%     | 0/3      |

### Missing Codegen Features

| Feature | Status | Impact |
|---------|--------|--------|
| Shared memory (ld.shared/st.shared) | **Missing** for TC kernels | 4-10× for large GEMM |
| cp.async (async global→shared) | **Missing** entirely | 1.5-2× memory pipeline |
| shfl (warp shuffle) | **Missing** | 2-5× for reductions |
| Software prefetch | **Missing** | 1.3× for bandwidth-bound |
| Implicit GEMM for conv2d | **Partially working** | 8× for TC vs scalar |
| Double buffering | **Missing** | 1.5× memory pipeline |

---

## 2. Root Cause Analysis

### 2a. Why TC Kernels Don't Use Shared Memory

The code flow from matmul → PTX:

```
Tensor.matmul()
  → Scheduler: Ops.REDUCE(Ops.MUL) over reduce axis
  → postrange.py: _apply_tc_opt() matches MUL→REDUCE pattern
    - Creates AxisType.LOCAL dimensions (thread block indices)
    - Converts to WMMA UOp (register-only)
    - Does NOT create GROUP_REDUCE
  → expander.py: fix_group_for_reduce()
    - Checks for GROUP_REDUCE → finds NONE → no shared memory allocated
  → gpudims.py: creates lidx for LOCAL dimensions
    - No DEFINE_LOCAL ops → no .shared declarations
  → ptx.py: renders loads as ld.global, WMMA as mma.sync
```

**Key architectural decision**: tinygrad maps TC operations as purely register-level
operations. Data flows: `global memory → L1/L2 cache → registers → WMMA → accumulators`.

In contrast, CUTLASS/cuBLAS uses: `global → shared memory (cooperative load) → registers
→ WMMA → accumulators` with double-buffered shared memory tiles.

**The impact**: Without cooperative loading through shared memory, there is no data reuse
between warps. Each warp independently loads its own portion from global memory. For a
2048×2048 GEMM, this means:
- Tinygrad: each warp loads 2048×16 (K×mma_K) elements per iteration independently
- CUTLASS: all warps cooperatively load a 128×32 tile into shared memory, then each
  warp reads its 16×16 portion from shared — 4-8× less global memory traffic

**Quantified**: The 2048×2048 GEMM achieves 3.8 TFLOPS (14.6% of 26 TFLOPS peak).
CUTLASS on SM87 typically achieves 60-80% peak = 15.6-20.8 TFLOPS = **4-5.5× faster**.

### 2b. Why Conv2d Doesn't Use Tensor Cores

Conv2d gets lowered to a loop over input channels with scalar FP16 multiply-add.
The implicit GEMM transformation (im2col → matmul) either:
- Doesn't trigger for certain dimension combinations
- The resulting matmul shape doesn't match TC templates (need K%16==0)

**Example**: `conv2d [1,256,14,14] → [1,512,14,14]` k=3:
- Effective GEMM: M=14×14=196, N=512, K=256×3×3=2304
- K=2304 is divisible by 16 ✓, M=196 is not an issue
- But the kernel runs scalar FP16 — TC matching fails
- **Result**: 1102× gap to theory (19.6ms vs 17.8µs theoretical)

### 2c. Reduction Kernels Missing Warp Shuffle

Softmax/layernorm use `GROUP_REDUCE` which goes through shared memory for cross-warp
reduction. But within a warp, they don't use `shfl` for intra-warp reduction. This
requires `bar.sync` + shared memory even for warp-local operations.

---

## 3. Optimization Roadmap (Priority Order)

### P0: Shared Memory for TC GEMM (Expected: 3-5× for large GEMM)

**What**: Add cooperative shared memory staging for tensor core matmul kernels.

**Where to modify**:
1. `codegen/opt/postrange.py: _apply_tc_opt()` — Generate GROUP_REDUCE or equivalent
   shared memory allocation for TC data staging
2. `codegen/late/expander.py: fix_group_for_reduce()` — Allow TC kernels to request
   shared memory buffers
3. `codegen/gpudims.py` — Ensure cooperative load pattern for shared memory tiles
4. `renderer/ptx.py` — Already supports DEFINE_LOCAL → .shared (no change needed)

**Design pattern**:
```
// Per-block cooperative load (all threads help)
for tile_k in range(K // TILE_K):
    // Load A_tile[TILE_M × TILE_K] into shared memory A (cooperative)
    // Load B_tile[TILE_K × TILE_N] into shared memory B (cooperative)
    __syncthreads()
    // Each warp reads from shared memory for WMMA
    mma.sync on shared memory tiles
    __syncthreads()
```

**Expected impact**: 4-5× for large GEMMs (matching CUTLASS-level performance).

### P1: TC Pattern Matching for Conv2d (Expected: 8× for affected shapes)

**What**: Fix/extend the TC pattern matcher to handle conv2d implicit GEMM shapes.

The conv2d → GEMM lowering already happens, but TC matching fails for certain
output dimension sizes. Need to either:
- Add PADTO support for TC dimensions
- Lower conv2d to explicit im2col then matmul

**VALIDATED FIX: im2col → GEMM with forced kernel separation**

By splitting conv2d into:
1. im2col (pad + _pool + reshape + realize) → separate kernel
2. matmul (single reduce axis → TC matches) → TC-accelerated kernel
3. reshape output

Results (BEAM=0, Orin AGX):

| Conv Shape | Native µs | im2col→GEMM µs | Speedup | Notes |
|-----------|-----------|-----------------|---------|-------|
| (1,256,14,14)→512 | 19,586 | 566 | **34.6×** | Worst case. K=2304, M=196→208 padded |
| (1,128,28,28)→256 | 5,627 | 624 | **9.0×** | K=2304, M=784 |
| (1,128,80,80)→256 | 5,800 | 3,167 | **1.8×** | Large spatial, K=1152 |
| (1,64,56,56)→64 | 1,217 | 718 | **1.7×** | K=576, M=3136 |
| (1,3,224,224)→64 | 1,917 | 6,613 | 0.29× | Small Cin=3: im2col overhead > benefit |
| (1,3,640,640)→32 | 1,577 | 7,786 | 0.20× | Small Cin=3: same |

**Smart policy**: Use im2col→GEMM when Cin>16 and K≥64, native otherwise.

**Root cause of TC failure**: Conv2d creates 3 reduce axes (H, W, Cin) but TC matching
requires single reduce axis unless `TC_OPT>=1`. Even with `TC_OPT=2`, multi-axis TC
averaging only 3-5% peak. Im2col flattens to single K axis → standard TC matching works.

**Code**: `examples/tinygrad/phase1-search/tc_conv2d.py`

### P2: cp.async Memory Pipeline (Expected: 1.5-2× stacked on P0)

**What**: Use `cp.async` for async global→shared memory loads with `bar.arrive`/
`bar.wait` for double buffering.

**Required**: P0 must be done first (need shared memory to pipeline into).

### P3: Warp Shuffle for Reductions (Expected: 2-3× for softmax)

**What**: Add `shfl.sync.down` intrinsic for intra-warp reductions, eliminating
shared memory for warp-local reduce operations.

### P4: L2 Cache Carve-out (Orin-specific, Expected: 1.2-1.5×)

**What**: Orin supports L2 cache partitioning. Pin hot data (weights) in L2 while
streaming activations through L1.

---

## 4. Per-Workload Deep Dive

### GEMM 2048×2048×2048 (6.9× gap)

```
Actual:      4,546 µs = 3.78 TFLOPS (14.5% peak)
Theory:        661 µs = 26.0 TFLOPS (100% peak)  
CUTLASS est: ~1,100 µs = 15.6 TFLOPS (60% peak)

Kernel: r_32_16_32_4_2_2_4_4_128_2
Grid: 16 × 32 blocks, 128 threads/block (32×4 = 4 warps)
Registers: 92 per thread
Shared memory: 0 bytes  ← THE PROBLEM

Inner loop: 128 iterations × 16 mma.sync.m16n8k16
  - 32 global loads per iteration (16 half + 16 half2)
  - All direct global memory, no reuse between warps
  - Memory traffic: ~80 bytes/thread/iteration × 128 threads = 10 KB/block/iter
  - 128 iterations × 512 blocks = 655 MB total traffic  
  - Minimum traffic with shared mem: ~32 MB (20× less)
```

### Conv2d 256→512 at 14×14 (1102× gap)

```
Actual:     19,607 µs = 0.024 TFLOPS (0.09% of TC peak, 0.7% of FMA peak)
Theory:         18 µs = 26.0 TFLOPS (100% TC peak)
FMA theory:    141 µs = 3.3 TFLOPS (100% FMA peak)

Kernel: r_4_7_7_32_2_2_4_256_3_3
Grid: 4 × 7 × 7 blocks = 196 blocks, 128 threads/block
Registers: 40 per thread
Shared memory: 0 bytes
TC usage: NONE — scalar half multiply-add

Problems:
  1. No tensor cores (scalar FP16 multiply-add) → 8× slower than TC
  2. No shared memory → no cooperative data reuse  
  3. Loop over 256 input channels with 9 loads each → 2304 global loads/thread
  4. Conditional loads for padding → branch divergence
  5. Only 796 threads needed (196 blocks × 4 outputs each) → massive under-parallelism
```

---

## 5. Quantified Improvement Targets

| Optimization | Workload | Current | Target | Speedup |
|-------------|----------|---------|--------|---------|
| P0: Shared mem GEMM | gemm_2048³ | 4,546 µs | ~1,100 µs | 4× |
| P0: Shared mem GEMM | gemm_4096³ | 32,546 µs | ~8,000 µs | 4× |
| P1: TC conv2d | conv_256→512_14² | 19,607 µs | ~200 µs | 100× |
| P1: TC conv2d | conv_64→64_56² | 1,483 µs | ~50 µs | 30× |
| P3: shfl reduce | softmax_65536 | 155 µs | ~10 µs | 15× |
| P3: shfl reduce | layernorm_512×4096 | 870 µs | ~100 µs | 9× |

---

## 6. PTX Instruction Analysis

### What tinygrad emits (confirmed from PTX dumps):
- `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` — correct WMMA instruction
- Direct `ld.global` (implicit in pointer dereference) — no staging
- `bar.sync` — only for GROUP_REDUCE kernels
- Scalar half multiply-add for conv2d — not using TC

### What CUTLASS emits (for comparison):
- `mma.sync.aligned.m16n8k16` — same instruction
- `cp.async.ca.shared.global` — async global → shared
- `bar.arrive` / `bar.wait` — async barrier
- `ld.shared` for WMMA operand staging
- `shfl.sync.down` for partial reduction
- Double-buffered shared memory tiles

### Gap: 5 missing instruction classes × their individual speedups ≈ 6-10× total
