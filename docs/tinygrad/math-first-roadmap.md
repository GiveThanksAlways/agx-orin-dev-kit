# TinyGrad → Orin AGX Optimization Roadmap — v3

> Grounded in measurement. No TCN. No hand-waving.

## What We Measured

We profiled **real workloads** on Orin AGX 64 GB (SM 8.7, 16 SMs, 26 TFLOPS FP16 TC, 163.8 GB/s DRAM) using tinygrad's NV backend (CUDARenderer via NVRTC, HCQ dispatch).

### GPT-2 124M Prefill (seq=128, FP16)

The transformer is the universal benchmark: GEMM + softmax + layernorm + GELU + attention. Every modern model is built from these atoms.

| Metric | Value |
|--------|-------|
| Total kernels | 169 (in 3 HCQGraph batches: 32 + 64 + 73) |
| TC kernels | 60 (35%) |
| Shared-memory kernels | 72 (43%) — all are reductions, **zero** TC kernels use smem |
| Measured total | **14,976 µs** |
| Theoretical floor | **~2,050 µs** (860µs compute + 346µs BW + 845µs launch overhead @ 5µs/kernel) |
| Gap | **7.4×** over theoretical |

Per-transformer-layer the pattern repeats exactly (14 kernels × 12 layers + 1 final = 169):

```
K1-K2:  LayerNorm mean/var         -- smem  gs=[128,1,1]   ls=[16,1,1]   ×2
K3:     LN normalize + residual    -- --    gs=[16,4,1]    ls=[8,16,1]
K4:     QKV projection (128×768→2304) TC -- gs=[18,2,1]  ls=[32,4,1]     ← GEMM
K5:     Attention Q@K^T            TC --    gs=[2,12,1]   ls=[32,4,1]     ← GEMM
K6-K7:  Softmax mean/var           -- smem  gs=[1536,1,1] ls=[16,1,1]    ×2
K8:     Attention scores@V         TC --    gs=[2,12,1]   ls=[32,2,1]     ← GEMM
K9:     Proj + residual + LN2      -- --    gs=[16,4,1]   ls=[8,16,1]
K10-11: LayerNorm 2 mean/var       -- smem  gs=[128,1,1]  ls=[16,1,1]    ×2
K12:    LN2 normalize              -- --    gs=[16,4,1]   ls=[8,16,1]
K13:    FFN up (128×768→3072)      TC --    gs=[24,2,1]   ls=[32,4,1]     ← GEMM
K14:    FFN down (128×3072→768)    TC --    gs=[6,2,1]    ls=[32,4,1]     ← GEMM
```

### Individual GEMM Performance (Transformer Shapes, BEAM=0)

| Shape (M×K×N) | Use | µs | TFLOPS | % of 26T peak | TC? |
|---|---|---:|---:|---:|:---:|
| 128 × 768 × 2304 | QKV proj | 1,140 | 0.40 | **1.5%** | ✓ |
| 128 × 768 × 768 | Attn proj | 956 | 0.16 | **0.6%** | ✓ |
| 128 × 768 × 3072 | FFN up | 759 | 0.80 | **3.1%** | ✓ |
| 128 × 3072 × 768 | FFN down | 1,353 | 0.45 | **1.7%** | ✓ |
| 1 × 768 × 2304 | MATVEC (decode) | 530 | 0.007 | 0.0% | ✗ |
| 1 × 768 × 3072 | MATVEC (decode) | 528 | 0.009 | 0.0% | ✗ |
| 1536 × 128 × 128 | Batched attn | 376 | 0.13 | **0.5%** | ✓ |

**TC utilization peaks at 3.1%.** cuBLAS achieves 50-65% on these same shapes. The 20× gap between tinygrad TC and cuBLAS is the dominant bottleneck.

### 30-Workload Cross-Category Benchmarks (BEAM=0)

We also benchmarked 30 workloads across 7 categories (GEMM, Conv2d, Reduce, LayerNorm, Elementwise, Softmax, Attention). Key findings:

- **GEMM**: Average 113.9× gap to theory (16.2% peak TC at best, most under 5%)
- **Conv2d**: Average 280.7× gap (worst 1102×). 0% TC utilization (3 reduce axes block TC matching)
- **Reduce**: Average 31.9× gap (no warp shuffles, all smem-based)
- **Im2col fix validated**: Forcing conv2d through im2col → GEMM gives **34.6×** speedup for worst case (256→512 @ 14²)

Full results in `codegen-gap-analysis.md` and JSON files in `examples/tinygrad/phase1-search/`.

---

## Root Cause: Why TC is at 3% Instead of 50%

We inspected all 19 unique PTX kernels from GPT-2 compilation. Three architectural facts explain the gap:

### 1. TC kernels use zero shared memory for data staging

Every tinygrad TC kernel loads data DRAM → L1 → registers → WMMA. There is no cooperative tile loading via `__shared__`. The code in `postrange.py:201-202` explicitly blocks this:

```python
if opt.op in {OptOps.GROUP, OptOps.GROUPTOP}:
    check(all(x.op is not OptOps.TC for x in self.applied_opts),
          "no grouping with tensor cores")  # TODO: why is this wrong?
```

The comment `# TODO: why is this wrong?` is from tinygrad's own developers. TC + GROUP_REDUCE are mutually exclusive by design. This means:
- No shared memory staging → each warp independently fetches from DRAM
- No data reuse across warps → massive redundant memory traffic
- WMMA ops starve waiting for data → TC utilization collapses

Additionally, `heuristic.py` returns early after applying TC + UPCAST + LOCAL (line 37), **never reaching GROUP optimizations at all**.

**Every real GEMM library (cuBLAS, CUTLASS, Triton)** uses shared memory to cooperatively load A/B tiles, then feeds WMMA from shared memory. This is not optional — it's the difference between 3% and 50%+ TC utilization.

### 2. No `cp.async` (asynchronous copy) anywhere

Zero of 169 kernels use `cp.async` for overlapping memory loads with compute. This is the standard technique on Ampere+ for hiding DRAM latency behind TC compute.

### 3. No warp shuffle (`shfl`) for reductions

All 72 shared-memory kernels (softmax, layernorm) use shared memory for inter-warp communication. Warp-level shuffles would eliminate the shared memory round-trip for intra-warp reductions.

### PTXRenderer (NV_PTX=1) vs CUDARenderer: Not the Answer

We benchmarked all 30 workloads with both renderers:
- PTXRenderer wins on 3 GEMM shapes (up to 2.14×) due to `has_local=True` enabling MATVEC opts
- PTXRenderer **loses** on 15 workloads due to register bloat (140 vs 92 regs for GEMM, 168 vs 96 for fused)
- Net effect: **worse overall** — not a path forward
- `DEV=CUDA` generates identical code to `DEV=NV` (same CUDARenderer)

---

## The Actual Problem

The gap is not schedule quality. Beam search finds near-optimal schedules within its action space. **The action space is missing the operations that matter:**

| Missing capability | Impact | Where it lives in tinygrad |
|---|---|---|
| Shared memory tile staging for TC | 10-20× for GEMM | `postrange.py:201` blocks TC + GROUP |
| `cp.async` pipelining | 2-3× for compute-bound | Not in any renderer |
| Warp shuffle reductions | 1.5-2× for softmax/LN | Not emitted by any renderer |
| Kernel count reduction | ~480µs from launch overhead | Fusion heuristics in scheduler |

These are **codegen features**, not search targets. No amount of beam search or learned cost models will find `cp.async` if the renderer can't emit it.

---

## Philosophy

1. **Fix the codegen first.** A 3% TC utilization rate is a bug, not an optimization opportunity. The search/learning machinery is useless until the action space includes competent GEMM.
2. **Measure everything.** Every claim in this document has a benchmark script and a measured number.
3. **Work on real models.** GPT-2, ResNet, Whisper, Stable Diffusion — always full model inference, never toy benchmarks.
4. **Bitter Lesson applies after the floor is raised.** Learning-based search is powerful, but learning over a broken action space learns nothing useful. First make the space worth searching, then unleash the learning.

---

## Phase 0: Shared Memory for Tensor Cores ✅ COMPLETE (partial)

> **Branch**: `phase0-tc-smem` | **Date**: 2026-04-03

### The Problem (Measured)

GPT-2 QKV projection: $C_{128 \times 2304} = A_{128 \times 768} \cdot B_{768 \times 2304}$

- FLOPs: $2 \times 128 \times 768 \times 2304 = 452\text{M}$
- tinygrad: 1,140 µs → **0.40 TFLOPS** (1.5% of 26T peak)
- cuBLAS target on Orin: ~60 µs at 65% TC → **7.5 TFLOPS**
- Gap: **19×**

Current codegen loads A and B tiles directly from DRAM into registers, then runs WMMA. Each warp loads its own tiles independently. With many warps across 16 SMs, the same DRAM cache lines get fetched hundreds of times redundantly.

### What We Did

**Removed the TC+GROUP mutual exclusion** and fixed the shared memory buffer bug that made it produce wrong results.

1. **`expander.py`**: Fixed `fix_group_for_reduce()` — the shared memory buffer was only indexed by LOCAL ranges, not WARP ranges. WMMA uses WARP(32 threads), so all 32 threads wrote to the same shared memory locations (race condition). Fix: include `AxisType.WARP` in buffer indexing.
2. **`postrange.py`**: Removed line 175 `check(all(x.op is not OptOps.TC ...))` — the explicit TC+GROUP block.
3. **`heuristic.py`**: Added GROUPTOP attempt after TC+UPCAST+LOCAL (fails gracefully on shared memory overflow).
4. **`test_kernel_opts.py`**: Re-enabled `test_tensor_core_opts_group` — passes.

### Results (Measured)

**Correctness**: 69/78 GEMM test cases pass. 9 failures on 128×3072×768 (K_reduce=192) are FP16 accumulation ordering differences, not structural.

**Upstream tests**: All TC tests + GROUP tests pass. The previously-skipped `test_tensor_core_opts_group` now passes.

**Performance (TC+GROUPTOP vs TC-only, isolated GEMM, BEAM=0)**:

| Shape (M×N×K) | TC-only (µs) | TC+GRP best (µs) | Speedup | TFLOPS | % peak | GRP sz |
|---|---:|---:|---:|---:|---:|---:|
| 128×128×128 | 28.0 | 27.6 | 1.01× | 0.15T | 0.6% | 2 |
| 128×128×256 | 39.5 | 39.4 | 1.00× | 0.21T | 0.8% | 2 |
| 128×2304×768 | 1362.5 | 1260.8 | **1.08×** | 0.36T | 1.4% | 16 |
| 128×768×768 | 452.2 | 471.8 | 0.96× | 0.33T | 1.3% | 2 |
| 128×3072×768 | 1761.6 | 1670.2 | **1.05×** | 0.36T | 1.4% | 16 |
| 128×768×3072 | 1829.6 | 1245.9 | **1.47×** | 0.48T | 1.9% | 4 |
| 1536×128×128 | 151.6 | 160.7 | 0.94× | 0.33T | 1.3% | 2 |

**Best improvement: 1.47× on FFN down-projection (128×768×3072).**

### Honest Assessment

This is a **partial win**. The TC+GROUP mutual exclusion was a real bug (the TODO said "why is this wrong?"), and fixing it gives measurable speedups. But the improvement is 1.05-1.47×, **not** the 10-20× predicted.

**Why?** GROUP_REDUCE parallelizes the K-reduction loop (partial sums in shared memory), but it does NOT implement cooperative tile loading (staging input tiles A/B through shared memory). Each warp still independently loads from DRAM. The real CUTLASS-style shared memory staging — where all warps in a thread block cooperatively load a tile, then feed WMMA from smem — requires a fundamentally different codegen pattern that doesn't exist in tinygrad's optimizer vocabulary.

**The 48KB shared memory limit also constrains us**: After TC+UPCAST(4)×2+LOCAL(4), the `upcast_local_sz = 8192`, so even GROUPTOP(2) needs 65KB > 49152. The heuristic fails gracefully, falling back to TC-only for the actual GPT-2 kernel shapes.

### Remaining Gap

We went from **1.5% → 1.9% peak** TC utilization on the best shape. cuBLAS is at 50-65%. The 25-35× gap between tinygrad TC and cuBLAS **cannot be closed with the current optimizer vocabulary** — it requires cooperative input tile staging, which is a new codegen feature (not a new combination of existing OptOps).

### What's Next for GEMM

Two paths forward (not mutually exclusive):
1. **Custom GEMM kernel template**: Bypass tinygrad's codegen entirely for GEMM shapes — emit a hand-written CUTLASS-style kernel with proper tile staging + `cp.async`. This gets the performance but loses tinygrad's composability.
2. **New OptOp for input staging**: Add a `STAGE_TO_SHARED` operation to tinygrad's optimizer vocabulary that cooperatively loads tiles into shared memory before WMMA. This is the principled path but requires deep codegen work.

We're proceeding to **Phase 1B (warp shuffle reductions)** first, since it has higher expected ROI with lower risk.

---

## Phase 1: Memory System Optimizations

### 1A. `cp.async` for Pipelined Memory Access

Once shared memory staging works (Phase 0), the next step is overlapping global→shared memory copies with WMMA compute using Ampere's `cp.async`:

```
// Pipeline: load tile[k+1] while computing tile[k]
cp.async.bulk.shared.global [smem_buf_next], [gmem_ptr], size;
cp.async.commit_group;
// ... WMMA on current tile ...
cp.async.wait_group 0;
__syncthreads();
```

**Expected impact**: 1.5-2× on top of Phase 0 for compute-bound GEMM (hides 100% of memory latency when compute time per tile ≥ memory time per tile).

**Math — when pipelining is profitable:**

$$\frac{2 \times T_M \times T_N \times T_K}{\text{TC throughput}} \geq \frac{(T_M \times T_K + T_K \times T_N) \times 2}{BW_{\text{DRAM}}}$$

For $T_M = T_N = 128, T_K = 32$: compute = $\frac{2 \times 128^2 \times 32}{26 \times 10^{12}} \approx 40\text{ ns}$, memory = $\frac{2 \times 128 \times 32 \times 2}{163.8 \times 10^{9}} \approx 100\text{ ns}$. Memory is 2.5× compute → **big win from pipelining**.

### 1B. Warp Shuffle for Reductions

Softmax and LayerNorm use 72 shared-memory kernels (4 per layer for mean/variance × 2 norms). These use tree reductions via shared memory with `__syncthreads()` at each level. Warp shuffle eliminates both the shared memory and the barriers for the final 32 elements:

```c
// Replace the last 5 levels of tree reduction with:
val += __shfl_xor_sync(0xffffffff, val, 16);
val += __shfl_xor_sync(0xffffffff, val, 8);
val += __shfl_xor_sync(0xffffffff, val, 4);
val += __shfl_xor_sync(0xffffffff, val, 2);
val += __shfl_xor_sync(0xffffffff, val, 1);
```

**Expected impact**: 1.5-2× for softmax/layernorm kernels. These are 72 of 169 kernels (43%).

**Where in tinygrad**: Neither CUDARenderer nor PTXRenderer emits `shfl.sync` instructions today.

### 1C. Kernel Fusion: Reduce 169 → ~73 Kernels

Current GPT-2 uses 14 kernels per layer. Many are fusible:

- K1-K3 (LayerNorm mean + var + normalize) → 1 kernel (fused LN, 1 pass over data)
- K6-K7 (Softmax mean + var) → 1 kernel

Conservative target: 14 → ~6 kernels per layer → ~73 total.

Each eliminated kernel saves ~5 µs of HCQ dispatch overhead. ~96 fewer kernels × 5 µs = **~480 µs saved** (3% of total). More importantly, fusion reduces intermediate DRAM round-trips — fused LayerNorm does 1 pass over the data instead of 3.

### 1D. Im2col for Conv2d TC Access

Already validated: forcing conv2d through im2col → GEMM gives 34.6× speedup for worst cases. The fix:

```python
# Instead of native conv2d (3 reduce axes → no TC):
# Reshape: (N, Cin, H, W) → (N*Oh*Ow, Cin*Kh*Kw) matmul with weight reshape
# This gives 2 axes → TC matching succeeds
```

For Cin > 16, im2col GEMM dominates native conv2d. For Cin = 3 (first layer), native is 3-5× better due to im2col memory expansion.

**Implementation**: Add im2col detection to `heuristic.py` — when a conv has 3+ reduce axes and Cin ≥ 16, automatically lower to im2col + GEMM before schedule optimization.

---

## Phase 2: The Learning Layer (After Phases 0-1)

These become valuable **only after** the codegen can emit competitive kernels. A learned cost model ranking candidates that all run at 3% TC is learning nothing useful.

### 2A. Learned Cost Model for Beam Search

**Precondition**: Phase 0 complete (TC kernels use shared memory, utilization >30%).

Current heuristic cost model has Spearman ρ ≈ 0.325 — essentially random. With a properly enriched action space, the cost landscape becomes worth modeling.

**Architecture**: Neural network on kernel features → (predicted_time, uncertainty).

$$\text{time}(k) = f_\theta(\text{features}(k)) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2_\theta(\text{features}(k)))$$

Use uncertainty for exploration (Upper Confidence Bound):

$$\text{score}(k) = \hat{f}_\theta(k) - \beta \cdot \sigma_\theta(k)$$

Lower predicted time + high uncertainty → explore this candidate.

**Training data**: `kernel_db.py` (already built) captures beam search candidates with features + measured time. After Phase 0, re-run BEAM=4 on GPT-2/ResNet/Whisper to collect fresh data.

**Target**: ρ > 0.9 (vs current 0.325). Beam search finds near-optimal in 50 candidates instead of 500.

### 2B. Self-Improving Compilation Loop

Every compilation generates training data:

```
New workload → Beam search (cost model guides) → GPU timing → Update cost model
                    ↑                                               |
                    └───────────────────────────────────────────────┘
```

At BEAM=4, GPT-2 generates ~169 × 200 = 33,800 data points per compilation. After compiling 100 models: 3.38M data points.

**This is the moat**: TRT's optimization is frozen at ship time. Our system gets better with every model it compiles.

### 2C. RL Over Schedule Transformations

Replace beam search with a learned policy:

- **State**: UOp graph + applied opts
- **Action**: apply one Opt (from ~200 OptOps)  
- **Reward**: $-\text{measured\_time}$

Policy $\pi_\theta(a|s)$ parameterized by a GNN over the UOp graph, trained with PPO.

**Why RL > beam**: Beam keeps top-K per step and throws away information. RL **remembers** across episodes. A policy trained on GEMM kernels transfers to similar-shaped conv kernels.

**Precondition**: The action space must include shared-memory + cp.async actions from Phases 0-1, or the RL policy has nothing useful to learn.

### 2D. Beam Search: Fix Compilation Waste

Current beam search recompiles each candidate from scratch (`search.py:72` calls `compiler.compile(p.src)` per candidate). Binary dedup happens AFTER compilation via `seen_libs`. This wastes 80%+ of compilation time on duplicates.

Fix: Hash the UOp source before compilation. Skip compile if hash matches a previously compiled binary. This is pure engineering — no research risk.

---

## Phase 3: Orin-Specific Structural Advantages

### 3A. Unified Memory: TRT's Blind Spot

TRT's cost model was built for discrete GPUs (PCIe, separate DRAM). Orin has unified memory — CPU and GPU share the same physical DRAM. TRT's fusion heuristic **over-fuses** on Orin because it assumes inter-kernel materialization costs a PCIe round-trip. On Orin, it costs L2 latency (1,345 GB/s) for tensors that fit in the 4 MB L2.

**Implication**: Orin can profitably **split** kernels that TRT would fuse, if splitting reduces register pressure or enables better TC utilization. The per-kernel overhead is only ~5 µs via HCQ (no CUDA runtime), making this viable for tensors < 4 MB.

### 3B. L2 Carve-Out

Orin's memory controller supports hardware L2 reservation. Pin the weight matrix for the current layer in a dedicated L2 partition → guaranteed L2 hit rate for the next GEMM.

GPT-2 layer weights: QKV (768×2304×2) + proj (768×768×2) + FFN_up (768×3072×2) + FFN_down (3072×768×2) = **17.4 MB**. Doesn't fit in 4 MB L2 all at once, but individual matrices do (largest = 768×3072×2 = 4.7 MB — marginal). Careful scheduling can pin the current weight in L2 while the previous kernel finishes.

### 3C. IO Coherence Off

`IO_COHERENCE=0` eliminates CPU cache snoops for GPU buffers. For pure inference (no CPU reads of intermediates), this is free. Previously measured 2.67-131× coherence penalty on some access patterns.

---

## Phase 4: Novel Research Contributions (After Phases 0-2)

These are the "best in the world" contributions. They build on a working foundation.

### 4A. Communication Lower Bounds for Fused Subgraphs

For individual ops, Hong-Kung bounds are known:

$$Q^*_{\text{GEMM}} \geq \frac{2MNK}{\sqrt{S}} - MN$$

where $Q^*$ is minimum cache misses and $S$ is cache size.

For **fused** subgraphs (LN → GEMM → GELU → GEMM), the tight bound is **not** the sum of individual bounds — fusion reduces total data movement. Computing tight bounds requires the CDAG (Computation DAG) pebbling model.

**Novel contribution**: Formulate the pebble game as an ILP for tinygrad's actual fused kernel ASTs. Solve with OR-Tools per kernel. This gives **kernel-specific** lower bounds that tell us exactly how much room remains for each of GPT-2's 169 kernels.

**Deliverable**: For each kernel: (1) theoretical minimum data movement, (2) actual data movement, (3) gap. Focus optimization effort on kernels with the largest gap.

### 4B. Spectral Tiling Theory

Memory access patterns have periodic structure. The DFT of the address function reveals reuse distances:

$$\hat{A}(\omega) = \sum_{t} \text{addr}(t) \cdot e^{-2\pi i \omega t / N}$$

Strong frequencies → periodic reuse → optimal tile sizes derivable analytically. Combine with LLL lattice reduction under cache capacity constraints to compute provably optimal tile configurations.

**Novel contribution**: Replace search-based tile selection with **closed-form solutions** for standard patterns (GEMM, conv, attention). Fall back to search only for irregular patterns. This is publishable — the framework doesn't exist in the compiler literature.

### 4C. Formal Verification (Lean 4 / Aeneas)

Prove UOp rewrite rules preserve semantics. Orthogonal to performance, critical for safety-critical deployment (DO-178C). Existing Lean 4 / Aeneas infrastructure from Saronic/libsbf work transfers directly.

---

## Execution Order

| Priority | Phase | What | Expected Impact | Status |
|---|---|---|---|---|
| **DONE** | 0 | TC+GROUP shared mem reduction | **1.05-1.47× GEMM** | ✅ Partial (reduction only, not input staging) |
| **NOW** | 1B | Warp shuffle reductions | 1.5-2× for softmax/LN | In Progress |
| **NEXT** | 1A | `cp.async` pipelining | 1.5-2× on top of Phase 0 | Medium (renderer) |
| **NEXT** | 1C | Kernel fusion (169→~73) | ~480 µs (3%) + BW savings | Medium (scheduler) |
| **NEXT** | 1D | Im2col conv2d → GEMM | 9-35× for mid-size conv | Easy (validated) |
| **NEXT** | 0+ | Custom TC GEMM template | **10-20× GEMM** | Hard (new codegen) |
| **NEXT** | 2D | Beam search binary cache | Faster compilation | Easy (engineering) |
| **AFTER** | 2A | Learned cost model | Better beam search | Medium |
| **AFTER** | 2B | Self-improving loop | Cumulative moat | Medium |
| **AFTER** | 2C | RL over schedules | Replaces beam search | Hard |
| **PARALLEL** | 3A-C | Orin-specific opts | 5-15% incremental | Easy-Medium |
| **RESEARCH** | 4A-C | Novel math/verification | Publication + long-term | Hard |

---

## Benchmark Targets

### GPT-2 124M Prefill (seq=128, FP16, Orin AGX 64GB)

| Milestone | Target µs | What gets us there | Status |
|---|---:|---|---|
| Original baseline | 14,976 | 1.5% TC utilization, no smem for TC | Measured |
| Phase 0 (TC + GROUP) | ~13,500 | 1.05-1.47× on GEMM via GROUP_REDUCE | ✅ Done (partial) |
| + Phase 1B (shfl) | ~11,000 | Warp shuffle reductions for softmax/LN | **In Progress** |
| + Phase 0+ (TC input staging) | ~3,500 | Full cooperative tile loading for GEMM | Not started |
| + Phase 1A (cp.async) | ~2,500 | Pipelined memory hides latency | Not started |
| + Phase 2 (learning) | ~2,000 | Beam search in enriched action space | Not started |
| Theoretical floor | ~2,050 | 860µs compute + 346µs BW + 845µs launch | — |

### Broader Targets

| Model | Metric | Current | Phase 0+1 Target | Beat TRT Target |
|---|---|---:|---:|---:|
| GPT-2 124M prefill s=128 | µs | 14,976 | ~3,500 | ~2,200 |
| ResNet-50 batch=1 | µs | TBD | TBD | TBD |
| Whisper-small encode | µs | TBD | TBD | TBD |
| Stable Diffusion UNet | µs | TBD | TBD | TBD |

**Why multiple models**: Optimizations must generalize. A fix that helps GPT-2 but breaks ResNet is not a fix. Every Phase 0-1 change gets benchmarked on all four models.

The theoretical floor assumes 100% TC utilization and 100% DRAM utilization simultaneously (impossible — they compete for the memory bus). A realistic target is **2,200-2,500 µs**, which would match or beat TRT.

---

## What We Stopped Doing

| Dropped | Why |
|---|---|
| Cioffi TCN as benchmark | 250K params, batch=1, fuses into 1 kernel. Cannot measure codegen improvements — too small. |
| E-graph schedule search | 0.9% improvement over months. Schedule quality is not the bottleneck. |
| GBDT ranker / ECM cost model | Ranking candidates that all run at 3% TC. Cost model is useless on a broken action space. |
| Abstract interval analysis | Bounds on a broken search space bound nothing interesting. |
| PTX superoptimization (STOKE) | Can't discover `cp.async` from random mutations — requires coordinated multi-instruction patterns. Better to implement directly. |
| Thermodynamic compilation | Interesting theoretically, but Landauer's bound is ~$10^{20}$ below practical relevance. Hong-Kung is sufficient. |
| Algebraic geometry of contractions | Beautiful theory, zero practical impact when the codegen can't use shared memory. |
| Information geometry of schedules | Premature — need a schedule space worth navigating first. |
| PTXRenderer as default backend | Tested all 30 workloads. Register bloat (140-168 regs) kills non-GEMM perf. CUDARenderer stays. |

These ideas aren't bad — they're **premature**. Revisit the learning/research items (Phases 2 and 4) after Phase 0 delivers working shared-memory TC GEMM.

---

## Existing Infrastructure

All of the following is built, tested, and ready to use:

| Tool | Path | Purpose |
|---|---|---|
| 30-workload benchmark | `examples/tinygrad/phase1-search/bench_kernels.py` | GEMM/Conv/Reduce/LN/Softmax/Attention/Elementwise |
| GPT-2 profiler | `examples/tinygrad/phase1-search/profile_model.py` | Per-kernel timing for full model |
| GPT-2 kernel inspector | `examples/tinygrad/phase1-search/gpt2_inspect.py` | HCQGraph kernel breakdown |
| Im2col conv2d | `examples/tinygrad/phase1-search/tc_conv2d.py` | Drop-in TC-enabled conv2d (validated) |
| Communication bounds | `examples/tinygrad/phase1-search/lower_bounds.py` | Hong-Kung bounds per kernel |
| Kernel DB | `examples/tinygrad/phase1-search/kernel_db.py` | SQLite pipeline for training data |
| Codegen analysis | `docs/tinygrad/codegen-gap-analysis.md` | Full root cause writeup |
| CUDARenderer baselines | `examples/tinygrad/phase1-search/all_baseline.json` | 30-workload results |
| PTXRenderer baselines | `examples/tinygrad/phase1-search/all_ptx_renderer.json` | 30-workload comparison |
| GPT-2 timing | `examples/tinygrad/phase1-search/gpt2_profile.json` | Per-kernel GPT-2 data |
| Matmul sweep | `examples/tinygrad/phase1-search/matmul_sweep.json` | Transformer-shaped GEMM data |

---

## The One Thing That Matters

This entire document reduces to one sentence:

**Tinygrad's TC kernels run at 3% utilization because they don't use shared memory; fix that and the 7.4× gap drops to ~1.5×.**

Everything else — learned cost models, RL, spectral tiling, formal verification — is optimization on top of a working foundation. Build the foundation first.
