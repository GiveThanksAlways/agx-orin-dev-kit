# Phase 0 Remaining Gaps — What Needs to Be Done

**Date**: 2026-03-30 (audited, revalidated 2026-04-02)  
**Hardware**: Orin AGX 64GB, SM 8.7, 16 SMs, JetPack 6.2, CUDA 12.6  
**Status**: ★★★ FOUNDATION SOLID, NOT COMPLETE — Phase 0 is materially better after audit, and the latest live seeded suite now clears the empirical 95% coverage target, but enough heuristic structure remains that later phases should still treat Phase 0 as strong scaffolding, not finished science.

## Environment Setup

All phase0-hw-model scripts require the tinygrad nix dev shell:

```bash
cd examples/tinygrad && nix develop
cd phase0-hw-model
DEV=NV python3 <script>.py
```

The flake at `examples/tinygrad/flake.nix` provides CUDA 12.6, Python 3.12, and
sets PYTHONPATH to include `external/tinygrad/`.

## Phase 0 Final Metrics (Validated 2026-03-30)

| Metric | Phase 0 (ECM) | Phase 1 (pairwise) | Target | Notes |
| ------ | ------------- | ------------------ | ------ | ----- |
| Corpus size | 319 logs, 28320 candidates | same corpus | — | |
| MAPE | 70.9% | n/a (ranking model) | ≤20% | MAPE is a pointwise metric |
| Spearman ρ (offline CV) | 0.325 | **0.425** | ≥0.80 | +0.100 from Phase 1 |
| Spearman ρ (live, per-iter) | — | **0.079** | ≥0.80 | Avg over iters with ≥3 candidates |
| Best-pick match | 13% | **20%** | ≥50% | +7pp |
| Top-5 overlap | 36% | **49%** | ≥70% | +13pp |
| Abstract soundness | — | **98.4%** | ≥95% | ✅ Met |
| Abstract prune rate | — | **3.1%** | — | Free pruning |

## Phase 0 Conclusion

Phase 0 is **not done** in the strict sense. It is now a useful hardware-aware
baseline and feature pipeline. The earlier **93.0%** live GEMM coverage miss is
no longer representative after the later lower-bound and small-grid fixes; the
latest Phase 1 seeded live suite measured **98.8% minimum** interval coverage
across the representative workloads that were rerun. That closes the immediate
empirical-coverage gap, but it does **not** mean the model is finished science.
The ECM and interval models still contain heuristic assumptions around working
set shape, read/write split, and latency penalties that need continued
tightening.

What Phase 0 now provides reliably:

- Real kernel resource extraction from tinygrad's NV runtime metadata instead of weak fixed defaults.
- Occupancy estimation that respects Ampere-like register allocation granularity.
- A stronger feature path for Phase 1 ranking and beam pruning.

What Phase 0 still does not provide:

- A live interval model with strong causal justification instead of empirical calibration.
- A sufficiently data-driven read/write decomposition.
- A cost model precise enough to remove the need for benchmarking in live beam search.

Phase 0 deliverables:

- `orin_hw_model.toml` — hardware parameter file ✅
- `ecm_cost_model.py` — analytical ECM model ✅
- `residual_corrector.py` — learned residual corrector ✅
- `ecm_validate.py` — validation harness ✅
- `collect_beam_data.py` — beam data collection ✅
- Corpus: 319 beam logs, 28320 candidates ✅

---

### 1. Feature Extraction: Working Set Estimation is Wrong — ✅ IMPLEMENTED

**Impact**: MAPE > 60%, 63% of predictions bottleneck on l2_bw  
**File**: `ecm_validate.py:67`

The ECM validator uses `bytes_unique = c['memory_bytes']` as the working set. But `memory_bytes` from tinygrad's beam search is the *total unique buffer footprint* — it does not reflect *spatial reuse within a tile*. For a 512×512 matmul with 128×128 tiles, the actual working set per wave is ~196KB (fits in L2), not 1.5MB (the full buffer set).

**Fix**: Compute working set from tile sizes:

```text
ws_per_tile = (tile_m × tile_k + tile_k × tile_n + tile_m × tile_n) × dtype_bytes
ws_per_wave = ws_per_tile × min(grid_blocks, sm_count × blocks_per_sm)
working_set = min(ws_per_wave, memory_bytes)
```

This requires extracting tile dimensions from the `opts` list (`LOCAL`, `GROUP`, `UPCAST` axes).

### 2. Feature Extraction: Read/Write Split is Heuristic Guesswork — ✅ IMPLEMENTED

**Impact**: ~15-30% error contribution  
**File**: `ecm_validate.py:42-52`

The read/write split uses a crude `reuse_ratio` heuristic (>2.0 → 85% read, <1.5 → 50% read). Beam candidates have `load_store_bytes` but no separate `bytes_read`/`bytes_written`. This introduces systematic bias for kernels with unusual read/write patterns (e.g., in-place operations, scatter patterns).

**Fix**: Parse the UOp AST key or extract load vs store counts from tinygrad's kernel info. Alternatively, log `bytes_read` and `bytes_written` separately in beam_instrument.py.

### 3. Feature Extraction: Registers and Shared Memory Are Unknown — ✅ IMPLEMENTED

**Impact**: Occupancy calculation is wrong → latency penalty is wrong  
**File**: `ecm_validate.py:76-77`

Currently hardcoded: `regs_per_thread=32`, `smem_per_block=0`. Real tinygrad kernels may:

- Use 64-128 registers (occupancy drops from 100% to 50-25%)
- Use shared memory for local buffers (further occupancy reduction)

**Fix**: Add `regs_per_thread` and `smem_bytes` to beam_instrument.py output. These are available from `cuModuleGetFunction` + `cuFuncGetAttribute` after kernel compilation in tinygrad's NV runtime.

### 4. Feature Extraction: Tensor Core Detection is String Matching — ✅ IMPLEMENTED

**Impact**: Compute throughput off by 7× for TC kernels  
**File**: `ecm_validate.py:71`

`use_tc = 'TC' in opts_str` — checks if any opt string contains "TC". But tinygrad may or may not emit TC opts depending on shapes and dtypes. Should detect from the compiled SASS/PTX or from tinygrad's `has_tc` flag.

**Fix**: Log `uses_tensor_cores: bool` from tinygrad's linearizer/compiler in beam_instrument.py.

### 5. ECM Model: No Instruction-Level Modeling — ✅ IMPLEMENTED

**Impact**: Cannot distinguish kernels with same FLOPs/bytes but different instruction mixes  
**Current**: `compute_cycles = flops / peak_tflops` assumes 100% ALU utilization

Real kernels have:

- Integer address arithmetic (indexing)
- Predication overhead
- Branch divergence costs
- Memory instruction scheduling bubbles

**Fix**: Either (a) use `n_uops` as a scalar correction factor (already available in beam data), or (b) model instruction mix from the UOp DAG structure.

### 6. Residual Corrector: Feature Path Fixed, Log-Linear Model Helps — ✅ IMPLEMENTED

**Impact**: Layer 3 of the 4-layer model is not contributing  
**Status**: ECM 85.7% → Corrected 79.1% on 5-fold CV; bucket correction disabled

The corrector was useful when ECM had ~10× systematic bias (old DRAM BW). After fixing sustained DRAM BW (163.8 GB/s), the residual bias is ~2×. The log-linear + bucket corrections now overfit noise instead of correcting systematic bias.

After expanding the feature path with grid/block shape, opt-count, per-block,
and register/shared-memory signals, the log-linear corrector now improves MAPE.
The bucket model still hurts and stays disabled in the saved model.

**Fix**: The corrector needs richer features beyond `(compute_ops, memory_bytes, n_uops)`:

- Tile dimensions (extracted from opts)
- Occupancy (computed from regs + smem)
- Working set / L2 ratio
- TC usage flag
- Grid dimensions

With better features, the corrector can learn *which kernels* the ECM systematically over/under-predicts.

---

## Significant Gaps (Should Fix — Quality Improvement)

### 7. No NCU Cross-Validation — ✅ IMPLEMENTED (offline fallback run)

**Impact**: Cannot diagnose ECM bottleneck misclassification  
**Status**: `ncu_cross_validate.py` is implemented and was run, but real Nsight
Compute is not available in the current Nix dev shell so the script used its
offline fallback analysis.

The ECM says 63% of kernels are l2_bw bound. We have no ground truth to verify this. `ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,...` on a representative subset would reveal whether ECM's bottleneck classification is correct.

Offline fallback result on 10 representative beam logs:

- 70% `l2_bw`
- 30% `latency(dram_bw)`

**Fix**: Run NCU on 5-10 representative kernels once `ncu` is available in the shell. Compare:

- ECM predicted bottleneck vs NCU's `sm__throughput.avg_pct_of_peak_sustained_elapsed`
- ECM predicted DRAM bytes vs NCU's `dram__bytes.sum`
- ECM predicted compute cycles vs NCU's `sm__cycles_elapsed.avg`

### 8. Cache Residency Curve: Uses Global Sequential Reads Only — ✅ IMPLEMENTED

**Impact**: Does not capture strided or random access patterns  
**File**: `orin_hw_model.toml` `[cache_residency]`

The cache residency curve was measured with sequential 128-byte reads. Real kernels have:

- Strided access (tensor dimension traversal)
- Partially coalesced access (thread divergence)
- Random-like access (gather/scatter)

These can reduce effective bandwidth by 2-10× vs sequential.

**Fix**: Add strided and random access bandwidth curves to bench_memory.py. Use stride information from beam candidates (derivable from global_size / local_size / axis layout) to select the appropriate curve.

### 9. No Per-Op-Type Accuracy Analysis — ✅ IMPLEMENTED

**Impact**: Cannot identify which op types need targeted improvement  
**Status**: 75 beam logs analyzed as a monolithic set

Different kernels (matmul, conv, reduce, elementwise) have fundamentally different cost characteristics. The aggregate MAPE=68% may hide that matmul is at 20% MAPE while reduce is at 200%.

**Fix**: Add op-type classification to ecm_validate.py:

- Classify by `compute_ops / memory_bytes` ratio (high = matmul, low = bw-bound)
- Classify by `global_size` patterns (reduction = typically 1D)
- Report per-category MAPE, ρ, best-pick

### 10. Beam Data: Only BEAM=2, Only Default Workload — ✅ IMPLEMENTED

**Impact**: Limited diversity in training/validation data  
**Status**: Broader corpus collected. We now have 319 logs and 28320 candidates,
including standard, YOLO-like, LLM-like, and BEAM=8 subsets.

BEAM=2 generates few candidates per kernel (typically 20-60). Higher beam widths would:

- Generate more diverse candidates
- Better test ranking accuracy
- Provide richer training data for the residual corrector

**Fix**:

- Run BEAM=4 and BEAM=8 for a subset of kernels
- Run on YOLO-specific workload (detection, pose)
- Run on LLM attention/FFN patterns (different shape profile)

### 11. TRT Competitive Validation: Blocked on SM 8.7 — ✅ IMPLEMENTED (reference mode)

**Impact**: Cannot compare against the optimization target  
**Status**: TRT 10.7 doesn't support SM 87; TRT 10.3 has CUDA driver mismatch

This was a Phase 0 deliverable: "Cost function ranks TRT schedules above tinygrad." Without TRT comparison, we can't measure the gap we're trying to close.

**Fix options** (in priority order):

1. Use JetPack's bundled TRT (`/usr/lib/aarch64-linux-gnu/libnvinfer.so`) via the nixos module — may need jetpack-nixos TRT overlay
2. Download TRT 10.8+ which should add SM 87 support (check NVIDIA's latest release)
3. Use published NVIDIA benchmark numbers for Orin (MLPerf, DLA comparisons) as proxy
4. Cross-compile TRT engine on a supported GPU, run inference on Orin

---

## Minor Gaps (Nice to Have — Polish)

### 12. IO_COHERENCE: Data Collected But Not Integrated into ECM

**Impact**: Low priority — only matters for concurrent CPU+GPU workloads  
**Status**: Penalties measured (1MB→131.9×, 8MB→9.0×, 32MB→2.7×, 64MB→3.9×)

The IO_COHERENCE benchmark produced dramatic results showing zero-copy mapped memory penalties. This data is in `orin_hw_model.toml` but the ECM model doesn't use it because standard tinygrad kernels don't use mapped memory.

**When to integrate**: Only when modeling real-time pipelines with concurrent CPU→GPU data feeds.

### 13. Active Learning Loop Not Implemented

**Impact**: Training data efficiency  
**Status**: Mentioned in roadmap but not built

The idea: use the ECM model's uncertainty to select which kernels to benchmark next. High-uncertainty kernels (where ECM is least confident) give the most information per benchmark.

**Fix**: Add an `uncertainty` field to ECM predictions (e.g., distance from training distribution). Feed this to a selection strategy in collect_beam_data.py.

### 14. MAPE Formula Inconsistency — ✅ FIXED

**Impact**: Minor — affects reporting, not model quality  

ecm_validate.py uses `abs(predicted - actual) / actual` (MAPE).  
residual_corrector.py uses `abs(1/actual_ratio - 1)` where `actual_ratio = actual/predicted`.  
These are mathematically equivalent but coded differently, making cross-comparison confusing.

**Fix**: Standardize on one MAPE formula across all files.

### 15. Grid Blocks Default Estimation — ✅ FIXED

**Impact**: Affects all predictions where grid_blocks is not provided  
**File**: `ecm_cost_model.py:238`

`grid_blocks = hw.sm_count * 4` — hardcoded default. Real kernels range from 1 block to 65535+ blocks. The beam data has actual `global_size` and `local_size`, so this default is only used in the `cost_matmul`/`cost_elementwise` convenience functions, but those are what the self-test and _quick_ecm.py use.

**Fix**: Compute `grid_blocks = ceil(global_total / threads_per_block)` from the candidate data. Already done in ecm_validate.py but not in the convenience functions.

---

## Definition of Done (Phase 0) — Checklist

| # | Criterion | Status | Notes |
| - | --------- | ------ | ----- |
| 1 | `orin_hw_model.toml` with all Layer 1 params including Orin-specific | ✅ DONE | 17 sections, Orin-specific IO_COHERENCE + thermal included |
| 2 | ECM model validated against ≥10 hand-timed kernels | ✅ DONE | Validated against 319 beam logs (28320 kernel candidates) |
| 3 | Residual model trained on ≥500 benchmarks with active learning | ⚠️ PARTIAL | 28320 training pairs exist; corrector helps, but active learning loop is still missing |
| 4 | Validation harness showing ≥80% ranking accuracy | ❌ NOT MET | ρ=0.325 (target ≥0.80); larger corpus improved robustness, not rank quality |
| 5 | Beam search instrumentation for YOLO workload | ✅ CODE READY | YOLO + LLM + high-beam modes in collect_beam_data.py |
| 6 | Cost function ranks TRT schedules above tinygrad | ⚠️ BLOCKED | TRT 10.7 doesn't support SM 87; reference mode added |

## Root Cause Analysis — Why ρ=0.325 (Not ≥0.80)

The ECM model captures **macro features** (flops, bytes, working set) but not
**micro features** (tile layout, unrolling, coalescing patterns). Analysis of
28320 candidates across 319 beam logs reveals:

1. **Grid blocks is the #1 ranking feature** (ρ=0.60 with actual time across
   100% of logs), but the ECM only recently started modeling it via per-block
   scheduling overhead.

2. **A non-trivial tail of logs still has negative or near-zero Spearman ρ**.
   These logs have constant flops AND constant memory bytes across all
   candidates (everything varies only in opts / block size / grid size).
   The ECM sees no difference → near-constant predictions → random ranking.

3. **Flops/bytes don't differentiate within a kernel.** All candidates for the
   same kernel have identical `compute_ops` and `memory_bytes` (same logical
   operation). What varies is `n_uops` (instruction count), `local_size`
   (block shape), and `global_size` (grid shape) — features the ECM treats
   as secondary.

4. **Residual correction helps MAPE but not enough for ranking.** The new
   log-linear corrector can reduce aggregate timing error, but it still does
   not recover enough within-kernel ordering signal to drive beam search at
   the ≥0.80 ranking target.

### What Phase 1 Must Fix

The path from ρ=0.325 to ρ≥0.80 requires modeling HOW opts change performance:

- **n_uops as instruction count proxy**: When flops is constant, n_uops varies
  5x across candidates and anti-correlates with actual time (more UOps =
  more unrolling = better register reuse = faster). This is a ~0.15 ρ
  improvement opportunity.

- **Memory coalescing from block shape**: `threads_per_block` determines warp
  count and coalescing efficiency. Small blocks (1-8 threads) achieve 30-50%
  of peak L2 bandwidth vs large blocks (128-1024 threads).

- **Cache residency per tile**: Different tile sizes create different L1/L2
  hit rates. The current model uses a global working set; per-tile analysis
  would improve candidates where tile size varies.

- **Op-specific models**: the expanded corpus shows matmul remains the largest
  error source by volume, while mixed kernels remain highly misranked. A
  single global corrector is not enough.

## Recommended Next Steps

1. **Phase 1 priority**: turn the current residual corrector into a true
   ranking model trained per candidate set, not just a global MAPE minimizer
2. **Add real NCU support to the dev shell** so `ncu_cross_validate.py` can
   replace the current offline bottleneck sanity check
3. **Split the model by kernel family**: at minimum matmul vs mixed vs
   elementwise, since the global model is averaging incompatible regimes
4. **Wire the trained model into live beam search hybrid mode** and measure
   actual search speedup/quality tradeoffs on the new corpus
5. **TRT reference**: monitor TRT releases for SM 87 support
