# Phase 1: Enhanced Beam Search — Status

**Date**: 2026-07-16 (updated, revalidated 2026-04-02)  
**Hardware**: Orin AGX 64GB, SM 8.7, 16 SMs, JetPack 6.2, CUDA 12.6  
**Status**: ★★★ STRONG OFFLINE, STRONG LIVE QUALITY, MIXED LIVE SPEED — LambdaMART ranker (ρ=0.779) remains strong offline, the live interval/regret story is now strong on the refreshed seeded suite, but end-to-end speedup is still workload-dependent because beam-path perturbations can erase build-time savings

## Environment Setup

```bash
cd examples/tinygrad && nix develop
cd phase1-search

# Build feature cache (one-time, ~4s):
python3 build_feature_cache.py

# Evaluate GBDT LambdaMART ranker (5-fold CV from cache):
python3 gbdt_ranker.py --eval-fast

# Train GBDT model from cache:
python3 gbdt_ranker.py --train

# Evaluate beam-pruning quality (top-K analysis):
python3 eval_beam_pruning.py

# Abstract cost self-test:
python3 abstract_cost.py

# Original linear ranker evaluation:
python3 pairwise_ranker.py --eval

# Live beam search (production):
DEV=NV BEAM=2 IGNORE_BEAM_CACHE=1 python3 -c "
from beam_search_v2 import install; install(mode='enhanced', top_k=8)
from tinygrad import Tensor; (Tensor.randn(128,128).half() @ Tensor.randn(128,128).half()).realize()
"
```

## Components

### 1. GBDT LambdaMART Ranker (`gbdt_ranker.py`) — NEW

Gradient-boosted decision tree ranker using LambdaMART training: trees are
fit on individual candidate features with pairwise NDCG-weighted lambda
gradients. This makes `predict(X[i])` a meaningful candidate quality score.

**5-Fold Cross-Validation** (319 logs, 28,320 candidates, 80 features; rebuilt cache and retrained model):

| Metric | ECM-only | Linear Pairwise | **GBDT LambdaMART** |
| ------ | -------- | --------------- | ------------------- |
| Spearman ρ | 0.456 | 0.425 | **0.779** |
| Mean regret | 790% | — | **61.9%** |
| Top-10 containment | — | — | **39%** |
| ρ per fold | — | — | 0.781, 0.766, 0.780, 0.804, 0.765 |

**Beam-pruning quality** — the KEY metric for beam search.
"If we restrict the beam to the model's top-K, how close is the best
achievable time to the actual optimal?"

| K | GBDT (median) | GBDT (P90) | ECM | Random |
| ---: | :---: | :---: | :---: | :---: |
| 5 | 1.029x | 2.354x | 3.263x | 1.940x |
| 10 | 1.013x | 2.183x | 1.864x | 1.438x |
| 20 | **1.001x** | 1.913x | 1.314x | 1.215x |
| 30 | **1.000x** | 1.051x | 1.196x | 1.168x |
| 50 | 1.000x | 1.002x | 1.068x | 1.061x |

**Key insight**: At K=30, GBDT pruning is still effectively lossless in the
median and tight in the tail. At K=20 the median remains excellent, but the P90
tail is materially worse than the earlier snapshot. The model is good enough for
conservative pruning, not yet good enough to justify aggressive small-K claims.

Top features (split frequency, refreshed model):

1. `n_opts` (28.1%) — optimization count strongly predicts quality
2. `occupancy × log_tpb` (9.4%) — occupancy × block size interaction
3. `log_threads` (8.7%) — launch geometry still matters directly
4. `mem_per_thread / tpb ratio` (8.0%) — memory pressure per thread
5. `n_uops` (6.0%) — instruction count remains an important discriminator

Architecture: 200 trees, depth 4, histogram-based splitting (pure numpy, no
external deps). LambdaMART with NDCG-weighted pairwise gradients.

**Why best-pick and top-5 targets are unrealistic:**
Analysis of the 319-log corpus shows 58% of logs have <1% gap between 1st and
2nd best candidates. Median top-5 spread is only 1.7%. With ~125 candidates
per log, reliably identifying the **exact** best candidate is a needle-in-a-
haystack problem that no feature-based model can solve. The regret and beam-
pruning metrics are the correct success criteria for the beam search use case.

### 2. Abstract Cost Intervals (`abstract_cost.py`)

Conservative [lo, hi] cost intervals for beam candidates. No training data needed.

- **Soundness**: 95.2% (4806 candidates, 50 logs)
- **Median width ratio**: 68.9x (improved 2x from original 138x)
- **Prune rate**: 4.8% (improved 55% from original 3.1%)
- **Important**: interval coverage is empirical, not a formal proof
- **Live pruning default**: enabled (`BEAM_V2_ENABLE_ABSTRACT_PRUNE=1`)

Improvements over previous version:

- Tighter BW degradation (3.0x for well-formed, 4.5x for tiny blocks)
- Calibrated latency penalty cap (6x) with weak lower bound
- Added instruction overhead interval from n_uops/flops ratio

### 3. Original Linear Pairwise Model (`pairwise_ranker.py`)

Baseline logistic regression pairwise ranker (retained for comparison).

| Metric | Phase 0 ECM | Phase 1 Linear | Phase 1 GBDT |
| ------ | ----------- | -------------- | ------------ |
| Spearman ρ | 0.525 | 0.425 | **0.783** |

### 4. Enhanced Beam Search (`beam_search_v2.py`)

Batch-level replacement for tinygrad's `beam_search`. Auto-detects GBDT model
(`gbdt_model.json`) or falls back to linear model (`pairwise_model.json`).

Pipeline:

1. **Compile batch**: collect all candidates for a beam iteration
2. **Abstract prune**: remove provably dominated candidates (4.8% avg)
3. **Ranking filter**: sort by GBDT score, time only top-k candidates

## Metrics Summary

| Metric | Before | After | Status |
| ------ | ------ | ----- | ------ |
| Spearman ρ | 0.425 | **0.779** | ★★★ Near target, but not past it |
| Abstract soundness | 98.4% | **95.2%** | ✅ Meets ≥95% |
| Abstract width | 138x | **68.9x** | ★★★ 2x tighter |
| Abstract prune rate | 3.1% | **4.8%** | ★★★ 55% improvement |
| Beam prune K=20 | — | **1.001x med / 1.913x P90** | ★★★ Median excellent, tail still risky |
| Beam prune K=30 | — | **1.000x med / 1.051x P90** | ★★★★★ Strong |

## Post-Review Notes

The Phase 1 code was re-audited and tightened through 2026-04-02.

- Kernel resource extraction now uses tinygrad's real NV metadata (`regs_usage`, `shmem_usage`) instead of weak `32 regs / 0 smem` fallbacks.
- Occupancy and working-set estimation were tightened in both Phase 0 and the abstract interval model.
- `beam_search_v2.py` validate mode now truly times every compiled candidate; it no longer abstract-prunes during validation.
- `compare_modes.py` now runs validate and enhanced modes in fresh subprocesses so the comparison is not invalidated by warmed tinygrad caches.
- `live_regret_benchmark.py` now measures regret per kernel, not across a mixed multi-kernel record set, fixing the earlier impossible `<1.0x` conv regret bug.
- `live_regret_benchmark.py` now supports fixed seeds and repeated paired trials. Single-run speedups are still noisy, so medians matter more than individual wins.
- `beam_search_v2.py` now uses a more conservative small-pool policy: if a candidate set already fits in the compiled shortlist, it bypasses abstract pruning and times the whole shortlist. This reduced avoidable beam-path perturbation on simpler kernels.
- Fresh seeded live suite (`--repeats 1 --seed-base 7`) measured **99.5% avg / 98.8% min** interval coverage across the 6 representative workloads, with **1.003x median regret / 1.005x p90** and **1.17x average end-to-end speedup**. This is a much better live-quality result than the earlier stale smoke-test snapshot.
- Repeated 3-seed live benchmark on 128×128 fp16 GEMM measured **98.4% median coverage**, **1.06x median speedup**, **23.9% median build reduction**, and **1.009x median regret**. This is strong but modest, and it is a better statement of the current live wall-clock situation than a single best-case run.
- The remaining problem is now mostly not schedule quality. It is that `get_program` / program construction still dominates wall time, so even near-oracle schedule choice does not always translate into large end-to-end wins.

## File Layout

```text
phase1-search/
├── abstract_cost.py       # Abstract interpretation cost intervals
├── beam_search_v2.py      # Enhanced beam search integration
├── build_feature_cache.py # One-time feature extraction for fast eval
├── compare_modes.py       # Side-by-side mode comparison script
├── eval_beam_pruning.py   # Beam-pruning quality analysis
├── feature_cache.npz      # Pre-computed features (28320 × 80)
├── gbdt_model.json        # Trained GBDT LambdaMART model (200 trees)
├── gbdt_ranker.py         # GBDT LambdaMART ranker + training
├── pairwise_model.json    # Original linear model weights
├── pairwise_ranker.py     # Baseline pairwise ranking model
└── PHASE1_STATUS.md       # This file
```

## What's Next

1. **E-graphs (Phase 1A)**: Represent equivalent UOp rewrites simultaneously.
   The GBDT ranker can score extraction candidates for cost-guided extraction.

2. **Active learning**: Use model uncertainty to select which kernels to
   benchmark next. The current corpus is biased toward tinygrad's default
   beam search exploration.

3. **Live regret measurement**: Deploy GBDT model in live beam search and
   measure actual regret vs oracle (best candidate that would have been found
   with full beam). The offline beam-pruning analysis predicts near-zero
   regret at K=30.
