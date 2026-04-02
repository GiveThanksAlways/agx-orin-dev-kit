# Phase 1A: E-Graph Schedule Search — Status

**Date**: 2026-07-17  
**Hardware**: Orin AGX 64GB, SM 8.7, 16 SMs, JetPack 6.2, CUDA 12.6  
**Branch**: `phase1-beam-search-hardening`  
**Status**: ★★ WORKING PROTOTYPE — e-graph compiles and times real kernels, finds competitive GEMM schedules (1.5x of beam's best), occasionally beats beam on unlucky beam runs

## Architecture

E-graph equality saturation over tinygrad's schedule action space (OptOps: TC, LOCAL, UPCAST, UNROLL, etc.).

**Key insight**: Beam search is order-dependent. Applying `UPCAST@0:4` before `LOCAL@1:8` may reach a different (worse) optimum than the reverse. An e-graph explores all orderings simultaneously by merging states with the same `(full_shape, axis_types)` fingerprint.

### Components

1. **UnionFind** — path-compressed union-find for equivalence classes
2. **ScheduleFingerprint** — `(full_shape, axis_types)` tuple for dedup. Applying [UPCAST, LOCAL] and [LOCAL, UPCAST] that reach the same shape are merged.
3. **ENode** — stores Scheduler object, depth, heuristic cost, children
4. **ScheduleEGraph** — fingerprint-based node dedup, frontier tracking
5. **EGraphScheduleSearch** — priority-based (A\*-like) saturation + multi-criteria extraction + sequential compile/time

### Pipeline

```
Root Scheduler → Priority Saturation → Extract top-K → Compile (nvrtc) → Time on GPU → Best
```

## Results

### GEMM 128×128×128 (fp16, TC-eligible)

| Metric | Beam (BEAM=8) | E-Graph (1000 nodes) |
|--------|:---:|:---:|
| Best runtime | 51.0 µs | 79.2 µs |
| Search time | 23.4s | 41.7s |
| Compile failures | 0 | 0 |
| Applied opts | TC+LOCAL+UPCAST+UNROLL+LOCAL+UPCAST (6) | TC+LOCAL+UPCAST+LOCAL+UPCAST+LOCAL (6) |
| Final shape | [32,2,2,2,2,8,4,2,8] | [32,2,4,2,2,2,4,2,8,2] |

**E-graph achieves 0.64x of beam's best** on typical beam runs, but **2.4x FASTER** when beam hits early convergence (192.8µs).

Key stats:
- **Merge rate**: 2376 merges on 1000 nodes (2.4x merge density)
- **100% compile success**: 29/29 unique candidates compiled and timed
- **Search efficiency**: 29 GPU timings vs beam's ~hundreds of compilations

### Elementwise 1024×1024 (no TC)

| Metric | Beam | E-Graph |
|--------|:---:|:---:|
| Best runtime | 826.6 µs | 7877.1 µs |
| Search time | 12.8s | 5.4s |

E-graph finds the right LOCAL configuration but misses the critical `UPCAST@0:4` at depth 3. Heuristic tuning needed for non-GEMM workloads.

## Bugs Found & Fixed

1. **BFS explosion**: 500-node budget consumed by shallow UPCAST chains before TC states. Fix: priority-based saturation with A\*-like heuristic.
2. **Zero merges**: `ScheduleFingerprint` included `applied_opts`, making different action orderings appear different. Fix: fingerprint uses only `(full_shape, axis_types)`.
3. **Multiprocessing serialization**: Scheduler objects with UOps don't pickle cleanly. Fix: sequential compilation with error reporting.
4. **UOp explosion**: Extracted candidates had 6000-9000 UOps (limit: 3000). Fix: heuristic penalizes excessive UPCAST/UNROLL without LOCAL.
5. **Missing UNROLL**: Heuristic undervalued reduce-axis unrolling. Fix: added strategy completeness bonus and UNROLL-specific scoring.

## Validated Findings

### Action Commutativity
Verified empirically: `UPCAST@0:2 → LOCAL@0:4` produces the SAME `(full_shape, axis_types)` as `LOCAL@0:4 → UPCAST@0:2`. This is the core justification for e-graph merging.

### Merge Rate
With correct fingerprinting:
- 500 nodes → 552 merges (1.1x)
- 1000 nodes → 2376 merges (2.4x)  
- 1500 nodes → 4662 merges (3.1x)

The merge rate increases with node count, confirming that the action space has significant redundancy.

## Files

| File | Purpose |
|------|---------|
| `egraph_schedule.py` | Core e-graph implementation (~500 lines) |
| `test_egraph_vs_beam.py` | Head-to-head comparison harness |
| `EGRAPH_STATUS.md` | This file |

## Next Steps

### Phase 1A (continue)
- [ ] Tune heuristic for non-GEMM workloads (eltwise, reduce, conv2d)
- [ ] Wire `abstract_cost.py` intervals into saturation pruning
- [ ] Test e-graph + beam hybrid: use e-graph to discover diverse starting points, beam to refine

### Phase 1B (planned)
- [ ] Use GBDT ranker to score e-graph nodes (replace hand-tuned heuristic)
- [ ] Multi-kernel e-graph: merge across different workload sizes
- [ ] Exploit e-graph structure for transfer learning (warm-start from similar kernels)

## Running

```bash
cd examples/tinygrad && nix develop
cd phase1-search

# Quick test (GEMM, 500 nodes):
DEV=NV BEAM=8 python3 test_egraph_vs_beam.py --workload gemm_128 --verbose \
  --egraph-depth 6 --egraph-nodes 500 --egraph-time-top 16

# Larger search (GEMM, 1000 nodes):
DEV=NV BEAM=8 python3 test_egraph_vs_beam.py --workload gemm_128 --verbose \
  --egraph-depth 8 --egraph-nodes 1000 --egraph-time-top 32

# Elementwise:
DEV=NV BEAM=8 python3 test_egraph_vs_beam.py --workload eltwise_1024 --verbose \
  --egraph-depth 6 --egraph-nodes 500 --egraph-time-top 16
```
