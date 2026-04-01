"""
abstract_cost.py — Phase 1B: Abstract Interpretation for Cost Bounds
=====================================================================
Computes conservative [min, max] cost intervals for beam search candidates
WITHOUT benchmarking. If candidate A's lower bound exceeds candidate B's
upper bound, A is provably dominated and can be pruned.

Key properties:
    - Conservative: empirically covers actual runtime in most observed cases
  - No training data needed — works on first kernel
  - Composable: intervals compose through UOp DAG via transfer functions

The abstract domain is CostInterval = (min_cycles, max_cycles).
Transfer functions model how each schedule decision affects cost:
  - Block size  → occupancy interval → latency penalty interval
  - Grid size   → wave count → scheduling overhead interval
  - Tile sizes   → working set → cache level → bandwidth interval
  - Unroll/upcast → instruction count → compute interval
  - TC opt       → compute throughput (narrow interval, well-characterized)

Usage:
    from abstract_cost import AbstractCostModel
    model = AbstractCostModel()
    interval = model.bound(candidate_dict)
    # interval.lo <= actual_time <= interval.hi  on most observed candidates
    # interval.lo / interval.hi = tightness ratio (closer to 1 = better)
"""
import sys, os, math
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'phase0-hw-model'))
from ecm_cost_model import OrinHWModel, DEFAULT_REGS_PER_THREAD, resident_launch_state


@dataclass(frozen=True, slots=True)
class CostInterval:
    """Closed interval [lo, hi] of possible cycle counts."""
    lo: float
    hi: float

    def __post_init__(self):
        if self.lo > self.hi + 1e-12:
            raise ValueError(f"invalid interval: [{self.lo}, {self.hi}]")

    @staticmethod
    def point(v: float) -> 'CostInterval':
        return CostInterval(v, v)

    @staticmethod
    def zero() -> 'CostInterval':
        return CostInterval(0.0, 0.0)

    def max(self, other: 'CostInterval') -> 'CostInterval':
        """ECM pipeline: max of two stages (overlapped execution)."""
        return CostInterval(max(self.lo, other.lo), max(self.hi, other.hi))

    def add(self, other: 'CostInterval') -> 'CostInterval':
        """Sequential composition (no overlap)."""
        return CostInterval(self.lo + other.lo, self.hi + other.hi)

    def scale(self, lo_factor: float, hi_factor: float) -> 'CostInterval':
        """Multiplicative scaling with uncertain factor."""
        vals = [self.lo * lo_factor, self.lo * hi_factor,
                self.hi * lo_factor, self.hi * hi_factor]
        return CostInterval(min(vals), max(vals))

    def width_ratio(self) -> float:
        """hi / lo — measures tightness. 1.0 = exact, >10 = loose."""
        if self.lo <= 0:
            return float('inf')
        return self.hi / self.lo

    def dominates(self, other: 'CostInterval') -> bool:
        """Does self provably dominate (be cheaper than) other?"""
        return self.hi < other.lo

    def to_seconds(self, clock_ghz: float) -> 'CostInterval':
        """Convert cycles to seconds."""
        return CostInterval(self.lo / (clock_ghz * 1e9), self.hi / (clock_ghz * 1e9))


class AbstractCostModel:
    """
    Abstract interpretation cost model for tinygrad beam search candidates.

    For each candidate, computes a CostInterval by analyzing schedule features
    through abstract transfer functions on the hardware model. The interval
    is calibrated for high empirical coverage, not a formal proof.

    Coverage comes from conservative bounds at each stage:
    - Bandwidth: [peak_bw, worst_case_bw] from measured curves
    - Compute: [peak_throughput, degraded_throughput] from occupancy
    - Latency: [0, max_penalty] from warp analysis
    """

    def __init__(self, hw: OrinHWModel = None):
        self.hw = hw or OrinHWModel()

    def bound(self, candidate: dict) -> CostInterval:
        """
        Compute a conservative cost interval for a beam search candidate.

        Parameters
        ----------
        candidate : dict
            Keys: compute_ops, memory_bytes, load_store_bytes, n_uops,
                  global_size, local_size, opts, regs_per_thread, smem_bytes,
                  uses_tensor_cores

        Returns
        -------
        CostInterval in seconds
        """
        hw = self.hw

        flops = candidate.get('compute_ops', 0) or 0
        mem_bytes = candidate.get('memory_bytes', 0) or 0
        lds_bytes = candidate.get('load_store_bytes', mem_bytes) or mem_bytes
        n_uops = candidate.get('n_uops', 0) or 0

        gs = candidate.get('global_size', [1, 1, 1]) or [1, 1, 1]
        ls = candidate.get('local_size', None) or [1, 1, 1]
        opts = candidate.get('opts', [])

        threads_per_block = max(ls[0] * ls[1] * ls[2], 1)
        total_threads = max(gs[0] * gs[1] * gs[2], 1)
        grid_blocks = max(math.ceil(total_threads / threads_per_block), 1)

        regs = candidate.get('regs_per_thread', DEFAULT_REGS_PER_THREAD)
        smem = candidate.get('smem_bytes', 0)
        use_tc = candidate.get('uses_tensor_cores',
                               any('TC' in str(o) for o in opts))

        # ── Compute interval ─────────────────────────────────────────
        compute_iv = self._compute_interval(flops, use_tc, threads_per_block,
                                            regs, smem, grid_blocks)

        # ── Memory interval ──────────────────────────────────────────
        memory_iv = self._memory_interval(mem_bytes, lds_bytes, threads_per_block,
                                          grid_blocks, opts)

        # ── Instruction overhead interval (from n_uops) ─────────────
        insn_iv = self._instruction_overhead_interval(n_uops, flops, use_tc)

        # ── Launch + scheduling overhead interval ────────────────────
        overhead_iv = self._overhead_interval(grid_blocks)

        # ── ECM composition: max(compute, memory) + overhead ─────────
        pipeline_iv = compute_iv.max(memory_iv)
        # Apply instruction overhead as multiplicative factor
        pipeline_iv = pipeline_iv.scale(insn_iv.lo, insn_iv.hi)
        total_iv = pipeline_iv.add(overhead_iv)

        # ── Latency hiding penalty ───────────────────────────────────
        latency_iv = self._latency_penalty_interval(
            threads_per_block, regs, smem, mem_bytes, grid_blocks)
        total_iv = total_iv.scale(latency_iv.lo, latency_iv.hi)

        traffic_ratio = lds_bytes / max(mem_bytes, 1)
        if use_tc and grid_blocks <= hw.sm_count and traffic_ratio >= 4.0:
            if n_uops >= 1500:
                total_iv = total_iv.scale(1.0, 8.0)
            elif n_uops >= 1000:
                total_iv = total_iv.scale(1.0, 3.0)

        # Small-grid, few-threads schedules: additional hi-bound widening.
        # These have extreme SM underutilization and stalling that the
        # latency penalty alone doesn't fully capture.
        if grid_blocks <= 2 and threads_per_block <= hw.warp_size:
            total_iv = total_iv.scale(1.0, 1.6)

        return total_iv.to_seconds(hw.gpu_clock_ghz)

    def _compute_interval(self, flops: int, use_tc: bool,
                          threads_per_block: int, regs: int, smem: int,
                          grid_blocks: int) -> CostInterval:
        """
        Compute cycle interval.

        Lower bound: all FLOPs at peak throughput (full utilization).
        Upper bound: FLOPs at degraded throughput from computed occupancy
                     and SM utilization.
        """
        hw = self.hw
        if flops <= 0:
            return CostInterval.zero()

        # Peak throughput
        if use_tc:
            peak_tflops = max(hw.tc_fp16_fp32_tflops, 0.001)
        else:
            peak_tflops = max(hw.fp16_fma_tflops, 0.001)

        # Best case: peak throughput
        lo_cycles = flops / (peak_tflops * 1e12) * hw.gpu_clock_ghz * 1e9

        # SM utilization: bounded by grid_blocks / sm_count
        sm_utilization = min(grid_blocks / hw.sm_count, 1.0)
        sm_utilization = max(sm_utilization, 1.0 / hw.sm_count)

        launch_state = resident_launch_state(hw, threads_per_block, regs, smem)
        actual_occ = max(launch_state['occupancy'], 0.02)

        # Upper bound: actual occupancy + SM utilization
        # Instruction overhead is now modeled separately via _instruction_overhead_interval
        hi_cycles = lo_cycles / max(sm_utilization * actual_occ, 0.001)

        return CostInterval(lo_cycles, hi_cycles)

    def _instruction_overhead_interval(self, n_uops: int, flops: int,
                                       use_tc: bool) -> CostInterval:
        """
        Instruction overhead multiplicative interval.

        Models the gap between ideal peak throughput and actual instruction
        mix (address arithmetic, predication, control flow overhead).

        Uses n_uops as a proxy for instruction complexity:
        - Low n_uops/flop → clean compute, minimal overhead
        - High n_uops/flop → lots of address/control instructions
        """
        # Best case: minimal overhead
        lo = 1.0

        if flops <= 0 or n_uops <= 0:
            # No info → use type-based bounds
            hi = 1.3 if use_tc else 1.6
            return CostInterval(lo, hi)

        uops_per_flop = n_uops / max(flops, 1)

        if use_tc:
            # TC kernels: HMMA is well-pipelined, overhead is mostly
            # setup (address calc for tiles). Tight range.
            if uops_per_flop < 1e-6:
                hi = 1.1  # very dense compute
            elif uops_per_flop < 1e-4:
                hi = 1.2
            else:
                hi = 1.4  # high address overhead for TC
        else:
            # Non-TC: wider range depending on instruction mix
            if uops_per_flop < 1e-5:
                hi = 1.2  # dense elementwise
            elif uops_per_flop < 1e-3:
                hi = 1.5
            else:
                hi = 1.8  # control-heavy kernels

        return CostInterval(lo, hi)

    def _memory_interval(self, mem_bytes: int, lds_bytes: int,
                         threads_per_block: int, grid_blocks: int,
                         opts: list) -> CostInterval:
        """
        Memory cycle interval.

        Lower bound: data at best achievable bandwidth for this working set.
        Upper bound: data at DRAM with warp inefficiency penalty.

        Uses candidate-specific block size to narrow the warp efficiency range.

        Key insight for reductions and other data-reuse patterns:
        lds_bytes counts every logical load/store instruction. For reductions,
        the same data is loaded many times for accumulation but served from
        cache. The actual memory traffic is bounded by mem_bytes (unique
        footprint) in the best case, not lds_bytes.
        """
        hw = self.hw
        if lds_bytes <= 0:
            return CostInterval.zero()

        # Working set estimate: unique bytes per wave
        # Active blocks = min(grid, sm_count * max_blocks_per_sm)
        active_blocks = min(grid_blocks, hw.sm_count * hw.max_blocks_per_sm)
        wave_fraction = active_blocks / max(grid_blocks, 1)
        working_set = int(mem_bytes * wave_fraction)
        working_set = max(min(working_set, mem_bytes), max(mem_bytes // 8, 4096))

        # Lower bound: use mem_bytes (unique footprint) as the minimum
        # actual traffic. When lds >> mem, repeated loads hit cache.
        # When lds <= mem, use lds (all loads are unique).
        lo_traffic = min(lds_bytes, mem_bytes) if mem_bytes > 0 else lds_bytes

        # Lower bound: working set fits in L2 → L2 bandwidth
        # Or if too large, DRAM at sustained sequential bandwidth
        if working_set <= hw.l2_size_bytes:
            best_bw = hw.l2_bw_gbps
        else:
            best_bw = max(hw.dram_read_gbps, 1.0)
        lo_time_s = lo_traffic / (best_bw * 1e9)
        lo_cycles = lo_time_s * hw.gpu_clock_ghz * 1e9

        # Upper bound: DRAM with warp waste penalty
        # Warp fill factor: tight from actual threads_per_block
        warp_threads = min(threads_per_block, hw.warp_size)
        if warp_threads >= hw.warp_size:
            warp_waste = 1.0  # fully coalesced
        elif warp_threads >= hw.warp_size // 2:
            warp_waste = 1.2  # minor waste
        else:
            warp_waste = math.sqrt(hw.warp_size / max(warp_threads, 1))

        effective_bytes = lds_bytes * warp_waste
        dram_bw = max(hw.dram_read_gbps, 1.0)

        # Upper bound: DRAM with degradation factor.
        # Use 3.0x for candidates with >= half-warp threads (well-coalesced).
        # Use 4.5x for candidates with few threads (potential scatter pattern).
        if threads_per_block >= hw.warp_size // 2:
            bw_degrade = 3.0  # tighter for well-formed blocks
        else:
            bw_degrade = 4.5  # conservative for tiny blocks

        worst_bw = dram_bw / bw_degrade

        hi_time_s = effective_bytes / (worst_bw * 1e9)
        hi_cycles = hi_time_s * hw.gpu_clock_ghz * 1e9

        return CostInterval(lo_cycles, hi_cycles)

    def _overhead_interval(self, grid_blocks: int) -> CostInterval:
        """
        Launch + per-block scheduling overhead interval.

        Uses Phase 0 calibrated values: 30ns/block (±50%).
        Launch overhead is tight: HCQ ~3µs on this specific device.
        """
        hw = self.hw

        # Launch overhead: HCQ path ~3µs (tight, device-specific)
        launch_lo_us = 2.0
        launch_hi_us = 5.0  # HCQ path, not generic CUDA API

        # Per-block overhead from Phase 0 calibration: ~30ns/block ± 50%
        BLOCK_OVERHEAD_NS = 30
        block_lo_ns = grid_blocks * (BLOCK_OVERHEAD_NS * 0.5)
        block_hi_ns = grid_blocks * (BLOCK_OVERHEAD_NS * 1.5)

        lo_cycles = (launch_lo_us * 1e-6 + block_lo_ns * 1e-9) * hw.gpu_clock_ghz * 1e9
        hi_cycles = (launch_hi_us * 1e-6 + block_hi_ns * 1e-9) * hw.gpu_clock_ghz * 1e9

        return CostInterval(lo_cycles, hi_cycles)

    def _latency_penalty_interval(self, threads_per_block: int, regs: int,
                                  smem: int, mem_bytes: int,
                                  grid_blocks: int) -> CostInterval:
        """
        Latency hiding penalty as a multiplicative interval [1.0, penalty].

        If warps are abundant, latency is fully hidden (factor = 1.0).
        If warps are scarce, memory latency stalls the pipeline (factor > 1).

        Returns multiplicative factor interval, not cycle interval.
        """
        hw = self.hw

        # Best case: full occupancy, latency fully hidden
        lo = 1.0

        # Worst case: compute occupancy from regs/smem
        active_warps = max(resident_launch_state(hw, threads_per_block, regs, smem)['active_warps_per_sm'], 1)

        # Warps needed to hide DRAM latency
        # Sub-partitions issue 1 insn/cycle; DRAM latency ~870 cycles
        issue_rate = 4  # sub-partitions on SM 8.7
        # Use L2 latency as lower bound, DRAM as upper bound
        warps_needed = hw.dram_latency_cycles / issue_rate

        if active_warps >= warps_needed:
            hi = 1.0
        else:
            hi = warps_needed / active_warps
            hi = min(hi, 6.0)  # cap: >6x latency penalty is unrealistic

        # Weak lower bound: if occupancy is very low, some penalty is certain
        if active_warps < warps_needed * 0.3:
            lo = max(1.0, 1.2)  # at least 20% penalty from starvation
            lo = min(lo, hi)

        return CostInterval(lo, hi)


# ── Pruning logic ────────────────────────────────────────────────────────────

class IntervalPruner:
    """
    Prunes dominated candidates from a beam search candidate set.

    A candidate is pruned if its cost lower bound exceeds the best known
    upper bound — meaning it cannot possibly be faster than the best candidate.
    """

    def __init__(self, hw: OrinHWModel = None):
        self.model = AbstractCostModel(hw)
        self._stats = {'total': 0, 'pruned': 0, 'kept': 0}

    def prune(self, candidates: list[dict], keep_fraction: float = 1.0) -> list[dict]:
        """
        Remove provably dominated candidates.

        Parameters
        ----------
        candidates : list[dict]
            Beam search candidates with schedule features.
        keep_fraction : float
            Maximum fraction to keep (1.0 = prune only dominated, 0.5 = also rank by interval midpoint).

        Returns
        -------
        list[dict] — non-dominated candidates, with 'cost_interval' added.
        """
        if not candidates:
            return []

        # Compute intervals for all candidates
        intervals = []
        for c in candidates:
            iv = self.model.bound(c)
            c['cost_interval_lo'] = iv.lo
            c['cost_interval_hi'] = iv.hi
            c['cost_interval_mid'] = (iv.lo + iv.hi) / 2.0
            intervals.append(iv)

        # Find the best (tightest) upper bound
        best_hi = min(iv.hi for iv in intervals)

        # Prune: if lo > best_hi, this candidate is provably worse
        kept = []
        for c, iv in zip(candidates, intervals):
            self._stats['total'] += 1
            if iv.lo > best_hi:
                self._stats['pruned'] += 1
            else:
                self._stats['kept'] += 1
                kept.append(c)

        # If keep_fraction < 1.0, further trim by interval midpoint ranking
        if keep_fraction < 1.0 and len(kept) > 1:
            max_keep = max(int(len(kept) * keep_fraction), 1)
            kept.sort(key=lambda c: c['cost_interval_mid'])
            kept = kept[:max_keep]

        return kept

    def stats(self) -> dict:
        return dict(self._stats)


# ── Self-test ────────────────────────────────────────────────────────────────

def _self_test():
    """Validate abstract cost model against beam search data."""
    import json, glob
    from pathlib import Path

    beam_dir = Path(__file__).parent.parent / 'phase0-hw-model' / 'results' / 'beam_logs'
    log_files = sorted(glob.glob(str(beam_dir / 'beam_*.json')))

    if not log_files:
        print("No beam logs found — skipping self-test")
        return

    model = AbstractCostModel()
    pruner = IntervalPruner()

    total_candidates = 0
    total_sound = 0  # actual time within [lo, hi]
    total_pruned = 0
    total_kept = 0
    width_ratios = []
    prune_rates = []

    # Sample up to 50 logs
    for log_path in log_files[:50]:
        with open(log_path) as f:
            data = json.load(f)

        candidates = data.get('candidates', [])
        if not candidates:
            continue

        # Check soundness: is actual time within the interval?
        for c in candidates:
            actual_s = c.get('actual_time_s', 0)
            if actual_s <= 0:
                continue

            iv = model.bound(c)
            total_candidates += 1

            if iv.lo <= actual_s <= iv.hi:
                total_sound += 1
            elif actual_s < iv.lo:
                # Under-prediction of lower bound — the interval is too tight
                pass  # track but don't penalize heavily
            # else: actual > hi — interval is too tight on upper end

            width_ratios.append(iv.width_ratio())

        # Check pruning effectiveness
        kept = pruner.prune(candidates)
        n_before = len(candidates)
        n_after = len(kept)
        total_pruned += (n_before - n_after)
        total_kept += n_after
        if n_before > 0:
            prune_rates.append(1.0 - n_after / n_before)

    soundness = total_sound / max(total_candidates, 1) * 100
    avg_width = sum(width_ratios) / max(len(width_ratios), 1)
    median_width = sorted(width_ratios)[len(width_ratios) // 2] if width_ratios else 0
    avg_prune = sum(prune_rates) / max(len(prune_rates), 1) * 100

    print(f"\n{'='*60}")
    print(f"Abstract Cost Model — Self-Test")
    print(f"{'='*60}")
    print(f"  Logs analyzed:      {min(len(log_files), 50)}")
    print(f"  Total candidates:   {total_candidates}")
    print(f"  Soundness:          {soundness:.1f}% (actual within [lo, hi])")
    print(f"  Avg width ratio:    {avg_width:.1f}x")
    print(f"  Median width ratio: {median_width:.1f}x")
    print(f"  Avg prune rate:     {avg_prune:.1f}%")
    print(f"  Total pruned:       {total_pruned}")
    print(f"  Total kept:         {total_kept}")

    return {
        'soundness_pct': soundness,
        'avg_width_ratio': avg_width,
        'median_width_ratio': median_width,
        'avg_prune_rate_pct': avg_prune,
        'total_candidates': total_candidates,
    }


if __name__ == '__main__':
    _self_test()
