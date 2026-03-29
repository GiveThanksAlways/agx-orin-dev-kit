"""
beam_instrument.py — Phase 0B: Tinygrad Beam Search Instrumentation
=====================================================================
Wraps tinygrad's beam_search() via monkey-patching to collect:
  - Per-candidate: (ProgramSpec features, actual_time) pairs for cost model training
  - Per-iteration: candidates generated / compiled / timed, action type breakdown
  - Per-search: convergence curve, final opts, wall time, legality rate

Architecture: wraps _try_compile and _time_program to capture data, then
delegates to the original beam_search(). This avoids reimplementing the
search loop and stays resilient to upstream changes.

Usage:
    # Inside nix shell: cd examples/tinygrad && nix develop && cd phase0-hw-model
    NV=1 BEAM=2 python3 beam_instrument.py          # self-test
    # Or from your own script:
    from beam_instrument import install_hook, get_training_pairs
    install_hook()
    # ... run tinygrad code with BEAM>0 ...
    pairs = get_training_pairs()  # list of (features_dict, actual_time_s)
"""
import sys, os, time, json, math, threading
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)

HERE = Path(__file__).parent
LOG_DIR = HERE / 'results' / 'beam_logs'


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class CandidateRecord:
    """One compiled+timed candidate from beam search."""
    opts: list[str]
    last_opt: str
    n_uops: int
    compute_ops: int       # FLOPs from Estimates
    memory_bytes: int      # unique bytes from Estimates
    load_store_bytes: int  # total load+store bytes from Estimates
    global_size: list[int]
    local_size: list[int] | None
    actual_time_s: float   # best of cnt runs
    compile_time_s: float
    regs_per_thread: int = 32    # Gap #3: from cuFuncGetAttribute
    smem_bytes: int = 0          # Gap #3: from cuFuncGetAttribute
    uses_tensor_cores: bool = False  # Gap #4: detected from opts/has_tc

@dataclass
class SearchRecord:
    """Full record of one beam_search() invocation."""
    ast_key: str
    beam_width: int
    device: str
    start_time: float = 0.0
    wall_time_s: float = 0.0
    n_iterations: int = 0
    final_best_time_s: float | None = None
    final_opts: list[str] = field(default_factory=list)
    candidates: list[CandidateRecord] = field(default_factory=list)
    convergence: list[tuple] = field(default_factory=list)


# ── Global state ─────────────────────────────────────────────────────────────

_lock = threading.Lock()
_search_records: list[SearchRecord] = []
_current_search: SearchRecord | None = None
_hooks_installed = False


# ── Hook wrappers ────────────────────────────────────────────────────────────

_original_beam_search = None
_original_time_program = None


def _hooked_time_program(p, lib, var_vals, rawbufs, **kwargs):
    """Wraps _time_program to capture (features, actual_time) pairs.
    Always runs in main process (timing is never parallelized)."""
    tms = _original_time_program(p, lib, var_vals, rawbufs, **kwargs)
    best_t = min(tms)

    from tinygrad.uop.ops import sym_infer
    est = p.estimates
    ops_val = sym_infer(est.ops, var_vals) if hasattr(est.ops, 'ssimplify') else int(est.ops)
    lds_val = sym_infer(est.lds, var_vals) if hasattr(est.lds, 'ssimplify') else int(est.lds)
    mem_val = sym_infer(est.mem, var_vals) if hasattr(est.mem, 'ssimplify') else int(est.mem)

    # --- Gap #3: Extract register count and shared memory from compiled kernel ---
    regs_per_thread = 32  # default
    smem_bytes = 0
    try:
        # Try to get function attributes from the compiled library
        if hasattr(lib, 'func') and hasattr(lib.func, 'num_regs'):
            regs_per_thread = lib.func.num_regs
        elif hasattr(lib, 'regs'):
            regs_per_thread = lib.regs
        # Try smem
        if hasattr(lib, 'func') and hasattr(lib.func, 'shared_mem'):
            smem_bytes = lib.func.shared_mem
        elif hasattr(lib, 'shared'):
            smem_bytes = lib.shared
    except Exception:
        pass

    # --- Gap #4: Detect tensor core usage from opts ---
    opts_strs = [str(o) for o in (p.applied_opts or [])]
    uses_tc = any('TC' in o for o in opts_strs)

    record = CandidateRecord(
        opts=opts_strs,
        last_opt=str(p.applied_opts[-1]) if p.applied_opts else "none",
        n_uops=len(p.uops) if p.uops else 0,
        compute_ops=int(ops_val),
        memory_bytes=int(mem_val),
        load_store_bytes=int(lds_val),
        global_size=[sym_infer(s, var_vals) if not isinstance(s, int) else s
                     for s in p.global_size],
        local_size=([sym_infer(s, var_vals) if not isinstance(s, int) else s
                     for s in p.local_size] if p.local_size else None),
        actual_time_s=best_t,
        compile_time_s=0.0,
        regs_per_thread=regs_per_thread,
        smem_bytes=smem_bytes,
        uses_tensor_cores=uses_tc,
    )

    with _lock:
        if _current_search is not None:
            _current_search.candidates.append(record)

    return tms


def _hooked_beam_search(s, rawbufs, amt, allow_test_size=True, disable_cache=None):
    """Wraps beam_search to capture per-search metrics."""
    global _current_search
    from tinygrad.helpers import IGNORE_BEAM_CACHE

    if disable_cache is None:
        disable_cache = IGNORE_BEAM_CACHE.value

    rec = SearchRecord(
        ast_key=str(s.ast.key),
        beam_width=amt,
        device=s.ren.device,
        start_time=time.perf_counter(),
    )

    with _lock:
        _current_search = rec

    try:
        result = _original_beam_search(s, rawbufs, amt,
                                       allow_test_size=allow_test_size,
                                       disable_cache=disable_cache)
    finally:
        with _lock:
            rec.wall_time_s = time.perf_counter() - rec.start_time

            if rec.candidates:
                rec.final_best_time_s = min(c.actual_time_s for c in rec.candidates)
            rec.final_opts = [str(o) for o in result.applied_opts]
            rec.n_iterations = _estimate_iterations(rec)

            _search_records.append(rec)
            _current_search = None

    _print_search_summary(rec)
    _save_log(rec)

    return result


def _estimate_iterations(rec: SearchRecord):
    """Estimate iteration count from candidate time progression.
    Heuristic: each beam iteration evaluates ~beam_width candidates.
    We detect iteration boundaries by looking for jumps where a candidate
    is significantly worse than the running best (new exploration batch),
    and count how many times the running best improves."""
    if not rec.candidates:
        return 0
    beam_w = max(rec.beam_width, 1)
    # Primary estimate: ceil(candidates / beam_width) since each iteration
    # evaluates roughly beam_width candidates
    iter_by_count = max(1, -(-len(rec.candidates) // beam_w))  # ceil div
    # Secondary: count distinct improvements to running best
    running_best = float('inf')
    improvements = 0
    for c in rec.candidates:
        if c.actual_time_s < running_best * 0.99:  # meaningful improvement
            running_best = c.actual_time_s
            improvements += 1
    # Use the more conservative (larger) estimate
    return max(iter_by_count, improvements)


# ── Output ───────────────────────────────────────────────────────────────────

def _print_search_summary(rec: SearchRecord):
    print(f"\n[BEAM_INSTRUMENT] Search complete ({rec.device}):")
    print(f"  Beam width:    {rec.beam_width}")
    print(f"  Wall time:     {rec.wall_time_s:.2f} s")
    print(f"  Candidates:    {len(rec.candidates)} timed")
    if rec.final_best_time_s:
        print(f"  Best time:     {rec.final_best_time_s * 1e6:.1f} us")
    print(f"  Final opts:    {rec.final_opts}")

    # Action type breakdown across all candidates
    action_counts = defaultdict(int)
    action_best = defaultdict(lambda: float('inf'))
    for c in rec.candidates:
        a = c.last_opt.split('(')[0].strip() if '(' in c.last_opt else c.last_opt
        action_counts[a] += 1
        action_best[a] = min(action_best[a], c.actual_time_s)
    if action_counts:
        print(f"  Action breakdown:")
        for a in sorted(action_counts, key=lambda x: -action_counts[x])[:8]:
            best = action_best[a]
            print(f"    {a:20s}: {action_counts[a]:4d} timed, best={best*1e6:.1f}us")

    # Timing distribution
    if len(rec.candidates) >= 2:
        times = sorted(c.actual_time_s for c in rec.candidates)
        print(f"  Timing range:  {times[0]*1e6:.1f} - {times[-1]*1e6:.1f} us "
              f"(median={times[len(times)//2]*1e6:.1f}us)")


def _save_log(rec: SearchRecord):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fname = f'beam_{hash(rec.ast_key) & 0xFFFFFFFF:08x}_{int(time.time())}.json'
    log_path = LOG_DIR / fname

    data = {
        'ast_key': rec.ast_key,
        'beam_width': rec.beam_width,
        'device': rec.device,
        'wall_time_s': rec.wall_time_s,
        'n_candidates_timed': len(rec.candidates),
        'final_best_time_s': rec.final_best_time_s,
        'final_best_time_us': rec.final_best_time_s * 1e6 if rec.final_best_time_s else None,
        'final_opts': rec.final_opts,
        'candidates': [asdict(c) for c in rec.candidates],
    }
    with open(log_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    print(f"[BEAM_INSTRUMENT] Log saved: {log_path}")


# ── Public API ───────────────────────────────────────────────────────────────

def install_hook():
    """Monkey-patch tinygrad's beam_search and _time_program with instrumented wrappers.
    Note: _try_compile is NOT patched because it runs in multiprocessing workers."""
    global _original_beam_search, _original_time_program
    global _hooks_installed

    if _hooks_installed:
        print("[BEAM_INSTRUMENT] Hooks already installed")
        return

    import tinygrad.codegen.opt.search as sm

    _original_beam_search = sm.beam_search
    _original_time_program = sm._time_program

    sm.beam_search = _hooked_beam_search
    sm._time_program = _hooked_time_program

    _hooks_installed = True
    print("[BEAM_INSTRUMENT] Hooks installed — beam_search is now instrumented")


def get_search_records() -> list[SearchRecord]:
    """Return all beam search records from this session."""
    return _search_records


def get_training_pairs() -> list[dict]:
    """Extract (features, actual_time) pairs for cost model training.

    Returns list of dicts with keys:
      compute_ops, memory_bytes, load_store_bytes, n_uops,
      global_size, local_size, actual_time_s, opts
    """
    pairs = []
    for rec in _search_records:
        for c in rec.candidates:
            pairs.append({
                'compute_ops': c.compute_ops,
                'memory_bytes': c.memory_bytes,
                'load_store_bytes': c.load_store_bytes,
                'n_uops': c.n_uops,
                'global_size': c.global_size,
                'local_size': c.local_size,
                'actual_time_s': c.actual_time_s,
                'opts': c.opts,
                'device': rec.device,
                'regs_per_thread': c.regs_per_thread,
                'smem_bytes': c.smem_bytes,
                'uses_tensor_cores': c.uses_tensor_cores,
            })
    return pairs


def aggregate_report():
    """Print aggregate report across all beam searches in this session."""
    if not _search_records:
        print("No beam search logs collected.")
        return

    print("\n" + "=" * 60)
    print("BEAM SEARCH AGGREGATE REPORT")
    print("=" * 60)

    total_time = sum(r.wall_time_s for r in _search_records)
    total_candidates = sum(len(r.candidates) for r in _search_records)

    print(f"  Kernels searched: {len(_search_records)}")
    print(f"  Total wall time:  {total_time:.1f} s")
    print(f"  Total candidates timed: {total_candidates}")

    for i, rec in enumerate(_search_records):
        if rec.final_best_time_s:
            print(f"  [{i}] {rec.final_best_time_s * 1e6:.1f} us "
                  f"({len(rec.candidates)} candidates, "
                  f"{rec.n_iterations} iters, {rec.wall_time_s:.1f}s)")

    # Arithmetic intensity distribution
    print(f"\n  Arithmetic intensity distribution:")
    for rec in _search_records:
        for c in rec.candidates[:5]:  # sample
            if c.memory_bytes > 0:
                ai = c.compute_ops / c.memory_bytes
                print(f"    ops={c.compute_ops:.0e} mem={c.memory_bytes:.0e} "
                      f"AI={ai:.1f} t={c.actual_time_s*1e6:.1f}us")


# ── Self-test ────────────────────────────────────────────────────────────────

def _self_test():
    """Run a small beam search with instrumentation on a simple matmul."""
    print("=" * 60)
    print("Beam Search Instrumentation — Self Test")
    print("=" * 60)

    install_hook()

    from tinygrad import Tensor, Device
    from tinygrad.helpers import Context

    print(f"\nDevice: {Device.DEFAULT}")

    # Small matmul to test beam search
    with Context(BEAM=2, IGNORE_BEAM_CACHE=1):
        a = Tensor.randn(128, 128).half()
        b = Tensor.randn(128, 128).half()
        c = (a @ b).realize()

    aggregate_report()

    # Show training pairs
    pairs = get_training_pairs()
    print(f"\n  Training pairs collected: {len(pairs)}")
    if pairs:
        print(f"  Sample pair: {pairs[0]}")


if __name__ == '__main__':
    _self_test()
