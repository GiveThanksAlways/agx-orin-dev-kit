#!/usr/bin/env python3
"""
test_egraph_vs_beam.py — Compare e-graph schedule search against beam search
=============================================================================
Runs both search strategies on the same kernel(s) and compares:
  - Solution quality (runtime)
  - Search cost (wall-clock, candidates explored)
  - Diversity (unique schedules found)

Usage:
    DEV=NV python3 test_egraph_vs_beam.py [--workload gemm_128] [--verbose]
"""
import sys, os, time, math, argparse
sys.path.insert(0, os.path.dirname(__file__))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workload', default='gemm_128',
                        choices=['gemm_128', 'gemm_256', 'gemm_128x64x256',
                                 'eltwise_1024', 'reduce_1024', 'conv2d_64'])
    parser.add_argument('--beam-width', type=int, default=8)
    parser.add_argument('--egraph-depth', type=int, default=5)
    parser.add_argument('--egraph-nodes', type=int, default=3000)
    parser.add_argument('--egraph-time-top', type=int, default=32)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Set seed for reproducibility
    from tinygrad import Tensor, dtypes
    Tensor.manual_seed(args.seed)
    import random, numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ── Build workload ──────────────────────────────────────────────────
    print(f"{'='*72}")
    print(f"WORKLOAD: {args.workload}")
    print(f"{'='*72}")

    if args.workload == 'gemm_128':
        A = Tensor.empty(128, 128, dtype=dtypes.half)
        B = Tensor.empty(128, 128, dtype=dtypes.half)
        C = (A @ B).contiguous()
    elif args.workload == 'gemm_256':
        A = Tensor.empty(256, 256, dtype=dtypes.half)
        B = Tensor.empty(256, 256, dtype=dtypes.half)
        C = (A @ B).contiguous()
    elif args.workload == 'gemm_128x64x256':
        A = Tensor.empty(128, 256, dtype=dtypes.half)
        B = Tensor.empty(256, 64, dtype=dtypes.half)
        C = (A @ B).contiguous()
    elif args.workload == 'eltwise_1024':
        X = Tensor.empty(1024, 1024, dtype=dtypes.half)
        C = (X * 2.0 + 1.0).contiguous()
    elif args.workload == 'reduce_1024':
        X = Tensor.empty(1024, 1024, dtype=dtypes.half)
        C = X.sum(axis=1).contiguous()
    elif args.workload == 'conv2d_64':
        X = Tensor.empty(1, 64, 56, 56, dtype=dtypes.half)
        W = Tensor.empty(64, 64, 3, 3, dtype=dtypes.half)
        C = X.conv2d(W, padding=1).contiguous()
    else:
        raise ValueError(f"Unknown workload: {args.workload}")

    # Get schedule item
    si_list = C.schedule()
    si = si_list[0]

    from tinygrad.codegen.opt.postrange import Scheduler
    from tinygrad.codegen.opt.search import get_kernel_actions, beam_search, _ensure_buffer_alloc
    from tinygrad.device import Device

    ren = Device[si.bufs[0].device if hasattr(si.bufs[0], 'device') else "NV"].renderer
    s_orig = Scheduler(si.ast, ren)
    rawbufs = _ensure_buffer_alloc(si.bufs)

    print(f"Kernel shape: {s_orig.full_shape}")
    print(f"Axis types:   {s_orig.axis_types}")

    # Count total available actions at root
    root_actions = get_kernel_actions(s_orig)
    print(f"Root actions: {len(root_actions)}")
    print()

    # ── Run beam search ─────────────────────────────────────────────────
    print("--- BEAM SEARCH ---")
    st = time.perf_counter()
    s_beam = beam_search(s_orig.copy(), rawbufs, amt=args.beam_width,
                         allow_test_size=True, disable_cache=True)
    beam_time = time.perf_counter() - st

    # Time the beam result
    from tinygrad.codegen.opt.search import _time_program
    from tinygrad.codegen import get_program
    from tinygrad.uop.ops import sym_infer

    var_vals = {k.expr: int(k.vmax + k.vmin) // 2 for k in s_orig.ast.variables()}
    dev = Device[ren.device]

    p_beam = get_program(s_beam.copy().get_optimized_ast(name_override="beam"), s_beam.ren)
    lib_beam = p_beam.lib if p_beam.lib is not None else dev.compiler.compile(p_beam.src)
    tms_beam = _time_program(p_beam, lib_beam, var_vals, rawbufs,
                             allow_test_size=True, clear_l2=hasattr(dev, 'invalidate_caches'),
                             cnt=5)
    beam_runtime = min(tms_beam)
    print(f"  Wall-clock search: {beam_time:.2f}s")
    print(f"  Best runtime:      {beam_runtime*1e6:.1f} µs")
    print(f"  Applied opts:      {s_beam.applied_opts}")
    print(f"  Final shape:       {s_beam.full_shape}")
    print()

    # ── Run e-graph search ──────────────────────────────────────────────
    print("--- E-GRAPH SEARCH ---")

    from egraph_schedule import EGraphScheduleSearch

    searcher = EGraphScheduleSearch(
        abstract_cost_model=None,  # No abstract cost model yet — pure exploration
        max_depth=args.egraph_depth,
        max_nodes=args.egraph_nodes,
        max_time_candidates=args.egraph_time_top,
        enable_abstract_pruning=False,  # Disable until we wire up cost model
        verbose=args.verbose,
    )

    st = time.perf_counter()
    s_egraph = searcher.search(s_orig.copy(), rawbufs)
    egraph_time = time.perf_counter() - st

    # Time the e-graph result
    p_eg = get_program(s_egraph.copy().get_optimized_ast(name_override="egraph"), s_egraph.ren)
    lib_eg = p_eg.lib if p_eg.lib is not None else dev.compiler.compile(p_eg.src)
    tms_eg = _time_program(p_eg, lib_eg, var_vals, rawbufs,
                           allow_test_size=True, clear_l2=hasattr(dev, 'invalidate_caches'),
                           cnt=5)
    egraph_runtime = min(tms_eg)

    print(f"  Wall-clock search: {egraph_time:.2f}s")
    print(f"  Best runtime:      {egraph_runtime*1e6:.1f} µs")
    print(f"  Applied opts:      {s_egraph.applied_opts}")
    print(f"  Final shape:       {s_egraph.full_shape}")
    print()

    # ── E-Graph exploration stats ───────────────────────────────────────
    print("--- E-GRAPH STATS ---")
    for k, v in sorted(searcher.stats.items()):
        print(f"  {k}: {v}")
    print()

    # ── Comparison ──────────────────────────────────────────────────────
    print("--- COMPARISON ---")
    speedup = beam_runtime / egraph_runtime if egraph_runtime > 0 else float('inf')
    search_ratio = egraph_time / beam_time if beam_time > 0 else float('inf')
    print(f"  E-graph vs Beam runtime: {speedup:.3f}x ({'FASTER' if speedup > 1.01 else 'SLOWER' if speedup < 0.99 else 'SAME'})")
    print(f"  E-graph vs Beam search cost: {search_ratio:.2f}x")
    print(f"  Beam: {beam_runtime*1e6:.1f}µs in {beam_time:.1f}s search")
    print(f"  E-graph: {egraph_runtime*1e6:.1f}µs in {egraph_time:.1f}s search")

    # ── Hand-coded baseline ────────────────────────────────────────────
    print()
    print("--- HAND-CODED BASELINE ---")
    try:
        from tinygrad.codegen.opt.postrange import hand_coded_optimizations
    except ImportError:
        try:
            from tinygrad.codegen.opt import hand_coded_optimizations
        except ImportError:
            print("  (hand_coded_optimizations not found, skipping)")
            return

    s_hc = s_orig.copy()
    hand_coded_optimizations(s_hc)
    p_hc = get_program(s_hc.copy().get_optimized_ast(name_override="handcoded"), s_hc.ren)
    lib_hc = p_hc.lib if p_hc.lib is not None else dev.compiler.compile(p_hc.src)
    tms_hc = _time_program(p_hc, lib_hc, var_vals, rawbufs,
                           allow_test_size=True, clear_l2=hasattr(dev, 'invalidate_caches'),
                           cnt=5)
    hc_runtime = min(tms_hc)
    print(f"  Runtime: {hc_runtime*1e6:.1f} µs")
    print(f"  Applied opts: {s_hc.applied_opts}")
    print(f"  Beam vs Hand-coded: {hc_runtime/beam_runtime:.3f}x")
    print(f"  E-graph vs Hand-coded: {hc_runtime/egraph_runtime:.3f}x")


if __name__ == '__main__':
    main()
