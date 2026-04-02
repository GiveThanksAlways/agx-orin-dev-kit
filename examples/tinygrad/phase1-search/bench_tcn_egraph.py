#!/usr/bin/env python3
"""bench_tcn_egraph.py — End-to-end TCN benchmark: beam vs e-graph vs hybrid.

Runs the Cioffi TCN (~250K params, learned inertial odometry) under three
scheduling modes and compares kernel compilation + end-to-end inference latency.

Modes:
  beam    — tinygrad's stock beam search (JITBEAM env var)
  egraph  — e-graph equality saturation replaces beam
  hybrid  — e-graph discovers diverse starts, beam refines each

Usage (from nix develop shell):
  cd examples/tinygrad && nix develop
  cd phase1-search
  NV=1 JITBEAM=8 python3 bench_tcn_egraph.py --mode beam
  NV=1 JITBEAM=8 python3 bench_tcn_egraph.py --mode egraph
  NV=1 JITBEAM=8 python3 bench_tcn_egraph.py --mode hybrid
  NV=1 JITBEAM=8 python3 bench_tcn_egraph.py --mode all    # runs all three as subprocesses

Compares against TensorRT baseline: 291µs (CUDA Graph), 588µs (stock).
"""
import os, sys, argparse, time, ctypes, json, subprocess
import numpy as np

# ── Path setup ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
TCN_DIR = os.path.join(REPO_ROOT, "examples", "archive", "learned-inertial-odometry")
sys.path.insert(0, TCN_DIR)
sys.path.insert(0, SCRIPT_DIR)

from cioffi_tcn import (
    INPUT_DIM, OUTPUT_DIM, SEQ_LEN,
    generate_weights, generate_input_pool, build_tinygrad_tcn,
)


def run_single_mode(mode, warmup=5, n_iters=500, verbose=False):
    """Run TCN benchmark in a single mode. Must be called in a fresh process."""

    # Install e-graph monkey-patch BEFORE building model / importing tinygrad JIT
    if mode in ("egraph", "hybrid"):
        import egraph_schedule
        egraph_schedule.install(
            mode=mode,
            verbose=verbose,
            max_depth=5,
            max_nodes=2000,
            max_time_candidates=24,
            hybrid_nodes=500,
            hybrid_depth=3,
            hybrid_starts=5,
            hybrid_beam=4,
        )
        print(f"[{mode}] E-graph scheduling installed")

    from tinygrad import Tensor, dtypes, Device
    from tinygrad.engine.jit import TinyJit

    weights = generate_weights()
    use_fp16 = True
    tg_dtype = dtypes.float16
    np_dtype = np.float16

    model, param_count = build_tinygrad_tcn(weights, use_fp16=use_fp16)

    # Static buffers for direct memmove
    static_x = Tensor.zeros(1, INPUT_DIM, SEQ_LEN, dtype=tg_dtype).contiguous().realize()
    static_out = Tensor.zeros(1, OUTPUT_DIM, dtype=tg_dtype).contiguous().realize()

    in_addr = static_x._buffer()._buf.cpu_view().addr
    out_addr = static_out._buffer()._buf.cpu_view().addr
    in_nbytes = INPUT_DIM * SEQ_LEN * 2  # fp16
    out_nbytes = OUTPUT_DIM * 2

    @TinyJit
    def run():
        static_out.assign(model(static_x)).realize()

    pool = generate_input_pool(warmup + n_iters)

    # ── Warmup (this is where beam/egraph search fires for each kernel) ──
    print(f"[{mode}] Warming up ({warmup} iters, compiling kernels)...")
    t_compile_start = time.perf_counter()
    for i in range(warmup):
        ctypes.memmove(in_addr, pool[i].ctypes.data, in_nbytes)
        run()
        Device["NV"].synchronize()
    t_compile_end = time.perf_counter()
    compile_time = t_compile_end - t_compile_start
    print(f"[{mode}] Compile+warmup: {compile_time:.1f}s")

    # ── Benchmark loop (JIT replay) ──
    print(f"[{mode}] Benchmarking ({n_iters} iters)...")
    result_buf = np.zeros(OUTPUT_DIM, dtype=np_dtype)
    times = []
    for i in range(n_iters):
        ctypes.memmove(in_addr, pool[warmup + i].ctypes.data, in_nbytes)
        t0 = time.perf_counter()
        run()
        Device["NV"].synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)
    ctypes.memmove(result_buf.ctypes.data, out_addr, out_nbytes)

    times_arr = np.array(times)
    median = float(np.median(times_arr))
    p99 = float(np.percentile(times_arr, 99))
    p999 = float(np.percentile(times_arr, 99.9))
    min_t = float(np.min(times_arr))
    max_t = float(np.max(times_arr))
    hz = 1e6 / median if median > 0 else 0

    result = {
        "mode": mode,
        "params": param_count,
        "compile_s": round(compile_time, 1),
        "median_us": round(median, 1),
        "p99_us": round(p99, 1),
        "p999_us": round(p999, 1),
        "min_us": round(min_t, 1),
        "max_us": round(max_t, 1),
        "hz": round(hz, 0),
        "n_iters": n_iters,
        "output": result_buf.tolist(),
    }

    print(f"\n{'='*70}")
    print(f"  {mode.upper():10s}  median={median:8.1f} µs  "
          f"p99={p99:8.1f}  p999={p999:8.1f}  "
          f"max={max_t:9.1f}  freq={hz:8.0f} Hz")
    print(f"  Compile: {compile_time:.1f}s  Params: {param_count:,}")
    print(f"{'='*70}")

    # Write JSON result
    out_path = os.path.join(SCRIPT_DIR, f"tcn_result_{mode}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_path}")

    return result


def run_all_modes(warmup=5, n_iters=500, verbose=False):
    """Run all three modes as separate subprocesses (clean tinygrad state)."""
    results = {}
    for mode in ["beam", "egraph", "hybrid"]:
        print(f"\n{'#'*70}")
        print(f"# Running mode: {mode}")
        print(f"{'#'*70}\n")

        env = os.environ.copy()
        cmd = [
            sys.executable, __file__,
            "--mode", mode,
            "--warmup", str(warmup),
            "--iters", str(n_iters),
        ]
        if verbose:
            cmd.append("--verbose")

        proc = subprocess.run(cmd, env=env, capture_output=False, text=True)
        if proc.returncode != 0:
            print(f"  [{mode}] FAILED (exit code {proc.returncode})")
            continue

        # Read result from JSON
        result_path = os.path.join(SCRIPT_DIR, f"tcn_result_{mode}.json")
        if os.path.exists(result_path):
            with open(result_path) as f:
                results[mode] = json.load(f)

    # ── Summary comparison ──
    if len(results) >= 2:
        print(f"\n{'='*70}")
        print(f"  CIOFFI TCN END-TO-END COMPARISON")
        print(f"  Model: {results[list(results.keys())[0]].get('params', '?'):,} params, "
              f"FP16, input=(1,6,{SEQ_LEN})")
        print(f"{'='*70}")
        print(f"  {'Mode':12s} {'Median':>10s} {'p99':>10s} {'p999':>10s} "
              f"{'Compile':>10s} {'Freq':>10s}")
        print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

        beam_median = results.get("beam", {}).get("median_us", None)
        for mode, r in results.items():
            speedup = ""
            if beam_median and mode != "beam":
                s = beam_median / r["median_us"]
                speedup = f" ({s:.2f}x)"
            print(f"  {mode:12s} {r['median_us']:8.1f}µs {r['p99_us']:8.1f}µs "
                  f"{r['p999_us']:8.1f}µs {r['compile_s']:7.1f}s "
                  f"{r['hz']:8.0f}Hz{speedup}")

        # TensorRT baselines
        print(f"\n  Reference (from prior benchmarks):")
        print(f"  {'TRT stock':12s} {'588.0':>8s}µs")
        print(f"  {'TRT CUDAGraph':12s} {'291.0':>8s}µs")
        print(f"  {'tinygrad NV':12s} {'195.0':>8s}µs")
        print(f"{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TCN e-graph benchmark")
    parser.add_argument("--mode", choices=["beam", "egraph", "hybrid", "all"],
                        default="all")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.mode == "all":
        run_all_modes(warmup=args.warmup, n_iters=args.iters, verbose=args.verbose)
    else:
        run_single_mode(args.mode, warmup=args.warmup, n_iters=args.iters,
                        verbose=args.verbose)
