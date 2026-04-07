#!/usr/bin/env python3
"""diagnose_kernels.py — Per-kernel gap analysis for TinyGrad TCN.

Phase 0A of the v2 roadmap: diagnose WHERE the performance gap lives
by extracting per-kernel PTX, resource usage, timing, and roofline data.

Usage (from nix develop shell):
  cd examples/tinygrad && nix develop
  cd phase1-search
  NV=1 python3 diagnose_kernels.py
  NV=1 python3 diagnose_kernels.py --dump-ptx          # also write per-kernel PTX files
  NV=1 python3 diagnose_kernels.py --timing-iters 100   # more timing iterations
"""
import os, sys, time, ctypes, argparse, json, re
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
TCN_DIR = os.path.join(REPO_ROOT, "examples", "archive", "learned-inertial-odometry")
sys.path.insert(0, TCN_DIR)
sys.path.insert(0, SCRIPT_DIR)

# Orin AGX hardware parameters (from orin_hw_model.toml)
ORIN = {
    "sm_count": 16,
    "max_warps_per_sm": 48,
    "warp_size": 32,
    "l2_size_bytes": 4 * 1024 * 1024,  # 4 MB
    "dram_bw_bytes_s": 163.82e9,        # sustained DRAM BW
    "l2_bw_bytes_s": 1344.97e9,         # L2 BW
    "fp16_tc_tflops": 26.0,             # FP16 tensor core
    "fp16_fma_tflops": 3.3,             # FP16 non-TC
    "fp32_fma_tflops": 1.65,            # FP32
    "reg_file_per_sm": 65536,           # 64K registers per SM
    "smem_per_sm": 163840,              # 160 KB shared memory per SM (configurable)
}
# Roofline balance point: AI where compute=memory
ORIN["balance_fp16_tc"] = ORIN["fp16_tc_tflops"] * 1e12 / ORIN["dram_bw_bytes_s"]   # ~158.7 FLOPs/byte
ORIN["balance_fp16_fma"] = ORIN["fp16_fma_tflops"] * 1e12 / ORIN["dram_bw_bytes_s"]  # ~20.1 FLOPs/byte


def compute_occupancy(regs_per_thread, smem_per_block, threads_per_block):
    """Compute theoretical occupancy on Orin AGX (SM 8.7)."""
    if threads_per_block == 0:
        return 0.0
    warps_per_block = (threads_per_block + 31) // 32
    # Register limit: granularity 256 regs per warp, 65536 total
    regs_per_warp = max(1, regs_per_thread) * 32
    regs_per_warp_alloc = ((regs_per_warp + 255) // 256) * 256
    max_warps_from_regs = (65536 // regs_per_warp_alloc) if regs_per_warp_alloc > 0 else 48
    # Shared memory limit
    if smem_per_block > 0:
        max_blocks_from_smem = ORIN["smem_per_sm"] // smem_per_block
    else:
        max_blocks_from_smem = 32  # hardware max blocks per SM
    # Block limit
    max_blocks_per_sm = min(32, max_warps_from_regs // warps_per_block if warps_per_block > 0 else 32,
                            max_blocks_from_smem)
    max_blocks_per_sm = max(max_blocks_per_sm, 0)
    active_warps = min(max_blocks_per_sm * warps_per_block, 48)
    return active_warps / 48.0


def classify_roofline(flops, mem_bytes, uses_tc):
    """Classify kernel as compute-bound or memory-bound on Orin."""
    if mem_bytes == 0:
        return "compute", float('inf')
    ai = flops / mem_bytes  # arithmetic intensity (FLOPs/byte)
    balance = ORIN["balance_fp16_tc"] if uses_tc else ORIN["balance_fp16_fma"]
    if ai >= balance:
        return "compute", ai
    else:
        return "memory", ai


def extract_kernel_info(ei, kernel_idx):
    """Extract detailed info from a JIT cache ExecItem."""
    from tinygrad.engine.realize import CompiledRunner
    info = {"idx": kernel_idx}

    if not isinstance(getattr(ei, 'prg', None), CompiledRunner):
        info["type"] = "non-compute"
        info["name"] = str(getattr(ei.prg, 'display_name', '?'))
        return info

    prg = ei.prg
    p = prg.p

    # Basic info
    info["name"] = p.name or f"kernel_{kernel_idx}"
    info["type"] = "compute"
    info["device"] = p.device

    # Estimates from tinygrad
    est = p.estimates
    info["est_flops"] = int(est.ops) if hasattr(est, 'ops') else 0
    info["est_mem_bytes"] = int(est.mem) if hasattr(est, 'mem') else 0
    info["est_lds_bytes"] = int(est.lds) if hasattr(est, 'lds') else 0

    # Launch dimensions
    gs = p.global_size
    ls = p.local_size
    info["global_size"] = [int(x) if not hasattr(x, 'val') else int(x.val) for x in gs] if gs else []
    info["local_size"] = [int(x) if not hasattr(x, 'val') else int(x.val) for x in ls] if ls else []

    threads_per_block = 1
    for x in (info["local_size"] or [1]):
        threads_per_block *= x
    info["threads_per_block"] = threads_per_block

    grid_blocks = 1
    if info["global_size"] and info["local_size"]:
        for g, l in zip(info["global_size"], info["local_size"]):
            grid_blocks *= max(1, (g + l - 1) // l) if l > 0 else g
    info["grid_blocks"] = grid_blocks

    # Applied optimizations
    if hasattr(p, 'applied_opts') and p.applied_opts:
        info["applied_opts"] = [str(o) for o in p.applied_opts]
    else:
        info["applied_opts"] = []

    info["uses_tc"] = any("TC" in str(o) for o in (p.applied_opts or []))

    # PTX source
    info["has_ptx"] = p.src is not None
    info["ptx_lines"] = len(p.src.split('\n')) if p.src else 0

    # NV runtime attributes (registers, shared memory)
    runtime_prg = getattr(prg, '_prg', None)
    if runtime_prg is not None:
        info["regs"] = getattr(runtime_prg, 'regs_usage', 0)
        info["smem_bytes"] = getattr(runtime_prg, 'shmem_usage', 0)
        info["lcmem_bytes"] = getattr(runtime_prg, 'lcmem_usage', 0)
        info["max_threads"] = getattr(runtime_prg, 'max_threads', 0)
    else:
        # Try parsing from PTX
        info["regs"] = 0
        info["smem_bytes"] = 0
        info["lcmem_bytes"] = 0
        info["max_threads"] = 0

    # Occupancy
    info["occupancy"] = compute_occupancy(info["regs"], info["smem_bytes"], threads_per_block)

    # Roofline classification
    bound, ai = classify_roofline(info["est_flops"], info["est_mem_bytes"], info["uses_tc"])
    info["roofline_bound"] = bound
    info["arithmetic_intensity"] = round(ai, 2) if ai != float('inf') else "inf"

    # Communication lower bound (Hong-Kung for matmul-like ops)
    if info["est_flops"] > 0 and info["est_mem_bytes"] > 0:
        S = ORIN["l2_size_bytes"]
        # Generic: Q* >= 2*flops/sqrt(S) for matmul-like
        # For general kernels, use: min_bytes >= flops / peak_throughput
        peak = ORIN["fp16_tc_tflops"] * 1e12 if info["uses_tc"] else ORIN["fp16_fma_tflops"] * 1e12
        min_time_compute_s = info["est_flops"] / peak
        min_time_mem_s = info["est_mem_bytes"] / ORIN["dram_bw_bytes_s"]
        info["theoretical_min_us"] = round(max(min_time_compute_s, min_time_mem_s) * 1e6, 3)
    else:
        info["theoretical_min_us"] = 0

    return info


def time_kernels_individually(jit_fn, n_iters=50):
    """Time each kernel in the JIT cache individually.

    Runs the full JIT replay but measures per-kernel time using
    device synchronization between kernels (expensive but accurate).
    """
    from tinygrad import Device
    from tinygrad.engine.realize import CompiledRunner

    cache = jit_fn.jit_cache
    # For HCQ graph replay, we can't easily time individual kernels
    # Instead, we use tinygrad's built-in per-kernel timing via DEBUG
    # For now, estimate from total time / kernel count weighted by estimates

    # First, get total time with sync
    kernel_times = {}
    compute_kernels = [(i, ei) for i, ei in enumerate(cache) if isinstance(getattr(ei, 'prg', None), CompiledRunner)]

    if not compute_kernels:
        return {}

    # Try to time each kernel individually by running them one at a time
    # This requires running outside HCQ graph mode
    print(f"  Timing {len(compute_kernels)} kernels individually ({n_iters} iters each)...")

    for ki, (cache_idx, ei) in enumerate(compute_kernels):
        times = []
        prg = ei.prg
        bufs = ei.bufs

        # Get raw buffers for timing
        raw_bufs = []
        for b in bufs:
            if b is not None:
                raw_bufs.append(b)

        for _ in range(n_iters):
            Device["NV"].synchronize()
            t0 = time.perf_counter()
            ei.run({}, jit=True)
            Device["NV"].synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1e6)

        times_arr = np.array(times[5:])  # drop first 5 warmup
        kernel_times[cache_idx] = {
            "median_us": round(float(np.median(times_arr)), 3),
            "min_us": round(float(np.min(times_arr)), 3),
            "max_us": round(float(np.max(times_arr)), 3),
            "p99_us": round(float(np.percentile(times_arr, 99)), 3),
            "std_us": round(float(np.std(times_arr)), 3),
        }
        print(f"    kernel {ki:2d}: {kernel_times[cache_idx]['median_us']:8.1f} µs  "
              f"(min={kernel_times[cache_idx]['min_us']:.1f}, "
              f"regs={extract_kernel_info(ei, ki).get('regs', '?')})")

    return kernel_times


def main():
    parser = argparse.ArgumentParser(description="Per-kernel diagnostic analysis for TCN")
    parser.add_argument("--dump-ptx", action="store_true", help="Write per-kernel PTX to files")
    parser.add_argument("--timing-iters", type=int, default=50, help="Iterations per kernel for timing")
    parser.add_argument("--no-timing", action="store_true", help="Skip individual kernel timing")
    parser.add_argument("--beam", type=int, default=2, help="BEAM width for compilation")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    # Set environment
    os.environ.setdefault("NV", "1")
    os.environ.setdefault("BEAM", str(args.beam))

    from tinygrad import Tensor, dtypes, Device
    from tinygrad.engine.jit import TinyJit
    from tinygrad.engine.realize import CompiledRunner

    from cioffi_tcn import (
        INPUT_DIM, OUTPUT_DIM, SEQ_LEN,
        generate_weights, generate_input_pool, build_tinygrad_tcn,
    )

    print("=" * 70)
    print("  PHASE 0A: Per-Kernel Diagnostic Analysis")
    print(f"  Hardware: Orin AGX 64GB, SM 8.7, {ORIN['sm_count']} SMs")
    print(f"  BEAM={args.beam}")
    print("=" * 70)

    # ── Build model ──
    print("\n[1] Building TCN model...")
    weights = generate_weights()
    model, param_count = build_tinygrad_tcn(weights, use_fp16=True)
    print(f"    Params: {param_count:,}, FP16")

    # Static buffers
    tg_dtype = dtypes.float16
    static_x = Tensor.zeros(1, INPUT_DIM, SEQ_LEN, dtype=tg_dtype).contiguous().realize()
    static_out = Tensor.zeros(1, OUTPUT_DIM, dtype=tg_dtype).contiguous().realize()

    in_addr = static_x._buffer()._buf.cpu_view().addr
    in_nbytes = INPUT_DIM * SEQ_LEN * 2

    @TinyJit
    def run():
        static_out.assign(model(static_x)).realize()

    # ── Compile (warmup) ──
    print("\n[2] Compiling kernels (beam search)...")
    pool = generate_input_pool(10)
    t0 = time.perf_counter()
    for i in range(5):
        ctypes.memmove(in_addr, pool[i].ctypes.data, in_nbytes)
        run()
        Device["NV"].synchronize()
    compile_time = time.perf_counter() - t0
    print(f"    Compile time: {compile_time:.1f}s")

    # ── Extract kernel info ──
    print("\n[3] Extracting per-kernel information...")
    cache = run.jit_cache
    print(f"    Total JIT cache entries: {len(cache)}")

    kernels = []
    for i, ei in enumerate(cache):
        info = extract_kernel_info(ei, i)
        if info["type"] == "compute":
            kernels.append(info)

    print(f"    Compute kernels: {len(kernels)}")

    # ── Dump PTX ──
    if args.dump_ptx:
        ptx_dir = os.path.join(SCRIPT_DIR, "ptx_dump")
        os.makedirs(ptx_dir, exist_ok=True)
        for i, ei in enumerate(cache):
            if isinstance(getattr(ei, 'prg', None), CompiledRunner) and ei.prg.p.src:
                ptx_path = os.path.join(ptx_dir, f"kernel_{i:02d}.ptx")
                with open(ptx_path, "w") as f:
                    f.write(ei.prg.p.src)
        print(f"    PTX dumped to {ptx_dir}/")

    # ── Per-kernel timing ──
    kernel_times = {}
    if not args.no_timing:
        print("\n[4] Per-kernel timing...")
        kernel_times = time_kernels_individually(run, n_iters=args.timing_iters)
        for k in kernels:
            if k["idx"] in kernel_times:
                k.update(kernel_times[k["idx"]])

    # ── End-to-end timing for reference ──
    print("\n[5] End-to-end timing (200 iters)...")
    e2e_times = []
    for i in range(200):
        ctypes.memmove(in_addr, pool[i % len(pool)].ctypes.data, in_nbytes)
        Device["NV"].synchronize()
        t0 = time.perf_counter()
        run()
        Device["NV"].synchronize()
        t1 = time.perf_counter()
        e2e_times.append((t1 - t0) * 1e6)
    e2e = np.array(e2e_times[10:])  # drop first 10
    e2e_median = float(np.median(e2e))
    e2e_p99 = float(np.percentile(e2e, 99))

    # ── Analysis ──
    print("\n" + "=" * 70)
    print("  PER-KERNEL ANALYSIS")
    print("=" * 70)

    # Header
    print(f"\n  {'#':>2s} {'Name':>28s} {'Time µs':>8s} {'ThMin µs':>8s} {'Gap':>6s} "
          f"{'Regs':>4s} {'Smem':>6s} {'Occ':>5s} {'AI':>7s} {'Bound':>7s} {'TC':>3s} {'Opts':>4s}")
    print("  " + "-" * 100)

    total_kernel_us = 0
    total_theoretical_us = 0
    for k in kernels:
        med = k.get("median_us", 0)
        th_min = k.get("theoretical_min_us", 0)
        gap = med / th_min if th_min > 0 and med > 0 else 0
        total_kernel_us += med
        total_theoretical_us += th_min

        ai_str = f"{k['arithmetic_intensity']:>7.1f}" if isinstance(k['arithmetic_intensity'], (int, float)) else f"{'∞':>7s}"
        tc_str = "TC" if k.get("uses_tc") else ""
        n_opts = len(k.get("applied_opts", []))

        print(f"  {k['idx']:2d} {k['name'][:28]:>28s} {med:8.1f} {th_min:8.3f} {gap:5.1f}x "
              f"{k.get('regs', 0):4d} {k.get('smem_bytes', 0):6d} {k.get('occupancy', 0):5.1%} "
              f"{ai_str} {k['roofline_bound']:>7s} {tc_str:>3s} {n_opts:4d}")

    print("  " + "-" * 100)
    sum_gap = total_kernel_us / total_theoretical_us if total_theoretical_us > 0 else 0
    overhead = e2e_median - total_kernel_us
    print(f"  {'SUM':>31s} {total_kernel_us:8.1f} {total_theoretical_us:8.3f} {sum_gap:5.1f}x")
    print(f"  {'E2E median':>31s} {e2e_median:8.1f}")
    print(f"  {'Overhead (dispatch+sync)':>31s} {overhead:8.1f}")

    # ── Roofline summary ──
    n_compute = sum(1 for k in kernels if k["roofline_bound"] == "compute")
    n_memory = sum(1 for k in kernels if k["roofline_bound"] == "memory")
    n_tc = sum(1 for k in kernels if k.get("uses_tc"))
    print(f"\n  Roofline: {n_compute} compute-bound, {n_memory} memory-bound")
    print(f"  Tensor cores: {n_tc}/{len(kernels)} kernels")

    # ── TRT comparison context ──
    trt_cuda_graph_us = 291.0
    print(f"\n  TRT CUDA Graph reference: {trt_cuda_graph_us:.0f} µs")
    print(f"  Current E2E median:       {e2e_median:.1f} µs")
    print(f"  Gap to TRT:               {e2e_median - trt_cuda_graph_us:.1f} µs ({e2e_median/trt_cuda_graph_us:.2f}x)")
    print(f"  Theoretical minimum:      {total_theoretical_us:.1f} µs")
    if total_theoretical_us > 0:
        print(f"  Headroom to theory:       {total_kernel_us - total_theoretical_us:.1f} µs ({total_kernel_us/total_theoretical_us:.2f}x)")

    # ── Identify biggest optimization targets ──
    if any(k.get("median_us", 0) > 0 for k in kernels):
        print(f"\n  TOP OPTIMIZATION TARGETS (largest gap to theory):")
        ranked = sorted([k for k in kernels if k.get("median_us", 0) > 0 and k.get("theoretical_min_us", 0) > 0],
                        key=lambda k: k["median_us"] - k["theoretical_min_us"], reverse=True)
        for k in ranked[:5]:
            gap_us = k["median_us"] - k["theoretical_min_us"]
            print(f"    kernel {k['idx']:2d}: {gap_us:6.1f} µs potential "
                  f"({k['median_us']:.1f} → {k['theoretical_min_us']:.3f} µs theoretical, "
                  f"{k['roofline_bound']}-bound, regs={k.get('regs', '?')})")

    # ── PTX analysis ──
    print(f"\n  PTX CODEGEN ANALYSIS:")
    for i, ei in enumerate(cache):
        if isinstance(getattr(ei, 'prg', None), CompiledRunner) and ei.prg.p.src:
            src = ei.prg.p.src
            has_cp_async = "cp.async" in src
            has_mma = "mma.sync" in src or "wmma" in src
            has_bar = src.count("bar.sync")
            has_prefetch = "prefetch" in src
            n_ld_global = src.count("ld.global")
            n_st_global = src.count("st.global")
            n_ld_shared = src.count("ld.shared")
            n_st_shared = src.count("st.shared")

            k = next((k for k in kernels if k["idx"] == i), None)
            if k:
                k["ptx_has_cp_async"] = has_cp_async
                k["ptx_has_mma"] = has_mma
                k["ptx_n_bar_sync"] = has_bar
                k["ptx_has_prefetch"] = has_prefetch
                k["ptx_n_ld_global"] = n_ld_global
                k["ptx_n_st_global"] = n_st_global
                k["ptx_n_ld_shared"] = n_ld_shared
                k["ptx_n_st_shared"] = n_st_shared

    any_cp_async = any(k.get("ptx_has_cp_async", False) for k in kernels)
    any_prefetch = any(k.get("ptx_has_prefetch", False) for k in kernels)
    n_mma = sum(1 for k in kernels if k.get("ptx_has_mma", False))
    print(f"    cp.async used: {'YES' if any_cp_async else 'NO ← MISSING (potential 2-3x for mem-bound kernels)'}")
    print(f"    prefetch used: {'YES' if any_prefetch else 'NO ← MISSING'}")
    print(f"    mma/wmma used: {n_mma}/{len(kernels)} kernels")
    print(f"    Total global loads across all kernels: {sum(k.get('ptx_n_ld_global', 0) for k in kernels)}")
    print(f"    Total shared loads across all kernels: {sum(k.get('ptx_n_ld_shared', 0) for k in kernels)}")

    # ── Save results ──
    output_path = args.output or os.path.join(SCRIPT_DIR, "kernel_diagnosis.json")
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": "Orin AGX 64GB, SM 8.7",
        "beam": args.beam,
        "compile_time_s": round(compile_time, 1),
        "e2e_median_us": round(e2e_median, 1),
        "e2e_p99_us": round(e2e_p99, 1),
        "trt_reference_us": trt_cuda_graph_us,
        "n_kernels": len(kernels),
        "total_kernel_us": round(total_kernel_us, 1),
        "total_theoretical_min_us": round(total_theoretical_us, 3),
        "kernels": kernels,
        "orin_params": ORIN,
        "codegen_missing": {
            "cp_async": not any_cp_async,
            "prefetch": not any_prefetch,
            "software_pipelining": True,  # always missing in current tinygrad
            "warp_specialization": True,  # always missing
            "bank_conflict_opt": True,    # always missing
        },
    }
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Results saved to {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
