#!/usr/bin/env python3
"""bench_kernels.py — Cross-workload kernel diagnostic for tinygrad vs theory.

Tests the fundamental kernel building blocks that matter for beating TRT:
  1. GEMM (matmul) — the mother of all kernels, TRT's strongest suit
  2. Conv2d — vision workloads (YOLO, ResNet)
  3. Reduce (softmax, layernorm) — attention bottleneck
  4. Elementwise (GELU, residual add) — fusion targets
  5. Fused patterns (matmul+bias+gelu, conv+bn+relu) — where TRT shines

For each kernel: measures tinygrad time, computes theoretical minimum (roofline
+ Hong-Kung), extracts PTX instruction mix, reports gap to theory.

Usage:
  cd examples/tinygrad && nix develop
  cd phase1-search
  NV=1 python3 bench_kernels.py
  NV=1 python3 bench_kernels.py --workload gemm        # single workload
  NV=1 python3 bench_kernels.py --beam 4 --dump-ptx    # higher beam + PTX dump
  NV=1 python3 bench_kernels.py --all --json results.json
"""
import os, sys, time, argparse, json, math
import numpy as np

os.environ.setdefault("DEV", "NV")

# ── Orin AGX hardware parameters ──────────────────────────────────────────
ORIN = {
    "sm_count": 16,
    "max_warps_per_sm": 48,
    "warp_size": 32,
    "l2_size_bytes": 4 * 1024 * 1024,
    "dram_bw_bytes_s": 163.82e9,
    "l2_bw_bytes_s": 1344.97e9,
    "fp16_tc_tflops": 26.0,
    "fp16_fma_tflops": 3.3,
    "fp32_fma_tflops": 1.65,
    "int8_tops": 51.8,
    "smem_per_sm": 163840,
    "reg_file_per_sm": 65536,
}

def hong_kung_bound(M, N, K, S_bytes, dtype_bytes=2):
    """Hong-Kung lower bound on cache misses for matmul C[M,N] = A[M,K] @ B[K,N]."""
    S = S_bytes // dtype_bytes
    return max(0, 2*M*N*K / math.sqrt(S) - M*N) * dtype_bytes

def roofline_min_us(flops, mem_bytes, uses_tc=True):
    """Minimum time from roofline model on Orin."""
    peak = ORIN["fp16_tc_tflops"]*1e12 if uses_tc else ORIN["fp16_fma_tflops"]*1e12
    t_compute = flops / peak
    t_memory = mem_bytes / ORIN["dram_bw_bytes_s"]
    return max(t_compute, t_memory) * 1e6  # µs

def analyze_ptx(src):
    """Extract instruction mix from PTX source."""
    if not src:
        return {}
    return {
        "lines": len(src.split('\n')),
        "cp_async": "cp.async" in src,
        "mma_sync": "mma.sync" in src,
        "wmma": "wmma" in src,
        "bar_sync": src.count("bar.sync"),
        "ld_global": src.count("ld.global"),
        "st_global": src.count("st.global"),
        "ld_shared": src.count("ld.shared"),
        "st_shared": src.count("st.shared"),
        "fma": src.count("fma.rn"),
        "mad": src.count("mad.lo"),
        "shfl": "shfl" in src,
        "prefetch": "prefetch" in src,
    }

# ══════════════════════════════════════════════════════════════════════════
# Workload definitions: each returns (name, setup_fn, theoretical_info)
# ══════════════════════════════════════════════════════════════════════════

def make_workloads(args):
    """Build dict of workloads to run."""
    from tinygrad import Tensor, dtypes
    workloads = {}

    # ── GEMM: the fundamental kernel ──────────────────────────────────
    for M, N, K in [(128,128,128), (512,512,512), (1024,1024,1024),
                    (2048,2048,2048), (4096,4096,4096),
                    (1,4096,4096),    # batched decode (LLM)
                    (32,4096,4096),   # batched prefill
                    (1,128,128*50)]:  # TCN-like small matmul
        name = f"gemm_{M}x{N}x{K}"
        flops = 2*M*N*K
        mem_bytes = (M*K + K*N + M*N) * 2  # fp16
        hk = hong_kung_bound(M, N, K, ORIN["l2_size_bytes"])
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=True)
        ai = flops / mem_bytes

        def _make(M=M, N=N, K=K):
            a = Tensor.randn(M, K, dtype=dtypes.float16).contiguous().realize()
            b = Tensor.randn(K, N, dtype=dtypes.float16).contiguous().realize()
            def run(): return (a @ b).realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "hong_kung_bytes": hk, "theory_us": theory_us, "ai": ai,
            "category": "gemm", "uses_tc": True,
        }

    # ── GEMM + bias + GELU (fused pattern) ────────────────────────────
    for M, N, K in [(512,512,512), (2048,2048,2048)]:
        name = f"gemm_bias_gelu_{M}x{N}x{K}"
        flops = 2*M*N*K + M*N*9  # matmul + bias + GELU (~9 flops/elem)
        mem_bytes = (M*K + K*N + N + M*N) * 2
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=True)
        ai = flops / mem_bytes

        def _make(M=M, N=N, K=K):
            a = Tensor.randn(M, K, dtype=dtypes.float16).contiguous().realize()
            b = Tensor.randn(K, N, dtype=dtypes.float16).contiguous().realize()
            bias = Tensor.randn(N, dtype=dtypes.float16).contiguous().realize()
            def run(): return (a @ b + bias).gelu().realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": ai,
            "category": "fused_gemm", "uses_tc": True,
        }

    # ── Conv2d ────────────────────────────────────────────────────────
    for B, Ci, Co, H, W, K in [
        (1, 3, 64, 224, 224, 7),      # ResNet first layer
        (1, 64, 64, 56, 56, 3),       # ResNet block
        (1, 128, 256, 28, 28, 3),     # ResNet mid
        (1, 256, 512, 14, 14, 3),     # ResNet deep
        (1, 3, 32, 640, 640, 3),      # YOLO first layer
        (1, 128, 256, 80, 80, 3),     # YOLO mid
    ]:
        Hout = H - K + 1 + 2*(K//2)  # same padding
        Wout = W - K + 1 + 2*(K//2)
        name = f"conv2d_{B}x{Ci}x{H}x{W}_k{K}_c{Co}"
        flops = 2 * B * Co * Hout * Wout * Ci * K * K
        mem_bytes = (B*Ci*H*W + Co*Ci*K*K + B*Co*Hout*Wout) * 2
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=True)
        ai = flops / mem_bytes

        def _make(B=B, Ci=Ci, Co=Co, H=H, W=W, K=K):
            x = Tensor.randn(B, Ci, H, W, dtype=dtypes.float16).contiguous().realize()
            w = Tensor.randn(Co, Ci, K, K, dtype=dtypes.float16).contiguous().realize()
            def run(): return x.conv2d(w, padding=K//2).realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": ai,
            "category": "conv2d", "uses_tc": True,
        }

    # ── Reduce (sum, softmax) ─────────────────────────────────────────
    for shape, axis, label in [
        ((1, 32, 128, 128), -1, "attn_softmax_32x128"),   # attention-like
        ((1, 8, 512, 512), -1, "attn_softmax_8x512"),     # longer seq
        ((1, 8, 2048, 2048), -1, "attn_softmax_8x2048"),  # long context
        ((1024, 1024), -1, "reduce_1024x1024"),
        ((65536,), 0, "reduce_65536"),
    ]:
        name = f"softmax_{label}"
        n_elem = 1
        for s in shape:
            n_elem *= s
        # softmax: x - max(x), exp, sum, div  ≈ 5 flops/elem
        flops = n_elem * 5
        mem_bytes = n_elem * 2 * 2  # read + write, fp16
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=False)
        ai = flops / mem_bytes

        def _make(shape=shape, axis=axis):
            x = Tensor.randn(*shape, dtype=dtypes.float16).contiguous().realize()
            def run(): return x.softmax(axis=axis).realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": ai,
            "category": "reduce", "uses_tc": False,
        }

    # ── Layernorm (fused reduce + elementwise) ────────────────────────
    for shape in [(1, 512, 4096), (1, 2048, 4096), (32, 128, 768)]:
        name = f"layernorm_{'x'.join(str(s) for s in shape)}"
        n_elem = 1
        for s in shape:
            n_elem *= s
        # layernorm: mean, var, normalize, scale, shift ≈ 10 flops/elem
        flops = n_elem * 10
        mem_bytes = n_elem * 2 * 2 + shape[-1] * 2 * 2  # input+output + gamma+beta
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=False)

        def _make(shape=shape):
            x = Tensor.randn(*shape, dtype=dtypes.float16).contiguous().realize()
            def run(): return x.layernorm().realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": flops/mem_bytes,
            "category": "layernorm", "uses_tc": False,
        }

    # ── Elementwise (bandwidth-bound) ─────────────────────────────────
    for N in [1024*1024, 4*1024*1024, 16*1024*1024]:
        name = f"gelu_{N//1024}K"
        flops = N * 9  # GELU approx
        mem_bytes = N * 2 * 2  # read + write fp16
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=False)

        def _make(N=N):
            x = Tensor.randn(N, dtype=dtypes.float16).contiguous().realize()
            def run(): return x.gelu().realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": flops/mem_bytes,
            "category": "elementwise", "uses_tc": False,
        }

    # ── Flash-attention-like pattern ──────────────────────────────────
    for B, H, S, D in [(1, 8, 128, 64), (1, 8, 512, 64), (1, 32, 128, 64)]:
        name = f"attention_{B}x{H}x{S}x{D}"
        # Q@K^T + softmax + @V
        flops_qk = 2 * B * H * S * S * D
        flops_softmax = B * H * S * S * 5
        flops_av = 2 * B * H * S * D * S
        flops = flops_qk + flops_softmax + flops_av
        mem_bytes = (B*H*S*D*3 + B*H*S*D) * 2  # Q,K,V in + output
        theory_us = roofline_min_us(flops, mem_bytes, uses_tc=True)

        def _make(B=B, H=H, S=S, D=D):
            q = Tensor.randn(B, H, S, D, dtype=dtypes.float16).contiguous().realize()
            k = Tensor.randn(B, H, S, D, dtype=dtypes.float16).contiguous().realize()
            v = Tensor.randn(B, H, S, D, dtype=dtypes.float16).contiguous().realize()
            def run():
                attn = (q @ k.transpose(-2,-1)) * (D ** -0.5)
                attn = attn.softmax(axis=-1)
                return (attn @ v).realize()
            return run

        workloads[name] = {
            "make": _make,
            "flops": flops, "mem_bytes": mem_bytes,
            "theory_us": theory_us, "ai": flops/mem_bytes,
            "category": "attention", "uses_tc": True,
        }

    return workloads


# ══════════════════════════════════════════════════════════════════════════
# Benchmark engine
# ══════════════════════════════════════════════════════════════════════════

def benchmark_one(name, wl, beam, n_warmup=5, n_iters=100, dump_ptx=False):
    """Benchmark a single workload: compile with beam search, time, extract PTX info."""
    from tinygrad import Device
    from tinygrad.engine.jit import TinyJit

    os.environ["BEAM"] = str(beam)

    result = {"name": name, **{k: v for k, v in wl.items() if k != "make"}}

    # Build callable
    run_fn = wl["make"]()

    # Wrap in JIT for accurate timing (includes fusion)
    @TinyJit
    def jit_run():
        return run_fn()

    # Warmup + compile
    t_compile_start = time.perf_counter()
    for i in range(n_warmup):
        jit_run()
        Device["NV"].synchronize()
    t_compile = time.perf_counter() - t_compile_start
    result["compile_s"] = round(t_compile, 2)

    # Count kernels
    n_kernels = 0
    ptx_analysis = []
    if hasattr(jit_run, 'jit_cache'):
        from tinygrad.engine.realize import CompiledRunner
        for ei in jit_run.jit_cache:
            prg = getattr(ei, 'prg', None)
            if isinstance(prg, CompiledRunner):
                n_kernels += 1
                p = prg.p
                ptx_info = analyze_ptx(p.src)

                # Get runtime metadata
                runtime_prg = getattr(prg, '_prg', None)
                regs = getattr(runtime_prg, 'regs_usage', 0) if runtime_prg else 0
                smem = getattr(runtime_prg, 'shmem_usage', 0) if runtime_prg else 0

                gs = p.global_size or []
                ls = p.local_size or []
                tpb = 1
                for x in ls:
                    tpb *= int(x) if not hasattr(x, 'val') else int(x.val)

                ptx_info.update({
                    "regs": regs, "smem": smem, "threads_per_block": tpb,
                    "global_size": [int(x) if not hasattr(x, 'val') else int(x.val) for x in gs],
                    "local_size": [int(x) if not hasattr(x, 'val') else int(x.val) for x in ls],
                    "opts": [str(o) for o in (p.applied_opts or [])],
                    "uses_tc": any("TC" in str(o) for o in (p.applied_opts or [])),
                })
                ptx_analysis.append(ptx_info)

                if dump_ptx and p.src:
                    ptx_dir = os.path.join(os.path.dirname(__file__), "ptx_dump")
                    os.makedirs(ptx_dir, exist_ok=True)
                    fname = f"{name}_k{n_kernels-1}.ptx"
                    with open(os.path.join(ptx_dir, fname), "w") as f:
                        f.write(p.src)

    result["n_kernels"] = n_kernels
    result["ptx"] = ptx_analysis

    # Benchmark
    times = []
    for _ in range(n_iters):
        Device["NV"].synchronize()
        t0 = time.perf_counter()
        jit_run()
        Device["NV"].synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)

    times = np.array(times[5:])  # drop first few
    result["median_us"] = round(float(np.median(times)), 2)
    result["min_us"] = round(float(np.min(times)), 2)
    result["p99_us"] = round(float(np.percentile(times, 99)), 2)
    result["std_us"] = round(float(np.std(times)), 2)

    # Gap analysis
    theory = wl["theory_us"]
    result["gap_to_theory"] = round(result["median_us"] / theory, 1) if theory > 0 else float('inf')

    # Achieved bandwidth & throughput
    if result["median_us"] > 0:
        result["achieved_bw_gbs"] = round(wl["mem_bytes"] / (result["median_us"] * 1e-6) / 1e9, 1)
        result["achieved_tflops"] = round(wl["flops"] / (result["median_us"] * 1e-6) / 1e12, 3)
    result["peak_bw_gbs"] = round(ORIN["dram_bw_bytes_s"] / 1e9, 1)
    result["peak_tc_tflops"] = ORIN["fp16_tc_tflops"]

    # Memory efficiency
    if result.get("achieved_bw_gbs") and result["peak_bw_gbs"]:
        result["bw_efficiency"] = round(result["achieved_bw_gbs"] / result["peak_bw_gbs"], 3)
    # Compute efficiency
    if result.get("achieved_tflops") and result.get("uses_tc"):
        result["compute_efficiency"] = round(result["achieved_tflops"] / ORIN["fp16_tc_tflops"], 3)

    return result


def print_results(results):
    """Print a formatted table of all results."""
    # Group by category
    categories = {}
    for r in results:
        cat = r.get("category", "other")
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(r)

    print("\n" + "=" * 120)
    print("  CROSS-WORKLOAD KERNEL DIAGNOSTIC — Orin AGX 64GB / SM 8.7 / CUDA 12.6")
    print("=" * 120)

    for cat, items in categories.items():
        print(f"\n  ── {cat.upper()} {'─' * (100 - len(cat))}")
        print(f"  {'Workload':<40s} {'Med µs':>8s} {'Theory':>8s} {'Gap':>6s} "
              f"{'BW GB/s':>8s} {'TFLOPS':>8s} {'AI':>6s} {'Kern':>4s} {'TC':>3s} "
              f"{'cp.a':>4s} {'Regs':>5s}")
        print("  " + "-" * 115)

        for r in sorted(items, key=lambda x: x["median_us"]):
            tc = "✓" if any(p.get("uses_tc") for p in r.get("ptx", [])) else ""
            cp_async = "✓" if any(p.get("cp_async") for p in r.get("ptx", [])) else "✗"
            max_regs = max((p.get("regs", 0) for p in r.get("ptx", [])), default=0)
            bw = r.get("achieved_bw_gbs", 0)
            tflops = r.get("achieved_tflops", 0)
            print(f"  {r['name']:<40s} {r['median_us']:8.1f} {r['theory_us']:8.2f} "
                  f"{r['gap_to_theory']:5.1f}x {bw:8.1f} {tflops:8.3f} "
                  f"{r['ai']:6.1f} {r['n_kernels']:4d} {tc:>3s} {cp_async:>4s} {max_regs:5d}")

    # Summary
    print(f"\n  {'─' * 115}")
    print(f"\n  SUMMARY:")
    print(f"  {'Category':<20s} {'Avg Gap':>10s} {'Best BW%':>10s} {'Best TC%':>10s} {'Avg Kernels':>12s}")
    print(f"  {'─' * 65}")
    for cat, items in categories.items():
        avg_gap = np.mean([r["gap_to_theory"] for r in items if r["gap_to_theory"] < float('inf')])
        best_bw = max((r.get("bw_efficiency", 0) for r in items), default=0)
        best_tc = max((r.get("compute_efficiency", 0) for r in items), default=0)
        avg_kern = np.mean([r["n_kernels"] for r in items])
        print(f"  {cat:<20s} {avg_gap:9.1f}x {best_bw:9.1%} {best_tc:9.1%} {avg_kern:11.1f}")

    # Codegen gaps
    any_cp_async = any(p.get("cp_async") for r in results for p in r.get("ptx", []))
    any_shfl = any(p.get("shfl") for r in results for p in r.get("ptx", []))
    any_prefetch = any(p.get("prefetch") for r in results for p in r.get("ptx", []))
    n_mma = sum(1 for r in results for p in r.get("ptx", []) if p.get("mma_sync"))
    n_total_kernels = sum(r["n_kernels"] for r in results)

    print(f"\n  CODEGEN GAP ANALYSIS:")
    print(f"    cp.async:    {'YES' if any_cp_async else 'MISSING ← no async memory pipelining'}")
    print(f"    shfl:        {'YES' if any_shfl else 'MISSING ← no warp shuffle (reduce/scan perf)'}")
    print(f"    prefetch:    {'YES' if any_prefetch else 'MISSING ← no software prefetch'}")
    print(f"    mma.sync:    {n_mma}/{n_total_kernels} kernels use tensor cores")

    # Peak efficiency
    peak_bw_pct = max((r.get("bw_efficiency", 0) for r in results), default=0)
    peak_tc_pct = max((r.get("compute_efficiency", 0) for r in results), default=0)
    print(f"\n  PEAK EFFICIENCY ACHIEVED:")
    print(f"    Best DRAM BW:      {peak_bw_pct:.1%} of {ORIN['dram_bw_bytes_s']/1e9:.1f} GB/s")
    print(f"    Best TC throughput: {peak_tc_pct:.1%} of {ORIN['fp16_tc_tflops']:.1f} TFLOPS")

    # Biggest win opportunities
    print(f"\n  TOP OPTIMIZATION TARGETS (largest µs gap to roofline theory):")
    ranked = sorted([r for r in results if r["gap_to_theory"] < float('inf')],
                    key=lambda r: r["median_us"] - r["theory_us"], reverse=True)
    for r in ranked[:10]:
        gap_us = r["median_us"] - r["theory_us"]
        print(f"    {r['name']:<40s}  {gap_us:8.1f} µs recoverable  "
              f"({r['median_us']:.1f} → {r['theory_us']:.2f} µs, {r['gap_to_theory']:.1f}x)")

    print()


def main():
    parser = argparse.ArgumentParser(description="Cross-workload kernel diagnostic")
    parser.add_argument("--workload", "-w", default=None,
                        help="Run specific workload (substring match) or 'all'")
    parser.add_argument("--all", action="store_true", help="Run all workloads")
    parser.add_argument("--beam", type=int, default=int(os.environ.get("BEAM", "0")), help="BEAM width")
    parser.add_argument("--iters", type=int, default=100, help="Timing iterations")
    parser.add_argument("--dump-ptx", action="store_true", help="Dump PTX to files")
    parser.add_argument("--json", default=None, help="Save results to JSON")
    parser.add_argument("--category", "-c", default=None,
                        help="Run only a category: gemm, conv2d, reduce, elementwise, attention, layernorm, fused_gemm")
    args = parser.parse_args()

    # Default: run a representative subset
    default_workloads = [
        "gemm_512x512x512",
        "gemm_2048x2048x2048",
        "gemm_1x4096x4096",       # LLM decode
        "gemm_bias_gelu_2048x2048x2048",
        "conv2d_1x64x56x56_k3_c64",
        "conv2d_1x128x256x80x80_k3_c256",
        "softmax_attn_softmax_8x512",
        "layernorm_1x512x4096",
        "gelu_1024K",
        "gelu_16384K",
        "attention_1x8x512x64",
    ]

    os.environ["BEAM"] = str(args.beam)
    print(f"\n  Building workloads (BEAM={args.beam})...")
    all_workloads = make_workloads(args)

    if args.all:
        selected = list(all_workloads.keys())
    elif args.category:
        selected = [k for k, v in all_workloads.items() if v["category"] == args.category]
    elif args.workload:
        selected = [k for k in all_workloads if args.workload in k]
    else:
        selected = [k for k in default_workloads if k in all_workloads]

    if not selected:
        print(f"  No workloads matched. Available: {list(all_workloads.keys())}")
        return

    print(f"  Running {len(selected)} workloads...\n")

    results = []
    for i, name in enumerate(selected):
        wl = all_workloads[name]
        print(f"  [{i+1}/{len(selected)}] {name} (category={wl['category']})...", end="", flush=True)
        try:
            r = benchmark_one(name, wl, args.beam, n_iters=args.iters, dump_ptx=args.dump_ptx)
            results.append(r)
            print(f" {r['median_us']:.1f} µs ({r['gap_to_theory']:.1f}x theory), "
                  f"{r['n_kernels']} kernels")
        except Exception as e:
            print(f" FAILED: {e}")
            results.append({"name": name, "error": str(e), "category": wl["category"]})

    # Print analysis
    good_results = [r for r in results if "error" not in r]
    if good_results:
        print_results(good_results)

    # Save JSON
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Results saved to {args.json}")


if __name__ == "__main__":
    main()
