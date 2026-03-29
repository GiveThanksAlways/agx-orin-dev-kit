"""
run_benchmarks.py — Master runner for Phase 0 hardware model
==============================================================
Runs all microbenchmark suites, populates orin_hw_model.toml.

Usage:
    cd examples/tinygrad && nix develop
    cd phase0-hw-model
    python3 run_benchmarks.py [--suite memory|compute|smem|orin|all]
    python3 run_benchmarks.py --populate  # just regenerate TOML from existing results
"""
import argparse, json, os, sys, time, subprocess, tomllib
from pathlib import Path

HERE = Path(__file__).parent
RESULTS_DIR = HERE / 'results'
TOML_PATH = HERE / 'orin_hw_model.toml'


def _compute_spill_cliff(reg_data):
    """Derive spill cliff from ns_per_op data: find where ns_per_op jumps >40%."""
    # If microbench detected it, use that. Otherwise derive from the data.
    cliff = reg_data.get('spill_cliff', 0)
    if cliff and cliff > 32:
        return cliff
    # Walk the data: ignore 'spill_cliff' key, only look at numeric keys
    prev_ns = None
    for key in sorted((k for k in reg_data if isinstance(k, int) or (isinstance(k, str) and k.isdigit())),
                      key=lambda x: int(x)):
        entry = reg_data[key]
        if isinstance(entry, dict):
            ns = entry.get('ns_per_op', 0)
            if prev_ns and ns > prev_ns * 1.4 and int(key) > 32:
                return int(key)
            prev_ns = ns
    return cliff or 96  # fallback to 96 based on our measured data


def check_thermal_stability():
    """Check GPU clocks are stable before benchmarking."""
    print("Checking thermal stability...")
    try:
        # Try tegrastats for clock info
        result = subprocess.run(['tegrastats', '--interval', '1000'],
                              capture_output=True, text=True, timeout=3)
        if result.stdout:
            print(f"  tegrastats: {result.stdout.strip()[:200]}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check nvidia-smi for temp and clocks
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=temperature.gpu,clocks.gr,clocks.mem,power.draw',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5)
        if result.stdout:
            parts = result.stdout.strip().split(',')
            print(f"  GPU temp: {parts[0].strip()}")
            print(f"  GPU clock: {parts[1].strip()}")
            print(f"  Mem clock: {parts[2].strip()}")
            if len(parts) > 3:
                print(f"  Power: {parts[3].strip()}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  nvidia-smi not available for thermal check")

    print()


def run_suite(name):
    """Import and run a benchmark suite, return results."""
    if name == 'memory':
        from bench_memory import run_all
    elif name == 'compute':
        from bench_compute import run_all
    elif name == 'smem':
        from bench_smem_regs import run_all
    elif name == 'orin':
        from bench_orin import run_all
    else:
        raise ValueError(f"Unknown suite: {name}")
    return run_all()


def load_results():
    """Load all existing results from JSON files."""
    data = {}
    for name in ['memory', 'compute', 'smem_regs', 'orin']:
        path = RESULTS_DIR / f'{name}.json'
        if path.exists():
            with open(path) as f:
                data[name] = json.load(f)
    return data


def populate_toml(data):
    """Generate orin_hw_model.toml from benchmark results."""
    mem = data.get('memory', {})
    comp = data.get('compute', {})
    smem = data.get('smem_regs', {})
    orin = data.get('orin', {})

    attrs = smem.get('device_attrs', {})
    seq_bw = mem.get('sequential_bw', {})
    strided = mem.get('strided_bw', {})
    latency = mem.get('latency', {})
    l2_info = mem.get('l2_line_size', {})
    cache_curve = mem.get('cache_residency', [])
    mlp_data = mem.get('mlp', {})
    smem_bw = smem.get('shared_memory', {})
    reg_data = smem.get('register_spill', {})
    occ_data = smem.get('occupancy', {})
    lat_data = smem.get('instruction_latency', {})
    alu_data = comp.get('alu_peak', {})
    tc_data = comp.get('tensor_core', {})
    launch_data = orin.get('launch_overhead', {})
    stream_data = orin.get('multi_stream', {})

    # Derive L2 bandwidth from cache residency curve (largest in-L2 measurement)
    l2_bw = 0.0
    dram_bw_from_curve = 0.0
    for entry in cache_curve:
        size, bw = entry
        if size <= 4 * 1024 * 1024:  # ≤ L2 size
            l2_bw = max(l2_bw, bw)
        if size >= 64 * 1024 * 1024:
            dram_bw_from_curve = max(dram_bw_from_curve, bw)

    # Find L2 hit/miss latency from pointer-chase data
    l2_hit_ns = 0.0
    dram_miss_ns = 0.0
    for size_kb_str, ns in latency.items():
        size_kb = int(size_kb_str)
        if 64 <= size_kb <= 512:  # Should be L2 resident
            if l2_hit_ns == 0 or ns < l2_hit_ns:
                l2_hit_ns = ns
        if size_kb >= 16384:  # Way beyond L2
            if dram_miss_ns == 0 or ns > dram_miss_ns:
                dram_miss_ns = ns

    gpu_clock_mhz = lat_data.get('gpu_clock_mhz', attrs.get('clock_rate_khz', 0) // 1000)
    gpu_freq_ghz = gpu_clock_mhz / 1000 if gpu_clock_mhz else 0

    l2_hit_cycles = l2_hit_ns * gpu_freq_ghz if gpu_freq_ghz else 0
    dram_miss_cycles = dram_miss_ns * gpu_freq_ghz if gpu_freq_ghz else 0

    # L1 size heuristic from latency curve: find where latency jumps from L1 to L2
    l1_size_kb = 0
    prev_ns = None
    for size_kb_str in sorted(latency.keys(), key=lambda x: int(x)):
        size_kb = int(size_kb_str)
        ns = latency[size_kb_str]
        if prev_ns is not None and ns > prev_ns * 1.5 and l1_size_kb == 0:
            l1_size_kb = int(size_kb_str)
        prev_ns = ns

    # Build TOML content
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S %Z')

    # Derive sustained DRAM bandwidth from large working set entries in cache residency curve
    sustained_read_gbps = 0.0
    for entry in cache_curve:
        size, bw = entry
        if size >= 64 * 1024 * 1024:  # >= 64MB = definitely DRAM
            sustained_read_gbps = max(sustained_read_gbps, bw)
    if sustained_read_gbps == 0.0:
        sustained_read_gbps = seq_bw.get('sequential_read_gbps', 0.0)

    # Theoretical peak: LPDDR5 256-bit @ 3200 MT/s = 204.8 GB/s bidirectional
    theoretical_peak_gbps = 204.8

    lines = [
        '# ==============================================================================',
        '# Orin AGX 64GB Hardware Performance Model',
        '# ==============================================================================',
        f'# Generated by: run_benchmarks.py',
        f'# Date: {timestamp}',
        '# ==============================================================================',
        '',
        '[device]',
        'name = "Orin AGX 64GB"',
        'compute_capability = "8.7"',
        f'sm_count = {attrs.get("multiprocessor_count", 16)}',
        'driver_version = "540.4.0"',
        'cuda_version = "12.6"',
        'jetpack_version = "6.2"',
        'l4t_version = "R36.4.4"',
        '',
        '# ==============================================================================',
        '# DRAM (Unified LPDDR5)',
        '# ==============================================================================',
        '[dram]',
        f'capacity_bytes = {64 * 1024 * 1024 * 1024}  # 64 GB',
        f'sequential_read_gbps = {seq_bw.get("sequential_read_gbps", 0.0)}  # single-kernel, often underloaded',
        f'sequential_write_gbps = {seq_bw.get("sequential_write_gbps", 0.0)}  # likely L2 write-combining',
        f'sustained_read_gbps = {round(sustained_read_gbps, 2)}  # from cache_residency curve at large working set',
        f'theoretical_peak_gbps = {theoretical_peak_gbps}  # 256-bit LPDDR5 @ 3200 MT/s',
        f'random_access_latency_ns = {dram_miss_ns}',
        '',
        '[dram.strided_read_gbps]',
    ]

    for stride_bytes, gbps in sorted(strided.items(), key=lambda x: int(x[0])):
        lines.append(f'"stride_{stride_bytes}B" = {gbps}')

    lines += [
        '',
        '# ==============================================================================',
        '# L2 Cache',
        '# ==============================================================================',
        '[l2_cache]',
        f'size_bytes = {attrs.get("l2_cache_size", 4194304)}',
        f'line_size_bytes = 128  # SM 8.7 standard; microbench detection is unreliable',
        f'hit_latency_cycles = {round(l2_hit_cycles, 1)}',
        f'miss_latency_cycles = {round(dram_miss_cycles, 1)}',
        f'hit_latency_ns = {l2_hit_ns}',
        f'miss_latency_ns = {dram_miss_ns}',
        f'bandwidth_gbps = {l2_bw}',
        '',
        '# ==============================================================================',
        '# L1 / Texture Cache (per SM)',
        '# ==============================================================================',
        '[l1_cache]',
        f'size_bytes = {l1_size_kb * 1024 if l1_size_kb else 0}  # heuristic from latency curve',
    ]

    lines += [
        '',
        '# ==============================================================================',
        '# Shared Memory (per SM)',
        '# ==============================================================================',
        '[shared_memory]',
        f'max_size_bytes = {attrs.get("max_shared_memory_per_multiprocessor", 0)}',
        'bank_count = 32',
        'bank_width_bytes = 4',
        f'bandwidth_no_conflict_gbps = {smem_bw.get("no_conflict", 0.0)}',
        f'bandwidth_stride2_gbps = {smem_bw.get("stride_2", 0.0)}',
        f'bandwidth_stride4_gbps = {smem_bw.get("stride_4", 0.0)}',
        f'bandwidth_stride32_gbps = {smem_bw.get("stride_32", 0.0)}',
        f'bank_conflict_penalty_32way = {smem_bw.get("bank_conflict_penalty_32way", 0.0)}',
        '',
        '# ==============================================================================',
        '# Tensor Cores',
        '# ==============================================================================',
        '[tensor_cores]',
    ]

    if tc_data:
        for key, val in tc_data.items():
            lines.append(f'{key} = {val}')

    lines += [
        '',
        '# ==============================================================================',
        '# ALU Peak Throughput',
        '# ==============================================================================',
        '[alu]',
        f'fp32_fma_tflops = {alu_data.get("fp32_fma_tflops", 0.0)}',
        f'fp16_fma_tflops = {alu_data.get("fp16_fma_tflops", 0.0)}',
        f'int_add_gops = {alu_data.get("int_add_gops", 0.0)}',
        '',
        '# ==============================================================================',
        '# Warp Scheduler / Execution',
        '# ==============================================================================',
        '[warp_scheduler]',
        f'warp_size = {attrs.get("warp_size", 32)}',
        f'max_warps_per_sm = {attrs.get("max_threads_per_multiprocessor", 0) // 32}',
        f'max_threads_per_sm = {attrs.get("max_threads_per_multiprocessor", 0)}',
        f'max_threads_per_block = {attrs.get("max_threads_per_block", 0)}',
        f'max_blocks_per_sm = {attrs.get("max_blocks_per_multiprocessor", 0)}',
        '',
        '[warp_scheduler.latencies]',
        '# Measured via dependent-chain single-thread microbenchmarks',
        '# NOTE: shared_load is inflated by single-warp method; real latency ~20-30 cycles at full occupancy',
    ]

    for op, info in lat_data.items():
        if isinstance(info, dict) and 'cycles' in info:
            lines.append(f'{op}_cycles = {info["cycles"]}')
            lines.append(f'{op}_ns = {info["ns"]}')

    lines += [
        '',
        '# ==============================================================================',
        '# Register File',
        '# ==============================================================================',
        '[registers]',
        f'registers_per_sm = {attrs.get("max_registers_per_multiprocessor", 0)}',
        f'max_registers_per_block = {attrs.get("max_registers_per_block", 0)}',
        f'max_registers_per_thread = 255  # hardware limit',
        f'spill_cliff_registers = {_compute_spill_cliff(reg_data)}',
        '',
        '# ==============================================================================',
        '# Occupancy vs Performance',
        '# ==============================================================================',
        '[occupancy.bandwidth_by_block_size]',
    ]

    for tpb, gbps in sorted(occ_data.items(), key=lambda x: int(x[0])):
        lines.append(f'"tpb_{tpb}" = {gbps}')

    lines += [
        '',
        '# ==============================================================================',
        '# Memory Level Parallelism',
        '# ==============================================================================',
        '[mlp]',
    ]

    mlp_vals = mlp_data.get('mlp', {})
    for n, mlp_val in sorted(mlp_vals.items(), key=lambda x: int(x[0])):
        lines.append(f'chains_{n}_effective_mlp = {mlp_val}')

    lines += [
        '',
        '# ==============================================================================',
        '# Kernel Launch Overhead',
        '# ==============================================================================',
        '[launch]',
        f'cuda_api_null_kernel_us = {launch_data.get("cuda_api_null_kernel_us", 0.0)}',
        f'cuda_api_tiny_kernel_us = {launch_data.get("cuda_api_tiny_kernel_us", 0.0)}',
        f'wall_clock_launch_sync_us = {launch_data.get("wall_clock_launch_sync_us", 0.0)}',
        '',
        '# ==============================================================================',
        '# Multi-Stream Interference',
        '# ==============================================================================',
        '[multi_stream]',
        f'solo_gbps = {stream_data.get("solo_gbps", 0.0)}',
        f'dual_aggregate_gbps = {stream_data.get("dual_aggregate_gbps", 0.0)}',
        f'dual_per_stream_gbps = {stream_data.get("dual_per_stream_gbps", 0.0)}',
        f'interference_factor = {stream_data.get("interference_factor", 0.0)}',
    ]

    # IO coherence data from managed-memory CPU+GPU contention benchmark
    contention_data = orin.get('cpu_gpu_contention', {})
    if contention_data:
        lines += [
            '',
            '# ==============================================================================',
            '# IO Coherence (CPU+GPU Managed Memory Contention)',
            '# ==============================================================================',
            '# Measures GPU bandwidth degradation when CPU concurrently accesses',
            '# managed (unified) memory. Critical for Orin unified memory architecture.',
            '# coherence_penalty = managed_gpu_only / managed_gpu_with_cpu  (>1 = slower)',
            '[io_coherence]',
        ]
        for label, vals in sorted(contention_data.items()):
            if isinstance(vals, dict) and 'coherence_penalty' in vals:
                lines.append(f'# {label}: device={vals.get("gpu_only_device_gbps", 0)} GB/s, '
                             f'mapped={vals.get("gpu_only_mapped_gbps", 0)} GB/s, '
                             f'contention={vals.get("gpu_with_cpu_gbps", 0)} GB/s')
                lines.append(f'{label}_coherence_penalty = {vals["coherence_penalty"]}')
                lines.append(f'{label}_mapped_vs_device = {vals.get("mapped_vs_device_ratio", 1.0)}')

    lines += [
        '',
        '# ==============================================================================',
        '# Cache Residency Curve',
        '# ==============================================================================',
        '[cache_residency]',
        '# [working_set_bytes, effective_bandwidth_gbps]',
        f'curve = {json.dumps(cache_curve)}',
        '',
        '# ==============================================================================',
        '# Memory Latency Curve (pointer chase)',
        '# ==============================================================================',
        '[latency_curve]',
        '# working_set_kb -> latency_ns',
    ]

    for size_kb_str, ns in sorted(latency.items(), key=lambda x: int(x[0])):
        lines.append(f'"ws_{size_kb_str}KB" = {ns}')

    lines += [
        '',
        '# ==============================================================================',
        '# Thermal State During Benchmarks',
        '# ==============================================================================',
        '[thermal]',
        f'gpu_clock_mhz = {gpu_clock_mhz}',
        f'mem_clock_mhz = {attrs.get("memory_clock_rate_khz", 0) // 1000}',
    ]

    toml_content = '\n'.join(lines) + '\n'
    with open(TOML_PATH, 'w') as f:
        f.write(toml_content)
    print(f"\n{'='*60}")
    print(f"TOML written to {TOML_PATH}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Phase 0 Hardware Model Benchmarks')
    parser.add_argument('--suite', choices=['memory', 'compute', 'smem', 'orin', 'all'],
                       default='all', help='Which benchmark suite to run')
    parser.add_argument('--populate', action='store_true',
                       help='Just regenerate TOML from existing results')
    args = parser.parse_args()

    if args.populate:
        data = load_results()
        populate_toml(data)
        return

    RESULTS_DIR.mkdir(exist_ok=True)

    check_thermal_stability()

    suites = ['memory', 'compute', 'smem', 'orin'] if args.suite == 'all' else [args.suite]

    for suite in suites:
        print(f"\n{'='*60}")
        print(f"Running {suite} benchmark suite...")
        print(f"{'='*60}")
        try:
            run_suite(suite)
        except Exception as e:
            print(f"\nERROR in {suite}: {e}")
            import traceback
            traceback.print_exc()

    # Populate TOML from all results
    data = load_results()
    populate_toml(data)


if __name__ == '__main__':
    main()
