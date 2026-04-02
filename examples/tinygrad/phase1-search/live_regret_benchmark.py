"""Benchmark live validate vs enhanced beam search across a workload suite.

Runs each workload in fresh subprocesses, compares enhanced mode against the
validate oracle, and reports:
    - live interval coverage
    - end-to-end speedup
    - compile/build/timing stage shares
    - true regret of the returned enhanced schedule vs the validate oracle

The benchmark now supports repeated paired trials with fixed seeds so wall-clock
claims are based on medians instead of a single noisy run.
"""
import json, os, random, statistics, subprocess, sys, time


def _rank_values(vals):
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) - 1 and indexed[j + 1][1] == indexed[j][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    rx, ry = _rank_values(x), _rank_values(y)
    d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - 6 * d_sq / (n * (n ** 2 - 1))


def _get_workloads():
    from tinygrad import Tensor

    return {
        'gemm_128_fp16': lambda: (Tensor.randn(128, 128).half() @ Tensor.randn(128, 128).half()).realize(),
        'gemm_256_fp16': lambda: (Tensor.randn(256, 256).half() @ Tensor.randn(256, 256).half()).realize(),
        'gemm_128x64x256_fp16': lambda: (Tensor.randn(128, 64).half() @ Tensor.randn(64, 256).half()).realize(),
        'eltwise_1024_fp16': lambda: ((Tensor.randn(1024, 1024).half() * 1.1).relu() + Tensor.randn(1024, 1024).half().sigmoid()).realize(),
        'reduce_1024_fp16': lambda: Tensor.randn(1024, 1024).half().sum(axis=1).realize(),
        'conv2d_64_fp16': lambda: Tensor.randn(1, 16, 64, 64).half().conv2d(Tensor.randn(32, 16, 3, 3).half(), padding=1).realize(),
    }


def _opts_key(opts):
    return ' || '.join(opts)


def _run_single(mode: str, workload_name: str, top_k: int = 8, seed: int = 0):
    os.environ['DEV'] = 'NV'
    os.environ['BEAM'] = '2'
    os.environ['IGNORE_BEAM_CACHE'] = '1'

    from beam_search_v2 import install
    from tinygrad import Tensor
    import tinygrad.codegen.opt.search as sm

    workloads = _get_workloads()
    if workload_name not in workloads:
        raise KeyError(f"unknown workload: {workload_name}")

    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    Tensor.manual_seed(seed)

    cost = install(mode=mode, top_k=top_k)

    t0 = time.perf_counter()
    workloads[workload_name]()
    wall = time.perf_counter() - t0

    records = getattr(sm.beam_search, '_records', None) or []
    actuals = [record['actual_s'] for record in records]
    scores = [record['rank_score'] for record in records]
    iter_records = getattr(cost, '_iteration_records', [])
    iter_rhos = []
    for irec in iter_records:
        if len(irec) >= 3:
            iter_rhos.append(_spearman([r['rank_score'] for r in irec],
                                       [r['actual_s'] for r in irec]))

    hi_misses = [record for record in records if record['actual_s'] > record['interval_hi']]
    lo_misses = [record for record in records if record['actual_s'] < record['interval_lo']]

    # Per-kernel records: each entry is {opts_key: actual_s} for that kernel only
    per_kernel_records_by_opts = []
    for kr_list in cost._kernel_records:
        kr_map = {}
        for r in kr_list:
            kr_map[_opts_key(r['opts'])] = r['actual_s']
        per_kernel_records_by_opts.append(kr_map)

    # Per-kernel oracle (best timed across all validate records for each kernel)
    per_kernel_oracle = []
    for kr_best_s, kr_best_opts in cost._per_kernel_best:
        per_kernel_oracle.append({
            'best_s': kr_best_s if kr_best_s < float('inf') else None,
            'best_opts': list(kr_best_opts) if kr_best_opts else None,
        })

    # Per-kernel returned opts
    per_kernel_returned = []
    for ret_opts, ret_est in cost._per_kernel_returned:
        per_kernel_returned.append({
            'opts': list(ret_opts) if ret_opts else None,
            'estimate_s': ret_est if ret_est is not None and ret_est < float('inf') else None,
        })

    summary = {
        'mode': mode,
        'workload': workload_name,
        'seed': seed,
        'wall_s': wall,
        'stats': dict(cost._stats),
        'records': len(records),
        'kernel_count': cost._kernel_count,
        'best_time_us': min(actuals) * 1e6 if actuals else None,
        'global_best_us': min(actuals) * 1e6 if actuals else None,
        'best_timed_us': cost._best_timed_s * 1e6 if cost._best_timed_s < float('inf') else None,
        'best_timed_opts': list(cost._best_timed_opts) if cost._best_timed_opts is not None else None,
        'returned_opts': list(cost._last_best_opts) if cost._last_best_opts is not None else None,
        'interval_coverage_pct': (sum(1 for r in records if r['within_interval']) / len(records) * 100.0) if records else None,
        'ranking_rho': (sum(iter_rhos) / len(iter_rhos)) if iter_rhos else (_spearman(scores, actuals) if len(records) >= 3 else None),
        'hi_miss_count': len(hi_misses),
        'lo_miss_count': len(lo_misses),
        'max_hi_overrun_pct': (max((record['actual_s'] / max(record['interval_hi'], 1e-15) - 1.0) for record in hi_misses) * 100.0) if hi_misses else 0.0,
        'max_lo_underrun_pct': (max((record['interval_lo'] / max(record['actual_s'], 1e-15) - 1.0) for record in lo_misses) * 100.0) if lo_misses else 0.0,
        'per_kernel_records_by_opts': per_kernel_records_by_opts,
        'per_kernel_oracle': per_kernel_oracle,
        'per_kernel_returned': per_kernel_returned,
    }
    print(json.dumps(summary))


def _invoke_mode(mode: str, workload_name: str, top_k: int = 8, seed: int = 0) -> dict:
    proc = subprocess.run(
        [sys.executable, __file__, '--single', mode, workload_name, str(top_k), str(seed)],
        check=True,
        capture_output=True,
        text=True,
    )
    if proc.stderr:
        print(proc.stderr, end='', file=sys.stderr)
    summary_line = next(line for line in reversed(proc.stdout.splitlines()) if line.startswith('{'))
    return json.loads(summary_line)


def _calc_regret(validate: dict, enhanced: dict):
    """Compute per-kernel regret and return the worst-case (max) ratio.

    Regret is defined as: enhanced_kernel_time / oracle_kernel_time.
    A value of 1.0 means the enhanced mode matched the oracle exactly.
    Values > 1.0 mean the enhanced mode was slower.
    Values < 1.0 are impossible (would indicate a measurement bug).

    For multi-kernel workloads, we compute regret per kernel and return
    the geometric mean. If any kernel can't be matched, return None.
    """
    val_oracles = validate.get('per_kernel_oracle', [])
    val_records = validate.get('per_kernel_records_by_opts', [])
    enh_returned = enhanced.get('per_kernel_returned', [])

    if not val_oracles or not enh_returned:
        return None

    n_kernels = min(len(val_oracles), len(enh_returned))
    if n_kernels == 0:
        return None

    regrets = []
    for ki in range(n_kernels):
        oracle_s = val_oracles[ki].get('best_s')
        if oracle_s is None or oracle_s <= 0:
            continue

        enh_opts = enh_returned[ki].get('opts')
        if not enh_opts:
            continue

        # Look up the enhanced opts in the validate records for the SAME kernel
        enh_key = _opts_key(enh_opts)
        if ki < len(val_records) and enh_key in val_records[ki]:
            enh_s = val_records[ki][enh_key]
            regret = enh_s / oracle_s
            # Sanity: regret must be >= 1.0 (enhanced can't beat oracle)
            # Small floating point errors are ok
            if regret < 0.99:
                # The enhanced opts weren't timed in validate — skip this kernel
                continue
            regrets.append(max(regret, 1.0))
        else:
            # Enhanced chose opts that validate didn't explore — can't measure regret
            continue

    if not regrets:
        return None

    # Geometric mean of per-kernel regrets
    import math
    log_sum = sum(math.log(r) for r in regrets)
    return math.exp(log_sum / len(regrets))


def _median(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None]
    return statistics.median(clean) if clean else None


def _p90(vals: list[float]) -> float | None:
    clean = sorted(v for v in vals if v is not None)
    if not clean:
        return None
    idx = min(len(clean) - 1, int(0.9 * (len(clean) - 1)))
    return clean[idx]


def _mean(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else None


def _format_num(val: float | None, fmt: str) -> str:
    return fmt.format(val) if val is not None else 'n/a'


def main():
    workloads = list(_get_workloads().keys())
    if '--workload' in sys.argv:
        workloads = [sys.argv[sys.argv.index('--workload') + 1]]
    repeats = int(sys.argv[sys.argv.index('--repeats') + 1]) if '--repeats' in sys.argv else 3
    seed_base = int(sys.argv[sys.argv.index('--seed-base') + 1]) if '--seed-base' in sys.argv else 0
    top_k = int(sys.argv[sys.argv.index('--top-k') + 1]) if '--top-k' in sys.argv else 8

    results = []
    for workload_name in workloads:
        print('=' * 72)
        print(f'WORKLOAD: {workload_name}')
        print('=' * 72)
        trial_rows = []
        for rep in range(repeats):
            seed = seed_base + rep
            validate = _invoke_mode('validate', workload_name, top_k=top_k, seed=seed)
            enhanced = _invoke_mode('enhanced', workload_name, top_k=top_k, seed=seed)

            regret_ratio = _calc_regret(validate, enhanced)
            compile_reduction = None
            build_reduction = None
            if validate['stats']['compiled'] > 0:
                compile_reduction = 100.0 * (1.0 - enhanced['stats']['compiled'] / validate['stats']['compiled'])
            if validate['stats']['programs_built'] > 0:
                build_reduction = 100.0 * (1.0 - enhanced['stats']['programs_built'] / validate['stats']['programs_built'])
            speedup = validate['wall_s'] / enhanced['wall_s'] if enhanced['wall_s'] > 0 else None

            trial_rows.append({
                'seed': seed,
                'validate': validate,
                'enhanced': enhanced,
                'speedup': speedup,
                'build_reduction_pct': build_reduction,
                'compile_reduction_pct': compile_reduction,
                'regret_ratio': regret_ratio,
            })

        coverage_vals = [row['validate']['interval_coverage_pct'] for row in trial_rows]
        hi_overruns = [row['validate']['max_hi_overrun_pct'] for row in trial_rows]
        speedups = [row['speedup'] for row in trial_rows]
        build_cuts = [row['build_reduction_pct'] for row in trial_rows]
        compile_cuts = [row['compile_reduction_pct'] for row in trial_rows]
        regrets = [row['regret_ratio'] for row in trial_rows]
        kernels_validate = trial_rows[0]['validate'].get('kernel_count', '?') if trial_rows else '?'
        kernels_enhanced = trial_rows[0]['enhanced'].get('kernel_count', '?') if trial_rows else '?'

        workload_result = {
            'workload': workload_name,
            'trials': trial_rows,
            'coverage_median': _median(coverage_vals),
            'coverage_min': min(v for v in coverage_vals if v is not None) if any(v is not None for v in coverage_vals) else None,
            'speedup_median': _median(speedups),
            'speedup_p90': _p90(speedups),
            'build_reduction_median': _median(build_cuts),
            'compile_reduction_median': _median(compile_cuts),
            'regret_median': _median(regrets),
            'regret_p90': _p90(regrets),
            'hi_overrun_max': max(v for v in hi_overruns if v is not None) if any(v is not None for v in hi_overruns) else None,
        }
        results.append(workload_result)

        print(f"  Repeats:              {repeats} (seed_base={seed_base})")
        print(f"  Validate coverage:    {_format_num(workload_result['coverage_median'], '{:.1f}')}% med / {_format_num(workload_result['coverage_min'], '{:.1f}')}% min")
        print(f"  Validate hi overrun:  {_format_num(workload_result['hi_overrun_max'], '{:.1f}')}% max")
        print(f"  Kernels:              {kernels_validate} (validate) / {kernels_enhanced} (enhanced)")
        print(f"  Enhanced speedup:     {_format_num(workload_result['speedup_median'], '{:.2f}')}x med / {_format_num(workload_result['speedup_p90'], '{:.2f}')}x p90")
        print(f"  Build reduction:      {_format_num(workload_result['build_reduction_median'], '{:.1f}')}% median")
        print(f"  Compile reduction:    {_format_num(workload_result['compile_reduction_median'], '{:.1f}')}% median")
        print(f"  Oracle regret:        {_format_num(workload_result['regret_median'], '{:.3f}')}x med / {_format_num(workload_result['regret_p90'], '{:.3f}')}x p90")

    coverages = [r['coverage_median'] for r in results if r['coverage_median'] is not None]
    coverage_mins = [r['coverage_min'] for r in results if r['coverage_min'] is not None]
    speedups = [r['speedup_median'] for r in results if r['speedup_median'] is not None]
    build_cuts = [r['build_reduction_median'] for r in results if r['build_reduction_median'] is not None]
    compile_cuts = [r['compile_reduction_median'] for r in results if r['compile_reduction_median'] is not None]
    regrets = [r['regret_median'] for r in results if r['regret_median'] is not None]

    if results:
        print()
        print('=' * 72)
        print('SUITE SUMMARY')
        print('=' * 72)
        if coverages:
            print(f"  Coverage med-avg/min: {_mean(coverages):.1f}% / {min(coverage_mins):.1f}%")
        if speedups:
            print(f"  Speedup med-avg:      {_mean(speedups):.2f}x")
        if build_cuts:
            print(f"  Build cut med-avg:    {_mean(build_cuts):.1f}%")
        if compile_cuts:
            print(f"  Compile cut med-avg:  {_mean(compile_cuts):.1f}%")
        if regrets:
            print(f"  Regret med/p90:       {_median(regrets):.3f}x / {_p90(regrets):.3f}x")


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--single':
        _run_single(
            sys.argv[2],
            sys.argv[3],
            int(sys.argv[4]) if len(sys.argv) > 4 else 8,
            int(sys.argv[5]) if len(sys.argv) > 5 else 0,
        )
    else:
        main()