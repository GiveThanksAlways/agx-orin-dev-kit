"""Benchmark live validate vs enhanced beam search across a workload suite.

Runs each workload in fresh subprocesses, compares enhanced mode against the
validate oracle, and reports:
  - live interval coverage
  - end-to-end speedup
  - compile/build/timing stage shares
  - true regret of the returned enhanced schedule vs the validate oracle
"""
import json, os, subprocess, sys, time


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


def _run_single(mode: str, workload_name: str, top_k: int = 8):
    os.environ['DEV'] = 'NV'
    os.environ['BEAM'] = '2'
    os.environ['IGNORE_BEAM_CACHE'] = '1'

    from beam_search_v2 import install
    import tinygrad.codegen.opt.search as sm

    workloads = _get_workloads()
    if workload_name not in workloads:
        raise KeyError(f"unknown workload: {workload_name}")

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
    records_by_opts = {
        _opts_key(record['opts']): record['actual_s'] for record in records
    }
    oracle_record = min(records, key=lambda record: record['actual_s']) if records else None
    returned_actual_s = records_by_opts.get(_opts_key(list(cost._last_best_opts))) if cost._last_best_opts is not None else None

    summary = {
        'mode': mode,
        'workload': workload_name,
        'wall_s': wall,
        'stats': dict(cost._stats),
        'records': len(records),
        'best_time_us': min(actuals) * 1e6 if actuals else None,
        'global_best_us': min(actuals) * 1e6 if actuals else None,
        'best_timed_us': cost._best_timed_s * 1e6 if cost._best_timed_s < float('inf') else None,
        'best_timed_opts': list(cost._best_timed_opts) if cost._best_timed_opts is not None else None,
        'returned_opts': list(cost._last_best_opts) if cost._last_best_opts is not None else None,
        'returned_actual_us': returned_actual_s * 1e6 if returned_actual_s is not None else None,
        'returned_estimate_us': cost._last_best_estimate_s * 1e6 if cost._last_best_estimate_s is not None and cost._last_best_estimate_s < float('inf') else None,
        'oracle_best_opts': list(oracle_record['opts']) if oracle_record is not None else None,
        'interval_coverage_pct': (sum(1 for r in records if r['within_interval']) / len(records) * 100.0) if records else None,
        'ranking_rho': (sum(iter_rhos) / len(iter_rhos)) if iter_rhos else (_spearman(scores, actuals) if len(records) >= 3 else None),
        'hi_miss_count': len(hi_misses),
        'lo_miss_count': len(lo_misses),
        'max_hi_overrun_pct': (max((record['actual_s'] / max(record['interval_hi'], 1e-15) - 1.0) for record in hi_misses) * 100.0) if hi_misses else 0.0,
        'max_lo_underrun_pct': (max((record['interval_lo'] / max(record['actual_s'], 1e-15) - 1.0) for record in lo_misses) * 100.0) if lo_misses else 0.0,
        'records_by_opts': records_by_opts,
    }
    print(json.dumps(summary))


def _invoke_mode(mode: str, workload_name: str, top_k: int = 8) -> dict:
    proc = subprocess.run(
        [sys.executable, __file__, '--single', mode, workload_name, str(top_k)],
        check=True,
        capture_output=True,
        text=True,
    )
    if proc.stderr:
        print(proc.stderr, end='', file=sys.stderr)
    summary_line = next(line for line in reversed(proc.stdout.splitlines()) if line.startswith('{'))
    return json.loads(summary_line)


def _calc_regret(validate: dict, enhanced: dict):
    oracle_us = validate.get('returned_actual_us')
    if oracle_us is None or not validate.get('records_by_opts'):
        return None

    for key in ('returned_opts', 'best_timed_opts'):
        opts = enhanced.get(key)
        if not opts:
            continue
        match = validate['records_by_opts'].get(_opts_key(opts))
        if match is not None:
            return match * 1e6 / oracle_us
    return None


def main():
    workloads = list(_get_workloads().keys())
    if '--workload' in sys.argv:
        workloads = [sys.argv[sys.argv.index('--workload') + 1]]

    results = []
    for workload_name in workloads:
        print('=' * 72)
        print(f'WORKLOAD: {workload_name}')
        print('=' * 72)
        validate = _invoke_mode('validate', workload_name)
        enhanced = _invoke_mode('enhanced', workload_name)

        regret_ratio = _calc_regret(validate, enhanced)
        compile_reduction = None
        build_reduction = None
        if validate['stats']['compiled'] > 0:
            compile_reduction = 100.0 * (1.0 - enhanced['stats']['compiled'] / validate['stats']['compiled'])
        if validate['stats']['programs_built'] > 0:
            build_reduction = 100.0 * (1.0 - enhanced['stats']['programs_built'] / validate['stats']['programs_built'])
        speedup = validate['wall_s'] / enhanced['wall_s'] if enhanced['wall_s'] > 0 else None

        results.append({
            'workload': workload_name,
            'validate': validate,
            'enhanced': enhanced,
            'speedup': speedup,
            'build_reduction_pct': build_reduction,
            'compile_reduction_pct': compile_reduction,
            'regret_ratio': regret_ratio,
        })

        print(f"  Validate coverage:    {validate['interval_coverage_pct']:.1f}%" if validate['interval_coverage_pct'] is not None else '  Validate coverage:    n/a')
        print(f"  Validate hi misses:   {validate['hi_miss_count']} (max overrun {validate['max_hi_overrun_pct']:.1f}%)")
        print(f"  Enhanced speedup:     {speedup:.2f}x" if speedup is not None else '  Enhanced speedup:     n/a')
        print(f"  Build reduction:      {build_reduction:.1f}%" if build_reduction is not None else '  Build reduction:      n/a')
        print(f"  Compile reduction:    {compile_reduction:.1f}%" if compile_reduction is not None else '  Compile reduction:    n/a')
        print(f"  Oracle regret:        {regret_ratio:.3f}x" if regret_ratio is not None else '  Oracle regret:        n/a')

    coverages = [r['validate']['interval_coverage_pct'] for r in results if r['validate']['interval_coverage_pct'] is not None]
    speedups = [r['speedup'] for r in results if r['speedup'] is not None]
    build_cuts = [r['build_reduction_pct'] for r in results if r['build_reduction_pct'] is not None]
    compile_cuts = [r['compile_reduction_pct'] for r in results if r['compile_reduction_pct'] is not None]
    regrets = [r['regret_ratio'] for r in results if r['regret_ratio'] is not None]

    if results:
        print()
        print('=' * 72)
        print('SUITE SUMMARY')
        print('=' * 72)
        if coverages:
            print(f"  Coverage avg/min:     {sum(coverages)/len(coverages):.1f}% / {min(coverages):.1f}%")
        if speedups:
            print(f"  Speedup avg:          {sum(speedups)/len(speedups):.2f}x")
        if build_cuts:
            print(f"  Build cut avg:        {sum(build_cuts)/len(build_cuts):.1f}%")
        if compile_cuts:
            print(f"  Compile cut avg:      {sum(compile_cuts)/len(compile_cuts):.1f}%")
        if regrets:
            sorted_regrets = sorted(regrets)
            print(f"  Regret median/p90:    {sorted_regrets[len(sorted_regrets)//2]:.3f}x / {sorted_regrets[min(len(sorted_regrets)-1, int(0.9*(len(sorted_regrets)-1)))]:.3f}x")


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--single':
        _run_single(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    else:
        main()