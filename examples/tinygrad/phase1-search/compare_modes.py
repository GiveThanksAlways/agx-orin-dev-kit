"""Compare enhanced mode vs validate mode using isolated subprocesses.

Running both modes in one interpreter reuses tinygrad caches and invalidates the
comparison. This script launches each mode in a fresh Python process.
"""
import json, os, subprocess, sys, time


def _rank_values(vals):
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) - 1 and indexed[j+1][1] == indexed[j][1]:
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


def _run_single(mode: str, top_k: int = 8):
    os.environ['DEV'] = 'NV'
    os.environ['BEAM'] = '2'
    os.environ['IGNORE_BEAM_CACHE'] = '1'

    from beam_search_v2 import install
    import tinygrad.codegen.opt.search as sm
    from tinygrad import Tensor

    cost = install(mode=mode, top_k=top_k)

    t0 = time.perf_counter()
    a = Tensor.randn(128, 128).half()
    b = Tensor.randn(128, 128).half()
    (a @ b).realize()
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

    summary = {
        'mode': mode,
        'wall_s': wall,
        'stats': dict(cost._stats),
        'records': len(records),
        'best_time_us': min(actuals) * 1e6 if actuals else None,
        'worst_time_us': max(actuals) * 1e6 if actuals else None,
        'interval_coverage_pct': (sum(1 for r in records if r['within_interval']) / len(records) * 100.0) if records else None,
        'ranking_rho': (sum(iter_rhos) / len(iter_rhos)) if iter_rhos else (_spearman(scores, actuals) if len(records) >= 3 else None),
    }
    print(json.dumps(summary))


def _invoke_mode(mode: str, top_k: int = 8) -> dict:
    proc = subprocess.run([sys.executable, __file__, '--single', mode, str(top_k)],
                          check=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end='')
    if proc.stderr:
        print(proc.stderr, end='', file=sys.stderr)
    summary_line = next(line for line in reversed(proc.stdout.splitlines()) if line.startswith('{'))
    return json.loads(summary_line)


def main():
    print("=" * 60)
    print("TEST 1: VALIDATE MODE (fresh process)")
    print("=" * 60)
    validate = _invoke_mode('validate')

    print()
    print("=" * 60)
    print("TEST 2: ENHANCED MODE (fresh process)")
    print("=" * 60)
    enhanced = _invoke_mode('enhanced')

    print()
    print("=" * 60)
    print("SUMMARY COMPARISON")
    print("=" * 60)
    print(f"  Validate wall time:   {validate['wall_s']:.2f}s  ({validate['stats']['timed']} GPU timings)")
    print(f"  Enhanced wall time:   {enhanced['wall_s']:.2f}s  ({enhanced['stats']['timed']} GPU timings)")
    if enhanced['wall_s'] > 0:
        print(f"  Speedup:              {validate['wall_s'] / enhanced['wall_s']:.2f}x")
    print(f"  Validate coverage:    {validate['interval_coverage_pct']:.1f}%" if validate['interval_coverage_pct'] is not None else "  Validate coverage:    n/a")
    print(f"  Validate rank rho:    {validate['ranking_rho']:.3f}" if validate['ranking_rho'] is not None else "  Validate rank rho:    n/a")
    print(f"  Enhanced avoided:     {enhanced['stats']['pruned'] + enhanced['stats']['predicted']} candidates")
    if validate['best_time_us'] is not None:
        print(f"  Validate best kernel: {validate['best_time_us']:.1f} us")
    if enhanced['best_time_us'] is not None:
        print(f"  Enhanced best kernel: {enhanced['best_time_us']:.1f} us")


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == '--single':
        _run_single(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    else:
        main()
