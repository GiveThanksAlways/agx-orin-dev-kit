"""
ecm_validate.py — Validate ECM cost model against real beam search data
=========================================================================
Reads beam search JSON logs (from beam_instrument.py) and compares:
  - ECM predicted time vs actual measured time
  - Correlation, MAPE, ranking accuracy (Spearman rho)

This is the bridge between Phase 0A (hw model + ECM) and Phase 0B (beam search).
The output tells us how well the ECM model ranks candidates — if it can rank
correctly, it can replace actual timing as the beam search cost function.

Usage:
    python3 ecm_validate.py                   # analyze all logs in results/beam_logs/
    python3 ecm_validate.py results/beam_logs/beam_*.json  # specific logs
"""
import sys, os, json, math, glob
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from ecm_cost_model import ECMCostModel, OrinHWModel


def ecm_predict_from_candidate(model: ECMCostModel, c: dict) -> dict:
    """Predict time for a beam search candidate using ECM model.

    The candidate dict has: compute_ops, memory_bytes, load_store_bytes,
    n_uops, global_size, local_size.
    """
    hw = model.hw

    flops = c['compute_ops']
    # load_store_bytes = total loads+stores (may double-count shared buffers)
    # memory_bytes = unique bytes (after dedup)
    bytes_total = c['load_store_bytes']
    bytes_unique = c['memory_bytes']

    # Estimate read vs write split: most kernels read more than write
    # Approximation: writes = bytes_unique / (n_inputs + 1), reads = rest
    bytes_read = int(bytes_total * 0.75)
    bytes_written = bytes_total - bytes_read

    # Thread configuration from global/local sizes
    gs = c.get('global_size', [1, 1, 1])
    ls = c.get('local_size', None) or [1, 1, 1]
    threads_per_block = ls[0] * ls[1] * ls[2]
    grid_blocks = max(1, (gs[0] * gs[1] * gs[2]) // max(threads_per_block, 1))

    # Detect TC usage from opts
    opts_str = ' '.join(c.get('opts', []))
    use_tc = 'TC' in opts_str

    # Detect dtype from opts or default to fp16
    dtype = 'fp16'

    # Working set = unique bytes (best estimate)
    working_set = bytes_unique

    return model.predict_kernel(
        flops=flops,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        working_set_bytes=working_set,
        threads_per_block=max(threads_per_block, 1),
        regs_per_thread=32,  # default estimate
        smem_per_block=0,  # unknown from beam data
        grid_blocks=grid_blocks,
        dtype=dtype,
        use_tensor_cores=use_tc,
    )


def analyze_log(log_path: str, model: ECMCostModel) -> dict:
    """Analyze one beam search log: predicted vs actual times."""
    with open(log_path) as f:
        data = json.load(f)

    candidates = data.get('candidates', [])
    if not candidates:
        return None

    pairs = []
    for c in candidates:
        actual_s = c['actual_time_s']
        if actual_s <= 0 or math.isinf(actual_s):
            continue

        pred = ecm_predict_from_candidate(model, c)
        pred_s = pred['time_s']

        pairs.append({
            'actual_s': actual_s,
            'predicted_s': pred_s,
            'actual_us': actual_s * 1e6,
            'predicted_us': pred_s * 1e6,
            'ratio': pred_s / actual_s if actual_s > 0 else float('inf'),
            'bottleneck': pred['bottleneck'],
            'opts': c.get('opts', []),
            'flops': c['compute_ops'],
            'mem': c['memory_bytes'],
        })

    if not pairs:
        return None

    # Compute metrics
    ratios = [p['ratio'] for p in pairs]
    abs_errors = [abs(p['predicted_s'] - p['actual_s']) / p['actual_s'] for p in pairs]
    mape = sum(abs_errors) / len(abs_errors) * 100

    # Spearman rank correlation
    actual_ranked = _rank([p['actual_s'] for p in pairs])
    predicted_ranked = _rank([p['predicted_s'] for p in pairs])
    n = len(pairs)
    if n > 1:
        d_sq = sum((a - p) ** 2 for a, p in zip(actual_ranked, predicted_ranked))
        spearman = 1 - 6 * d_sq / (n * (n ** 2 - 1))
    else:
        spearman = 1.0

    # Does ECM pick the same best candidate?
    actual_best_idx = min(range(len(pairs)), key=lambda i: pairs[i]['actual_s'])
    pred_best_idx = min(range(len(pairs)), key=lambda i: pairs[i]['predicted_s'])
    best_match = actual_best_idx == pred_best_idx

    # Top-5 overlap
    n_top = min(5, len(pairs))
    actual_top5 = set(sorted(range(len(pairs)), key=lambda i: pairs[i]['actual_s'])[:n_top])
    pred_top5 = set(sorted(range(len(pairs)), key=lambda i: pairs[i]['predicted_s'])[:n_top])
    top5_overlap = len(actual_top5 & pred_top5) / n_top

    return {
        'log_path': log_path,
        'n_candidates': len(pairs),
        'mape': mape,
        'spearman_rho': spearman,
        'best_match': best_match,
        'top5_overlap': top5_overlap,
        'median_ratio': sorted(ratios)[len(ratios) // 2],
        'mean_ratio': sum(ratios) / len(ratios),
        'actual_best_us': pairs[actual_best_idx]['actual_us'],
        'predicted_best_us': pairs[pred_best_idx]['predicted_us'],
        'actual_at_pred_best_us': pairs[pred_best_idx]['actual_us'],
        'pairs': pairs,
        'beam_width': data.get('beam_width', 0),
        'final_opts': data.get('final_opts', []),
    }


def _rank(values):
    """Assign ranks to values (1-based, ties get average rank)."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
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


def print_report(results: list[dict]):
    """Print aggregate validation report."""
    print("\n" + "=" * 70)
    print("ECM vs ACTUAL — Validation Report")
    print("=" * 70)

    total_candidates = sum(r['n_candidates'] for r in results)
    avg_mape = sum(r['mape'] for r in results) / len(results)
    avg_spearman = sum(r['spearman_rho'] for r in results) / len(results)
    best_match_rate = sum(1 for r in results if r['best_match']) / len(results)
    avg_top5 = sum(r['top5_overlap'] for r in results) / len(results)

    print(f"\n  Logs analyzed:        {len(results)}")
    print(f"  Total candidates:     {total_candidates}")
    print(f"  Avg MAPE:             {avg_mape:.1f}%")
    print(f"  Avg Spearman rho:     {avg_spearman:.3f}")
    print(f"  Best-pick match rate: {best_match_rate:.0%}")
    print(f"  Avg top-5 overlap:    {avg_top5:.0%}")

    print(f"\n  Per-log details:")
    print(f"  {'Log':<45} {'N':>4} {'MAPE':>7} {'rho':>6} {'Best?':>6} {'Top5':>5}")
    print(f"  {'-'*45} {'----':>4} {'-----':>7} {'-----':>6} {'-----':>6} {'----':>5}")
    for r in results:
        name = os.path.basename(r['log_path'])
        print(f"  {name:<45} {r['n_candidates']:>4} {r['mape']:>6.1f}% {r['spearman_rho']:>6.3f} "
              f"{'  YES' if r['best_match'] else '   NO':>6} {r['top5_overlap']:>4.0%}")

    # Detail on worst-predicted kernel
    worst = max(results, key=lambda r: r['mape'])
    print(f"\n  Worst-predicted log: {os.path.basename(worst['log_path'])}")
    print(f"    MAPE = {worst['mape']:.1f}%, Spearman = {worst['spearman_rho']:.3f}")
    if worst['pairs']:
        worst_pair = max(worst['pairs'], key=lambda p: abs(p['ratio'] - 1))
        print(f"    Worst candidate: actual={worst_pair['actual_us']:.1f}us "
              f"pred={worst_pair['predicted_us']:.1f}us "
              f"ratio={worst_pair['ratio']:.2f} "
              f"bottleneck={worst_pair['bottleneck']}")
        print(f"      opts: {worst_pair['opts']}")

    # Bottleneck distribution
    bottleneck_counts = {}
    for r in results:
        for p in r['pairs']:
            b = p['bottleneck']
            bottleneck_counts[b] = bottleneck_counts.get(b, 0) + 1
    if bottleneck_counts:
        print(f"\n  Predicted bottleneck distribution:")
        for b, cnt in sorted(bottleneck_counts.items(), key=lambda x: -x[1]):
            print(f"    {b:<25}: {cnt:>4} ({cnt/total_candidates:.0%})")


def main():
    log_dir = Path(__file__).parent / 'results' / 'beam_logs'

    if len(sys.argv) > 1:
        log_files = sys.argv[1:]
    else:
        log_files = sorted(glob.glob(str(log_dir / '*.json')))

    if not log_files:
        print("No beam search logs found. Run beam_instrument.py first.")
        sys.exit(1)

    model = ECMCostModel()
    results = []

    for lf in log_files:
        r = analyze_log(lf, model)
        if r:
            results.append(r)

    if not results:
        print("No usable results from logs.")
        sys.exit(1)

    print_report(results)

    # Save training data (for Layer 3 residual corrector)
    training_data = []
    for r in results:
        for p in r['pairs']:
            training_data.append({
                'flops': p['flops'],
                'mem_bytes': p['mem'],
                'actual_us': p['actual_us'],
                'predicted_us': p['predicted_us'],
                'bottleneck': p['bottleneck'],
                'opts': p['opts'],
            })

    out_path = log_dir / 'ecm_training_data.json'
    with open(out_path, 'w') as f:
        json.dump(training_data, f, indent=2)
    print(f"\n  Training data saved: {out_path} ({len(training_data)} pairs)")


if __name__ == '__main__':
    main()
