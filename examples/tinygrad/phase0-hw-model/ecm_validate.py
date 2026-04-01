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
from ecm_cost_model import ECMCostModel, OrinHWModel, DEFAULT_REGS_PER_THREAD, resident_launch_state


def _parse_tile_dims(opts: list[str]) -> dict:
    """Extract tile dimensions from beam search opt strings.

    Tinygrad opts look like:
      'UPCAST 0 4'   → upcast axis 0 by 4
      'LOCAL 0 16'   → local (tile) axis 0 size 16
      'GROUP 0 8'    → group axis 0 by 8
      'TC 0 4 2'     → tensor core opt
    Returns dict with tile_sizes, upcast_sizes, group_sizes lists.
    """
    tile = {}  # axis -> size
    upcast = {}  # axis -> size
    group = {}  # axis -> size
    has_tc = False
    has_reduce = False
    n_local = 0
    n_upcast = 0

    for o in opts:
        parts = str(o).split()
        if len(parts) >= 3:
            kind, axis_str = parts[0], parts[1]
            try:
                axis = int(axis_str)
                size = int(parts[2])
            except (ValueError, IndexError):
                continue
            if kind == 'LOCAL':
                tile[axis] = tile.get(axis, 1) * size
                n_local += 1
            elif kind == 'UPCAST':
                upcast[axis] = upcast.get(axis, 1) * size
                n_upcast += 1
            elif kind == 'GROUP':
                group[axis] = group.get(axis, 1) * size
        if 'TC' in str(o):
            has_tc = True
        if 'REDUCE' in str(o).upper() or 'GROUP' in str(o):
            has_reduce = True

    return {
        'tile': tile,
        'upcast': upcast,
        'group': group,
        'has_tc': has_tc,
        'has_reduce': has_reduce,
        'n_local': n_local,
        'n_upcast': n_upcast,
    }


def _estimate_working_set(c: dict, opts_info: dict, hw) -> int:
    """Estimate per-wave working set from tile dimensions.

    The working set determines which level of the cache hierarchy the kernel
    operates in. Key insight: bytes_unique (memory_bytes from tinygrad) is the
    total unique buffer footprint. The actual working set per wave is a fraction
    of that, determined by how many blocks are concurrently active.

    Conservative approach: use fraction of unique bytes proportional to
    active blocks / grid blocks, with a floor at bytes_unique/4 to avoid
    pathologically small estimates that place everything in L2.
    """
    bytes_unique = c['memory_bytes']
    bytes_total = c['load_store_bytes']

    gs = c.get('global_size', [1, 1, 1])
    ls = c.get('local_size', None) or [1, 1, 1]
    tpb = max(ls[0] * ls[1] * ls[2], 1)
    grid = max(1, math.ceil((gs[0] * gs[1] * gs[2]) / tpb))

    regs_per_thread = c.get('regs_per_thread', DEFAULT_REGS_PER_THREAD)
    smem_per_block = c.get('smem_bytes', 0)
    launch_state = resident_launch_state(hw, tpb, regs_per_thread, smem_per_block)

    # Active blocks in one wave (occupancy-limited, not just architectural max)
    active_blocks = min(grid, hw.sm_count * launch_state['resident_blocks_per_sm'])
    wave_fraction = active_blocks / max(grid, 1)

    tile = opts_info['tile']
    upcast = opts_info['upcast']

    if tile:
        # Tiled: estimate per-tile footprint from tile dimensions
        all_axes = set(tile.keys()) | set(upcast.keys())
        tile_volume = 1
        for ax in all_axes:
            tile_volume *= tile.get(ax, 1) * upcast.get(ax, 1)

        # Per-tile unique bytes ≈ tile_volume × dtype × num_buffers
        # Conservative: assume each buffer contributes proportionally
        dtype_bytes = 2  # fp16
        # Use 3 buffers as rough estimate (2 inputs + 1 output)
        bytes_per_tile = tile_volume * dtype_bytes * 3
        ws_per_wave = bytes_per_tile * active_blocks
    else:
        # Untiled: each block touches unique_bytes / grid blocks
        ws_per_wave = int(bytes_unique * wave_fraction)

    # Conservative bounds:
    # - Floor: at least 1/4 of unique bytes (avoid placing everything in L2)
    # - Ceiling: never exceed unique bytes
    floor = max(bytes_unique // 8, 4096)
    return max(min(ws_per_wave, bytes_unique), floor)


def _estimate_read_write_split(c: dict, opts_info: dict) -> tuple[float, float]:
    """Estimate read/write byte split from kernel characteristics.

    Uses reuse ratio + opt pattern analysis:
    - High reuse (>2.0) + TC or GROUP → matmul/conv: 85-90% read
    - Reduction (GROUP opts, low output) → 90-95% read
    - Low reuse (<1.5), no GROUP → elementwise: 50% read
    """
    bytes_total = c['load_store_bytes']
    bytes_unique = c['memory_bytes']
    reuse_ratio = bytes_total / max(bytes_unique, 1)

    has_tc = opts_info['has_tc']
    has_reduce = opts_info['has_reduce']
    n_upcast = opts_info['n_upcast']

    # Compute / memory ratio as additional signal
    flops = c.get('compute_ops', 0)
    ai = flops / max(bytes_unique, 1)

    if has_tc or (reuse_ratio > 3.0 and ai > 10):
        # Matmul/conv with tensor cores: dominated by reads
        read_fraction = 0.90
    elif has_reduce or (reuse_ratio > 2.0 and ai > 2):
        # Reduction or high-reuse compute: mostly reads
        read_fraction = 0.85
    elif reuse_ratio > 2.0:
        read_fraction = 0.80
    elif reuse_ratio > 1.5:
        read_fraction = 0.70
    elif n_upcast > 0 and reuse_ratio < 1.3:
        # Vectorized elementwise: roughly balanced
        read_fraction = 0.50
    else:
        # Default: slightly read-heavy
        read_fraction = 0.60

    return read_fraction, 1.0 - read_fraction


def ecm_predict_from_candidate(model: ECMCostModel, c: dict) -> dict:
    """Predict time for a beam search candidate using ECM model.

    The candidate dict has: compute_ops, memory_bytes, load_store_bytes,
    n_uops, global_size, local_size, opts.
    Also supports optional: regs_per_thread, smem_bytes, uses_tensor_cores.
    """
    hw = model.hw

    flops = c['compute_ops']
    bytes_total = c['load_store_bytes']
    bytes_unique = c['memory_bytes']
    opts = c.get('opts', [])
    opts_info = _parse_tile_dims(opts)

    # --- Gap #1: Tile-based working set estimation ---
    # Use per-tile working set (not raw buffer footprint) for cache residency.
    # This is the #1 accuracy fix: raw memory_bytes causes 63% of predictions
    # to bottleneck on l2_bw because it overestimates what's live in cache.
    working_set = _estimate_working_set(c, opts_info, hw)

    # --- Gap #2: Read/write split from opts analysis ---
    read_frac, write_frac = _estimate_read_write_split(c, opts_info)
    bytes_read = int(bytes_total * read_frac)
    bytes_written = bytes_total - bytes_read

    # Thread configuration from global/local sizes
    gs = c.get('global_size', [1, 1, 1])
    ls = c.get('local_size', None) or [1, 1, 1]
    threads_per_block = ls[0] * ls[1] * ls[2]
    grid_blocks = max(1, math.ceil((gs[0] * gs[1] * gs[2]) / max(threads_per_block, 1)))

    # --- Gap #4: Robust TC detection ---
    use_tc = c.get('uses_tensor_cores', opts_info['has_tc'])

    # Detect dtype from opts or default to fp16
    dtype = c.get('dtype', 'fp16')

    # --- Gap #3: Use actual register/smem counts if available ---
    regs_per_thread = c.get('regs_per_thread', DEFAULT_REGS_PER_THREAD)
    smem_per_block = c.get('smem_bytes', 0)

    # --- Gap #5: Instruction-level correction via n_uops ---
    n_uops = c.get('n_uops', 0)
    insn_correction = 1.0
    if n_uops > 0 and flops > 0:
        uops_per_flop = n_uops / max(flops, 1)
        if uops_per_flop > 1e-3:
            insn_correction = 1.0 + min(math.log10(uops_per_flop / 1e-3) * 0.1, 0.3)

    # --- Warp efficiency: inflate memory traffic for under-filled warps ---
    # Under-filled warps fetch full cache lines (128B per transaction) but only
    # use active_threads × elem_size bytes. This wastes memory bandwidth.
    if threads_per_block > 0 and threads_per_block < hw.warp_size:
        # sqrt scaling: 1 thread → ~5.7× traffic, 16 threads → ~1.4×
        warp_waste = math.sqrt(hw.warp_size / threads_per_block)
        bytes_read = int(bytes_read * warp_waste)
        bytes_written = int(bytes_written * warp_waste)

    pred = model.predict_kernel(
        flops=flops,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        working_set_bytes=working_set,
        threads_per_block=max(threads_per_block, 1),
        regs_per_thread=regs_per_thread,
        smem_per_block=smem_per_block,
        grid_blocks=grid_blocks,
        dtype=dtype,
        use_tensor_cores=use_tc,
    )

    # Apply instruction overhead correction
    if insn_correction > 1.0:
        pred['time_s'] *= insn_correction
        pred['time_us'] *= insn_correction
        pred['cycles'] *= insn_correction
        pred['insn_correction'] = insn_correction

    # Carry through tile info for downstream consumers
    pred['working_set_bytes'] = working_set
    pred['read_fraction'] = read_frac
    pred['opts_info'] = opts_info

    return pred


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

        # --- Gap #9: Classify op type ---
        flops = c['compute_ops']
        mem = c['memory_bytes']
        ai = flops / max(mem, 1)
        opts_info = pred.get('opts_info', _parse_tile_dims(c.get('opts', [])))

        if opts_info['has_tc']:
            op_type = 'matmul_tc'
        elif ai > 10:
            op_type = 'matmul'
        elif opts_info['has_reduce']:
            op_type = 'reduce'
        elif ai < 1:
            op_type = 'elementwise'
        else:
            op_type = 'mixed'

        pairs.append({
            'actual_s': actual_s,
            'predicted_s': pred_s,
            'actual_us': actual_s * 1e6,
            'predicted_us': pred_s * 1e6,
            'ratio': pred_s / actual_s if actual_s > 0 else float('inf'),
            'bottleneck': pred['bottleneck'],
            'opts': c.get('opts', []),
            'flops': flops,
            'mem': mem,
            'compute_ops': flops,
            'memory_bytes': mem,
            'load_store_bytes': c.get('load_store_bytes', mem),
            'n_uops': c.get('n_uops', 0),
            'global_size': c.get('global_size', [1, 1, 1]),
            'local_size': c.get('local_size', [1, 1, 1]),
            'regs_per_thread': c.get('regs_per_thread', 32),
            'smem_bytes': c.get('smem_bytes', 0),
            'uses_tensor_cores': c.get('uses_tensor_cores', opts_info['has_tc']),
            'op_type': op_type,
            'working_set': pred.get('working_set_bytes', mem),
            'occupancy': pred.get('occupancy', 0.0),
            'latency_penalty': pred.get('latency_penalty', 1.0),
            'read_fraction': pred.get('read_fraction', 0.0),
            'eff_bandwidth_gbps': pred.get('eff_bandwidth_gbps', 0.0),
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

    # --- Gap #9: Per-op-type accuracy analysis ---
    op_type_pairs = {}
    for r in results:
        for p in r['pairs']:
            ot = p.get('op_type', 'unknown')
            op_type_pairs.setdefault(ot, []).append(p)

    if len(op_type_pairs) > 1:
        print(f"\n  Per-op-type accuracy breakdown:")
        print(f"  {'Op Type':<15} {'N':>5} {'MAPE':>7} {'Med Ratio':>10} {'Min Ratio':>10} {'Max Ratio':>10}")
        print(f"  {'-'*15} {'-----':>5} {'------':>7} {'---------':>10} {'---------':>10} {'---------':>10}")
        for ot in sorted(op_type_pairs.keys()):
            pairs = op_type_pairs[ot]
            ratios = [p['ratio'] for p in pairs]
            errors = [abs(p['predicted_s'] - p['actual_s']) / p['actual_s'] for p in pairs]
            ot_mape = sum(errors) / len(errors) * 100
            med = sorted(ratios)[len(ratios) // 2]
            print(f"  {ot:<15} {len(pairs):>5} {ot_mape:>6.1f}% "
                  f"{med:>10.2f} {min(ratios):>10.2f} {max(ratios):>10.2f}")


def main():
    log_dir = Path(__file__).parent / 'results' / 'beam_logs'

    if len(sys.argv) > 1:
        log_files = sys.argv[1:]
    else:
        log_files = sorted(glob.glob(str(log_dir / 'beam_*.json')))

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
    # Include enriched features so the corrector can learn meaningful residuals
    training_data = []
    for r in results:
        for p in r['pairs']:
            training_data.append({
                'flops': p['flops'],
                'mem_bytes': p['mem'],
                'compute_ops': p['compute_ops'],
                'memory_bytes': p['memory_bytes'],
                'load_store_bytes': p['load_store_bytes'],
                'n_uops': p['n_uops'],
                'global_size': p['global_size'],
                'local_size': p['local_size'],
                'regs_per_thread': p['regs_per_thread'],
                'smem_bytes': p['smem_bytes'],
                'uses_tensor_cores': p['uses_tensor_cores'],
                'actual_us': p['actual_us'],
                'predicted_us': p['predicted_us'],
                'bottleneck': p['bottleneck'],
                'opts': p['opts'],
                'op_type': p.get('op_type', 'unknown'),
                'working_set': p.get('working_set', p['mem']),
                'occupancy': p.get('occupancy', 0.0),
                'latency_penalty': p.get('latency_penalty', 1.0),
                'read_fraction': p.get('read_fraction', 0.0),
                'eff_bandwidth_gbps': p.get('eff_bandwidth_gbps', 0.0),
            })

    out_path = log_dir / 'ecm_training_data.json'
    with open(out_path, 'w') as f:
        json.dump(training_data, f, indent=2)
    print(f"\n  Training data saved: {out_path} ({len(training_data)} pairs)")


if __name__ == '__main__':
    main()
