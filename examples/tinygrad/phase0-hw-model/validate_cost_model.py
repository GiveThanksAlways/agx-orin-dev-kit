"""
validate_cost_model.py — Layer 4: End-to-end cost model validation
====================================================================
Comprehensive validation of the ECM + residual corrector cost model.

This script does THREE things:
  1. COLLECT: Run diverse kernels through beam search with real timing to
     build training data (beam_instrument.py hooks).
  2. TRAIN: Re-train the residual corrector on all collected data.
  3. VALIDATE: Run the same kernels again with the cost model plugged in,
     measuring prediction accuracy, ranking quality, and search speedup.

Usage:
    # Inside nix shell: cd examples/tinygrad && nix develop && cd phase0-hw-model
    DEV=NV python3 validate_cost_model.py                # full pipeline
    DEV=NV python3 validate_cost_model.py --skip-collect  # skip data collection
    DEV=NV python3 validate_cost_model.py --validate-only # skip collect + train
"""
import sys, os, time, json, math, argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)

HERE = Path(__file__).parent
LOG_DIR = HERE / 'results' / 'beam_logs'
TRAINING_DATA = LOG_DIR / 'ecm_training_data.json'
MODEL_PATH = HERE / 'results' / 'residual_model.json'
REPORT_PATH = HERE / 'results' / 'validation_report.json'


# ── Kernel definitions ────────────────────────────────────────────────────────
# Each kernel is (name, lambda_that_returns_realized_tensor)

def define_kernels():
    """Define diverse kernel workloads for validation."""
    from tinygrad import Tensor

    kernels = []

    # Matmuls: various sizes, the bread-and-butter of DNN
    for m, n, k in [(64, 64, 64), (128, 128, 128), (256, 256, 256),
                     (512, 512, 512), (128, 256, 64), (256, 128, 512)]:
        kernels.append((
            f"matmul_{m}x{n}x{k}",
            lambda m=m, n=n, k=k: (Tensor.randn(m, k).half() @ Tensor.randn(k, n).half()).realize()
        ))

    # Elementwise: bandwidth-bound kernels
    for n in [4096, 65536, 262144, 1048576]:
        kernels.append((
            f"relu_{n}",
            lambda n=n: Tensor.randn(n).half().relu().realize()
        ))
        kernels.append((
            f"gelu_{n}",
            lambda n=n: Tensor.randn(n).half().gelu().realize()
        ))

    # Reductions: common in normalization layers
    for r, c in [(256, 256), (512, 512), (1024, 1024), (256, 2048)]:
        kernels.append((
            f"sum_{r}x{c}",
            lambda r=r, c=c: Tensor.randn(r, c).half().sum(axis=-1).realize()
        ))
        kernels.append((
            f"max_{r}x{c}",
            lambda r=r, c=c: Tensor.randn(r, c).half().max(axis=-1).realize()
        ))

    # Softmax: compound kernel (exp + sum + div)
    for n in [256, 512, 1024]:
        kernels.append((
            f"softmax_{n}x{n}",
            lambda n=n: Tensor.randn(n, n).half().softmax(axis=-1).realize()
        ))

    # Layer norm pattern: common in transformers
    for n in [256, 512, 1024]:
        kernels.append((
            f"layernorm_{n}x{n}",
            lambda n=n: (lambda x: (x - x.mean(axis=-1, keepdim=True)) / (x.std(axis=-1, keepdim=True) + 1e-5))(
                Tensor.randn(n, n).half()
            ).realize()
        ))

    return kernels


# ── Phase A: Collect training data ────────────────────────────────────────────

def collect_training_data(kernels, beam_width=4):
    """Run kernels through instrumented beam search to collect (features, time) pairs."""
    from beam_instrument import install_hook, get_training_pairs, aggregate_report
    from tinygrad.helpers import Context

    install_hook()

    print("\n" + "=" * 70)
    print("PHASE A: Collecting beam search training data")
    print("=" * 70)

    t0 = time.perf_counter()
    for i, (name, fn) in enumerate(kernels):
        print(f"\n[{i+1}/{len(kernels)}] {name}")
        try:
            with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
                fn()
        except Exception as e:
            print(f"  ERROR: {e}")

    wall = time.perf_counter() - t0
    print(f"\nCollection complete in {wall:.1f}s")

    aggregate_report()
    pairs = get_training_pairs()
    print(f"Total training pairs: {len(pairs)}")

    return pairs


# ── Phase B: Train corrector ─────────────────────────────────────────────────

def train_corrector(pairs):
    """Build ECM training data and train residual corrector."""
    from ecm_validate import ecm_predict_from_candidate
    from ecm_cost_model import ECMCostModel
    from residual_corrector import ResidualCorrector, cross_validate

    print("\n" + "=" * 70)
    print("PHASE B: Training residual corrector")
    print("=" * 70)

    ecm = ECMCostModel()

    # Build training data with ECM predictions
    training_data = []
    for p in pairs:
        try:
            ecm_pred = ecm_predict_from_candidate(ecm, p)
        except Exception:
            continue

        training_data.append({
            **p,
            'predicted_us': ecm_pred['time_us'],
            'actual_us': p['actual_time_s'] * 1e6,
            'ecm_bottleneck': ecm_pred['bottleneck'],
        })

    # Save training data
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_DATA, 'w') as f:
        json.dump(training_data, f, indent=2, default=str)
    print(f"Saved {len(training_data)} training pairs to {TRAINING_DATA}")

    # Train
    corrector = ResidualCorrector(ecm)
    corrector.train(training_data)

    # Cross-validate
    print("\nCross-validation (5-fold):")
    cv = cross_validate(training_data, n_folds=5)
    for r in cv:
        print(f"  Fold {r['fold']}: ECM {r['ecm_mape']:.1f}% → Corrected {r['corrected_mape']:.1f}%")

    if cv:
        avg_ecm = sum(r['ecm_mape'] for r in cv) / len(cv)
        avg_corr = sum(r['corrected_mape'] for r in cv) / len(cv)
        improvement = (avg_ecm - avg_corr) / avg_ecm * 100
        print(f"\n  Average: ECM {avg_ecm:.1f}% → Corrected {avg_corr:.1f}% ({improvement:+.1f}%)")

    # Save model
    corrector.save(str(MODEL_PATH))

    return corrector, training_data, cv


# ── Phase C: Validate prediction accuracy ─────────────────────────────────────

def validate_predictions_offline(training_data, corrector):
    """Validate prediction accuracy OFFLINE using collected training data.

    Instead of re-running kernels (which hits tinygrad's compilation cache),
    we compute predictions for Phase A's collected candidates and compare
    against their actual measured times.

    Training data is grouped by kernel (ast_key or similar). We evaluate
    ranking quality within each kernel's candidate set.
    """
    from ecm_validate import ecm_predict_from_candidate

    print("\n" + "=" * 70)
    print("PHASE C: Validate prediction accuracy (offline)")
    print("=" * 70)

    # Group by beam search (each beam search produces candidates for one kernel)
    # We need to group candidates that share the same beam search run.
    # Use beam log files to get per-kernel grouping
    import glob
    log_files = sorted(glob.glob(str(LOG_DIR / 'beam_*.json')))

    # Filter to only recent logs (from this run)
    recent_logs = [f for f in log_files if os.path.getmtime(f) > time.time() - 3600]

    if not recent_logs:
        print("No recent beam logs found. Using training data directly.")
        recent_logs = log_files[-20:]  # Use last 20 logs

    results = []
    total_candidates = 0

    for log_path in recent_logs:
        with open(log_path) as f:
            log_data = json.load(f)

        candidates = log_data.get('candidates', [])
        if len(candidates) < 5:  # Skip trivial searches
            continue

        # Compute predictions for each candidate
        pairs = []
        for c in candidates:
            try:
                predicted_s = corrector.predict(c)
            except Exception:
                continue
            actual_s = c.get('actual_time_s', 0)
            if actual_s <= 0 or predicted_s <= 0:
                continue

            pairs.append({
                'predicted_s': predicted_s,
                'actual_s': actual_s,
                'ratio': predicted_s / actual_s,
            })

        if len(pairs) < 5:
            continue

        # Use ast_key or log filename as kernel name
        kernel_name = os.path.basename(log_path).replace('.json', '')
        if 'final_opts' in log_data:
            # Try to identify kernel type from opts
            opts_str = ' '.join(log_data.get('final_opts', []))
            if 'TC' in opts_str:
                kernel_name += '_TC'

        analysis = analyze_kernel_predictions(kernel_name, pairs, log_data.get('wall_time_s', 0))
        results.append(analysis)
        total_candidates += len(pairs)

    print(f"\nAnalyzed {len(results)} kernels with {total_candidates} total candidates")
    return results


def validate_predictions(kernels, beam_width=4):
    """Run kernels through beam search in validate mode.
    NOTE: This only works if the compilation cache is cleared. For reliable
    results, use validate_predictions_offline() instead."""
    from beam_cost_fn import install
    from tinygrad.helpers import Context

    print("\n" + "=" * 70)
    print("PHASE C: Validate prediction accuracy (live)")
    print("=" * 70)

    cost_fn = install(mode='validate')
    import tinygrad.codegen.opt.search as sm
    validate_fn = sm._time_program

    results = []
    for i, (name, fn) in enumerate(kernels):
        pairs_before = len(getattr(validate_fn, '_pairs', []))
        print(f"\n[{i+1}/{len(kernels)}] {name}")

        t0 = time.perf_counter()
        try:
            with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
                fn()
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        wall = time.perf_counter() - t0

        # Extract pairs for this kernel
        all_pairs = getattr(validate_fn, '_pairs', [])
        kernel_pairs = all_pairs[pairs_before:]

        if not kernel_pairs:
            print(f"  No prediction data")
            continue

        # Analyze this kernel's predictions
        analysis = analyze_kernel_predictions(name, kernel_pairs, wall)
        results.append(analysis)

        print(f"  {len(kernel_pairs)} candidates | "
              f"MAPE={analysis['mape']:.1f}% | "
              f"Spearman={analysis['spearman']:.3f} | "
              f"Best-pick={'MATCH' if analysis['best_pick_match'] else 'MISS'} | "
              f"Top-5 overlap={analysis['top5_overlap']*100:.0f}%")

    return results


def analyze_kernel_predictions(name, pairs, wall_time):
    """Analyze prediction quality for a single kernel's candidates."""
    # MAPE
    errors = []
    for p in pairs:
        if p['actual_s'] > 0:
            err = abs(p['predicted_s'] - p['actual_s']) / p['actual_s']
            errors.append(err)
    mape = (sum(errors) / len(errors) * 100) if errors else 999.0

    # Spearman rank correlation
    n = len(pairs)
    if n >= 3:
        predicted_rank = _rank([p['predicted_s'] for p in pairs])
        actual_rank = _rank([p['actual_s'] for p in pairs])
        d2 = sum((predicted_rank[i] - actual_rank[i]) ** 2 for i in range(n))
        spearman = 1 - 6 * d2 / (n * (n * n - 1))
    else:
        spearman = 0.0

    # Best-pick match: does cost model select the same kernel as real timing?
    if pairs:
        best_predicted_idx = min(range(n), key=lambda i: pairs[i]['predicted_s'])
        best_actual_idx = min(range(n), key=lambda i: pairs[i]['actual_s'])
        best_pick_match = best_predicted_idx == best_actual_idx

        # Quality of predicted best: how close is predicted-best's actual time
        # to the truly-best actual time?
        best_actual_time = pairs[best_actual_idx]['actual_s']
        predicted_best_actual_time = pairs[best_predicted_idx]['actual_s']
        quality_ratio = predicted_best_actual_time / best_actual_time if best_actual_time > 0 else float('inf')
    else:
        best_pick_match = False
        quality_ratio = float('inf')

    # Top-5 overlap
    if n >= 5:
        top5_predicted = set(sorted(range(n), key=lambda i: pairs[i]['predicted_s'])[:5])
        top5_actual = set(sorted(range(n), key=lambda i: pairs[i]['actual_s'])[:5])
        top5_overlap = len(top5_predicted & top5_actual) / 5
    else:
        top5_overlap = float(best_pick_match)

    return {
        'kernel': name,
        'n_candidates': n,
        'mape': mape,
        'spearman': spearman,
        'best_pick_match': best_pick_match,
        'quality_ratio': quality_ratio,
        'top5_overlap': top5_overlap,
        'wall_time_s': wall_time,
        'best_actual_us': min(p['actual_s'] for p in pairs) * 1e6 if pairs else 0,
        'best_predicted_us': min(p['predicted_s'] for p in pairs) * 1e6 if pairs else 0,
    }


def _rank(values):
    """Ranking with average rank for ties (1-based)."""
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


# ── Phase D: Speedup measurement ─────────────────────────────────────────────

def measure_speedup(kernels, beam_width=4):
    """Compare wall-clock time of beam search with/without cost model.

    Runs a SUBSET of kernels (to keep runtime reasonable) in three modes:
    1. baseline: real timing (normal beam search)
    2. hybrid: predict + time top-k
    3. predict_only: zero GPU timing in beam search
    """
    from tinygrad.helpers import Context

    print("\n" + "=" * 70)
    print("PHASE D: Beam search speedup measurement")
    print("=" * 70)

    # Pick a subset of kernels for speedup test (avoid very long runners)
    subset = [(n, f) for n, f in kernels if any(t in n for t in ['matmul_128', 'matmul_256', 'relu_65536', 'sum_512', 'softmax_512'])]
    if not subset:
        subset = kernels[:5]

    results = {}

    for mode_name, setup_fn in [
        ('baseline', lambda: _setup_baseline()),
        ('hybrid',   lambda: _setup_hybrid()),
        ('predict',  lambda: _setup_predict()),
    ]:
        print(f"\n--- Mode: {mode_name} ---")
        timings = {}

        setup_fn()

        for name, fn in subset:
            t0 = time.perf_counter()
            try:
                with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
                    fn()
            except Exception as e:
                print(f"  {name}: ERROR {e}")
                continue
            wall = time.perf_counter() - t0
            timings[name] = wall
            print(f"  {name}: {wall:.2f}s")

        results[mode_name] = timings

    # Restore baseline
    _setup_baseline()

    # Print speedup comparison
    print("\n--- Speedup Summary ---")
    print(f"{'Kernel':<30s} {'Baseline':>10s} {'Hybrid':>10s} {'Predict':>10s} {'Hybrid X':>10s} {'Predict X':>10s}")
    for name in results.get('baseline', {}):
        base = results['baseline'].get(name, 0)
        hyb = results.get('hybrid', {}).get(name, 0)
        pred = results.get('predict', {}).get(name, 0)
        hyb_x = base / hyb if hyb > 0 else 0
        pred_x = base / pred if pred > 0 else 0
        print(f"{name:<30s} {base:>9.2f}s {hyb:>9.2f}s {pred:>9.2f}s {hyb_x:>9.1f}x {pred_x:>9.1f}x")

    return results


def _setup_baseline():
    """Restore original _time_program (no cost model)."""
    import tinygrad.codegen.opt.search as sm
    # If we've saved the original, restore it
    if hasattr(sm, '_original_time_program_saved'):
        sm._time_program = sm._original_time_program_saved


def _setup_hybrid():
    """Install hybrid cost model."""
    import tinygrad.codegen.opt.search as sm
    if not hasattr(sm, '_original_time_program_saved'):
        sm._original_time_program_saved = sm._time_program
    from beam_cost_fn import install
    install(mode='hybrid')


def _setup_predict():
    """Install predict-only cost model."""
    import tinygrad.codegen.opt.search as sm
    if not hasattr(sm, '_original_time_program_saved'):
        sm._original_time_program_saved = sm._time_program
    from beam_cost_fn import install
    install(mode='predict')


# ── Report ────────────────────────────────────────────────────────────────────

def generate_report(cv_results, validation_results, speedup_results, training_size):
    """Generate final validation report."""
    print("\n" + "=" * 70)
    print("VALIDATION REPORT")
    print("=" * 70)

    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'training_size': training_size,
    }

    # Cross-validation summary
    if cv_results:
        avg_ecm = sum(r['ecm_mape'] for r in cv_results) / len(cv_results)
        avg_corr = sum(r['corrected_mape'] for r in cv_results) / len(cv_results)
        report['cross_validation'] = {
            'ecm_mape': round(avg_ecm, 1),
            'corrected_mape': round(avg_corr, 1),
            'improvement_pct': round((avg_ecm - avg_corr) / avg_ecm * 100, 1),
        }
        print(f"\n1. Cross-validation (5-fold):")
        print(f"   ECM MAPE:       {avg_ecm:.1f}%")
        print(f"   Corrected MAPE: {avg_corr:.1f}%")

    # Prediction accuracy summary
    if validation_results:
        avg_mape = sum(r['mape'] for r in validation_results) / len(validation_results)
        avg_spearman = sum(r['spearman'] for r in validation_results) / len(validation_results)
        best_match_rate = sum(r['best_pick_match'] for r in validation_results) / len(validation_results)
        avg_top5 = sum(r['top5_overlap'] for r in validation_results) / len(validation_results)
        avg_quality = sum(min(r['quality_ratio'], 10.0) for r in validation_results) / len(validation_results)

        report['prediction_accuracy'] = {
            'avg_mape': round(avg_mape, 1),
            'avg_spearman': round(avg_spearman, 3),
            'best_pick_match_rate': round(best_match_rate * 100, 1),
            'avg_top5_overlap': round(avg_top5 * 100, 1),
            'avg_quality_ratio': round(avg_quality, 3),
            'n_kernels': len(validation_results),
        }

        print(f"\n2. Prediction Accuracy ({len(validation_results)} kernels):")
        print(f"   Avg MAPE:           {avg_mape:.1f}%")
        print(f"   Avg Spearman ρ:     {avg_spearman:.3f}")
        print(f"   Best-pick match:    {best_match_rate*100:.0f}%")
        print(f"   Top-5 overlap:      {avg_top5*100:.0f}%")
        print(f"   Avg quality ratio:  {avg_quality:.3f}x (1.0 = perfect)")

        # Per-kernel table
        print(f"\n   Per-kernel breakdown:")
        print(f"   {'Kernel':<30s} {'MAPE':>7s} {'ρ':>7s} {'Best':>5s} {'Quality':>8s} {'Top5':>5s}")
        for r in sorted(validation_results, key=lambda x: x['mape']):
            print(f"   {r['kernel']:<30s} {r['mape']:>6.1f}% {r['spearman']:>6.3f} "
                  f"{'✓' if r['best_pick_match'] else '✗':>5s} {r['quality_ratio']:>7.3f}x {r['top5_overlap']*100:>4.0f}%")

    # Speedup summary
    if speedup_results and 'baseline' in speedup_results:
        base_total = sum(speedup_results['baseline'].values())
        report['speedup'] = {}
        for mode in ['hybrid', 'predict']:
            if mode in speedup_results:
                mode_total = sum(speedup_results[mode].values())
                if mode_total > 0:
                    report['speedup'][mode] = {
                        'total_baseline_s': round(base_total, 1),
                        'total_mode_s': round(mode_total, 1),
                        'speedup_x': round(base_total / mode_total, 1),
                    }

        if report['speedup']:
            print(f"\n3. Beam Search Speedup:")
            print(f"   Baseline total: {base_total:.1f}s")
            for mode, s in report['speedup'].items():
                print(f"   {mode:8s} total: {s['total_mode_s']:.1f}s ({s['speedup_x']:.1f}x speedup)")

    report['per_kernel'] = validation_results

    # Save report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to {REPORT_PATH}")

    # Grade
    print("\n4. Overall Grade:")
    if validation_results:
        if avg_spearman >= 0.8 and best_match_rate >= 0.6:
            print("   ★★★ EXCELLENT — Cost model is viable for beam search replacement")
        elif avg_spearman >= 0.5 and best_match_rate >= 0.3:
            print("   ★★☆ GOOD — Cost model useful for pruning, needs improvement for replacement")
        elif avg_spearman >= 0.2:
            print("   ★☆☆ FAIR — Cost model provides some signal, significant improvement needed")
        else:
            print("   ☆☆☆ POOR — Cost model not better than random, needs fundamental rework")

    return report


# ── Main ──────────────────────────────────────────────────────────────────────

def _load_candidates_from_beam_logs():
    """Load raw candidate data from beam log JSON files."""
    import glob
    log_files = sorted(glob.glob(str(LOG_DIR / 'beam_*.json')))
    candidates = []
    for lf in log_files:
        with open(lf) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            continue
        for c in data.get('candidates', []):
            if c.get('actual_time_s', 0) > 0:
                candidates.append(c)
    return candidates


def main():
    parser = argparse.ArgumentParser(description='Layer 4: Cost model validation')
    parser.add_argument('--skip-collect', action='store_true',
                        help='Skip data collection (use existing logs)')
    parser.add_argument('--validate-only', action='store_true',
                        help='Skip collection and training')
    parser.add_argument('--skip-speedup', action='store_true',
                        help='Skip speedup measurement')
    parser.add_argument('--beam-width', type=int, default=4,
                        help='Beam width for search (default: 4)')
    args = parser.parse_args()

    from tinygrad import Device
    print(f"Device: {Device.DEFAULT}")
    print(f"Beam width: {args.beam_width}")

    kernels = define_kernels()
    print(f"Defined {len(kernels)} test kernels")

    # Phase A: Collect
    pairs = []
    if not args.skip_collect and not args.validate_only:
        pairs = collect_training_data(kernels, beam_width=args.beam_width)

    # Phase B: Train
    cv_results = []
    corrector = None
    if not args.validate_only:
        if not pairs:
            # Load candidates directly from beam log files
            pairs_loaded = _load_candidates_from_beam_logs()
            print(f"Using existing beam logs: {len(pairs_loaded)} candidates")
        else:
            pairs_loaded = pairs

        if pairs_loaded:
            corrector, _, cv_results = train_corrector(
                pairs if pairs else pairs_loaded
            )
    else:
        # Load existing model
        if MODEL_PATH.exists():
            print(f"Using existing model: {MODEL_PATH}")
            from residual_corrector import ResidualCorrector
            from ecm_cost_model import ECMCostModel
            corrector = ResidualCorrector(ECMCostModel())
            corrector.load(str(MODEL_PATH))

    # Phase C: Validate predictions (offline — uses collected beam data)
    if corrector is not None:
        validation_results = validate_predictions_offline(
            pairs if pairs else [],
            corrector
        )
    else:
        print("No trained corrector available. Skipping validation.")
        validation_results = []

    # Phase D: Speedup
    speedup_results = {}
    if not args.skip_speedup:
        speedup_results = measure_speedup(kernels, beam_width=args.beam_width)

    # Report
    training_size = len(pairs) if pairs else 0
    if TRAINING_DATA.exists() and not pairs:
        with open(TRAINING_DATA) as f:
            training_size = len(json.load(f))

    report = generate_report(cv_results, validation_results, speedup_results, training_size)

    return report


if __name__ == '__main__':
    main()
