"""
residual_corrector.py — Layer 3: Learned Residual Correction
==============================================================
A lightweight model that learns the residual between ECM predictions and
actual measured times. The corrected prediction is:

    predicted_time = ecm_time * correction_factor(features)

where correction_factor is learned from beam search training data.

Architecture: gradient-boosted decision stumps (no external deps needed).
Alternatively, a simple linear correction on log-space features.

We use TWO correction strategies:
  1. Log-linear: log(actual/predicted) ~ linear(log_features)
  2. Lookup table: binned by (arithmetic_intensity, working_set_bucket)

Usage:
    python3 residual_corrector.py               # train on existing data
    python3 residual_corrector.py --validate     # cross-validate
"""
import sys, os, json, math
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from ecm_cost_model import ECMCostModel, OrinHWModel


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_features(candidate: dict, ecm_pred: dict) -> dict:
    """Extract features for the residual model from a candidate + ECM prediction."""
    flops = candidate.get('compute_ops', candidate.get('flops', 0)) or 0
    mem = candidate.get('memory_bytes', candidate.get('mem_bytes', 0)) or 0
    lds = candidate.get('load_store_bytes', mem) or 0
    n_uops = candidate.get('n_uops', 0) or 0

    gs = candidate.get('global_size', [1, 1, 1])
    ls = candidate.get('local_size', None) or [1, 1, 1]

    total_threads = gs[0] * gs[1] * gs[2]
    threads_per_block = ls[0] * ls[1] * ls[2]

    # Arithmetic intensity
    ai = flops / max(mem, 1)

    # Reuse ratio: total loads vs unique bytes
    reuse = lds / max(mem, 1)

    # Working set bucket (log2)
    ws_log2 = math.log2(max(mem, 1))

    # Grid size bucket
    grid_blocks = total_threads // max(threads_per_block, 1) if threads_per_block > 0 else 1

    # Opts encoding: count each opt type
    opts = candidate.get('opts', [])
    has_tc = any('TC' in str(o) for o in opts)
    has_local = any('LOCAL' in str(o) for o in opts)
    has_upcast = any('UPCAST' in str(o) for o in opts)
    has_unroll = any('UNROLL' in str(o) for o in opts)
    has_group = any('GROUP' in str(o) for o in opts)
    has_thread = any('THREAD' in str(o) for o in opts)
    n_opts = len(opts)

    # ECM prediction features
    ecm_bottleneck = ecm_pred.get('bottleneck', 'unknown')
    ecm_occupancy = ecm_pred.get('occupancy', 0.5)

    return {
        'log_flops': math.log2(max(flops, 1)),
        'log_mem': ws_log2,
        'log_lds': math.log2(max(lds, 1)),
        'log_ai': math.log2(max(ai, 0.01)),
        'reuse_ratio': reuse,
        'log_threads': math.log2(max(total_threads, 1)),
        'log_tpb': math.log2(max(threads_per_block, 1)),
        'log_grid': math.log2(max(grid_blocks, 1)),
        'n_uops': n_uops,
        'n_opts': n_opts,
        'has_tc': float(has_tc),
        'has_local': float(has_local),
        'has_upcast': float(has_upcast),
        'has_unroll': float(has_unroll),
        'has_group': float(has_group),
        'has_thread': float(has_thread),
        'ecm_occupancy': ecm_occupancy,
        'is_compute_bound': float(ecm_bottleneck == 'compute'),
        'is_l2_bound': float('l2' in ecm_bottleneck),
        'is_dram_bound': float('dram' in ecm_bottleneck),
    }


# ── Log-linear residual model ───────────────────────────────────────────────

class LogLinearCorrector:
    """
    Learns: log(actual_time / ecm_time) = w · features + b
    Prediction: corrected_time = ecm_time * exp(w · features + b)

    Trained via closed-form least squares in feature space.
    """

    def __init__(self):
        self.weights = {}
        self.bias = 0.0
        self.feature_names = []

    def train(self, samples: list[dict]):
        """Train on list of {features: dict, log_ratio: float} samples."""
        if not samples:
            return

        self.feature_names = sorted(samples[0]['features'].keys())
        n_features = len(self.feature_names)
        n_samples = len(samples)

        # Build X matrix and y vector
        X = []  # n_samples x (n_features + 1)
        y = []  # n_samples
        for s in samples:
            row = [s['features'][f] for f in self.feature_names] + [1.0]  # bias
            X.append(row)
            y.append(s['log_ratio'])

        # Normal equations: w = (X^T X)^-1 X^T y
        # Since we may have more features than needed, add L2 regularization
        n_cols = n_features + 1
        XtX = [[0.0] * n_cols for _ in range(n_cols)]
        Xty = [0.0] * n_cols

        for i in range(n_samples):
            for j in range(n_cols):
                Xty[j] += X[i][j] * y[i]
                for k in range(n_cols):
                    XtX[j][k] += X[i][j] * X[i][k]

        # Regularization (ridge)
        reg = 0.01 * n_samples
        for j in range(n_features):  # don't regularize bias
            XtX[j][j] += reg

        # Solve via Cholesky-like Gaussian elimination
        w = _solve_linear(XtX, Xty)

        for i, name in enumerate(self.feature_names):
            self.weights[name] = w[i]
        self.bias = w[-1]

    def predict_correction(self, features: dict) -> float:
        """Return multiplicative correction factor."""
        log_ratio = self.bias
        for name in self.feature_names:
            log_ratio += self.weights.get(name, 0.0) * features.get(name, 0.0)
        return math.exp(log_ratio)

    def to_dict(self):
        return {'weights': self.weights, 'bias': self.bias,
                'feature_names': self.feature_names}

    @staticmethod
    def from_dict(d):
        m = LogLinearCorrector()
        m.weights = d['weights']
        m.bias = d['bias']
        m.feature_names = d['feature_names']
        return m


def _solve_linear(A, b):
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    # Augmented matrix
    M = [row[:] + [b[i]] for i, row in enumerate(A)]

    for col in range(n):
        # Partial pivoting
        max_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[max_row] = M[max_row], M[col]

        if abs(M[col][col]) < 1e-12:
            continue

        for row in range(col + 1, n):
            factor = M[row][col] / M[col][col]
            for j in range(col, n + 1):
                M[row][j] -= factor * M[col][j]

    # Back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(M[i][i]) < 1e-12:
            x[i] = 0.0
            continue
        x[i] = M[i][n]
        for j in range(i + 1, n):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]

    return x


# ── Bucket lookup corrector ─────────────────────────────────────────────────

class BucketCorrector:
    """
    Bins candidates by (AI bucket, working set bucket) and learns
    average correction factor per bin.
    """

    AI_BINS = [0.1, 1.0, 10.0, 100.0, 1000.0]  # boundaries
    WS_BINS = [1024, 65536, 262144, 1048576, 4194304, 16777216]  # bytes

    def __init__(self):
        self.corrections = {}  # (ai_bin, ws_bin) -> (sum_ratio, count)
        self.default_correction = 1.0

    def _bin_ai(self, ai):
        for i, boundary in enumerate(self.AI_BINS):
            if ai < boundary:
                return i
        return len(self.AI_BINS)

    def _bin_ws(self, ws):
        for i, boundary in enumerate(self.WS_BINS):
            if ws < boundary:
                return i
        return len(self.WS_BINS)

    def train(self, samples: list[dict]):
        """Train from list of {ai: float, ws_bytes: int, ratio: float}."""
        buckets = defaultdict(list)
        for s in samples:
            ai_bin = self._bin_ai(s['ai'])
            ws_bin = self._bin_ws(s['ws_bytes'])
            buckets[(ai_bin, ws_bin)].append(s['ratio'])

        # Geometric mean of ratios per bucket
        self.corrections = {}
        all_ratios = []
        for key, ratios in buckets.items():
            log_mean = sum(math.log(max(r, 1e-10)) for r in ratios) / len(ratios)
            self.corrections[key] = math.exp(log_mean)
            all_ratios.extend(ratios)

        # Global fallback
        if all_ratios:
            log_mean = sum(math.log(max(r, 1e-10)) for r in all_ratios) / len(all_ratios)
            self.default_correction = math.exp(log_mean)

    def predict_correction(self, ai, ws_bytes):
        ai_bin = self._bin_ai(ai)
        ws_bin = self._bin_ws(ws_bytes)
        return self.corrections.get((ai_bin, ws_bin), self.default_correction)


# ── Combined corrector ───────────────────────────────────────────────────────

class ResidualCorrector:
    """
    Combined residual corrector: averages log-linear and bucket predictions.
    Provides the corrected ECM cost function.
    """

    def __init__(self, ecm_model: ECMCostModel = None):
        self.ecm = ecm_model or ECMCostModel()
        self.log_linear = LogLinearCorrector()
        self.bucket = BucketCorrector()
        self.trained = False

    def train_from_file(self, json_path: str):
        """Load training data and train both correctors."""
        with open(json_path) as f:
            data = json.load(f)
        self.train(data)

    def train(self, training_pairs: list[dict]):
        """Train from (features, actual_time, predicted_time) pairs."""
        from ecm_validate import ecm_predict_from_candidate

        ll_samples = []
        bucket_samples = []

        for pair in training_pairs:
            actual_us = pair.get('actual_us', pair.get('actual_time_s', 0) * 1e6)

            # Get ECM prediction
            if 'predicted_us' in pair:
                pred_us = pair['predicted_us']
            else:
                ecm_pred = ecm_predict_from_candidate(self.ecm, pair)
                pred_us = ecm_pred['time_us']

            if actual_us <= 0 or pred_us <= 0 or math.isinf(actual_us):
                continue

            ratio = actual_us / pred_us

            # Features for log-linear
            if 'predicted_us' not in pair:
                ecm_pred = ecm_predict_from_candidate(self.ecm, pair)
            else:
                ecm_pred = {'bottleneck': 'unknown', 'occupancy': 0.5}
            features = extract_features(pair, ecm_pred)

            ll_samples.append({
                'features': features,
                'log_ratio': math.log(ratio),
            })

            # For bucket
            flops = pair.get('compute_ops', pair.get('flops', 0)) or 0
            mem = pair.get('memory_bytes', pair.get('mem_bytes', 0)) or 0
            ai = flops / max(mem, 1)
            bucket_samples.append({
                'ai': ai,
                'ws_bytes': mem,
                'ratio': ratio,
            })

        if not ll_samples:
            print("Warning: no valid training samples")
            return

        self.log_linear.train(ll_samples)
        self.bucket.train(bucket_samples)
        self.trained = True

        print(f"[ResidualCorrector] Trained on {len(ll_samples)} samples")
        print(f"  Log-linear bias: {self.log_linear.bias:.3f}")
        top_weights = sorted(self.log_linear.weights.items(),
                             key=lambda x: abs(x[1]), reverse=True)[:5]
        for name, w in top_weights:
            print(f"    {name:20s}: {w:+.4f}")
        print(f"  Bucket corrections: {len(self.bucket.corrections)} bins")

    def predict(self, candidate: dict) -> float:
        """Predict kernel time in seconds using ECM + residual correction."""
        from ecm_validate import ecm_predict_from_candidate

        # Normalize key names (training data may use 'flops'/'mem_bytes')
        c = dict(candidate)
        if 'compute_ops' not in c and 'flops' in c:
            c['compute_ops'] = c['flops']
        if 'memory_bytes' not in c and 'mem_bytes' in c:
            c['memory_bytes'] = c['mem_bytes']
        if 'load_store_bytes' not in c:
            c['load_store_bytes'] = c.get('memory_bytes', 0)
        if 'n_uops' not in c:
            c['n_uops'] = 0
        if 'global_size' not in c:
            c['global_size'] = [1, 1, 1]

        ecm_pred = ecm_predict_from_candidate(self.ecm, c)
        ecm_time_s = ecm_pred['time_s']

        if not self.trained:
            return ecm_time_s

        features = extract_features(candidate, ecm_pred)

        # Log-linear correction
        ll_factor = self.log_linear.predict_correction(features)

        # Bucket correction
        flops = candidate.get('compute_ops', 0) or 0
        mem = candidate.get('memory_bytes', 0) or 0
        ai = flops / max(mem, 1)
        bucket_factor = self.bucket.predict_correction(ai, mem)

        # Geometric mean of both corrections, capped to prevent runaway
        combined_factor = math.sqrt(ll_factor * bucket_factor)
        combined_factor = max(0.01, min(combined_factor, 100.0))

        # Add launch overhead floor (GPU kernel launch ~10-15µs on Orin)
        ecm_time_with_launch = max(ecm_time_s, 10e-6)

        return ecm_time_with_launch * combined_factor

    def save(self, path: str):
        data = {
            'log_linear': self.log_linear.to_dict(),
            'bucket_corrections': {str(k): v for k, v in self.bucket.corrections.items()},
            'bucket_default': self.bucket.default_correction,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[ResidualCorrector] Saved to {path}")

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.log_linear = LogLinearCorrector.from_dict(data['log_linear'])
        self.bucket.corrections = {eval(k): v for k, v in data['bucket_corrections'].items()}
        self.bucket.default_correction = data['bucket_default']
        self.trained = True


# ── Cross-validation ─────────────────────────────────────────────────────────

def cross_validate(training_data: list[dict], n_folds=5):
    """K-fold cross-validation of the corrector."""
    import random
    random.seed(42)
    indices = list(range(len(training_data)))
    random.shuffle(indices)

    fold_size = len(indices) // n_folds
    results = []

    for fold in range(n_folds):
        test_idx = set(indices[fold * fold_size:(fold + 1) * fold_size])
        train = [training_data[i] for i in range(len(training_data)) if i not in test_idx]
        test = [training_data[i] for i in test_idx]

        if not train or not test:
            continue

        corrector = ResidualCorrector()
        corrector.train(train)

        # Evaluate
        errors_ecm = []
        errors_corrected = []
        for t in test:
            actual_us = t.get('actual_us', t.get('actual_time_s', 0) * 1e6)
            pred_us = t.get('predicted_us', 0)
            if actual_us <= 0 or pred_us <= 0:
                continue

            ecm_err = abs(pred_us - actual_us) / actual_us
            errors_ecm.append(ecm_err)

            corr_time = corrector.predict(t) * 1e6
            corr_err = abs(corr_time - actual_us) / actual_us
            errors_corrected.append(corr_err)

        if errors_ecm:
            results.append({
                'fold': fold,
                'n_test': len(errors_ecm),
                'ecm_mape': sum(errors_ecm) / len(errors_ecm) * 100,
                'corrected_mape': sum(errors_corrected) / len(errors_corrected) * 100,
            })

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    log_dir = Path(__file__).parent / 'results' / 'beam_logs'
    training_path = log_dir / 'ecm_training_data.json'

    if not training_path.exists():
        print("No training data found. Run ecm_validate.py first.")
        sys.exit(1)

    with open(training_path) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} training pairs")

    # Train
    corrector = ResidualCorrector()
    corrector.train(data)

    # Save model
    model_path = Path(__file__).parent / 'results' / 'residual_model.json'
    corrector.save(str(model_path))

    # Cross-validate
    if '--validate' in sys.argv or True:  # always validate
        print("\n" + "=" * 60)
        print("Cross-validation (5-fold)")
        print("=" * 60)

        cv_results = cross_validate(data)
        for r in cv_results:
            print(f"  Fold {r['fold']}: ECM MAPE={r['ecm_mape']:.1f}% -> "
                  f"Corrected MAPE={r['corrected_mape']:.1f}% "
                  f"(n={r['n_test']})")

        if cv_results:
            avg_ecm = sum(r['ecm_mape'] for r in cv_results) / len(cv_results)
            avg_corr = sum(r['corrected_mape'] for r in cv_results) / len(cv_results)
            print(f"\n  Average: ECM {avg_ecm:.1f}% -> Corrected {avg_corr:.1f}%")
            improvement = (avg_ecm - avg_corr) / avg_ecm * 100
            print(f"  Improvement: {improvement:+.1f}%")


if __name__ == '__main__':
    main()
