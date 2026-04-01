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

def _parse_opts(opts: list) -> dict:
    """Extract lightweight schedule features from tinygrad opt strings."""
    counts = {'LOCAL': 0, 'UPCAST': 0, 'GROUP': 0, 'UNROLL': 0, 'THREAD': 0}
    sizes = {'LOCAL': [], 'UPCAST': [], 'GROUP': [], 'UNROLL': [], 'THREAD': []}

    for opt in opts:
        parts = str(opt).split()
        if not parts:
            continue
        kind = parts[0].upper()
        if kind not in counts:
            continue
        counts[kind] += 1
        if len(parts) >= 3:
            try:
                sizes[kind].append(int(parts[2]))
            except ValueError:
                pass

    def product(vals):
        out = 1
        for val in vals:
            out *= val
        return out

    return {
        'counts': counts,
        'max_local': max(sizes['LOCAL'], default=1),
        'max_upcast': max(sizes['UPCAST'], default=1),
        'max_group': max(sizes['GROUP'], default=1),
        'local_volume': product(sizes['LOCAL']) if sizes['LOCAL'] else 1,
        'upcast_volume': product(sizes['UPCAST']) if sizes['UPCAST'] else 1,
        'group_volume': product(sizes['GROUP']) if sizes['GROUP'] else 1,
    }

def extract_features(candidate: dict, ecm_pred: dict) -> dict:
    """Extract features for the residual model from a candidate + ECM prediction.

    Gap #6: Enriched features beyond (compute_ops, memory_bytes, n_uops):
    - Tile dimensions and counts (from opts)
    - Occupancy (from ECM prediction)
    - Working set / L2 ratio
    - TC usage flag
    - Grid dimensions
    - Instruction overhead metric
    """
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

    working_set = candidate.get('working_set', ecm_pred.get('working_set_bytes', mem)) or mem
    ws_log2 = math.log2(max(working_set, 1))

    # Grid size
    grid_blocks = math.ceil(total_threads / max(threads_per_block, 1)) if threads_per_block > 0 else 1

    # Opts encoding: count each opt type
    opts = candidate.get('opts', [])
    has_tc = candidate.get('uses_tensor_cores', any('TC' in str(o) for o in opts))
    has_local = any('LOCAL' in str(o) for o in opts)
    has_upcast = any('UPCAST' in str(o) for o in opts)
    has_unroll = any('UNROLL' in str(o) for o in opts)
    has_group = any('GROUP' in str(o) for o in opts)
    has_thread = any('THREAD' in str(o) for o in opts)
    n_opts = len(opts)
    opt_meta = _parse_opts(opts)

    op_type = candidate.get('op_type', 'unknown')

    # ECM prediction features
    ecm_bottleneck = ecm_pred.get('bottleneck', 'unknown')
    ecm_occupancy = ecm_pred.get('occupancy', 0.5)

    # --- Gap #6: NEW enriched features ---
    # Working set / L2 ratio (critical for cache residency prediction)
    working_set = ecm_pred.get('working_set_bytes', working_set)
    l2_size = 4194304  # 4MB Orin L2
    ws_l2_ratio = working_set / max(l2_size, 1)

    # Read fraction from ECM
    read_fraction = ecm_pred.get('read_fraction', 0.7)

    # Tile dimensions from opts (if parsed)
    opts_info = ecm_pred.get('opts_info', {})
    tile_dims = opts_info.get('tile', {})
    n_tile_axes = len(tile_dims)
    max_tile = max(tile_dims.values()) if tile_dims else 0
    tile_volume = 1
    for v in tile_dims.values():
        tile_volume *= v

    # Instruction overhead: n_uops relative to compute
    uops_per_flop = n_uops / max(flops, 1) if flops > 0 else 0

    # Effective bandwidth from ECM
    eff_bw = ecm_pred.get('eff_bandwidth_gbps', 100.0)

    # Latency penalty from ECM
    lat_penalty = ecm_pred.get('latency_penalty', 1.0)

    warp_util = min(threads_per_block, 32) / 32.0 if threads_per_block > 0 else 0.0
    grid_per_sm = grid_blocks / 16.0
    mem_per_thread = lds / max(total_threads, 1)
    flops_per_block = flops / max(grid_blocks, 1)
    uops_per_block = n_uops / max(grid_blocks, 1)

    # Register/smem info (if available from beam_instrument)
    regs = candidate.get('regs_per_thread', 32)
    smem = candidate.get('smem_bytes', 0)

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
        'n_local_opts': float(opt_meta['counts']['LOCAL']),
        'n_upcast_opts': float(opt_meta['counts']['UPCAST']),
        'n_group_opts': float(opt_meta['counts']['GROUP']),
        'n_unroll_opts': float(opt_meta['counts']['UNROLL']),
        'n_thread_opts': float(opt_meta['counts']['THREAD']),
        'is_matmul': float(op_type in ('matmul', 'matmul_tc')),
        'is_elementwise': float(op_type == 'elementwise'),
        'is_reduce': float(op_type == 'reduce'),
        'is_mixed': float(op_type == 'mixed'),
        'ecm_occupancy': ecm_occupancy,
        'is_compute_bound': float(ecm_bottleneck == 'compute'),
        'is_l2_bound': float('l2' in ecm_bottleneck),
        'is_dram_bound': float('dram' in ecm_bottleneck),
        # New enriched features (Gap #6)
        'ws_l2_ratio': min(ws_l2_ratio, 100.0),
        'log_ws_l2_ratio': math.log2(max(ws_l2_ratio, 0.001)),
        'read_fraction': read_fraction,
        'n_tile_axes': float(n_tile_axes),
        'log_max_tile': math.log2(max(max_tile, 1)),
        'log_tile_volume': math.log2(max(tile_volume, 1)),
        'log_uops_per_flop': math.log2(max(uops_per_flop, 1e-10)),
        'log_eff_bw': math.log2(max(eff_bw, 0.01)),
        'latency_penalty': lat_penalty,
        'warp_utilization': warp_util,
        'grid_per_sm': grid_per_sm,
        'log_mem_per_thread': math.log2(max(mem_per_thread, 1e-6)),
        'log_flops_per_block': math.log2(max(flops_per_block, 1)),
        'log_uops_per_block': math.log2(max(uops_per_block, 1e-6)),
        'log_block_x': math.log2(max(ls[0], 1)),
        'log_block_y': math.log2(max(ls[1], 1)),
        'log_block_z': math.log2(max(ls[2], 1)),
        'log_max_local_opt': math.log2(max(opt_meta['max_local'], 1)),
        'log_max_upcast_opt': math.log2(max(opt_meta['max_upcast'], 1)),
        'log_max_group_opt': math.log2(max(opt_meta['max_group'], 1)),
        'log_local_volume': math.log2(max(opt_meta['local_volume'], 1)),
        'log_upcast_volume': math.log2(max(opt_meta['upcast_volume'], 1)),
        'log_group_volume': math.log2(max(opt_meta['group_volume'], 1)),
        'log_regs': math.log2(max(regs, 1)),
        'log_smem': math.log2(max(smem, 1)),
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
        """Predict correction with interpolation between adjacent buckets."""
        ai_bin = self._bin_ai(ai)
        ws_bin = self._bin_ws(ws_bytes)
        exact = self.corrections.get((ai_bin, ws_bin))
        if exact is not None:
            return exact
        # Try neighboring buckets and average
        neighbors = []
        for da in [-1, 0, 1]:
            for dw in [-1, 0, 1]:
                nb = self.corrections.get((ai_bin + da, ws_bin + dw))
                if nb is not None:
                    neighbors.append(nb)
        if neighbors:
            # Geometric mean of neighbors
            log_mean = sum(math.log(max(n, 1e-10)) for n in neighbors) / len(neighbors)
            return math.exp(log_mean)
        return self.default_correction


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

            # Always recompute ECM metadata when we have enough raw features.
            # The exported training data carries predicted_us for accuracy
            # reporting, but the corrector still needs the full ECM side-channel
            # features (occupancy, working set, bandwidth, latency penalty).
            can_recompute = all(k in pair for k in ('compute_ops', 'memory_bytes', 'load_store_bytes'))
            if can_recompute:
                ecm_pred = ecm_predict_from_candidate(self.ecm, pair)
            else:
                ecm_pred = {
                    'bottleneck': pair.get('bottleneck', 'unknown'),
                    'occupancy': pair.get('occupancy', 0.5),
                    'working_set_bytes': pair.get('working_set', pair.get('memory_bytes', pair.get('mem_bytes', 0))),
                    'read_fraction': pair.get('read_fraction', 0.7),
                    'eff_bandwidth_gbps': pair.get('eff_bandwidth_gbps', 100.0),
                    'latency_penalty': pair.get('latency_penalty', 1.0),
                }
            features = extract_features(pair, ecm_pred)

            ll_samples.append({
                'features': features,
                'log_ratio': math.log(ratio),
            })

            # For bucket
            flops = pair.get('compute_ops', pair.get('flops', 0)) or 0
            mem = pair.get('working_set', pair.get('memory_bytes', pair.get('mem_bytes', 0))) or 0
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

        # Evaluate whether bucket correction helps: compute training-set error
        # for log-linear-only vs combined, decide whether to use buckets
        self._use_buckets = self._should_use_buckets(ll_samples, bucket_samples)

        # Cross-validate: if the ENTIRE corrector hurts, disable it
        self._correction_disabled = self._check_correction_hurts(ll_samples, bucket_samples)

        print(f"[ResidualCorrector] Trained on {len(ll_samples)} samples")
        if self._correction_disabled:
            print(f"  *** CORRECTOR DISABLED — cross-val shows it hurts accuracy ***")
        else:
            print(f"  Log-linear bias: {self.log_linear.bias:.3f}")
            print(f"  Bucket correction: {'enabled' if self._use_buckets else 'DISABLED (adds noise)'}")
            top_weights = sorted(self.log_linear.weights.items(),
                                 key=lambda x: abs(x[1]), reverse=True)[:5]
            for name, w in top_weights:
                print(f"    {name:20s}: {w:+.4f}")
        print(f"  Bucket corrections: {len(self.bucket.corrections)} bins")

    def _should_use_buckets(self, ll_samples, bucket_samples):
        """Return True if bucket correction reduces error, False if it adds noise."""
        if len(ll_samples) < 20:
            return False
        # Compute MAPE for log-linear-only vs combined on training set
        ll_errors = []
        combined_errors = []
        for i, s in enumerate(ll_samples):
            actual_log_ratio = s['log_ratio']
            ll_pred = self.log_linear.predict_correction(s['features'])
            ll_err = abs(math.log(ll_pred) - actual_log_ratio)
            ll_errors.append(ll_err)

            bs = bucket_samples[i]
            bucket_pred = self.bucket.predict_correction(bs['ai'], bs['ws_bytes'])
            combined_pred = math.sqrt(ll_pred * bucket_pred)
            combined_err = abs(math.log(combined_pred) - actual_log_ratio)
            combined_errors.append(combined_err)

        ll_mape = sum(ll_errors) / len(ll_errors)
        combined_mape = sum(combined_errors) / len(combined_errors)
        # Only use buckets if they improve by at least 5%
        return combined_mape < ll_mape * 0.95

    def _check_correction_hurts(self, ll_samples, bucket_samples):
        """K-fold cross-val: return True if correction increases MAPE vs raw ECM."""
        import random
        if len(ll_samples) < 30:
            return False

        rng = random.Random(42)
        indices = list(range(len(ll_samples)))
        rng.shuffle(indices)
        n_folds = 5
        fold_size = len(indices) // n_folds

        ecm_mapes = []
        corr_mapes = []
        for fold in range(n_folds):
            test_idx = set(indices[fold * fold_size:(fold + 1) * fold_size])
            if not test_idx:
                continue

            # Train a fresh corrector on the training fold
            train_ll = [ll_samples[i] for i in range(len(ll_samples)) if i not in test_idx]
            train_bk = [bucket_samples[i] for i in range(len(bucket_samples)) if i not in test_idx]
            test_ll = [ll_samples[i] for i in test_idx]
            test_bk = [bucket_samples[i] for i in test_idx]

            if not train_ll or not test_ll:
                continue

            fold_ll = LogLinearCorrector()
            fold_ll.train(train_ll)
            fold_bk = BucketCorrector()
            fold_bk.train(train_bk)

            for i, s in enumerate(test_ll):
                actual_ratio = math.exp(s['log_ratio'])  # actual_time / ecm_time
                # MAPE = |predicted - actual| / actual = |ecm/actual - 1| = |1/ratio - 1|
                ecm_mapes.append(abs(1.0 / actual_ratio - 1.0) if actual_ratio > 0 else 1.0)

                ll_pred = fold_ll.predict_correction(s['features'])
                if self._use_buckets:
                    bk_pred = fold_bk.predict_correction(test_bk[i]['ai'], test_bk[i]['ws_bytes'])
                    combined = math.sqrt(ll_pred * bk_pred)
                else:
                    combined = ll_pred
                combined = max(0.01, min(combined, 100.0))
                # Corrected MAPE = |corrected - actual| / actual = |combined/ratio - 1|
                corr_mapes.append(abs(combined / actual_ratio - 1.0))

        if not ecm_mapes:
            return False

        ecm_avg = sum(ecm_mapes) / len(ecm_mapes)
        corr_avg = sum(corr_mapes) / len(corr_mapes)
        # Disable if correction is worse or negligible improvement (<5%)
        return corr_avg >= ecm_avg * 0.95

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
        if 'local_size' not in c:
            c['local_size'] = [1, 1, 1]

        ecm_pred = ecm_predict_from_candidate(self.ecm, c)
        ecm_time_s = ecm_pred['time_s']

        if not self.trained or getattr(self, '_correction_disabled', False):
            return ecm_time_s

        features = extract_features(c, ecm_pred)

        # Log-linear correction
        ll_factor = self.log_linear.predict_correction(features)

        # Bucket correction (only if it was determined to help during training)
        if getattr(self, '_use_buckets', True):
            flops = c.get('compute_ops', 0) or 0
            mem = c.get('working_set', c.get('memory_bytes', 0)) or 0
            ai = flops / max(mem, 1)
            bucket_factor = self.bucket.predict_correction(ai, mem)
            # Geometric mean of both corrections, capped to prevent runaway
            combined_factor = math.sqrt(ll_factor * bucket_factor)
        else:
            combined_factor = ll_factor

        combined_factor = max(0.01, min(combined_factor, 100.0))

        # Add launch overhead floor (GPU kernel launch ~10-15µs on Orin)
        ecm_time_with_launch = max(ecm_time_s, 10e-6)

        return ecm_time_with_launch * combined_factor

    def save(self, path: str):
        data = {
            'log_linear': self.log_linear.to_dict(),
            'bucket_corrections': {str(k): v for k, v in self.bucket.corrections.items()},
            'bucket_default': self.bucket.default_correction,
            'use_buckets': getattr(self, '_use_buckets', True),
            'correction_disabled': getattr(self, '_correction_disabled', False),
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[ResidualCorrector] Saved to {path}")

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.log_linear = LogLinearCorrector.from_dict(data['log_linear'])
        # Parse string tuple keys safely (they're stored as "(int, int)")
        self.bucket.corrections = {}
        for k, v in data['bucket_corrections'].items():
            # Parse "(a, b)" format without eval
            stripped = k.strip('() ')
            parts = [int(x.strip()) for x in stripped.split(',')]
            self.bucket.corrections[tuple(parts)] = v
        self.bucket.default_correction = data['bucket_default']
        self._use_buckets = data.get('use_buckets', True)
        self._correction_disabled = data.get('correction_disabled', False)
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
