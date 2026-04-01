"""
pairwise_ranker.py — Phase 1C: Pairwise Ranking Cost Model
=============================================================
Learns to rank kernel candidates by predicting "A is faster than B"
from feature differences, rather than predicting absolute runtime.

This directly optimizes Spearman ρ (the ranking metric) instead of
MAPE (the pointwise metric that Phase 0's residual corrector targets).

Key insight from Phase 0 root cause analysis:
  All candidates for the same kernel have IDENTICAL flops and memory_bytes.
  What varies is opts, block_size, grid_size, n_uops. A pointwise model
  that predicts absolute time cannot distinguish these — but a pairwise
  model that sees the DIFFERENCE in features between two candidates can.

Architecture:
  1. Feature extraction per candidate (reuses Phase 0's extract_features)
  2. Pairwise feature: f(A) - f(B) for each feature dimension
  3. Logistic regression on pairwise features: P(A < B) = σ(w · (f(A) - f(B)))
  4. Ranking by tournament: score(A) = Σ_B P(A < B) over comparison set

Training data: beam search logs where we know actual_time for each candidate.
Each log with N candidates gives N*(N-1)/2 pairwise training samples.

Usage:
    from pairwise_ranker import PairwiseRanker, RankingPipeline
    ranker = PairwiseRanker()
    ranker.train_from_beam_logs('results/beam_logs/')
    ranked = ranker.rank(candidates)  # sorted best-first
"""
import sys, os, json, math, glob, random
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'phase0-hw-model'))
from ecm_cost_model import ECMCostModel
from ecm_validate import ecm_predict_from_candidate, _parse_tile_dims


# ── Feature extraction (shared with Phase 0, extended for ranking) ───────────

# Features that DIFFERENTIATE within a kernel (same flops/mem across candidates)
RANKING_FEATURES = [
    # ECM predicted time — carries Phase 0 global calibration into ranking
    'log_ecm_time',
    # Block/grid shape (PRIMARY ranking signals from Phase 0 analysis)
    'log_tpb',             # threads per block
    'log_grid',            # grid blocks
    'log_block_x',         # block dim x
    'log_block_y',         # block dim y
    'log_block_z',         # block dim z
    # Instruction-level
    'n_uops',              # UOp count (varies 5x across candidates)
    'log_uops_per_block',  # per-block instruction density
    'log_total_uops',      # grid * n_uops — total instruction work
    # Opts encoding
    'n_opts',              # total optimization steps applied
    'n_local_opts',
    'n_upcast_opts',
    'n_group_opts',
    'n_unroll_opts',
    'n_thread_opts',
    'has_tc',
    'has_local',
    'has_upcast',
    'has_unroll',
    'has_group',
    'has_thread',
    # Tile sizes from opts
    'log_max_local_opt',
    'log_max_upcast_opt',
    'log_max_group_opt',
    'log_local_volume',
    'log_upcast_volume',
    'log_group_volume',
    # Derived metrics
    'warp_utilization',    # fraction of warp filled
    'grid_per_sm',         # blocks per SM
    'blocks_per_sm',       # grid_blocks / sm_count
    'ecm_occupancy',       # computed occupancy
    'log_mem_per_thread',  # memory per thread
    'log_flops_per_block', # compute per block
    # Register/smem (if available)
    'log_regs',
    'log_smem',
]

# Features that are CONSTANT within a kernel (useful for family splitting, not ranking)
KERNEL_FEATURES = [
    'log_flops',
    'log_mem',
    'log_ai',
    'is_matmul',
    'is_elementwise',
    'is_reduce',
    'is_mixed',
    'has_tc',  # also appears above — TC can vary within a kernel if TC opt is optional
]


def classify_candidate_family(candidate: dict) -> str:
    """Classify a candidate into a coarse kernel family for specialized models."""
    flops = candidate.get('compute_ops', candidate.get('flops', 0)) or 0
    mem = candidate.get('memory_bytes', candidate.get('mem_bytes', 0)) or 0
    opts = candidate.get('opts', []) or []
    has_tc = candidate.get('uses_tensor_cores', any('TC' in str(o) for o in opts))
    ai = flops / max(mem, 1)

    if has_tc or ai > 10:
        return 'matmul'
    if ai < 1:
        return 'elementwise'
    return 'mixed'


def extract_ranking_features(candidate: dict, ecm_model: ECMCostModel) -> dict:
    """Extract full feature vector for a candidate.

    Returns dict of feature_name -> float. Uses the Phase 0 feature
    extraction but adds ranking-specific features including the ECM
    predicted time itself (critical for anchoring the ranking).
    """
    c = dict(candidate)
    # Normalize keys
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

    # Get ECM prediction (for occupancy, bandwidth, etc.)
    ecm_pred = ecm_predict_from_candidate(ecm_model, c)

    # Import Phase 0's feature extractor
    from residual_corrector import extract_features
    feats = extract_features(c, ecm_pred)

    # Add ECM predicted time as a ranking feature — this carries the
    # global calibration from Phase 0 into the pairwise model
    ecm_time_us = ecm_pred.get('time_us', 0.0)
    feats['log_ecm_time'] = math.log2(max(ecm_time_us, 0.01))
    feats['ecm_time_us'] = ecm_time_us

    # Add interaction features that matter for within-kernel ranking
    gs = c.get('global_size', [1, 1, 1]) or [1, 1, 1]
    ls = c.get('local_size', [1, 1, 1]) or [1, 1, 1]
    tpb = max(ls[0] * ls[1] * ls[2], 1)
    grid = max(math.ceil((gs[0] * gs[1] * gs[2]) / tpb), 1)

    # Grid * n_uops interaction: total instruction work
    n_uops = c.get('n_uops', 0) or 0
    feats['log_total_uops'] = math.log2(max(grid * n_uops, 1))

    # Blocks / SM — key for scheduling overhead
    feats['blocks_per_sm'] = grid / max(ecm_model.hw.sm_count, 1)

    return feats


# ── Pairwise logistic regression ────────────────────────────────────────────

class PairwiseRanker:
    """
    Learns pairwise preferences: P(A faster than B) = σ(w · (f(A) - f(B))).

    This is equivalent to a Bradley-Terry model with features:
      strength(A) = w · f(A)
      P(A beats B) = σ(strength(A) - strength(B))

    Training: logistic regression with L2 regularization.
    Inference: rank by strength(A) = w · f(A).
    """

    def __init__(self, features: list[str] = None, reg_lambda: float = 0.01):
        self.features = features or RANKING_FEATURES
        self.weights = {}
        self.bias = 0.0
        self.reg_lambda = reg_lambda
        self.trained = False

        # Per-family models
        self._family_models = {}  # family -> (weights, bias)

    def train_from_beam_logs(self, beam_dir: str, max_logs: int = 500):
        """Train from beam search JSON logs."""
        log_files = sorted(glob.glob(os.path.join(beam_dir, 'beam_*.json')))
        if not log_files:
            print(f"[PairwiseRanker] No beam logs in {beam_dir}")
            return

        ecm = ECMCostModel()

        # Collect pairwise samples per kernel family
        all_samples = []
        family_samples = defaultdict(list)

        for log_path in log_files[:max_logs]:
            with open(log_path) as f:
                data = json.load(f)

            candidates = data.get('candidates', [])
            if len(candidates) < 2:
                continue

            # Extract features for all candidates in this log
            feats = []
            times = []
            family = 'unknown'

            for c in candidates:
                actual_s = c.get('actual_time_s', 0)
                if actual_s <= 0 or math.isinf(actual_s):
                    continue

                f_dict = extract_ranking_features(c, ecm)
                feats.append(f_dict)
                times.append(actual_s)

                # Classify family
                family = classify_candidate_family(c)

            if len(feats) < 2:
                continue

            # Generate pairwise samples (subsample to avoid O(n^2) blowup)
            pairs = self._generate_pairs(feats, times, max_pairs=500)
            all_samples.extend(pairs)
            family_samples[family].extend(pairs)

        if not all_samples:
            print("[PairwiseRanker] No valid training pairs")
            return

        # Train global model
        self.weights, self.bias = self._train_logistic(
            all_samples, self.features, self.reg_lambda)
        self.trained = True

        print(f"[PairwiseRanker] Trained on {len(all_samples)} pairs "
              f"from {min(len(log_files), max_logs)} logs")

        # Train per-family models
        for fam, samples in family_samples.items():
            if len(samples) >= 50:
                w, b = self._train_logistic(samples, self.features, self.reg_lambda)
                self._family_models[fam] = (w, b)
                print(f"  Family '{fam}': {len(samples)} pairs")

        # Print top features by |weight|
        top = sorted(self.weights.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        print(f"\n  Top features:")
        for name, w in top:
            print(f"    {name:25s}: {w:+.4f}")

    def _generate_pairs(self, feats: list[dict], times: list[float],
                        max_pairs: int = 200) -> list[dict]:
        """Generate pairwise training samples from a single beam log.

        Each sample: {feat_diff: dict, label: 1 if A faster, 0 if B faster}

        Subsamples to max_pairs if the full O(n^2) set is too large.
        Ensures balanced classes and focuses on informative pairs
        (avoid comparing near-identical times).
        """
        n = len(feats)
        pairs = []

        # All possible pairs
        indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

        # Subsample if too many
        if len(indices) > max_pairs:
            rng = random.Random(42)
            indices = rng.sample(indices, max_pairs)

        for i, j in indices:
            time_i, time_j = times[i], times[j]

            # Skip near-ties (< 5% difference) — uninformative
            ratio = max(time_i, time_j) / max(min(time_i, time_j), 1e-12)
            if ratio < 1.05:
                continue

            # Feature difference: f(i) - f(j)
            diff = {}
            for feat in self.features:
                fi = feats[i].get(feat, 0.0) or 0.0
                fj = feats[j].get(feat, 0.0) or 0.0
                diff[feat] = fi - fj

            # Label: 1 if i is faster (lower time)
            label = 1.0 if time_i < time_j else 0.0

            pairs.append({'diff': diff, 'label': label})

        return pairs

    def _train_logistic(self, samples: list[dict], features: list[str],
                        reg_lambda: float) -> tuple[dict, float]:
        """Train logistic regression via L-BFGS-style batch optimization.

        Uses numpy for vectorized gradient computation.
        P(label=1 | diff) = σ(w · diff + b)
        Loss = -Σ [y log(p) + (1-y) log(1-p)] + λ ||w||²
        """
        import numpy as np

        n_samples = len(samples)
        if n_samples == 0:
            return {f: 0.0 for f in features}, 0.0

        n_features = len(features)

        # Build data matrices (vectorized)
        X = np.zeros((n_samples, n_features), dtype=np.float64)
        y = np.zeros(n_samples, dtype=np.float64)

        for i, s in enumerate(samples):
            diff = s['diff']
            for j, f in enumerate(features):
                X[i, j] = diff.get(f, 0.0) or 0.0
            y[i] = s['label']

        # Normalize features for stable training
        std = X.std(axis=0)
        std[std < 1e-10] = 1.0
        mean = X.mean(axis=0)
        X = (X - mean) / std

        # Initialize
        w = np.zeros(n_features + 1, dtype=np.float64)  # +1 for bias

        # SGD with momentum (vectorized)
        lr = 0.1
        momentum = 0.9
        n_epochs = 150
        batch_size = min(1024, n_samples)
        v = np.zeros_like(w)

        rng = np.random.RandomState(42)

        for epoch in range(n_epochs):
            perm = rng.permutation(n_samples)

            for batch_start in range(0, n_samples, batch_size):
                idx = perm[batch_start:batch_start + batch_size]
                bs = len(idx)

                Xb = X[idx]
                yb = y[idx]

                # Forward
                z = Xb @ w[:n_features] + w[n_features]
                z = np.clip(z, -20, 20)
                p = 1.0 / (1.0 + np.exp(-z))

                # Gradient
                err = p - yb  # (bs,)
                gw = np.zeros(n_features + 1)
                gw[:n_features] = (Xb.T @ err) / bs + reg_lambda * w[:n_features]
                gw[n_features] = err.mean()

                # Momentum update
                v = momentum * v - lr * gw
                w += v

            # Decay LR
            if (epoch + 1) % 50 == 0:
                lr *= 0.5

        # Un-normalize weights: w_orig = w_norm / std, b_orig = b - sum(w_norm * mean / std)
        w_orig = w[:n_features] / std
        b_orig = w[n_features] - np.sum(w[:n_features] * mean / std)

        weights = {f: float(w_orig[j]) for j, f in enumerate(features)}
        return weights, float(b_orig)

    def score(self, candidate: dict, ecm_model: ECMCostModel = None,
              family: str = None) -> float:
        """
        Compute ranking score for a candidate. Lower = predicted faster.

        score(A) = -(w · f(A) + b)
        The negation makes lower score = higher probability of being fastest.
        """
        if not self.trained:
            return 0.0

        if ecm_model is None:
            ecm_model = ECMCostModel()

        feats = extract_ranking_features(candidate, ecm_model)

        # Use family model if available
        w, b = self.weights, self.bias
        if family is None:
            family = classify_candidate_family(candidate)
        if family and family in self._family_models:
            w, b = self._family_models[family]

        z = b
        for f in self.features:
            z += w.get(f, 0.0) * feats.get(f, 0.0)

        # Negate: higher z means "more likely to be faster than others"
        # so lower score = better candidate
        return -z

    def score_many(self, candidates: list[dict], ecm_model: ECMCostModel = None,
                   families: list[str] = None) -> list[float]:
        """Vectorized scoring for a batch of candidates."""
        import numpy as np

        if not self.trained:
            return [0.0] * len(candidates)

        if ecm_model is None:
            ecm_model = ECMCostModel()

        if families is None:
            families = [classify_candidate_family(candidate) for candidate in candidates]

        scores = np.zeros(len(candidates), dtype=np.float64)
        groups = defaultdict(list)
        for idx, family in enumerate(families):
            groups[family if family in self._family_models else '__global__'].append(idx)

        for group_name, indices in groups.items():
            weights, bias = (self.weights, self.bias) if group_name == '__global__' else self._family_models[group_name]
            X = np.zeros((len(indices), len(self.features)), dtype=np.float64)
            for row, idx in enumerate(indices):
                feats = extract_ranking_features(candidates[idx], ecm_model)
                for col, feature in enumerate(self.features):
                    X[row, col] = feats.get(feature, 0.0) or 0.0
            w = np.array([weights.get(feature, 0.0) for feature in self.features], dtype=np.float64)
            scores[np.array(indices)] = -(X @ w + bias)

        return scores.tolist()

    def rank(self, candidates: list[dict], ecm_model: ECMCostModel = None,
             family: str = None) -> list[dict]:
        """Rank candidates by predicted performance (best first)."""
        if not self.trained:
            return candidates

        if ecm_model is None:
            ecm_model = ECMCostModel()

        for c in candidates:
            c['ranking_score'] = self.score(c, ecm_model, family)

        return sorted(candidates, key=lambda c: c['ranking_score'])

    def save(self, path: str):
        data = {
            'features': self.features,
            'weights': self.weights,
            'bias': self.bias,
            'family_models': {
                fam: {'weights': w, 'bias': b}
                for fam, (w, b) in self._family_models.items()
            },
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.features = data['features']
        self.weights = data['weights']
        self.bias = data['bias']
        self._family_models = {
            fam: (m['weights'], m['bias'])
            for fam, m in data.get('family_models', {}).items()
        }
        self.trained = True


# ── Combined pipeline ────────────────────────────────────────────────────────

class RankingPipeline:
    """
    Three-stage candidate ranking pipeline:
      1. Abstract interpretation pruning (sound, removes provably bad)
      2. Pairwise ranking (learned, orders survivors)
      3. Top-k timing (precise, benchmarks finalists only)

    This replaces the Phase 0 beam_cost_fn.py with a more principled approach.
    """

    def __init__(self, pruner=None, ranker=None, ecm=None):
        from abstract_cost import IntervalPruner
        self.pruner = pruner or IntervalPruner()
        self.ranker = ranker or PairwiseRanker()
        self.ecm = ecm or ECMCostModel()
        self._stats = {
            'total_in': 0, 'after_prune': 0,
            'timed': 0, 'predicted': 0,
        }

    def filter_and_rank(self, candidates: list[dict],
                        top_k_to_time: int = 8) -> list[dict]:
        """
        Stage 1: Prune dominated candidates (abstract interpretation).
        Stage 2: Rank survivors (pairwise model).
        Stage 3: Return top-k for actual timing.

        Returns candidates sorted by predicted ranking, with
        'should_time' flag on top-k.
        """
        self._stats['total_in'] += len(candidates)

        # Stage 1: Abstract pruning
        kept = self.pruner.prune(candidates)
        self._stats['after_prune'] += len(kept)

        # Stage 2: Pairwise ranking
        ranked = self.ranker.rank(kept, self.ecm)

        # Stage 3: Mark top-k for timing
        for i, c in enumerate(ranked):
            c['should_time'] = i < top_k_to_time
            if c['should_time']:
                self._stats['timed'] += 1
            else:
                self._stats['predicted'] += 1

        return ranked

    def stats(self) -> dict:
        s = dict(self._stats)
        if s['total_in'] > 0:
            s['prune_rate'] = 1.0 - s['after_prune'] / s['total_in']
        return s


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_ranking(beam_dir: str, max_logs: int = 100):
    """
    Evaluate ranking quality with cross-validation.

    Trains on 80% of beam logs, evaluates on 20%.
    Reports Spearman ρ, best-pick accuracy, and top-5 overlap.
    """
    log_files = sorted(glob.glob(os.path.join(beam_dir, 'beam_*.json')))
    if not log_files:
        print("No beam logs found")
        return

    log_files = log_files[:max_logs]
    n_test = max(len(log_files) // 5, 1)
    rng = random.Random(42)
    rng.shuffle(log_files)

    train_logs = log_files[n_test:]
    test_logs = log_files[:n_test]

    print(f"\nTraining on {len(train_logs)} logs, testing on {len(test_logs)} logs")

    # Create a temp dir with train logs, train the ranker
    ranker = PairwiseRanker()
    ecm = ECMCostModel()

    # Train
    all_samples = []
    for log_path in train_logs:
        with open(log_path) as f:
            data = json.load(f)
        candidates = data.get('candidates', [])
        if len(candidates) < 2:
            continue
        feats = []
        times = []
        for c in candidates:
            actual_s = c.get('actual_time_s', 0)
            if actual_s <= 0 or math.isinf(actual_s):
                continue
            feats.append(extract_ranking_features(c, ecm))
            times.append(actual_s)
        if len(feats) >= 2:
            pairs = ranker._generate_pairs(feats, times, max_pairs=500)
            all_samples.extend(pairs)

    if not all_samples:
        print("No training pairs generated")
        return

    ranker.weights, ranker.bias = ranker._train_logistic(
        all_samples, ranker.features, ranker.reg_lambda)
    ranker.trained = True
    print(f"Trained on {len(all_samples)} pairs")

    # Evaluate on test set
    spearman_rhos = []
    best_pick_matches = []
    top5_overlaps = []

    for log_path in test_logs:
        with open(log_path) as f:
            data = json.load(f)
        candidates = data.get('candidates', [])
        if len(candidates) < 2:
            continue

        actuals = []
        scores = []
        for c in candidates:
            actual_s = c.get('actual_time_s', 0)
            if actual_s <= 0 or math.isinf(actual_s):
                continue
            actuals.append(actual_s)
            scores.append(ranker.score(c, ecm))

        if len(actuals) < 2:
            continue

        # Spearman ρ between scores and actual times
        # (lower score = predicted faster, lower actual = actually faster)
        rho = _spearman(scores, actuals)
        spearman_rhos.append(rho)

        # Best-pick match
        actual_best = min(range(len(actuals)), key=lambda i: actuals[i])
        pred_best = min(range(len(scores)), key=lambda i: scores[i])
        best_pick_matches.append(actual_best == pred_best)

        # Top-5 overlap
        n_top = min(5, len(actuals))
        actual_top5 = set(sorted(range(len(actuals)), key=lambda i: actuals[i])[:n_top])
        pred_top5 = set(sorted(range(len(scores)), key=lambda i: scores[i])[:n_top])
        top5_overlaps.append(len(actual_top5 & pred_top5) / n_top)

    if not spearman_rhos:
        print("No test logs with valid data")
        return

    avg_rho = sum(spearman_rhos) / len(spearman_rhos)
    avg_best = sum(best_pick_matches) / len(best_pick_matches) * 100
    avg_top5 = sum(top5_overlaps) / len(top5_overlaps) * 100

    print(f"\n{'='*60}")
    print(f"Pairwise Ranker — Evaluation (n_test={len(test_logs)})")
    print(f"{'='*60}")
    print(f"  Avg Spearman ρ:     {avg_rho:.3f}  (Phase 0 ECM: 0.325, target: ≥0.80)")
    print(f"  Best-pick match:    {avg_best:.1f}%  (Phase 0 ECM: 13%, target: ≥50%)")
    print(f"  Avg top-5 overlap:  {avg_top5:.1f}%  (Phase 0 ECM: 36%, target: ≥70%)")

    return {
        'spearman_rho': avg_rho,
        'best_pick_pct': avg_best,
        'top5_overlap_pct': avg_top5,
        'n_test_logs': len(test_logs),
        'n_train_pairs': len(all_samples),
    }


def _rank_values(values):
    """Assign ranks to values (1-based, average ties)."""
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


def _spearman(x, y):
    """Spearman rank correlation between two lists."""
    n = len(x)
    if n < 2:
        return 0.0
    rx = _rank_values(x)
    ry = _rank_values(y)
    d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - 6 * d_sq / (n * (n ** 2 - 1))


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    beam_dir = os.path.join(os.path.dirname(__file__), '..', 'phase0-hw-model',
                            'results', 'beam_logs')

    if '--train' in sys.argv:
        ranker = PairwiseRanker()
        ranker.train_from_beam_logs(beam_dir)
        out = os.path.join(os.path.dirname(__file__), 'pairwise_model.json')
        ranker.save(out)
        print(f"\nSaved to {out}")

    elif '--eval' in sys.argv:
        evaluate_ranking(beam_dir)

    else:
        # Default: train + evaluate
        print("Training and evaluating pairwise ranker...")
        evaluate_ranking(beam_dir)
