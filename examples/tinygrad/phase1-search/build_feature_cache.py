"""
build_feature_cache.py — Pre-compute all features for beam log candidates
=========================================================================
Feature extraction (ECM prediction + extended features) is the bottleneck
for cross-validation because it calls ecm_predict_from_candidate() per
candidate. This script pre-computes all features once and caches them.

Usage:
    python3 build_feature_cache.py   # creates feature_cache.npz
"""
import sys, os, json, math, glob, time
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'phase0-hw-model'))
sys.path.insert(0, os.path.dirname(__file__))

from ecm_cost_model import ECMCostModel
from pairwise_ranker import extract_ranking_features, classify_candidate_family
from gbdt_ranker import _build_extended_features

BEAM_DIR = Path(__file__).parent.parent / 'phase0-hw-model' / 'results' / 'beam_logs'
CACHE_PATH = Path(__file__).parent / 'feature_cache.npz'


def build_cache(beam_dir: str = None, max_logs: int = 500):
    """Build feature cache for all beam log candidates."""
    beam_dir = beam_dir or str(BEAM_DIR)
    log_files = sorted(glob.glob(os.path.join(beam_dir, 'beam_*.json')))[:max_logs]
    if not log_files:
        print(f"No beam logs found in {beam_dir}")
        return

    ecm = ECMCostModel()
    print(f"Processing {len(log_files)} beam logs...")

    # Collect per-log data
    all_logs = []  # list of (log_idx, n_candidates, family)
    all_features = []  # flat list of feature dicts
    all_times = []  # flat list of actual_time_s
    all_log_idx = []  # which log each candidate belongs to
    all_families = []

    t0 = time.time()
    feature_names = None

    for log_i, log_path in enumerate(log_files):
        with open(log_path) as f:
            data = json.load(f)
        candidates = data.get('candidates', [])
        if len(candidates) < 2:
            continue

        log_start = len(all_features)
        n_valid = 0
        family = 'mixed'

        for c in candidates:
            actual_s = c.get('actual_time_s', 0)
            if actual_s <= 0 or math.isinf(actual_s):
                continue

            # Base features from Phase 0/1
            base_feats = extract_ranking_features(c, ecm)
            # Extended features with interactions
            ext_feats = _build_extended_features(base_feats)

            if feature_names is None:
                feature_names = sorted(ext_feats.keys())

            all_features.append(ext_feats)
            all_times.append(actual_s)
            all_log_idx.append(log_i)
            family = classify_candidate_family(c)
            all_families.append(family)
            n_valid += 1

        if n_valid >= 2:
            all_logs.append({'log_idx': log_i, 'n_candidates': n_valid,
                             'family': family, 'log_path': log_path})

        if (log_i + 1) % 50 == 0:
            dt = time.time() - t0
            rate = (log_i + 1) / dt
            print(f"  {log_i+1}/{len(log_files)} logs, {len(all_features)} candidates, "
                  f"{rate:.1f} logs/s")

    dt = time.time() - t0
    print(f"\nExtracted {len(all_features)} candidates from {len(all_logs)} valid logs "
          f"in {dt:.1f}s")

    if not all_features:
        print("No valid candidates found")
        return

    # Build numpy arrays
    n_candidates = len(all_features)
    n_features = len(feature_names)

    X = np.zeros((n_candidates, n_features), dtype=np.float64)
    for i, feat_dict in enumerate(all_features):
        for j, fn in enumerate(feature_names):
            X[i, j] = feat_dict.get(fn, 0.0) or 0.0

    times = np.array(all_times, dtype=np.float64)
    log_indices = np.array(all_log_idx, dtype=np.int32)
    families = np.array(all_families)

    # Save
    np.savez_compressed(str(CACHE_PATH),
                        X=X, times=times, log_indices=log_indices,
                        feature_names=feature_names,
                        families=families,
                        n_logs=len(all_logs))

    print(f"Saved feature cache to {CACHE_PATH}")
    print(f"  Shape: {X.shape}")
    print(f"  Features: {n_features}")
    print(f"  Logs: {len(all_logs)}")
    print(f"  Candidates: {n_candidates}")

    return str(CACHE_PATH)


if __name__ == '__main__':
    build_cache()
