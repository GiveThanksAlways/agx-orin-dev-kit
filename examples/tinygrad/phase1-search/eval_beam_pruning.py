#!/usr/bin/env python3
"""Evaluate beam-pruning quality: if we restrict beam to model's top-K,
how close is the best achievable time to the actual best?"""
import numpy as np, sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'phase0-hw-model'))
from gbdt_ranker import GBDTRanker, _spearman

data = np.load(os.path.join(os.path.dirname(__file__), 'feature_cache.npz'), allow_pickle=True)
X, times, log_indices = data['X'], data['times'], data['log_indices']
feature_names = list(data['feature_names'])
ecm_idx = list(feature_names).index('log_ecm_time')

unique_logs = sorted(set(log_indices))
rng = random.Random(42)
rng.shuffle(unique_logs)

n_test = len(unique_logs) // 5
test_logs = set(unique_logs[:n_test])
train_logs = set(unique_logs[n_test:])
train_mask = np.array([li in train_logs for li in log_indices])

print("Training LambdaMART...", flush=True)
ranker = GBDTRanker(n_trees=150, max_depth=4, learning_rate=0.05,
                    reg_lambda=1.0, min_samples_leaf=5, subsample=0.8)
ranker.feature_names = feature_names
ranker._train_lambdarank(X[train_mask], times[train_mask], log_indices[train_mask])
ranker.trained = True

# Compute beam-pruning metric: best achievable in model's top-K
Ks = [3, 5, 10, 20, 30, 50]
gbdt_topK = {k: [] for k in Ks}
ecm_topK = {k: [] for k in Ks}
random_topK = {k: [] for k in Ks}

rng2 = random.Random(123)
for lid in sorted(test_logs):
    idx = np.where(log_indices == lid)[0]
    if len(idx) < 30:
        continue
    actuals = times[idx]
    best = actuals.min()
    scores = ranker._predict_raw_batch(X[idx])
    ecm_times = X[idx, ecm_idx]

    for K in Ks:
        if K > len(idx): continue
        # GBDT
        gt = np.argsort(-scores)[:K]
        gbdt_topK[K].append(actuals[gt].min() / best)
        # ECM
        et = np.argsort(ecm_times)[:K]
        ecm_topK[K].append(actuals[et].min() / best)
        # Random (avg of 10)
        rs = []
        for _ in range(10):
            rt = rng2.sample(range(len(idx)), K)
            rs.append(actuals[rt].min() / best)
        random_topK[K].append(np.mean(rs))

n_logs_eval = len(gbdt_topK[5])
print(f"\nBeam-pruning quality: best(top-K) / actual_best (n={n_logs_eval} logs)")
print(f"{'K':>3s}  {'GBDT(avg)':>10s} {'GBDT(med)':>10s} {'GBDT(p90)':>10s} {'ECM(avg)':>10s} {'Random':>10s}")
for K in Ks:
    g = np.array(gbdt_topK[K])
    e = np.array(ecm_topK[K])
    r = np.array(random_topK[K])
    print(f"{K:3d}  {g.mean():10.3f} {np.median(g):10.3f} {np.percentile(g, 90):10.3f} {e.mean():10.3f} {r.mean():10.3f}")

print("\nInterpretation: 1.000 = perfect (actual best is in top-K)")
print("Values close to 1.0 mean the model reliably includes good candidates.")
print("This is the KEY metric for beam search: can we prune safely?")
