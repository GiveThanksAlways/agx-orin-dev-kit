#!/usr/bin/env python3
"""Temporary debug script: diagnose ECM prediction issues."""
import json, math, glob
from ecm_cost_model import ECMCostModel, OrinHWModel
from ecm_validate import ecm_predict_from_candidate, _parse_tile_dims, _estimate_working_set

model = ECMCostModel()
hw = model.hw

logs = sorted(glob.glob("results/beam_logs/beam_*.json"))

# Collect all candidates across all logs
all_pairs = []
for lf in logs:
    d = json.load(open(lf))
    for c in d["candidates"]:
        if c["actual_time_s"] <= 0 or math.isinf(c["actual_time_s"]):
            continue
        pred = ecm_predict_from_candidate(model, c)
        actual_us = c["actual_time_s"] * 1e6
        pred_us = pred["time_us"]
        ratio = pred_us / actual_us if actual_us > 0 else 0
        all_pairs.append({
            "compute": c["compute_ops"],
            "mem": c["memory_bytes"],
            "ls_bytes": c["load_store_bytes"],
            "gs": c.get("global_size", [1,1,1]),
            "ls": c.get("local_size", [1,1,1]),
            "opts": c.get("opts", []),
            "actual_us": actual_us,
            "pred_us": pred_us,
            "ratio": ratio,
            "bottleneck": pred["bottleneck"],
            "ws": pred.get("working_set_bytes", 0),
            "n_uops": c.get("n_uops", 0),
        })

print(f"Total pairs: {len(all_pairs)}")
print()

# Sort by ratio to find extreme cases
all_pairs.sort(key=lambda x: x["ratio"])

# Show the smallest ratio cases (most under-predicted)
print("=== 5 MOST UNDER-PREDICTED (ratio << 1, ECM too optimistic) ===")
for p in all_pairs[:5]:
    print(f"  ratio={p['ratio']:.4f} pred={p['pred_us']:.1f}us actual={p['actual_us']:.1f}us "
          f"compute={p['compute']} mem={p['mem']} ls_bytes={p['ls_bytes']} "
          f"ws={p['ws']} bn={p['bottleneck']}")
    print(f"    gs={p['gs']} ls={p['ls']} opts={p['opts'][:2]}")

print()
print("=== 5 MOST OVER-PREDICTED (ratio >> 1, ECM too pessimistic) ===")
for p in all_pairs[-5:]:
    print(f"  ratio={p['ratio']:.4f} pred={p['pred_us']:.1f}us actual={p['actual_us']:.1f}us "
          f"compute={p['compute']} mem={p['mem']} ls_bytes={p['ls_bytes']} "
          f"ws={p['ws']} bn={p['bottleneck']}")
    print(f"    gs={p['gs']} ls={p['ls']} opts={p['opts'][:2]}")

print()

# Compute median ratio by size bucket
small = [p for p in all_pairs if p["mem"] < 1024]
medium = [p for p in all_pairs if 1024 <= p["mem"] < 1024*1024]
large = [p for p in all_pairs if p["mem"] >= 1024*1024]

for name, bucket in [("Small (<1KB)", small), ("Medium (1KB-1MB)", medium), ("Large (>1MB)", large)]:
    if bucket:
        ratios = sorted([p["ratio"] for p in bucket])
        med = ratios[len(ratios)//2]
        p10 = ratios[len(ratios)//10]
        p90 = ratios[int(len(ratios)*0.9)]
        print(f"{name:25s}: n={len(bucket):4d}  median_ratio={med:.3f}  p10={p10:.3f}  p90={p90:.3f}")

print()
# Bottleneck distribution
from collections import Counter
bn_counts = Counter(p["bottleneck"] for p in all_pairs)
total = len(all_pairs)
print("Bottleneck distribution:")
for bn, cnt in bn_counts.most_common():
    med_r = sorted([p["ratio"] for p in all_pairs if p["bottleneck"] == bn])[cnt//2]
    print(f"  {bn:25s}: {cnt:4d} ({100*cnt/total:.0f}%)  median_ratio={med_r:.3f}")

print()
# Show a few matmul-sized candidates
print("=== TYPICAL MATMUL-SIZED CANDIDATE (compute > 10000) ===")
matmuls = [p for p in all_pairs if p["compute"] > 10000]
matmuls.sort(key=lambda x: x["ratio"])
for p in matmuls[len(matmuls)//2 - 2 : len(matmuls)//2 + 2]:
    ai = p["compute"] / max(p["mem"], 1)
    print(f"  ratio={p['ratio']:.3f} pred={p['pred_us']:.1f}us actual={p['actual_us']:.1f}us "
          f"compute={p['compute']} mem={p['mem']} AI={ai:.1f} ws={p['ws']} bn={p['bottleneck']}")
    print(f"    gs={p['gs']} ls={p['ls']} opts={p['opts'][:3]}")
