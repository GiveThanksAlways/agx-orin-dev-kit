#!/usr/bin/env python3
"""Quick ECM predictions + tinygrad benchmarks for competitive report."""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

from ecm_cost_model import ECMCostModel, cost_matmul, cost_elementwise

model = ECMCostModel()

print("ECM Predictions for Standard Operations:")
print(f"{'Operation':<25s} {'Pred (us)':>10s} {'Bottleneck':>15s} {'AI':>8s}")
print("-" * 62)

ops = []
for M, N, K in [(256,256,256), (512,512,512), (1024,1024,1024), (128,256,64), (256,128,512)]:
    name = f"matmul_{M}x{N}x{K}"
    pred = cost_matmul(M, N, K, min(128,M), min(128,N), min(32,K), model=model, use_tc=True)
    flops = 2*M*N*K
    mem = (M*K + K*N + M*N) * 2
    ai = flops / mem
    print(f"{name:<25s} {pred['time_us']:>10.2f} {pred['bottleneck']:>15s} {ai:>8.1f}")
    ops.append((name, 'matmul', pred, M, N, K))

for N in [65536, 262144, 1048576, 4194304]:
    name = f"relu_{N}"
    pred = cost_elementwise(N, dtype="fp16", model=model)
    print(f"{name:<25s} {pred['time_us']:>10.2f} {pred['bottleneck']:>15s} {'bw':>8s}")
    ops.append((name, 'relu', pred, N, None, None))

# Quick tinygrad benchmarks (no beam search, just default schedule)
print("\nTinyGrad Benchmarks (no beam, default schedule):")
print(f"{'Operation':<25s} {'Actual (us)':>12s} {'ECM (us)':>10s} {'Ratio':>8s}")
print("-" * 60)

try:
    from tinygrad import Tensor
    from tinygrad.helpers import Context

    for name, typ, pred, *args in ops:
        if typ == 'matmul':
            M, N, K = args
            # Warmup
            for _ in range(3):
                c = (Tensor.randn(M, K).half() @ Tensor.randn(K, N).half()).realize()
                _ = c.numpy()
            # Timed
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                c = (Tensor.randn(M, K).half() @ Tensor.randn(K, N).half()).realize()
                _ = c.numpy()
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1e6)
            times.sort()
            actual_us = times[len(times)//2]
        elif typ == 'relu':
            Nv = args[0]
            for _ in range(3):
                _ = Tensor.randn(Nv).half().relu().realize().numpy()
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                _ = Tensor.randn(Nv).half().relu().realize().numpy()
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1e6)
            times.sort()
            actual_us = times[len(times)//2]
        else:
            continue
        ratio = pred['time_us'] / actual_us if actual_us > 0 else 0
        print(f"{name:<25s} {actual_us:>12.1f} {pred['time_us']:>10.2f} {ratio:>8.3f}")
except Exception as e:
    print(f"Tinygrad benchmarks failed: {e}")
    import traceback; traceback.print_exc()
