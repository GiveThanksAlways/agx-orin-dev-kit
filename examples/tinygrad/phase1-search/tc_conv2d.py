#!/usr/bin/env python3
"""tc_conv2d.py — Drop-in conv2d replacement that forces tensor core usage via im2col.

Strategy:
  1. Pad + _pool → im2col matrix (separate kernel via .contiguous().realize())
  2. Pad M dimension to multiple of 16 for TC alignment
  3. Standard matmul (gets TC automatically for single-reduce-axis GEMM)
  4. Slice output back to original shape

Usage:
  DEV=NV python3 tc_conv2d.py

Designed to be used as a monkey-patch for tinygrad's Tensor.conv2d:
  from tc_conv2d import tc_conv2d
  Tensor.conv2d = tc_conv2d
"""
import os, time
import numpy as np
os.environ.setdefault("DEV", "NV")

from tinygrad import Tensor, dtypes, Device
from tinygrad.engine.jit import TinyJit


def tc_conv2d(self, weight, bias=None, groups=1, stride=1, dilation=1, padding=0, acc_dtype=None):
    """Conv2d via explicit im2col → GEMM to force tensor core usage.

    Handles: arbitrary padding, stride, dilation, groups.
    Forces TC alignment by padding M to multiple of 16.
    """
    if isinstance(stride, int): stride = (stride, stride)
    if isinstance(dilation, int): dilation = (dilation, dilation)
    if isinstance(padding, int): padding = (padding, padding)

    B, Cin, H, W = self.shape
    Cout, CinG, kH, kW = weight.shape
    assert Cin == CinG * groups, f"Channel mismatch: {Cin} != {CinG}*{groups}"

    # Padded input dimensions
    Hp = H + 2 * padding[0]
    Wp = W + 2 * padding[1]
    Hout = (Hp - dilation[0] * (kH - 1) - 1) // stride[0] + 1
    Wout = (Wp - dilation[1] * (kW - 1) - 1) // stride[1] + 1

    # Fall back to native conv2d when im2col doesn't help:
    # - Groups > 1 (depthwise conv not easily im2col'd)
    # - Small Cin (first layer) — im2col overhead > TC benefit
    # - Large spatial + small Cin (im2col matrix too large for the FLOPs)
    K_size = Cin * kH * kW
    if groups > 1 or Cin <= 16 or K_size < 64:
        return self._original_conv2d(weight, bias, groups=groups, stride=stride,
                                     dilation=dilation, padding=padding, acc_dtype=acc_dtype)

    # Step 1: im2col — pad input, extract patches, reshape to matrix
    x = self
    if padding[0] > 0 or padding[1] > 0:
        x = x.pad(((0, 0), (0, 0), (padding[0], padding[0]), (padding[1], padding[1])))

    # _pool extracts sliding windows
    x_col = x._pool((kH, kW), stride=stride, dilation=dilation)
    # Shape: (B, Cin, Hout, Wout, kH, kW)

    M = Hout * Wout  # spatial output positions
    K = Cin * kH * kW  # flattened filter volume

    # Reshape to (B, M, K) for GEMM
    x_mat = x_col.permute(0, 2, 3, 1, 4, 5).reshape(B, M, K)

    # Pad M to multiple of 16 for TC alignment
    M_aligned = ((M + 15) // 16) * 16
    if M_aligned != M:
        x_mat = x_mat.pad(((0, 0), (0, M_aligned - M), (0, 0)))

    # Force kernel separation — this is the key to getting TC on the matmul
    x_mat = x_mat.contiguous().realize()

    # Step 2: GEMM — (B, M_aligned, K) @ (K, Cout) = (B, M_aligned, Cout)
    w_mat = weight.reshape(Cout, K)
    out = x_mat @ w_mat.T  # (B, M_aligned, Cout)

    # Step 3: Slice back to original M and reshape
    if M_aligned != M:
        out = out.shrink(((0, B), (0, M), (0, Cout)))

    out = out.reshape(B, Hout, Wout, Cout).permute(0, 3, 1, 2)

    if bias is not None:
        out = out + bias.reshape(1, -1, 1, 1)

    return out


def benchmark(fn, name, n_warmup=5, n_iters=50):
    """Benchmark a function with JIT."""
    @TinyJit
    def jit_fn():
        return fn()

    for _ in range(n_warmup):
        jit_fn()
        Device["NV"].synchronize()

    n_kernels = 0
    uses_tc = False
    if hasattr(jit_fn, 'jit_cache'):
        from tinygrad.engine.realize import CompiledRunner
        for ei in jit_fn.jit_cache:
            prg = getattr(ei, 'prg', None)
            if isinstance(prg, CompiledRunner):
                n_kernels += 1
                if prg.p.src and ("mma.sync" in prg.p.src or "wmma" in prg.p.src):
                    uses_tc = True

    times = []
    for _ in range(n_iters):
        Device["NV"].synchronize()
        t0 = time.perf_counter()
        jit_fn()
        Device["NV"].synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)

    times = np.array(times[5:])
    med = float(np.median(times))
    print(f"  {name:<50s} {med:8.1f} µs  ({n_kernels} kern, TC={'YES' if uses_tc else 'no'})")
    return med, uses_tc


def verify_correctness(B, Cin, Cout, H, W, kH, padding):
    """Check that tc_conv2d produces the same output as native conv2d."""
    x = Tensor.randn(B, Cin, H, W, dtype=dtypes.float16).contiguous().realize()
    w = Tensor.randn(Cout, Cin, kH, kH, dtype=dtypes.float16).contiguous().realize()

    out_native = x.conv2d(w, padding=padding).realize().numpy()
    out_tc = tc_conv2d(x, w, padding=padding).realize().numpy()

    max_diff = np.max(np.abs(out_native.astype(np.float32) - out_tc.astype(np.float32)))
    rel_diff = max_diff / (np.max(np.abs(out_native.astype(np.float32))) + 1e-8)
    ok = rel_diff < 0.05  # FP16 tolerance
    return ok, max_diff, rel_diff


def main():
    print("\n  === Conv2d: native vs im2col→GEMM (TC-forced) ===\n")

    configs = [
        # (B, Cin, Cout, H, W, kH, padding)
        (1, 3, 64, 224, 224, 7, 3),      # ResNet first layer
        (1, 64, 64, 56, 56, 3, 1),       # ResNet block
        (1, 128, 256, 28, 28, 3, 1),     # ResNet mid
        (1, 256, 512, 14, 14, 3, 1),     # ResNet deep (worst case)
        (1, 3, 32, 640, 640, 3, 1),      # YOLO first
        (1, 128, 256, 80, 80, 3, 1),     # YOLO mid
    ]

    print("  Correctness check...")
    for B, Cin, Cout, H, W, kH, pad in configs:
        ok, max_d, rel_d = verify_correctness(B, Cin, Cout, H, W, kH, pad)
        status = "✓" if ok else "✗"
        print(f"    {status} ({B},{Cin},{H},{W})k{kH}→{Cout}: max_diff={max_d:.6f}, rel={rel_d:.6f}")

    print("\n  Performance comparison:\n")
    for B, Cin, Cout, H, W, kH, pad in configs:
        flops = 2 * B * Cout * H * W * Cin * kH * kH
        theory = flops / (26e12) * 1e6
        print(f"  ({B},{Cin},{H},{W}) k={kH} → ({B},{Cout},{H},{W})  "
              f"FLOPs={flops/1e6:.0f}M  Theory={theory:.1f}µs")

        x = Tensor.randn(B, Cin, H, W, dtype=dtypes.float16).contiguous().realize()
        w = Tensor.randn(Cout, Cin, kH, kH, dtype=dtypes.float16).contiguous().realize()

        m1, tc1 = benchmark(lambda: x.conv2d(w, padding=pad).realize(), "native conv2d")
        m2, tc2 = benchmark(lambda: tc_conv2d(x, w, padding=pad).realize(), "im2col → GEMM (TC)")

        speedup = m1 / m2 if m2 > 0 else float('inf')
        winner = "TC wins" if speedup > 1 else "native wins"
        print(f"    Speedup: {speedup:.2f}× ({winner})\n")


if __name__ == "__main__":
    main()
