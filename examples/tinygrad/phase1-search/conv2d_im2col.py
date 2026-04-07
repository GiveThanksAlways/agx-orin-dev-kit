#!/usr/bin/env python3
"""conv2d_im2col.py — Test whether explicit im2col → GEMM gives TC speedup for conv2d.

The hypothesis: tinygrad's conv2d produces 3 reduce axes (H, W, Cin) which prevents
TC matching. By explicitly reshaping to a matmul with 1 reduce axis, we should
get tensor core acceleration.

Usage:
  DEV=NV python3 conv2d_im2col.py
  DEV=NV TC_OPT=2 python3 conv2d_im2col.py  # compare with TC_OPT
"""
import os, time
import numpy as np
os.environ.setdefault("DEV", "NV")

from tinygrad import Tensor, dtypes, Device

def im2col_conv2d(x, w, padding=0, stride=1):
    """Explicit im2col → GEMM convolution.
    x: (B, Cin, H, W)
    w: (Cout, Cin, kH, kW)
    Returns: (B, Cout, Hout, Wout)
    """
    B, Cin, H, W = x.shape
    Cout, _, kH, kW = w.shape

    if padding > 0:
        x = x.pad(((0, 0), (0, 0), (padding, padding), (padding, padding)))
        _, _, H, W = x.shape

    Hout = (H - kH) // stride + 1
    Wout = (W - kW) // stride + 1

    # im2col: extract patches as columns
    # Result shape: (B, Cin*kH*kW, Hout*Wout)
    cols = x.stride((1, 1, stride, stride)).reshape(B, Cin, H, W)

    # Use _pool to extract patches, then reshape for GEMM
    # Actually, let's use tinygrad's built-in stride/reshape approach
    # im2col via unfold-like operation
    patches = []
    for i in range(kH):
        for j in range(kW):
            patches.append(x[:, :, i:i+Hout*stride:stride, j:j+Wout*stride:stride])

    # Stack: (B, Cin, kH*kW, Hout, Wout)
    col = Tensor.stack(patches, dim=2)  # (kH*kW, B, Cin, Hout, Wout)

    # Reshape to (B, Cin*kH*kW, Hout*Wout)
    col = col.reshape(B, Cin * kH * kW, Hout * Wout)

    # Weight: (Cout, Cin*kH*kW)
    w_flat = w.reshape(Cout, Cin * kH * kW)

    # GEMM: (Cout, Cin*kH*kW) @ (Cin*kH*kW, Hout*Wout) = (Cout, Hout*Wout)
    # Use batch matmul: (B, Cout, Cin*kH*kW) @ (B, Cin*kH*kW, Hout*Wout)
    out = w_flat @ col  # (B, Cout, Hout*Wout) via broadcasting

    return out.reshape(B, Cout, Hout, Wout)


def im2col_conv2d_v2(x, w, padding=0, stride=1):
    """Simpler im2col using tinygrad's slice operations.
    Avoids Tensor.stack which may create many small kernels.
    """
    B, Cin, H, W = x.shape
    Cout, _, kH, kW = w.shape

    if padding > 0:
        x = x.pad(((0, 0), (0, 0), (padding, padding), (padding, padding)))
        _, _, Hp, Wp = x.shape
    else:
        Hp, Wp = H, W

    Hout = (Hp - kH) // stride + 1
    Wout = (Wp - kW) // stride + 1

    # Use expand+stride to create the im2col matrix
    # Shape: (B, Cin, Hout, Wout, kH, kW)
    # Then reshape to (B, Hout*Wout, Cin*kH*kW) for GEMM

    # tinygrad _pool already does this internally, but let's be explicit:
    # slide a [kH, kW] window over [Hp, Wp] with stride [stride, stride]
    x_col = x.reshape(B, Cin, Hp, 1, Wp, 1) \
             .expand(B, Cin, Hp, kH, Wp, kW) \
             .permute(0, 2, 4, 1, 3, 5)  # (B, Hp, Wp, Cin, kH, kW)

    # Slice to valid output positions
    # Actually this expand approach is wrong for the sliding window.
    # Let me use the pad+stride approach properly:

    # Use as_strided / shrink to get the window view
    # The correct approach: for each output position (oh, ow),
    # the input window is x[:, :, oh*s:oh*s+kH, ow*s:ow*s+kW]

    # With tinygrad, the most natural way is still Tensor._pool
    # Let's just do the matmul directly using reshape + matmul

    # Step 1: Low-level approach using _pool
    # x._pool((kH, kW), stride=(stride, stride), dilation=1) gives us
    # shape (B, Cin, Hout, Wout, kH, kW)
    x_col = x._pool((kH, kW), stride=(stride, stride), dilation=(1, 1))
    # Shape: (B, Cin, Hout, Wout, kH, kW)

    # Reshape to (B, Hout*Wout, Cin*kH*kW)
    x_mat = x_col.permute(0, 2, 3, 1, 4, 5).reshape(B, Hout * Wout, Cin * kH * kW)

    # Weight: (Cout, Cin*kH*kW)
    w_mat = w.reshape(Cout, Cin * kH * kW)

    # GEMM: (B, Hout*Wout, Cin*kH*kW) @ (Cin*kH*kW, Cout) = (B, Hout*Wout, Cout)
    out = x_mat @ w_mat.T

    # Reshape: (B, Hout, Wout, Cout) → (B, Cout, Hout, Wout)
    return out.reshape(B, Hout, Wout, Cout).permute(0, 3, 1, 2)


def benchmark(fn, name, n_warmup=5, n_iters=50):
    """Benchmark a function."""
    from tinygrad.engine.jit import TinyJit

    @TinyJit
    def jit_fn():
        return fn()

    # Warmup
    for _ in range(n_warmup):
        jit_fn()
        Device["NV"].synchronize()

    # Count kernels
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

    # Benchmark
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
    print(f"  {name:<50s} {med:8.1f} µs  ({n_kernels} kernels, TC={'YES' if uses_tc else 'no'})")
    return med, n_kernels, uses_tc


def main():
    print("\n  === Conv2d: native vs im2col → GEMM ===\n")

    configs = [
        # (B, Cin, Cout, H, W, kH)
        (1, 3, 64, 224, 224, 7),      # ResNet first layer
        (1, 64, 64, 56, 56, 3),       # ResNet block
        (1, 128, 256, 28, 28, 3),     # ResNet mid
        (1, 256, 512, 14, 14, 3),     # ResNet deep (worst case)
        (1, 3, 32, 640, 640, 3),      # YOLO first
        (1, 128, 256, 80, 80, 3),     # YOLO mid
    ]

    for B, Cin, Cout, H, W, kH in configs:
        padding = kH // 2
        print(f"\n  Config: ({B},{Cin},{H},{W}) k={kH} → ({B},{Cout},{H},{W})")
        flops = 2 * B * Cout * H * W * Cin * kH * kH
        print(f"    FLOPs: {flops/1e6:.1f}M, Theory: {flops/(26e12)*1e6:.2f} µs @ 26 TFLOPS TC")

        x = Tensor.randn(B, Cin, H, W, dtype=dtypes.float16).contiguous().realize()
        w = Tensor.randn(Cout, Cin, kH, kH, dtype=dtypes.float16).contiguous().realize()

        # Method 1: Native conv2d
        def native_conv():
            return x.conv2d(w, padding=padding).realize()

        # Method 2: im2col → GEMM (v2 using _pool)
        def im2col_conv():
            return im2col_conv2d_v2(x, w, padding=padding).realize()

        try:
            m1, k1, tc1 = benchmark(native_conv, f"native conv2d")
        except Exception as e:
            print(f"  native conv2d FAILED: {e}")
            m1, k1, tc1 = float('inf'), 0, False

        try:
            m2, k2, tc2 = benchmark(im2col_conv, f"im2col → GEMM")
        except Exception as e:
            print(f"  im2col → GEMM FAILED: {e}")
            m2, k2, tc2 = float('inf'), 0, False

        if m1 < float('inf') and m2 < float('inf'):
            speedup = m1 / m2
            print(f"    Speedup: {speedup:.2f}× ({'im2col wins' if speedup > 1 else 'native wins'})")


if __name__ == "__main__":
    main()
