#!/usr/bin/env python3
"""Profile real models kernel-by-kernel on the NV backend.

Usage:
  DEV=NV python3 profile_model.py --model gpt2       # GPT-2 124M token generation
  DEV=NV python3 profile_model.py --model resnet      # ResNet-50 inference
  DEV=NV python3 profile_model.py --model matmuls     # Pure matmul sweep (GEMM atoms)
"""
import os, sys, time, json, argparse, statistics
import numpy as np

# ── tinygrad imports ──────────────────────────────────────────────────────────
from tinygrad import Tensor, TinyJit, Device, GlobalCounters, dtypes
from tinygrad.helpers import getenv
from tinygrad.engine.realize import CompiledRunner

# ══════════════════════════════════════════════════════════════════════════════
# Model builders
# ══════════════════════════════════════════════════════════════════════════════

def build_gpt2_prefill():
    """GPT-2 124M — single prefill pass (seq=128).
    Tests: GEMM (3072×768, 768×768), softmax, layernorm, GELU, attention.
    """
    dim, n_heads, n_layers = 768, 12, 12
    seq_len = 128
    head_dim = dim // n_heads

    # Fake weights (we only care about kernel shapes, not correctness)
    class FakeLinear:
        def __init__(self, in_f, out_f):
            self.weight = Tensor.randn(out_f, in_f, dtype=dtypes.float16).contiguous().realize()
            self.bias = Tensor.randn(out_f, dtype=dtypes.float16).contiguous().realize()
        def __call__(self, x):
            return x.linear(self.weight.T, self.bias)

    class FakeLN:
        def __init__(self, dim):
            self.weight = Tensor.ones(dim, dtype=dtypes.float16).contiguous().realize()
            self.bias = Tensor.zeros(dim, dtype=dtypes.float16).contiguous().realize()
            self.eps = 1e-5
        def __call__(self, x):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return (x - mean) / (var + self.eps).sqrt() * self.weight + self.bias

    class FakeAttention:
        def __init__(self):
            self.c_attn = FakeLinear(dim, 3*dim)
            self.c_proj = FakeLinear(dim, dim)
        def __call__(self, x):
            B, T, C = x.shape
            qkv = self.c_attn(x).reshape(B, T, 3, n_heads, head_dim)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = q.scaled_dot_product_attention(k, v).transpose(1, 2).reshape(B, T, C)
            return self.c_proj(out)

    class FakeFFN:
        def __init__(self):
            self.c_fc = FakeLinear(dim, 4*dim)
            self.c_proj = FakeLinear(4*dim, dim)
        def __call__(self, x):
            return self.c_proj(self.c_fc(x).gelu())

    class FakeBlock:
        def __init__(self):
            self.attn = FakeAttention()
            self.ffn = FakeFFN()
            self.ln1 = FakeLN(dim)
            self.ln2 = FakeLN(dim)
        def __call__(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.ffn(self.ln2(x))
            return x.contiguous()

    blocks = [FakeBlock() for _ in range(n_layers)]

    x = Tensor.randn(1, seq_len, dim, dtype=dtypes.float16).contiguous().realize()
    out = Tensor.zeros(1, seq_len, dim, dtype=dtypes.float16).contiguous().realize()

    def forward(x_in):
        h = x_in
        for block in blocks:
            h = block(h)
        return h

    return x, out, forward, {
        "name": "gpt2_prefill_128",
        "desc": f"GPT-2 124M prefill seq={seq_len}",
        "params": "~124M equivalent shapes",
        "dim": dim, "n_heads": n_heads, "n_layers": n_layers, "seq_len": seq_len,
    }


def build_gpt2_decode():
    """GPT-2 124M — single decode step (seq=1, KV cache of 64).
    The hot path for autoregressive generation. Tests MATVEC + small attention.
    """
    dim, n_heads, n_layers = 768, 12, 12
    kv_len = 64
    head_dim = dim // n_heads

    class FakeLinear:
        def __init__(self, in_f, out_f):
            self.weight = Tensor.randn(out_f, in_f, dtype=dtypes.float16).contiguous().realize()
            self.bias = Tensor.randn(out_f, dtype=dtypes.float16).contiguous().realize()
        def __call__(self, x):
            return x.linear(self.weight.T, self.bias)

    class FakeLN:
        def __init__(self, dim):
            self.weight = Tensor.ones(dim, dtype=dtypes.float16).contiguous().realize()
            self.bias = Tensor.zeros(dim, dtype=dtypes.float16).contiguous().realize()
            self.eps = 1e-5
        def __call__(self, x):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return (x - mean) / (var + self.eps).sqrt() * self.weight + self.bias

    class FakeDecodeAttention:
        def __init__(self):
            self.c_attn = FakeLinear(dim, 3*dim)
            self.c_proj = FakeLinear(dim, dim)
            # Pre-populated KV cache
            self.k_cache = Tensor.randn(1, n_heads, kv_len, head_dim, dtype=dtypes.float16).contiguous().realize()
            self.v_cache = Tensor.randn(1, n_heads, kv_len, head_dim, dtype=dtypes.float16).contiguous().realize()

        def __call__(self, x):
            B, T, C = x.shape  # T=1 for decode
            qkv = self.c_attn(x).reshape(B, T, 3, n_heads, head_dim)
            q = qkv[:, :, 0].transpose(1, 2)   # (1, 12, 1, 64)
            k_new = qkv[:, :, 1].transpose(1, 2)
            v_new = qkv[:, :, 2].transpose(1, 2)
            # Append to cache
            k = self.k_cache.cat(k_new, dim=2)  # (1, 12, 65, 64)
            v = self.v_cache.cat(v_new, dim=2)
            out = q.scaled_dot_product_attention(k, v).transpose(1, 2).reshape(B, T, C)
            return self.c_proj(out)

    class FakeFFN:
        def __init__(self):
            self.c_fc = FakeLinear(dim, 4*dim)
            self.c_proj = FakeLinear(4*dim, dim)
        def __call__(self, x):
            return self.c_proj(self.c_fc(x).gelu())

    class FakeBlock:
        def __init__(self):
            self.attn = FakeDecodeAttention()
            self.ffn = FakeFFN()
            self.ln1 = FakeLN(dim)
            self.ln2 = FakeLN(dim)
        def __call__(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.ffn(self.ln2(x))
            return x.contiguous()

    blocks = [FakeBlock() for _ in range(n_layers)]
    x = Tensor.randn(1, 1, dim, dtype=dtypes.float16).contiguous().realize()
    out = Tensor.zeros(1, 1, dim, dtype=dtypes.float16).contiguous().realize()

    def forward(x_in):
        h = x_in
        for block in blocks:
            h = block(h)
        return h

    return x, out, forward, {
        "name": "gpt2_decode_kv64",
        "desc": f"GPT-2 124M decode step (kv_len={kv_len})",
        "params": "~124M equivalent shapes",
        "dim": dim, "n_heads": n_heads, "n_layers": n_layers, "kv_len": kv_len,
    }


def build_resnet_block():
    """ResNet-50 bottleneck block at stride 1, typical mid-network shapes.
    Tests: conv2d (1x1 and 3x3), BN (≈layernorm), ReLU, residual add.
    """
    # Typical ResNet-50 layer3 shapes: 256→128→128→512 at 14×14
    C_in, C_mid, C_out = 512, 128, 512
    H, W = 14, 14

    conv1_w = Tensor.randn(C_mid, C_in,  1, 1, dtype=dtypes.float16).contiguous().realize()
    conv2_w = Tensor.randn(C_mid, C_mid, 3, 3, dtype=dtypes.float16).contiguous().realize()
    conv3_w = Tensor.randn(C_out, C_mid, 1, 1, dtype=dtypes.float16).contiguous().realize()

    # Fake BN as scale+bias (folded)
    bn1_w = Tensor.ones(C_mid, dtype=dtypes.float16).contiguous().realize()
    bn1_b = Tensor.zeros(C_mid, dtype=dtypes.float16).contiguous().realize()
    bn2_w = Tensor.ones(C_mid, dtype=dtypes.float16).contiguous().realize()
    bn2_b = Tensor.zeros(C_mid, dtype=dtypes.float16).contiguous().realize()
    bn3_w = Tensor.ones(C_out, dtype=dtypes.float16).contiguous().realize()
    bn3_b = Tensor.zeros(C_out, dtype=dtypes.float16).contiguous().realize()

    x = Tensor.randn(1, C_in, H, W, dtype=dtypes.float16).contiguous().realize()
    out = Tensor.zeros(1, C_out, H, W, dtype=dtypes.float16).contiguous().realize()

    def forward(x_in):
        # Bottleneck: 1×1 → 3×3 → 1×1 + residual
        h = x_in.conv2d(conv1_w)
        h = h * bn1_w.reshape(1, -1, 1, 1) + bn1_b.reshape(1, -1, 1, 1)
        h = h.relu()

        h = h.conv2d(conv2_w, padding=1)
        h = h * bn2_w.reshape(1, -1, 1, 1) + bn2_b.reshape(1, -1, 1, 1)
        h = h.relu()

        h = h.conv2d(conv3_w)
        h = h * bn3_w.reshape(1, -1, 1, 1) + bn3_b.reshape(1, -1, 1, 1)

        return (h + x_in).relu().contiguous()

    return x, out, forward, {
        "name": "resnet50_bottleneck",
        "desc": f"ResNet-50 bottleneck block (512→128→128→512 @ {H}×{W})",
        "C_in": C_in, "C_mid": C_mid, "C_out": C_out, "H": H, "W": W,
    }


def build_matmul_sweep():
    """Pure matmul workloads at sizes that matter for transformers + conv.
    Tests TC utilization across shape regimes.
    """
    configs = [
        # Transformer GEMM shapes (GPT-2 124M, seq=128)
        ("attn_qkv",   128, 768, 2304),   # attention QKV projection
        ("attn_proj",  128, 768, 768),     # attention output projection
        ("ffn_up",     128, 768, 3072),    # FFN up-projection
        ("ffn_down",   128, 3072, 768),    # FFN down-projection
        # MATVEC (decode step)
        ("matvec_qkv", 1,   768, 2304),
        ("matvec_up",  1,   768, 3072),
        # Large GEMM (batched attention)
        ("batched_attn", 1536, 128, 128),  # 12 heads × 128 seq, head_dim=64 equiv
        # Conv-shaped GEMM (im2col)
        ("im2col_14",  196, 2304, 512),    # 14×14 conv 3×3 c=256→512
        ("im2col_28",  784, 1152, 256),    # 28×28 conv 3×3 c=128→256
    ]

    tensors = []
    for name, M, K, N in configs:
        a = Tensor.randn(M, K, dtype=dtypes.float16).contiguous().realize()
        b = Tensor.randn(K, N, dtype=dtypes.float16).contiguous().realize()
        out = Tensor.zeros(M, N, dtype=dtypes.float16).contiguous().realize()
        tensors.append((name, M, K, N, a, b, out))

    # We return the first matmul for the JIT wrapper, but benchmark all individually
    return tensors


# ══════════════════════════════════════════════════════════════════════════════
# Kernel profiler
# ══════════════════════════════════════════════════════════════════════════════

def analyze_jit_kernels(jit_fn):
    """Extract kernel metadata from a captured JIT."""
    kernels = []

    # Handle HCQGraph (wrapped) or raw jit_cache
    cache = None
    if hasattr(jit_fn, 'captured') and jit_fn.captured is not None:
        cache = jit_fn.captured._jit_cache
    elif hasattr(jit_fn, 'jit_cache'):
        cache = jit_fn.jit_cache

    if cache is None:
        return kernels

    for i, ei in enumerate(cache):
        prg = getattr(ei, 'prg', None)
        if not isinstance(prg, CompiledRunner):
            kernels.append({"idx": i, "type": type(prg).__name__ if prg else "None"})
            continue

        src = prg.p.src or ""
        info = {
            "idx": i,
            "name": prg.p.function_name[:80] if prg.p.function_name else f"kernel_{i}",
            "global_size": list(prg.p.global_size) if prg.p.global_size else None,
            "local_size": list(prg.p.local_size) if prg.p.local_size else None,
            "uses_tc": "mma.sync" in src or "wmma" in src.lower(),
            "has_shfl": "shfl" in src,
            "has_shared": "__shared__" in src or ".shared" in src,
            "has_cp_async": "cp.async" in src,
            "src_lines": src.count("\n") + 1 if src else 0,
        }
        kernels.append(info)

    return kernels


def benchmark_jit(jit_fn, warmup=10, iters=200):
    """Benchmark a JIT-captured function, return times in µs."""
    for _ in range(warmup):
        jit_fn()
        Device[Device.DEFAULT].synchronize()

    times = []
    for _ in range(iters):
        Device[Device.DEFAULT].synchronize()
        t0 = time.perf_counter_ns()
        jit_fn()
        Device[Device.DEFAULT].synchronize()
        times.append((time.perf_counter_ns() - t0) / 1e3)
    return times


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Profile real models kernel-by-kernel")
    parser.add_argument("--model", choices=["gpt2", "gpt2_decode", "resnet", "matmuls"], required=True)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--json", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    results = {}

    if args.model == "matmuls":
        # Special case: benchmark each matmul individually
        tensors = build_matmul_sweep()
        print(f"\n  Matmul sweep — {len(tensors)} configurations\n")
        all_results = []

        for name, M, K, N, a, b, out_t in tensors:
            @TinyJit
            def run(a=a, b=b, out_t=out_t):
                out_t.assign(a @ b).realize()

            # Warmup
            for _ in range(5):
                run()
                Device[Device.DEFAULT].synchronize()

            times = benchmark_jit(run, warmup=5, iters=args.iters)
            med = statistics.median(times)
            flops = 2 * M * K * N
            tflops = flops / (med * 1e-6) / 1e12
            mem = (M*K + K*N + M*N) * 2  # FP16

            kernels = analyze_jit_kernels(run)
            uses_tc = any(k.get("uses_tc", False) for k in kernels)

            print(f"  {name:20s}  ({M:>5}×{K:>5}×{N:>5})  {med:8.1f} µs  "
                  f"{'TC' if uses_tc else '--':>2}  {tflops:.3f} TFLOPS ({tflops/26*100:5.1f}%)  "
                  f"BW={mem/(med*1e-6)/1e9:.1f} GB/s  {len(kernels)} kern")

            all_results.append({
                "name": name, "M": M, "K": K, "N": N,
                "median_us": med, "tflops": tflops,
                "tc_pct": tflops/26*100, "uses_tc": uses_tc,
                "n_kernels": len(kernels), "kernels": kernels,
            })

        results = {"model": "matmuls", "workloads": all_results}

    else:
        # Model benchmarks
        if args.model == "gpt2":
            x, out_t, forward, meta = build_gpt2_prefill()
        elif args.model == "gpt2_decode":
            x, out_t, forward, meta = build_gpt2_decode()
        elif args.model == "resnet":
            x, out_t, forward, meta = build_resnet_block()
        else:
            raise ValueError(f"Unknown model: {args.model}")

        print(f"\n  Model: {meta['desc']}")

        @TinyJit
        def run():
            out_t.assign(forward(x)).realize()

        # Warmup (includes JIT capture)
        print(f"  Warming up...")
        for _ in range(5):
            run()
            Device[Device.DEFAULT].synchronize()

        # Analyze kernels
        kernels = analyze_jit_kernels(run)
        n_tc = sum(1 for k in kernels if k.get("uses_tc", False))
        n_shfl = sum(1 for k in kernels if k.get("has_shfl", False))
        n_smem = sum(1 for k in kernels if k.get("has_shared", False))

        print(f"  JIT: {len(kernels)} kernels ({n_tc} TC, {n_shfl} shfl, {n_smem} shared mem)")
        print(f"  Kernel breakdown:")
        for k in kernels:
            if "name" in k:
                flags = []
                if k.get("uses_tc"): flags.append("TC")
                if k.get("has_shfl"): flags.append("shfl")
                if k.get("has_shared"): flags.append("smem")
                if k.get("has_cp_async"): flags.append("cp.async")
                gs = k.get("global_size", [])
                ls = k.get("local_size", [])
                print(f"    K{k['idx']:2d}: gs={gs!s:20s} ls={ls!s:15s} "
                      f"[{','.join(flags) if flags else 'none':15s}] {k['name'][:60]}")
            else:
                print(f"    K{k['idx']:2d}: {k.get('type', '?')}")

        # Benchmark
        print(f"\n  Benchmarking ({args.iters} iters)...")
        times = benchmark_jit(run, warmup=10, iters=args.iters)
        med = statistics.median(times)
        mn = min(times)
        p99 = sorted(times)[int(0.99 * len(times))]

        print(f"\n  Results:")
        print(f"    median: {med:.1f} µs  ({1e6/med:,.0f} Hz)")
        print(f"    min:    {mn:.1f} µs")
        print(f"    p99:    {p99:.1f} µs")

        results = {
            "model": meta,
            "n_kernels": len(kernels),
            "n_tc": n_tc,
            "n_shfl": n_shfl,
            "n_smem": n_smem,
            "median_us": med,
            "min_us": mn,
            "p99_us": p99,
            "kernels": kernels,
        }

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Saved to {args.json}")

    print()


if __name__ == "__main__":
    main()
