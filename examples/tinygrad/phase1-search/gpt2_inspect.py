#!/usr/bin/env python3
"""Dig into HCQGraph to enumerate individual kernels for GPT-2."""
import os, sys, time
from tinygrad import Tensor, TinyJit, Device, dtypes
from tinygrad.engine.realize import CompiledRunner

dim, n_heads, n_layers = 768, 12, 12
seq_len = 128
head_dim = dim // n_heads

class L:
    def __init__(self, i, o):
        self.w = Tensor.randn(o, i, dtype=dtypes.float16).contiguous().realize()
        self.b = Tensor.randn(o, dtype=dtypes.float16).contiguous().realize()
    def __call__(self, x): return x.linear(self.w.T, self.b)

class LN:
    def __init__(self, d):
        self.w = Tensor.ones(d, dtype=dtypes.float16).contiguous().realize()
        self.b = Tensor.zeros(d, dtype=dtypes.float16).contiguous().realize()
    def __call__(self, x):
        m = x.mean(-1, keepdim=True)
        v = ((x - m)**2).mean(-1, keepdim=True)
        return (x - m) / (v + 1e-5).sqrt() * self.w + self.b

class Attn:
    def __init__(self):
        self.qkv = L(dim, 3*dim); self.proj = L(dim, dim)
    def __call__(self, x):
        B,T,C = x.shape
        qkv = self.qkv(x).reshape(B,T,3,n_heads,head_dim)
        q,k,v = qkv[:,:,0],qkv[:,:,1],qkv[:,:,2]
        q,k,v = q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
        return self.proj(q.scaled_dot_product_attention(k,v).transpose(1,2).reshape(B,T,C))

class FFN:
    def __init__(self):
        self.up = L(dim, 4*dim); self.down = L(4*dim, dim)
    def __call__(self, x): return self.down(self.up(x).gelu())

class Block:
    def __init__(self):
        self.attn = Attn(); self.ffn = FFN(); self.ln1 = LN(dim); self.ln2 = LN(dim)
    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x.contiguous()

blocks = [Block() for _ in range(n_layers)]
x = Tensor.randn(1, seq_len, dim, dtype=dtypes.float16).contiguous().realize()
out = Tensor.zeros(1, seq_len, dim, dtype=dtypes.float16).contiguous().realize()

@TinyJit
def run():
    h = x
    for block in blocks:
        h = block(h)
    out.assign(h).realize()

for i in range(5):
    run(); Device["NV"].synchronize()

# Dig into HCQGraph
cap = run.captured
cache = cap._jit_cache

total_k = 0
tc_count = 0
smem_count = 0

for batch_i, ei in enumerate(cache):
    g = getattr(ei, 'prg', ei)
    # Find inner kernel list
    inner = None
    for attr in ["jit_cache", "_jit_cache", "ji", "graph_entries"]:
        if hasattr(g, attr):
            inner = getattr(g, attr)
            break

    if inner is None:
        # Explore all attributes
        print(f"\nBatch {batch_i}: type={type(g).__name__}")
        for a in sorted(dir(g)):
            if a.startswith("_") and not a.startswith("__"):
                val = getattr(g, a)
                if hasattr(val, '__len__'):
                    print(f"  {a}: {type(val).__name__}[{len(val)}]")
                elif not callable(val):
                    print(f"  {a}: {type(val).__name__} = {val}")
        continue

    print(f"\nBatch {batch_i}: {len(inner)} kernels")
    for j, ej in enumerate(inner):
        prg = getattr(ej, 'prg', None)
        if isinstance(prg, CompiledRunner):
            src = prg.p.src or ""
            has_tc = "mma.sync" in src or "wmma" in src.lower()
            has_smem = "__shared__" in src or ".shared" in src
            gs = prg.p.global_size
            ls = prg.p.local_size
            fname = (prg.p.function_name or "?")[:50]
            if has_tc: tc_count += 1
            if has_smem: smem_count += 1
            tc_s = "TC" if has_tc else "--"
            sm_s = "sm" if has_smem else "--"
            total_k += 1
            print(f"  K{total_k:3d}: {tc_s} {sm_s} gs={str(gs):22s} ls={str(ls):18s} {fname}")
        else:
            total_k += 1
            tp = type(prg).__name__ if prg else "?"
            print(f"  K{total_k:3d}: [{tp}]")

print(f"\nSUMMARY: {total_k} kernels, {tc_count} TC, {smem_count} smem")

# Bench
times = []
for _ in range(100):
    Device["NV"].synchronize()
    t0 = time.perf_counter_ns()
    run()
    Device["NV"].synchronize()
    times.append((time.perf_counter_ns() - t0) / 1e3)

import statistics
med = statistics.median(times)
print(f"Total GPT-2 prefill: {med:.1f} us ({1e6/med:,.0f} Hz)")
