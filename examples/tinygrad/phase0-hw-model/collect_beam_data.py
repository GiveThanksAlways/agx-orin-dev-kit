"""
collect_beam_data.py — Collect diverse beam search training data
=================================================================
Runs beam search on varied kernel types (matmul, conv2d, elementwise,
reduce) at different sizes to build a comprehensive (features, time) dataset.

Usage:
    DEV=NV python3 collect_beam_data.py
"""
import sys, os, time

TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from beam_instrument import install_hook, get_training_pairs, aggregate_report
install_hook()

from tinygrad import Tensor, Device
from tinygrad.helpers import Context

print(f"Device: {Device.DEFAULT}")
print("Collecting beam search training data...\n")

BEAM_WIDTH = 4  # wider beam = more candidates per search

def run_kernel(name, fn):
    print(f"\n{'='*50}")
    print(f"Kernel: {name}")
    print(f"{'='*50}")
    t0 = time.perf_counter()
    with Context(BEAM=BEAM_WIDTH, IGNORE_BEAM_CACHE=1):
        fn()
    print(f"  Wall time: {time.perf_counter() - t0:.1f}s")

# ── Matmul sweep ────────────────────────────────────────────────────────────
for size in [64, 256, 512, 1024]:
    run_kernel(f"matmul_{size}x{size}_fp16", lambda s=size: (
        Tensor.randn(s, s).half() @ Tensor.randn(s, s).half()
    ).realize())

# ── Elementwise sweep ────────────────────────────────────────────────────────
for n in [1024, 65536, 1048576]:
    run_kernel(f"relu_{n}", lambda n=n: (
        Tensor.randn(n).half().relu()
    ).realize())

for n in [1024, 65536, 1048576]:
    run_kernel(f"add_{n}", lambda n=n: (
        Tensor.randn(n).half() + Tensor.randn(n).half()
    ).realize())

# ── Reduce sweep ─────────────────────────────────────────────────────────────
for shape in [(1024, 1024), (256, 4096), (4096, 256)]:
    run_kernel(f"sum_{shape[0]}x{shape[1]}", lambda s=shape: (
        Tensor.randn(*s).half().sum(axis=-1)
    ).realize())

# ── Softmax (compound) ──────────────────────────────────────────────────────
for n in [512, 2048]:
    run_kernel(f"softmax_{n}x{n}", lambda n=n: (
        Tensor.randn(n, n).half().softmax(axis=-1)
    ).realize())

# ── Conv2d ──────────────────────────────────────────────────────────────────
for c_in, c_out, h, w, k in [(3, 16, 32, 32, 3), (16, 32, 16, 16, 3), (32, 64, 8, 8, 3)]:
    run_kernel(f"conv2d_{c_in}c->{c_out}c_{h}x{w}_k{k}", lambda ci=c_in, co=c_out, h=h, w=w, k=k: (
        Tensor.randn(1, ci, h, w).half().conv2d(Tensor.randn(co, ci, k, k).half())
    ).realize())

# ── Report ──────────────────────────────────────────────────────────────────
aggregate_report()

pairs = get_training_pairs()
print(f"\n\nTotal training pairs collected: {len(pairs)}")
