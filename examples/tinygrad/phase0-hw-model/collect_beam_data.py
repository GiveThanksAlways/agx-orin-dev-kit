"""
collect_beam_data.py — Collect diverse beam search training data
=================================================================
Runs beam search on varied kernel types (matmul, conv2d, elementwise,
reduce) at different sizes to build a comprehensive (features, time) dataset.

Gap #10: Supports configurable beam width (BEAM=2,4,8) and diverse workloads
including YOLO-like detection patterns, LLM attention/FFN shapes, and
standard DNN operations.

Usage:
    # Inside nix shell: cd examples/tinygrad && nix develop && cd phase0-hw-model
    DEV=NV python3 collect_beam_data.py                    # default BEAM=4
    DEV=NV BEAM_COLLECT_WIDTH=8 python3 collect_beam_data.py  # BEAM=8
    DEV=NV python3 collect_beam_data.py --yolo              # YOLO workloads
    DEV=NV python3 collect_beam_data.py --llm               # LLM attention/FFN
"""
import sys, os, time, argparse

TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from beam_instrument import install_hook, get_training_pairs, aggregate_report
install_hook()

from tinygrad import Tensor, Device
from tinygrad.helpers import Context

print(f"Device: {Device.DEFAULT}")
print("Collecting beam search training data...\n")

BEAM_WIDTH = int(os.getenv('BEAM_COLLECT_WIDTH', '4'))

def run_kernel(name, fn, beam_width=None):
    bw = beam_width or BEAM_WIDTH
    print(f"\n{'='*50}")
    print(f"Kernel: {name} (BEAM={bw})")
    print(f"{'='*50}")
    t0 = time.perf_counter()
    with Context(BEAM=bw, IGNORE_BEAM_CACHE=1):
        fn()
    print(f"  Wall time: {time.perf_counter() - t0:.1f}s")


def collect_standard():
    """Standard DNN kernels — matmul, elementwise, reduce, softmax, conv2d."""
    # ── Matmul sweep ────────────────────────────────────────────────────────
    for size in [64, 256, 512, 1024]:
        run_kernel(f"matmul_{size}x{size}_fp16", lambda s=size: (
            Tensor.randn(s, s).half() @ Tensor.randn(s, s).half()
        ).realize())

    # ── Elementwise sweep ────────────────────────────────────────────────────
    for n in [1024, 65536, 1048576]:
        run_kernel(f"relu_{n}", lambda n=n: (
            Tensor.randn(n).half().relu()
        ).realize())

    for n in [1024, 65536, 1048576]:
        run_kernel(f"add_{n}", lambda n=n: (
            Tensor.randn(n).half() + Tensor.randn(n).half()
        ).realize())

    # ── Reduce sweep ─────────────────────────────────────────────────────────
    for shape in [(1024, 1024), (256, 4096), (4096, 256)]:
        run_kernel(f"sum_{shape[0]}x{shape[1]}", lambda s=shape: (
            Tensor.randn(*s).half().sum(axis=-1)
        ).realize())

    # ── Softmax (compound) ──────────────────────────────────────────────────
    for n in [512, 2048]:
        run_kernel(f"softmax_{n}x{n}", lambda n=n: (
            Tensor.randn(n, n).half().softmax(axis=-1)
        ).realize())

    # ── Conv2d ──────────────────────────────────────────────────────────────
    for c_in, c_out, h, w, k in [(3, 16, 32, 32, 3), (16, 32, 16, 16, 3), (32, 64, 8, 8, 3)]:
        run_kernel(f"conv2d_{c_in}c->{c_out}c_{h}x{w}_k{k}", lambda ci=c_in, co=c_out, h=h, w=w, k=k: (
            Tensor.randn(1, ci, h, w).half().conv2d(Tensor.randn(co, ci, k, k).half())
        ).realize())


def collect_yolo():
    """Gap #10: YOLO-like detection workloads (different shape profile)."""
    print("\n" + "=" * 60)
    print("YOLO-like workloads")
    print("=" * 60)

    # YOLOv8n backbone convolutions
    yolo_convs = [
        # (batch, c_in, c_out, h, w, kernel)
        (1, 3, 16, 640, 640, 3),    # stem
        (1, 16, 32, 320, 320, 3),   # P1
        (1, 32, 64, 160, 160, 3),   # P2
        (1, 64, 128, 80, 80, 3),    # P3 (detection scale)
        (1, 128, 256, 40, 40, 3),   # P4 (detection scale)
        (1, 256, 512, 20, 20, 3),   # P5 (detection scale)
    ]
    for b, ci, co, h, w, k in yolo_convs:
        run_kernel(f"yolo_conv_{ci}c->{co}c_{h}x{w}_k{k}", lambda ci=ci, co=co, h=h, w=w, k=k: (
            Tensor.randn(1, ci, h, w).half().conv2d(Tensor.randn(co, ci, k, k).half())
        ).realize())

    # YOLO head: 1x1 convolutions (point-wise, different profile)
    for ci, co, h, w in [(128, 64, 80, 80), (256, 128, 40, 40), (512, 256, 20, 20)]:
        run_kernel(f"yolo_1x1_{ci}c->{co}c_{h}x{w}", lambda ci=ci, co=co, h=h, w=w: (
            Tensor.randn(1, ci, h, w).half().conv2d(Tensor.randn(co, ci, 1, 1).half())
        ).realize())

    # YOLO cat/concat simulation (elementwise with different shapes)
    for n in [80*80*128, 40*40*256, 20*20*512]:
        run_kernel(f"yolo_cat_{n}", lambda n=n: (
            Tensor.randn(n).half() + Tensor.randn(n).half()
        ).realize())


def collect_llm():
    """Gap #10: LLM attention/FFN patterns (different shape profile)."""
    print("\n" + "=" * 60)
    print("LLM-like workloads (attention/FFN)")
    print("=" * 60)

    # Attention QKV projection
    for seq_len, d_model, n_heads in [(128, 768, 12), (256, 1024, 16), (512, 512, 8)]:
        d_head = d_model // n_heads
        run_kernel(f"attn_qkv_{seq_len}x{d_model}", lambda s=seq_len, d=d_model: (
            Tensor.randn(s, d).half() @ Tensor.randn(d, 3 * d).half()
        ).realize())

    # Attention scores: Q @ K^T  (seq_len, d_head) @ (d_head, seq_len) → (seq_len, seq_len)
    for seq_len, d_head in [(128, 64), (256, 64), (512, 64)]:
        run_kernel(f"attn_scores_{seq_len}x{d_head}", lambda s=seq_len, d=d_head: (
            Tensor.randn(s, d).half() @ Tensor.randn(d, s).half()
        ).realize())

    # Attention softmax
    for seq_len in [128, 256, 512]:
        run_kernel(f"attn_softmax_{seq_len}", lambda s=seq_len: (
            Tensor.randn(s, s).half().softmax(axis=-1)
        ).realize())

    # FFN: up-projection (d_model → 4*d_model) and down-projection
    for d_model in [512, 768, 1024]:
        run_kernel(f"ffn_up_{d_model}x{4*d_model}", lambda d=d_model: (
            Tensor.randn(128, d).half() @ Tensor.randn(d, 4*d).half()
        ).realize())
        run_kernel(f"ffn_down_{4*d_model}x{d_model}", lambda d=d_model: (
            Tensor.randn(128, 4*d).half() @ Tensor.randn(4*d, d).half()
        ).realize())

    # Layer norm (common in transformers)
    for n, d in [(128, 768), (256, 1024)]:
        run_kernel(f"layernorm_{n}x{d}", lambda n=n, d=d: (
            lambda x: (x - x.mean(axis=-1, keepdim=True)) / (x.std(axis=-1, keepdim=True) + 1e-5)
        )(Tensor.randn(n, d).half()).realize())


def collect_higher_beam():
    """Gap #10: Re-run subset at higher beam widths for diversity."""
    print("\n" + "=" * 60)
    print("Higher beam widths (BEAM=8)")
    print("=" * 60)

    subset = [
        ("matmul_256_b8", lambda: (Tensor.randn(256, 256).half() @ Tensor.randn(256, 256).half()).realize()),
        ("relu_65536_b8", lambda: Tensor.randn(65536).half().relu().realize()),
        ("sum_1024x1024_b8", lambda: Tensor.randn(1024, 1024).half().sum(axis=-1).realize()),
        ("softmax_512_b8", lambda: Tensor.randn(512, 512).half().softmax(axis=-1).realize()),
    ]
    for name, fn in subset:
        run_kernel(name, fn, beam_width=8)


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect beam search training data')
    parser.add_argument('--yolo', action='store_true', help='YOLO detection workloads')
    parser.add_argument('--llm', action='store_true', help='LLM attention/FFN workloads')
    parser.add_argument('--high-beam', action='store_true', help='Higher beam widths (8)')
    parser.add_argument('--all', action='store_true', help='All workload types')
    args = parser.parse_args()

    if args.all or (not args.yolo and not args.llm and not args.high_beam):
        collect_standard()
    if args.yolo or args.all:
        collect_yolo()
    if args.llm or args.all:
        collect_llm()
    if args.high_beam or args.all:
        collect_higher_beam()

    # ── Report ──────────────────────────────────────────────────────────────
    aggregate_report()

    pairs = get_training_pairs()
    print(f"\n\nTotal training pairs collected: {len(pairs)}")
