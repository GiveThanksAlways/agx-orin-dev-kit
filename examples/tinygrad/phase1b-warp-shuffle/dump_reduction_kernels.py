"""Dump generated CUDA code for a softmax and layernorm kernel."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from dataclasses import replace
from tinygrad import Tensor, dtypes, Device
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.engine.realize import get_program, CompiledRunner, run_schedule
from tinygrad.uop.ops import Ops, AxisType
from tinygrad.device import Buffer

def helper_realized_ast(r):
    if isinstance(r, Tensor): r = [r]
    s = Tensor.schedule(*r)
    run_schedule(s[:-1])
    bufs = [Buffer(x.device, x.size, x.dtype).allocate() if i < len(s[-1].ast.src) else x
            for i, x in enumerate(s[-1].bufs)]
    for b in bufs: b.ensure_allocated()
    return s[-1].ast, bufs

def dump_kernel(name, ast, bufs, opts=None):
    ren = Device[Device.DEFAULT].renderer
    if opts is None:
        opts = ()
    prg = get_program(ast, renderer=ren, opts=tuple(opts))
    print(f"\n{'='*72}")
    print(f"{name}")
    print(f"{'='*72}")
    print(f"Name: {prg.name}")
    print(f"Global: {prg.global_size}, Local: {prg.local_size}")
    print(f"\nCode:\n{prg.src}")

def main():
    print(f"Device: {Device.DEFAULT}")

    # Softmax (128, 768) - like GPT-2 attention
    print("\n" + "#"*72)
    print("# SOFTMAX (128, 768) - attention scores")
    print("#"*72)
    x = Tensor.rand(128, 768, dtype=dtypes.half)
    y = x.softmax(axis=-1)
    # Softmax decomposes into multiple kernels - let's see them all
    s = Tensor.schedule(y)
    print(f"Softmax schedule: {len(s)} steps")
    for i, si in enumerate(s):
        if si.ast.op is Ops.SINK:
            bufs = [Buffer(x.device, x.size, x.dtype).allocate() if j < len(si.ast.src) else x
                    for j, x in enumerate(si.bufs)]
            for b in bufs: b.ensure_allocated()
            dump_kernel(f"Softmax kernel {i}", si.ast, bufs)

    # LayerNorm (128, 768)
    print("\n" + "#"*72)
    print("# LAYERNORM (128, 768)")
    print("#"*72)
    x = Tensor.rand(128, 768, dtype=dtypes.half)
    y = x.layernorm()
    s = Tensor.schedule(y)
    print(f"LayerNorm schedule: {len(s)} steps")
    for i, si in enumerate(s):
        if si.ast.op is Ops.SINK:
            bufs = [Buffer(x.device, x.size, x.dtype).allocate() if j < len(si.ast.src) else x
                    for j, x in enumerate(si.bufs)]
            for b in bufs: b.ensure_allocated()
            dump_kernel(f"LayerNorm kernel {i}", si.ast, bufs)

    # Simple reduction: sum across 768 elements
    print("\n" + "#"*72)
    print("# SIMPLE SUM (128, 768) -> (128,)")
    print("#"*72)
    x = Tensor.rand(128, 768, dtype=dtypes.half)
    y = x.sum(axis=-1)
    ast, bufs = helper_realized_ast(y)
    dump_kernel("Sum reduction", ast, bufs)

if __name__ == "__main__":
    main()
