"""Dump TC GEMM kernel code showing per-warp load pattern."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from tinygrad import Tensor, dtypes, Device
from tinygrad.engine.realize import get_program
from tinygrad.device import Buffer
from tinygrad.engine.realize import run_schedule

def helper_realized_ast(r):
    if isinstance(r, Tensor): r = [r]
    s = Tensor.schedule(*r)
    run_schedule(s[:-1])
    bufs = [Buffer(x.device, x.size, x.dtype).allocate() if i < len(s[-1].ast.src) else x
            for i, x in enumerate(s[-1].bufs)]
    for b in bufs: b.ensure_allocated()
    return s[-1].ast, bufs

def main():
    print(f"Device: {Device.DEFAULT}")
    # Simple 128x128 matmul to see TC kernel
    a = Tensor.rand(128, 128, dtype=dtypes.half)
    b = Tensor.rand(128, 128, dtype=dtypes.half)
    c = a @ b
    ast, bufs = helper_realized_ast(c)

    ren = Device[Device.DEFAULT].renderer
    prg = get_program(ast, renderer=ren)
    print(f"Name: {prg.name}")
    print(f"Global: {prg.global_size}, Local: {prg.local_size}")
    print(f"\nCode:\n{prg.src}")

if __name__ == "__main__":
    main()
