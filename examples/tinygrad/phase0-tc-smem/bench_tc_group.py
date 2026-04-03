"""Benchmark TC-only vs TC+GROUP to measure the shared memory reduction impact."""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("TINYGRAD_PATH", os.path.join(os.path.dirname(__file__), "../../../external/tinygrad")))

from dataclasses import replace
from tinygrad import Tensor, dtypes, Device
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.engine.realize import get_program, CompiledRunner, run_schedule
from tinygrad.helpers import TC_SELECT, TC_OPT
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

def bench_kernel(ast, bufs, opts, warmup=5, iters=20):
  device = bufs[0].device
  ren = Device[device].renderer
  prg = CompiledRunner(replace(get_program(ast, renderer=ren, opts=tuple(opts)), device=device))
  for _ in range(warmup):
    prg.exec(bufs)
  times = []
  for _ in range(iters):
    et = prg(bufs, {}, wait=True)
    if et is not None:
      times.append(et * 1e6)
  if not times: return float('inf')
  times.sort()
  return times[len(times)//2]

def main():
  ren = Device[Device.DEFAULT].renderer
  print(f"Device: {Device.DEFAULT}, Renderer: {ren.__class__.__name__}, Arch: {getattr(ren, 'arch', 'N/A')}")
  print(f"TCs: {len(ren.tensor_cores)}, shared_max: {ren.shared_max}")
  print(f"Peak FP16 TC: 26 TFLOPS, DRAM BW: 163.8 GB/s")
  print()

  tc_opt = Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1))

  shapes = [
    (128, 128, 128),
    (128, 128, 256),
    (128, 2304, 768),
    (128, 768, 768),
    (128, 3072, 768),
    (128, 768, 3072),
    (1536, 128, 128),
  ]

  print(f"{'Shape':>20} | {'TC-only (µs)':>12} | {'TC+GRP best (µs)':>17} | {'Speedup':>8} | {'TFLOPS':>7} | {'% peak':>7} | {'Best GRP sz':>11}")
  print("-" * 110)

  for M, N, K in shapes:
    Tensor.manual_seed(42)
    a = Tensor.rand(M, K, dtype=dtypes.half)
    b = Tensor.rand(K, N, dtype=dtypes.half)
    c = a.matmul(b, dtype=dtypes.half)
    ast, bufs = helper_realized_ast(c)

    # TC-only baseline
    tc_time = bench_kernel(ast, bufs, [tc_opt])

    # Try various GROUP sizes
    best_grp_time = float('inf')
    best_grp_sz = 0
    for grp_sz in [2, 4, 8, 16, 32]:
      try:
        t = bench_kernel(ast, bufs, [tc_opt, Opt(OptOps.GROUPTOP, 0, grp_sz)])
        if t < best_grp_time:
          best_grp_time = t
          best_grp_sz = grp_sz
      except Exception:
        pass

    flops = 2 * M * N * K
    best_time = min(tc_time, best_grp_time)
    tflops = flops / best_time / 1e6
    pct_peak = tflops / 26.0 * 100

    speedup = tc_time / best_grp_time if best_grp_time < float('inf') else 0

    print(f"  {M:>4}x{N:>4}x{K:<4} | {tc_time:>12.1f} | {best_grp_time:>17.1f} | {speedup:>7.2f}x | {tflops:>6.2f}T | {pct_peak:>6.1f}% | {best_grp_sz:>11}")

  print()
  print("Note: 'Speedup' = TC-only / TC+GROUP best. >1.0 means GROUP is faster.")

if __name__ == "__main__":
  main()
