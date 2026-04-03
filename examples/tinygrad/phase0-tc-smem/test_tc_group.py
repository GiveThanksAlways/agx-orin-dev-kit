#!/usr/bin/env python3
"""Phase 0: Test TC + GROUP_REDUCE interaction.

Analyzes the kernel structure after TC optimization to understand
what REDUCE axes remain and whether GROUP can be applied.

Usage:
  DEV=NV python3 test_tc_group.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from tinygrad import Tensor, Device, dtypes
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.engine.realize import CompiledRunner, get_program, run_schedule
from tinygrad.helpers import TC_SELECT, TC_OPT, USE_TC
from tinygrad.uop.ops import Ops, AxisType
from tinygrad.device import Buffer
from dataclasses import replace
import numpy as np


def get_gemm_ast_and_bufs(M, N, K, dtype=dtypes.half):
  """Get the last GEMM AST and its buffers."""
  a = Tensor.rand(M, K, dtype=dtype)
  b = Tensor.rand(K, N, dtype=dtype)
  c = a.matmul(b, dtype=dtype)
  sched = c.schedule()
  # Find the matmul kernel (should be the last one with a REDUCE)
  for si in reversed(sched):
    if si.ast.op is Ops.SINK and any(u.op is Ops.REDUCE for u in si.ast.toposort()):
      bufs = [Buffer(x.device, x.size, x.dtype).allocate() if i < len(si.ast.src) else x
              for i, x in enumerate(si.bufs)]
      for b in bufs:
        b.ensure_allocated()
      return si.ast, bufs
  raise RuntimeError("No GEMM kernel found")


def analyze_tc_kernel(M, N, K, dtype=dtypes.half):
  """Analyze TC kernel shape and test GROUP applicability."""
  print(f"\n{'='*70}")
  print(f"GEMM: C[{M},{N}] = A[{M},{K}] @ B[{K},{N}] ({dtype.name})")
  print(f"FLOPs: {2*M*N*K:,.0f}")
  print(f"{'='*70}")

  ast, bufs = get_gemm_ast_and_bufs(M, N, K, dtype)
  ren = Device[Device.DEFAULT].renderer

  # 1. Baseline
  k_base = Scheduler(ast, ren)
  k_base.convert_loop_to_global()
  print(f"\n  Baseline shape: {k_base.colored_shape()}")
  print(f"  Axis types: {[str(x).split('.')[-1] for x in k_base.axis_types]}")
  print(f"  Full shape:  {k_base.full_shape}")

  # 2. Apply TC
  k_tc = k_base.copy()
  try:
    rngs = k_tc.apply_opt(Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1)))
    print(f"\n  After TC:")
    print(f"  Shape: {k_tc.colored_shape()}")
    print(f"  Axis types: {[str(x).split('.')[-1] for x in k_tc.axis_types]}")
    print(f"  Full shape:  {k_tc.full_shape}")

    # Show all axis info
    for at_name, at in [("GLOBAL", AxisType.GLOBAL), ("LOCAL", AxisType.LOCAL),
                        ("WARP", AxisType.WARP), ("REDUCE", AxisType.REDUCE),
                        ("UNROLL", AxisType.UNROLL), ("UPCAST", AxisType.UPCAST),
                        ("GROUP_REDUCE", AxisType.GROUP_REDUCE)]:
      ranges = k_tc.ranges_of(at)
      if ranges:
        print(f"  {at_name:14s} ranges: {[(r.arg[:-1], int(r.vmax+1)) for r in ranges]}")

    # 3. Try GROUP after TC
    for group_sz in [2, 4, 8, 16]:
      k_test = k_tc.copy()
      try:
        k_test.apply_opt(Opt(OptOps.GROUP, 0, group_sz))
        print(f"\n  TC + GROUP(sz={group_sz}) SUCCEEDED!")
        print(f"  Shape: {k_test.colored_shape()}")
        break
      except KernelOptError as e:
        print(f"  TC + GROUP(sz={group_sz}): BLOCKED ({e})")

    # 4. Try GROUPTOP after TC
    for group_sz in [2, 4, 8, 16]:
      k_test = k_tc.copy()
      try:
        k_test.apply_opt(Opt(OptOps.GROUPTOP, 0, group_sz))
        print(f"\n  TC + GROUPTOP(sz={group_sz}) SUCCEEDED!")
        print(f"  Shape: {k_test.colored_shape()}")
        break
      except KernelOptError as e:
        print(f"  TC + GROUPTOP(sz={group_sz}): BLOCKED ({e})")

    # 5. Show hand-coded opts path
    print(f"\n  Hand-coded opts applied:")
    k_hc = k_tc.copy()
    if rngs is not None:
      for tc_dim in [1, 0]:
        szs = [sz for sz in [5,4,3,2] if rngs[tc_dim].src[0].divides(sz) is not None]
        if szs:
          rngs[tc_dim] = k_hc.apply_opt(Opt(OptOps.UPCAST, k_hc.rngs.index(rngs[tc_dim]), szs[0]))[0]
          print(f"    UPCAST dim={tc_dim} sz={szs[0]}")
      if (szs := [sz for sz in [4,2] if rngs[0].src[0].divides(sz) is not None]):
        k_hc.apply_opt(Opt(OptOps.LOCAL, k_hc.rngs.index(rngs[0]), szs[0]))
        print(f"    LOCAL dim=0 sz={szs[0]}")
    print(f"  Final shape: {k_hc.colored_shape()}")
    print(f"  Axis types: {[str(x).split('.')[-1] for x in k_hc.axis_types]}")
    print(f"  Full shape:  {k_hc.full_shape}")

  except KernelOptError as e:
    print(f"\n  TC failed: {e}")


def bench_gemm(M, N, K, dtype=dtypes.half, warmup=5, iters=20):
  """Benchmark a GEMM."""
  a = Tensor.rand(M, K, dtype=dtype).realize()
  b = Tensor.rand(K, N, dtype=dtype).realize()

  for _ in range(warmup):
    c = a.matmul(b, dtype=dtype).realize()
    Device[Device.DEFAULT].synchronize()

  times = []
  for _ in range(iters):
    t0 = time.perf_counter()
    c = a.matmul(b, dtype=dtype).realize()
    Device[Device.DEFAULT].synchronize()
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1e6)

  med = sorted(times)[len(times)//2]
  flops = 2 * M * N * K
  tflops = flops / (med * 1e-6) / 1e12
  peak_pct = tflops / 26.0 * 100

  print(f"  {M:>5}x{K:>4}x{N:<5} {dtype.name}: {med:>8.0f} us  {tflops:.3f} TFLOPS  ({peak_pct:.1f}% of 26T peak)")
  return med, tflops


if __name__ == "__main__":
  print(f"Device: {Device.DEFAULT}")
  ren = Device[Device.DEFAULT].renderer
  print(f"Renderer: {ren.__class__.__name__}")
  if hasattr(ren, 'arch'): print(f"Arch: {ren.arch}")
  print(f"TC count: {len(ren.tensor_cores)}")
  print(f"Shared max: {ren.shared_max}")
  for i, tc in enumerate(ren.tensor_cores):
    print(f"  TC[{i}]: {tc.dims}  {tc.dtype_in.name}->{tc.dtype_out.name}  threads={tc.threads}  opts={tc.opts}")

  # Transformer-shaped GEMMs
  shapes = [
    (128, 2304, 768),   # QKV projection
    (128, 768, 768),    # Attention projection
    (128, 3072, 768),   # FFN up
    (128, 768, 3072),   # FFN down
    (1536, 128, 128),   # Batched attention
  ]

  for M, N, K in shapes:
    analyze_tc_kernel(M, N, K)

  print(f"\n{'='*70}")
  print("BENCHMARKS (current TC, no shared memory staging)")
  print(f"{'='*70}")
  for M, N, K in shapes:
    bench_gemm(M, N, K)
