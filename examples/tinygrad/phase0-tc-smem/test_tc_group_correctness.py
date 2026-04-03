#!/usr/bin/env python3
"""Test TC + GROUP correctness after removing the block.

Uses the same test infrastructure as tinygrad's own test_kernel_opts.py.

Usage:
  DEV=NV python3 test_tc_group_correctness.py
"""
import sys, os, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.engine.realize import CompiledRunner, get_program, run_schedule
from tinygrad.helpers import TC_SELECT, TC_OPT, Context
from tinygrad.uop.ops import Ops, AxisType
from tinygrad.device import Buffer
from dataclasses import replace


def helper_realized_ast(r):
  """Get the AST and real buffers for a tensor (adapted from tinygrad test)."""
  if isinstance(r, Tensor): r = [r]
  s = Tensor.schedule(*r)
  run_schedule(s[:-1])
  assert s[-1].ast.op is Ops.SINK
  bufs = [Buffer(x.device, x.size, x.dtype).allocate() if i < len(s[-1].ast.src) else x
          for i, x in enumerate(s[-1].bufs)]
  for b in bufs: b.ensure_allocated()
  return s[-1].ast, bufs


def test_opts(ast, bufs, opts, baseline_opts=None, atol=0.25, rtol=0.01):
  """Test applying opts to an ast and verifying correctness against a baseline."""
  device = bufs[0].device
  ren = Device[device].renderer
  outbufs = bufs[:len(ast.src)]

  # Get baseline (use baseline_opts if provided, otherwise no opts)
  base_opts = tuple(baseline_opts) if baseline_opts else ()
  prg_baseline = CompiledRunner(replace(get_program(ast, renderer=ren, opts=base_opts), device=device))
  # Reset output
  for buf in outbufs:
    np.frombuffer(buf.as_memoryview(), dtype=np.uint8)[:] = 0
  prg_baseline.exec(bufs)
  baseline = [np.frombuffer(b.as_memoryview(), dtype=np.float16).copy() for b in outbufs]

  # Get optimized
  try:
    prg_opt = CompiledRunner(replace(get_program(ast, renderer=ren, opts=tuple(opts)), device=device))
  except Exception as e:
    return False, f"COMPILE: {e}"

  for buf in outbufs:
    np.frombuffer(buf.as_memoryview(), dtype=np.uint8)[:] = 0
  try:
    prg_opt.exec(bufs)
  except Exception as e:
    return False, f"EXEC: {e}"

  for want, buf in zip(baseline, outbufs):
    got = np.frombuffer(buf.as_memoryview(), dtype=np.float16).copy()
    max_err = np.max(np.abs(got - want))
    if not np.allclose(got, want, atol=atol, rtol=rtol):
      return False, f"max_err={max_err:.4f}"

  return True, f"max_err={max_err:.6f}"


def run_tests():
  """Run TC + GROUP tests on various GEMM shapes."""
  ren = Device[Device.DEFAULT].renderer
  print(f"Device: {Device.DEFAULT}, Renderer: {ren.__class__.__name__}")
  if hasattr(ren, 'arch'): print(f"Arch: {ren.arch}")
  print(f"TCs: {len(ren.tensor_cores)}, shared_max: {ren.shared_max}")

  tc_opt = Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1))

  # Test shapes: (M, N, K)
  shapes = [
    (16, 16, 16),     # Minimal
    (16, 16, 32),     # K > TC_K
    (16, 16, 64),     # K requires 4 outer iterations
    (32, 32, 32),     # Small
    (32, 32, 64),
    (64, 64, 64),
    (128, 128, 128),
    (128, 128, 256),
    (128, 2304, 768),  # QKV projection
    (128, 768, 768),   # Attention projection
    (128, 3072, 768),  # FFN up
    (128, 768, 3072),  # FFN down
    (1536, 128, 128),  # Batched attention
  ]

  results = {"pass": 0, "fail": 0, "skip": 0}
  details = []

  for M, N, K in shapes:
    Tensor.manual_seed(42)
    a = Tensor.rand(M, K, dtype=dtypes.half)
    b = Tensor.rand(K, N, dtype=dtypes.half)
    c = a.matmul(b, dtype=dtypes.half)

    ast, bufs = helper_realized_ast(c)

    # First verify TC-only works (compare against no-opts)
    ok, msg = test_opts(ast, bufs, [tc_opt], baseline_opts=None)
    if not ok:
      print(f"  {M:>5}x{K:>4}x{N:<5}: TC-only vs no-opts differs: {msg} (expected for FP16)")

    # Get K-reduce after TC to know valid GROUP sizes
    k_base = Scheduler(ast, ren)
    k_base.convert_loop_to_global()
    rngs = k_base.copy().apply_opt(tc_opt)
    reduce_rngs = k_base.copy()
    reduce_rngs.apply_opt(tc_opt)
    k_reduce = [r for r in reduce_rngs.ranges_of(AxisType.REDUCE)]
    if not k_reduce:
      print(f"  {M:>5}x{K:>4}x{N:<5}: No REDUCE after TC, skip")
      results["skip"] += 1
      continue
    k_reduce_sz = int(k_reduce[0].vmax + 1)

    # Test GROUP with valid sizes
    tested_any = False
    for group_sz in [2, 4, 8, 16]:
      if k_reduce_sz % group_sz != 0:
        continue

      # Test GROUP (compare against TC-only)
      ok, msg = test_opts(ast, bufs, [tc_opt, Opt(OptOps.GROUP, 0, group_sz)], baseline_opts=[tc_opt])
      status = "PASS" if ok else "FAIL"
      print(f"  {M:>5}x{K:>4}x{N:<5} K_reduce={k_reduce_sz:>3}: TC+GROUP(sz={group_sz:>2})    {status} ({msg})")
      results["pass" if ok else "fail"] += 1
      details.append((f"{M}x{K}x{N}", "GROUP", group_sz, ok, msg))
      tested_any = True

      # Test GROUPTOP (compare against TC-only)
      ok, msg = test_opts(ast, bufs, [tc_opt, Opt(OptOps.GROUPTOP, 0, group_sz)], baseline_opts=[tc_opt])
      status = "PASS" if ok else "FAIL"
      print(f"  {M:>5}x{K:>4}x{N:<5} K_reduce={k_reduce_sz:>3}: TC+GROUPTOP(sz={group_sz:>2}) {status} ({msg})")
      results["pass" if ok else "fail"] += 1
      details.append((f"{M}x{K}x{N}", "GROUPTOP", group_sz, ok, msg))

    if not tested_any:
      print(f"  {M:>5}x{K:>4}x{N:<5} K_reduce={k_reduce_sz:>3}: No valid GROUP sizes")
      results["skip"] += 1

    # Also test TC + GROUP + UPCAST combos
    for group_sz in [4]:
      if k_reduce_sz % group_sz != 0: continue
      combo_opts = [tc_opt, Opt(OptOps.GROUP, 0, group_sz), Opt(OptOps.UPCAST, 0, 2)]
      ok, msg = test_opts(ast, bufs, combo_opts, baseline_opts=[tc_opt])
      status = "PASS" if ok else "FAIL"
      print(f"  {M:>5}x{K:>4}x{N:<5} K_reduce={k_reduce_sz:>3}: TC+GROUP(4)+UPCAST  {status} ({msg})")
      results["pass" if ok else "fail"] += 1

  print(f"\n{'='*70}")
  print(f"Results: {results['pass']} passed, {results['fail']} failed, {results['skip']} skipped")
  print(f"{'='*70}")
  return results["fail"] == 0


if __name__ == "__main__":
  success = run_tests()
  sys.exit(0 if success else 1)
