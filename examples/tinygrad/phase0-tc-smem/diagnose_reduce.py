#!/usr/bin/env python3
"""Diagnose REDUCE structure after TC to see if GROUP can work."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from tinygrad import Tensor, Device, dtypes
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.helpers import TC_SELECT, TC_OPT
from tinygrad.uop.ops import Ops, AxisType
from tinygrad.helpers import merge_dicts

a = Tensor.rand(128, 768, dtype=dtypes.half)
b = Tensor.rand(768, 2304, dtype=dtypes.half)
c = a.matmul(b, dtype=dtypes.half)
sched = c.schedule()
ast = None
for si in reversed(sched):
  if si.ast.op is Ops.SINK and any(u.op is Ops.REDUCE for u in si.ast.toposort()):
    ast = si.ast
    break

ren = Device[Device.DEFAULT].renderer
k = Scheduler(ast, ren)
k.convert_loop_to_global()
rngs = k.apply_opt(Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1)))

print("=== After TC ===")
print(f"Full shape: {k.full_shape}")
print(f"Axis types: {[str(x).split('.')[-1] for x in k.axis_types]}")
print()

# Check REDUCE ops
reduce_ops = [u for u in k.ast.backward_slice if u.op is Ops.REDUCE]
print(f"REDUCE ops in AST: {len(reduce_ops)}")
for i, red in enumerate(reduce_ops):
  reduce_ranges = list(red.src[1:])
  print(f"\n  REDUCE[{i}]:")
  print(f"    arg (reduce op): {red.arg}")
  print(f"    num range children: {len(reduce_ranges)}")
  for r in reduce_ranges:
    if r.op is Ops.RANGE:
      print(f"    range: arg={r.arg} size={r.vmax+1}")
    else:
      print(f"    non-range child: {r.op} {r.arg}")

  # Check ranges inside the reduce's body (for the nested check)
  body_ranges = [u for u in red.toposort() if u.op is Ops.RANGE]
  print(f"    All ranges in reduce body:")
  for br in body_ranges:
    print(f"      {str(br.arg[-1]).split('.')[-1]:15s} arg={br.arg[:-1]} size={br.vmax+1}")

  # Simulate the nested check from postrange.py:156-158
  # The REDUCE range we'd GROUP is the first REDUCE range in k.rngs
  reduce_rngs = k.ranges_of(AxisType.REDUCE)
  print(f"\n  REDUCE ranges from Scheduler: {[(r.arg[:-1], int(r.vmax+1)) for r in reduce_rngs]}")

  for rng in reduce_rngs:
    # Find the REDUCE that contains this range
    matching_reduces = [u for u in k.ast.backward_slice if u.op is Ops.REDUCE
                        and rng in merge_dicts([r.ranges for r in u.src[1:]])]
    for mred in matching_reduces:
      inner_ranges = list(mred.ranges)
      print(f"\n  Checking GROUP for range {rng.arg[:-1]} (size={rng.vmax+1}):")
      print(f"    REDUCE has {len(inner_ranges)} ranges:")
      for ir in inner_ranges:
        print(f"      {str(ir.arg[-1]).split('.')[-1]:15s} arg={ir.arg[:-1]} size={ir.vmax+1}")
      # The check: no REDUCE/UNROLL/GROUP_REDUCE inside this reduce
      problematic = [u for u in inner_ranges if u.arg[-1] in (AxisType.REDUCE, AxisType.UNROLL, AxisType.GROUP_REDUCE)]
      if problematic:
        print(f"    WOULD FAIL: nested check finds {[(str(u.arg[-1]).split('.')[-1], u.arg[:-1]) for u in problematic]}")
      else:
        print(f"    WOULD PASS: no problematic nested ranges")
