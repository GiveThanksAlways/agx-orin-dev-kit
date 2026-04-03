#!/usr/bin/env python3
"""Debug TC+GROUP: dump the generated kernel code to see what's wrong."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from tinygrad import Tensor, Device, dtypes
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.engine.realize import get_program
from tinygrad.helpers import TC_SELECT, TC_OPT
from tinygrad.uop.ops import Ops, AxisType

# Small GEMM for easier analysis
M, N, K = 16, 16, 32
a = Tensor.rand(M, K, dtype=dtypes.half)
b = Tensor.rand(K, N, dtype=dtypes.half)
c = a.matmul(b, dtype=dtypes.half)
sched = c.schedule()
ast = None
for si in reversed(sched):
  if si.ast.op is Ops.SINK and any(u.op is Ops.REDUCE for u in si.ast.toposort()):
    ast = si.ast
    break

ren = Device[Device.DEFAULT].renderer
tc_opt = Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1))

# 1. TC-only code
print("="*80)
print("TC-ONLY KERNEL")
print("="*80)
prg_tc = get_program(ast, renderer=ren, opts=(tc_opt,))
print(f"Name: {prg_tc.name}")
print(f"Global size: {prg_tc.global_size}")
print(f"Local size: {prg_tc.local_size}")
print(f"\nCode:\n{prg_tc.src}")

# 2. TC + GROUP code
print("\n" + "="*80)
print("TC + GROUP(sz=2) KERNEL")
print("="*80)
try:
  prg_group = get_program(ast, renderer=ren, opts=(tc_opt, Opt(OptOps.GROUP, 0, 2)))
  print(f"Name: {prg_group.name}")
  print(f"Global size: {prg_group.global_size}")
  print(f"Local size: {prg_group.local_size}")
  print(f"\nCode:\n{prg_group.src}")
except Exception as e:
  print(f"FAILED: {e}")
  import traceback; traceback.print_exc()

# 3. Dump the optimized AST for TC+GROUP
print("\n" + "="*80)
print("TC + GROUP AST ANALYSIS")
print("="*80)
k = Scheduler(ast, ren)
k.convert_loop_to_global()
rngs = k.apply_opt(tc_opt)
print(f"After TC: {k.colored_shape()}")
print(f"Axis types: {[str(x).split('.')[-1] for x in k.axis_types]}")
print(f"Full shape: {k.full_shape}")
print(f"REDUCE ranges: {[(r.arg, int(r.vmax+1)) for r in k.ranges_of(AxisType.REDUCE)]}")

k2 = k.copy()
k2.apply_opt(Opt(OptOps.GROUP, 0, 2))
print(f"\nAfter TC+GROUP: {k2.colored_shape()}")
print(f"Axis types: {[str(x).split('.')[-1] for x in k2.axis_types]}")
print(f"Full shape: {k2.full_shape}")
print(f"REDUCE ranges: {[(r.arg, int(r.vmax+1)) for r in k2.ranges_of(AxisType.REDUCE)]}")
print(f"GROUP_REDUCE ranges: {[(r.arg, int(r.vmax+1)) for r in k2.ranges_of(AxisType.GROUP_REDUCE)]}")
