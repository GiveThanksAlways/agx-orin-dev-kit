"""Debug which GROUPTOP sizes fit after TC+UPCAST+LOCAL."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))

from tinygrad import Tensor, dtypes, Device
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.engine.realize import run_schedule
from tinygrad.uop.ops import Ops, AxisType
from tinygrad.helpers import TC_SELECT, TC_OPT

a = Tensor.rand(128, 3072, dtype=dtypes.half)
b = Tensor.rand(3072, 768, dtype=dtypes.half)
c = a @ b
s = Tensor.schedule(c)
run_schedule(s[:-1])
ast = s[-1].ast

ren = Device["NV"].renderer
tk = Scheduler(ast, ren)
tk.convert_loop_to_global()
tc_opt = Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, 1))
rngs = tk.apply_opt(tc_opt)
for tc_dim in [1,0]:
    szs = [sz for sz in [5,4,3,2] if rngs[tc_dim].src[0].divides(sz) is not None]
    if szs:
        rngs[tc_dim] = tk.apply_opt(Opt(OptOps.UPCAST, tk.rngs.index(rngs[tc_dim]), szs[0]))[0]
szs = [sz for sz in [4,2] if rngs[0].src[0].divides(sz) is not None]
if szs:
    tk.apply_opt(Opt(OptOps.LOCAL, tk.rngs.index(rngs[0]), szs[0]))

print("REDUCE axes after TC+UPCAST+LOCAL:")
for r in tk.ranges_of(AxisType.REDUCE):
    print(f"  idx={tk.rngs.index(r)}, size={int(r.vmax+1)}")

for grp_sz in [16, 8, 4, 3, 2]:
    try:
        tk2 = tk.copy()
        tk2.apply_opt(Opt(OptOps.GROUPTOP, 0, grp_sz))
        print(f"GROUPTOP(0, {grp_sz}) OK")
        break
    except KernelOptError as e:
        print(f"GROUPTOP(0, {grp_sz}) FAIL: {e}")
