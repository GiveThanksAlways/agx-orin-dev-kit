#!/usr/bin/env python3
"""Minimal hot path example"""

import ctypes, numpy as np
from tinygrad import Tensor, dtypes, Device
from tinygrad.engine.jit import TinyJit
from export_graph import export_hot_path_config
from hot_path_ctypes import HotPathConfig, build_c_config

# 1. Build a model (anything tinygrad)
W1 = Tensor.randn(12, 128, dtype=dtypes.float16).contiguous().realize()
W2 = Tensor.randn(128, 4, dtype=dtypes.float16).contiguous().realize()


def forward(x):
    return x.linear(W1).gelu().linear(W2)


# 2. Allocate static buffers
static_x = Tensor.zeros(1, 12, dtype=dtypes.float16).contiguous().realize()
static_out = Tensor.zeros(1, 4, dtype=dtypes.float16).contiguous().realize()
in_addr = static_x._buffer()._buf.cpu_view().addr
out_addr = static_out._buffer()._buf.cpu_view().addr


# 3. Wrap in @TinyJit
@TinyJit
def run():
    static_out.assign(forward(static_x)).realize()


# 4. Warmup (20 calls captures JIT + builds HCQGraph)
for _ in range(20):
    run()
    Device["NV"].synchronize()

# 5. Export + load C hot path
cfg = export_hot_path_config(
    run, Device["NV"], static_x._buffer(), static_out._buffer()
)

lib = ctypes.CDLL("hot_path.so")
c_cfg = build_c_config(cfg)  # helper to fill the ctypes struct
lib.hot_path_init(ctypes.byref(c_cfg))

# 6. Keep calling the hot path
sensor = np.random.randn(12).astype(np.float16)
result = np.zeros(4, dtype=np.float16)
for _ in range(1000):
    ns = lib.hot_path_run_iteration(
        ctypes.byref(c_cfg), sensor.ctypes.data, result.ctypes.data
    )
print(f"last output: {result}, last iteration: {ns / 1000:.1f} us")
