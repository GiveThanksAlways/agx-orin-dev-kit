"""ctypes bindings for hot_path_config_t (must match hot_path.h)."""
import ctypes

MAX_PATCHES = 512
MAX_QUEUE_SIGNALS = 16

class PatchEntry(ctypes.Structure):
    _fields_ = [
        ("addr",     ctypes.c_uint64),
        ("var_type", ctypes.c_uint32),
        ("mask",     ctypes.c_uint32),
    ]

class HotPathConfig(ctypes.Structure):
    _fields_ = [
        ("input_buf_addr",       ctypes.c_uint64),
        ("output_buf_addr",      ctypes.c_uint64),
        ("input_size",           ctypes.c_uint32),
        ("output_size",          ctypes.c_uint32),
        ("gpfifo_ring_addr",     ctypes.c_uint64),
        ("gpfifo_gpput_addr",    ctypes.c_uint64),
        ("gpfifo_entries_count", ctypes.c_uint32),
        ("gpfifo_token",         ctypes.c_uint32),
        ("gpfifo_put_value",     ctypes.c_uint32),
        ("cmdq_gpu_addr",        ctypes.c_uint64),
        ("cmdq_len_u32",         ctypes.c_uint32),
        ("gpu_mmio_addr",        ctypes.c_uint64),
        ("timeline_signal_addr", ctypes.c_uint64),
        ("timeline_value",       ctypes.c_uint32),
        ("last_tl_value",        ctypes.c_uint32),
        ("kick_signal_addr",     ctypes.c_uint64),
        ("kickoff_value",        ctypes.c_uint32),
        ("num_queue_signals",    ctypes.c_uint32),
        ("queue_signal_addrs",   ctypes.c_uint64 * MAX_QUEUE_SIGNALS),
        ("num_patches",          ctypes.c_uint32),
        ("patches",              PatchEntry * MAX_PATCHES),
        ("gpfifo_entry",         ctypes.c_uint64),
    ]

_SCALAR_FIELDS = [
    "input_buf_addr", "output_buf_addr", "input_size", "output_size",
    "gpfifo_ring_addr", "gpfifo_gpput_addr", "gpfifo_entries_count",
    "gpfifo_token", "gpfifo_put_value", "cmdq_gpu_addr", "cmdq_len_u32",
    "gpu_mmio_addr", "timeline_signal_addr", "timeline_value", "last_tl_value",
    "kick_signal_addr", "kickoff_value",
]

def build_c_config(cfg_dict):
    """Populate a HotPathConfig from an export_hot_path_config() dict."""
    c = HotPathConfig()
    for f in _SCALAR_FIELDS:
        setattr(c, f, cfg_dict[f])
    for i, p in enumerate(cfg_dict["patches"]):
        c.patches[i].addr     = p["addr"]
        c.patches[i].var_type = p["var_type"]
        c.patches[i].mask     = p["mask"]
    c.num_patches = len(cfg_dict["patches"])
    for i, addr in enumerate(cfg_dict["queue_signal_addrs"]):
        c.queue_signal_addrs[i] = addr
    c.num_queue_signals = len(cfg_dict["queue_signal_addrs"])
    return c
