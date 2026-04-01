"""
ecm_cost_model.py — Symbolic ECM (Execution-Cache-Memory) Cost Model
======================================================================
Layer 2 of the 4-layer cost function for Orin AGX 64GB.

The ECM model predicts kernel execution cycles as:
    predicted_cycles = max(compute_cycles, L1_cycles, L2_cycles, DRAM_cycles)

Each term models one pipeline stage independently. This catches cases where
roofline says "compute bound" but you're actually L2-bandwidth bound.

Also models latency hiding via warp occupancy:
    warps_needed = memory_latency_cycles / instruction_issue_cycles
    If active_warps < warps_needed → latency-bound.
"""
import sys, os, math
try:
    import tomllib
except ImportError:
    import tomli as tomllib


DEFAULT_REGS_PER_THREAD = 64


def _round_up(value: int, quantum: int) -> int:
    if quantum <= 0:
        return value
    return ((value + quantum - 1) // quantum) * quantum


def _read_nested_attr(obj, *path):
    cur = obj
    for part in path:
        if cur is None or not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _coerce_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_kernel_resources(lib, default_regs_per_thread: int = DEFAULT_REGS_PER_THREAD) -> tuple[int, int]:
    """Best-effort extraction of register and shared-memory usage from tinygrad runtimes."""
    reg_paths = [
        ('func', 'num_regs'),
        ('func', 'regs'),
        ('num_regs',),
        ('regs_usage',),
        ('regs',),
    ]
    smem_paths = [
        ('func', 'shared_mem'),
        ('func', 'shared'),
        ('shared_mem',),
        ('shmem_usage',),
        ('shared',),
        ('smem',),
    ]

    regs = default_regs_per_thread
    for path in reg_paths:
        value = _read_nested_attr(lib, *path)
        if value is None:
            continue
        value = _coerce_int(value, 0)
        if value > 0:
            regs = value
            break

    smem = 0
    for path in smem_paths:
        value = _read_nested_attr(lib, *path)
        if value is None:
            continue
        value = _coerce_int(value, 0)
        if value >= 0:
            smem = value
            break

    return regs, smem


def sanitize_launch_config(hw, threads_per_block, regs_per_thread, smem_per_block) -> tuple[int, int, int]:
    """Clamp launch metadata to sane values for occupancy modeling."""
    tpb = _coerce_int(threads_per_block, 1)
    tpb = min(max(tpb, 1), max(hw.max_threads_per_block, 1))

    regs = _coerce_int(regs_per_thread, DEFAULT_REGS_PER_THREAD)
    if regs <= 0:
        regs = DEFAULT_REGS_PER_THREAD
    regs = min(regs, max(hw.max_regs_per_thread, 1))

    smem = _coerce_int(smem_per_block, 0)
    smem = max(smem, 0)
    if hw.smem_max_bytes > 0:
        smem = min(smem, hw.smem_max_bytes)

    return tpb, regs, smem


def resident_launch_state(hw, threads_per_block, regs_per_thread, smem_per_block) -> dict:
    """Estimate resident blocks/warps per SM using Ampere-like allocation granularity."""
    tpb, regs, smem = sanitize_launch_config(hw, threads_per_block, regs_per_thread, smem_per_block)
    warps_per_block = max(math.ceil(tpb / hw.warp_size), 1)

    blocks_by_limit = max(hw.max_blocks_per_sm, 1)
    blocks_by_threads = max(hw.max_threads_per_block // tpb, 1)

    regs_per_warp = _round_up(max(regs, 1) * hw.warp_size, 256)
    warps_by_regs = max(hw.regs_per_sm // max(regs_per_warp, 1), 1)
    blocks_by_regs = max(warps_by_regs // warps_per_block, 1)

    if smem > 0 and hw.smem_max_bytes > 0:
        smem_aligned = _round_up(smem, 128)
        blocks_by_smem = max(hw.smem_max_bytes // max(smem_aligned, 1), 1)
    else:
        blocks_by_smem = hw.max_blocks_per_sm

    resident_blocks = min(blocks_by_limit, blocks_by_threads, blocks_by_regs,
                          max(blocks_by_smem, 1))
    resident_blocks = max(resident_blocks, 1)
    active_warps = min(resident_blocks * warps_per_block, hw.max_warps_per_sm)

    return {
        'threads_per_block': tpb,
        'regs_per_thread': regs,
        'smem_per_block': smem,
        'warps_per_block': warps_per_block,
        'resident_blocks_per_sm': resident_blocks,
        'active_warps_per_sm': active_warps,
        'occupancy': active_warps / max(hw.max_warps_per_sm, 1),
    }


def load_hw_model(toml_path=None):
    """Load orin_hw_model.toml into a dict."""
    if toml_path is None:
        toml_path = os.path.join(os.path.dirname(__file__), 'orin_hw_model.toml')
    with open(toml_path, 'rb') as f:
        return tomllib.load(f)


class OrinHWModel:
    """Hardware parameters extracted from orin_hw_model.toml."""

    def __init__(self, toml_path=None):
        hw = load_hw_model(toml_path)

        # Device
        self.sm_count = hw['device']['sm_count']
        self.gpu_clock_ghz = hw['thermal']['gpu_clock_mhz'] / 1000.0

        # DRAM
        self.dram_read_gbps = hw['dram'].get('sustained_read_gbps', hw['dram']['sequential_read_gbps'])
        self.dram_write_gbps = hw['dram'].get('sustained_write_gbps', hw['dram']['sequential_write_gbps'])
        self.dram_latency_ns = hw['dram']['random_access_latency_ns']
        self.dram_latency_cycles = self.dram_latency_ns * self.gpu_clock_ghz

        # L2
        self.l2_size_bytes = hw['l2_cache']['size_bytes']
        self.l2_bw_gbps = hw['l2_cache']['bandwidth_gbps']
        self.l2_hit_ns = hw['l2_cache']['hit_latency_ns']
        self.l2_hit_cycles = hw['l2_cache']['hit_latency_cycles']

        # Shared memory
        self.smem_max_bytes = hw['shared_memory']['max_size_bytes']
        self.smem_bw_gbps = hw['shared_memory']['bandwidth_no_conflict_gbps']

        # Tensor Cores
        tc = hw.get('tensor_cores', {})
        self.tc_fp16_fp32_tflops = tc.get('fp16_fp32_m16n8k16_tflops', 0.0)
        self.tc_fp16_fp16_tflops = tc.get('fp16_fp16_m16n8k16_tflops', 0.0)
        self.tc_int8_tops = tc.get('int8_int32_m16n8k32_tops', 0.0)

        # ALU
        alu = hw.get('alu', {})
        self.fp32_fma_tflops = alu.get('fp32_fma_tflops', 0.0)
        self.fp16_fma_tflops = alu.get('fp16_fma_tflops', 0.0)

        # Warp scheduler
        ws = hw.get('warp_scheduler', {})
        self.warp_size = ws.get('warp_size', 32)
        self.max_warps_per_sm = ws.get('max_warps_per_sm', 48)
        self.max_threads_per_block = ws.get('max_threads_per_block', 1024)
        self.max_blocks_per_sm = ws.get('max_blocks_per_sm', 16)

        # Instruction latencies
        lat = ws.get('latencies', {})
        self.fma_fp32_cycles = lat.get('fma_fp32_cycles', 7.3)
        self.fma_fp16_cycles = lat.get('fma_fp16_cycles', 7.1)

        # Registers
        regs = hw.get('registers', {})
        self.regs_per_sm = regs.get('registers_per_sm', 65536)
        self.max_regs_per_thread = regs.get('max_registers_per_thread', 255)

        # Launch overhead
        launch = hw.get('launch', {})
        self.launch_overhead_us = launch.get('cuda_api_null_kernel_us', 15.0)

        # Multi-stream interference
        ms = hw.get('multi_stream', {})
        self.multi_stream_interference = ms.get('interference_factor', 1.0)

        # Cache residency curve (for interpolation)
        cr = hw.get('cache_residency', {})
        self.cache_curve = cr.get('curve', [])

        # Gap #8: Strided bandwidth data
        dram_strided = hw.get('dram', {}).get('strided_read_gbps', {})
        self.strided_bandwidth_gbps = {}
        for key, val in dram_strided.items():
            # Keys like "stride_4B" → parse byte stride
            try:
                stride_bytes = int(key.replace('stride_', '').replace('B', ''))
                self.strided_bandwidth_gbps[stride_bytes] = val
            except (ValueError, AttributeError):
                pass

        # MLP
        mlp = hw.get('mlp', {})
        self.mlp_values = {}
        for key, val in mlp.items():
            if key.startswith('chains_'):
                n = int(key.split('_')[1])
                self.mlp_values[n] = val


# ── ECM Model ────────────────────────────────────────────────────────────────

class ECMCostModel:
    """
    Execution-Cache-Memory cost model.

    Given a kernel's compute and memory characteristics, predicts execution
    time as max of overlapped pipeline stages.
    """

    def __init__(self, hw: OrinHWModel = None):
        self.hw = hw or OrinHWModel()

    def effective_bandwidth_gbps(self, working_set_bytes, access_stride_bytes=0):
        """Interpolate bandwidth from the cache residency curve.

        Gap #8: If access_stride_bytes > 0, apply a strided access penalty
        based on measured strided bandwidth data from orin_hw_model.toml.
        """
        curve = self.hw.cache_curve
        if not curve:
            if working_set_bytes <= self.hw.l2_size_bytes:
                return self.hw.l2_bw_gbps
            return self.hw.dram_read_gbps

        # Linear interpolation on sequential curve
        bw = None
        for i in range(len(curve) - 1):
            ws0, bw0 = curve[i]
            ws1, bw1 = curve[i + 1]
            if ws0 <= working_set_bytes <= ws1:
                frac = (working_set_bytes - ws0) / max(ws1 - ws0, 1)
                bw = bw0 + frac * (bw1 - bw0)
                break

        if bw is None:
            # Beyond curve bounds
            if working_set_bytes < curve[0][0]:
                bw = curve[0][1]
            else:
                bw = curve[-1][1]

        # Gap #8: Apply strided access penalty
        if access_stride_bytes > 0:
            strided_bw = self.hw.strided_bandwidth_gbps
            if strided_bw:
                # Find closest stride measurement
                stride_key = None
                min_diff = float('inf')
                for sb, sbw in strided_bw.items():
                    diff = abs(sb - access_stride_bytes)
                    if diff < min_diff:
                        min_diff = diff
                        stride_key = sb
                if stride_key is not None:
                    # Ratio of strided to sequential BW as penalty factor
                    seq_bw = self.hw.dram_read_gbps
                    if seq_bw > 0:
                        stride_penalty = strided_bw[stride_key] / seq_bw
                        bw *= stride_penalty

        return bw

    def occupancy(self, threads_per_block, regs_per_thread, smem_per_block):
        """Compute SM occupancy as fraction of max warps."""
        return resident_launch_state(self.hw, threads_per_block, regs_per_thread,
                                     smem_per_block)['occupancy']

    def latency_bound_penalty(self, active_warps_per_sm, memory_latency_cycles):
        """
        Compute latency-hiding penalty factor.
        warps_needed = memory_latency / instruction_issue_rate
        If active_warps < warps_needed, we're latency bound.
        """
        # The warp scheduler issues 1 instruction per cycle per sub-partition.
        # With 4 sub-partitions per SM on Ampere, issue rate = 4 insns/cycle.
        # Each warp needs memory_latency_cycles before it can issue next insn.
        issue_rate_per_cycle = 4  # sub-partitions on SM 8.7
        warps_needed = memory_latency_cycles / issue_rate_per_cycle
        if active_warps_per_sm >= warps_needed:
            return 1.0  # no penalty
        return warps_needed / max(active_warps_per_sm, 1)

    def predict_kernel(self, flops, bytes_read, bytes_written,
                       working_set_bytes=None,
                       threads_per_block=256, regs_per_thread=32,
                       smem_per_block=0, grid_blocks=None,
                       dtype='fp16', use_tensor_cores=False,
                       n_streams=1):
        """
        Predict kernel execution time in seconds.

        Parameters
        ----------
        flops : int
            Total floating point operations.
        bytes_read : int
            Total bytes read from memory.
        bytes_written : int
            Total bytes written to memory.
        working_set_bytes : int, optional
            Working set size (determines L2 vs DRAM). Auto-estimated if None.
        threads_per_block : int
        regs_per_thread : int
        smem_per_block : int
        grid_blocks : int, optional
            Number of thread blocks. Auto-estimated from SM count if None.
        dtype : str
            'fp16' or 'fp32' for compute throughput selection.
        use_tensor_cores : bool
            Whether kernel uses tensor core instructions.
        n_streams : int
            Number of concurrent streams (for interference modeling).

        Returns
        -------
        dict with 'time_s', 'cycles', 'bottleneck', breakdown terms
        """
        hw = self.hw

        if working_set_bytes is None:
            # Unique bytes is a better working set estimate than total traffic,
            # because reused data stays in cache. Use memory_bytes (unique) if
            # passed via bytes_read+bytes_written being the total traffic.
            working_set_bytes = bytes_read + bytes_written

        if grid_blocks is None:
            grid_blocks = hw.sm_count * 4  # reasonable default

        threads_per_block, regs_per_thread, smem_per_block = sanitize_launch_config(
            hw, threads_per_block, regs_per_thread, smem_per_block)

        # ── Compute cycles ────────────────────────────────────────────
        if use_tensor_cores:
            if dtype == 'fp16':
                peak_tflops = hw.tc_fp16_fp32_tflops
            elif dtype == 'int8':
                peak_tflops = hw.tc_int8_tops
            else:
                peak_tflops = hw.tc_fp16_fp32_tflops
        else:
            if dtype == 'fp16':
                peak_tflops = hw.fp16_fma_tflops
            else:
                peak_tflops = hw.fp32_fma_tflops

        if peak_tflops > 0:
            compute_time_s = flops / (peak_tflops * 1e12)
        else:
            compute_time_s = float('inf')
        compute_cycles = compute_time_s * hw.gpu_clock_ghz * 1e9

        # ── Memory cycles (ECM: separate L2 and DRAM) ────────────────
        eff_bw_gbps = self.effective_bandwidth_gbps(working_set_bytes)

        # Apply multi-stream interference
        if n_streams > 1:
            eff_bw_gbps *= hw.multi_stream_interference

        total_bytes = bytes_read + bytes_written
        if eff_bw_gbps > 0:
            mem_time_s = total_bytes / (eff_bw_gbps * 1e9)
        else:
            mem_time_s = float('inf')
        mem_cycles = mem_time_s * hw.gpu_clock_ghz * 1e9

        # Separate L2 and DRAM contributions
        if working_set_bytes <= hw.l2_size_bytes:
            l2_cycles = mem_cycles
            dram_cycles = 0.0
        else:
            # Fraction of accesses that miss L2
            l2_fraction = min(hw.l2_size_bytes / max(working_set_bytes, 1), 1.0)
            l2_bytes = total_bytes * l2_fraction
            dram_bytes = total_bytes * (1 - l2_fraction)
            l2_cycles = l2_bytes / (hw.l2_bw_gbps * 1e9) * hw.gpu_clock_ghz * 1e9
            dram_cycles = dram_bytes / (hw.dram_read_gbps * 1e9) * hw.gpu_clock_ghz * 1e9

        # ── Shared memory cycles (if kernel uses smem) ────────────────
        smem_cycles = 0.0
        if smem_per_block > 0 and hw.smem_bw_gbps > 0:
            # Estimate smem traffic: each block reads/writes its smem allocation
            # at least once per kernel execution. This is approximate.
            smem_total_bytes = smem_per_block * grid_blocks
            smem_cycles = smem_total_bytes / (hw.smem_bw_gbps * 1e9) * hw.gpu_clock_ghz * 1e9

        # ── Occupancy & latency hiding ────────────────────────────────
        launch_state = resident_launch_state(hw, threads_per_block, regs_per_thread,
                             smem_per_block)
        occ = launch_state['occupancy']
        active_warps_per_sm = launch_state['active_warps_per_sm']

        # Memory latency to hide depends on cache level
        if working_set_bytes <= hw.l2_size_bytes:
            mem_lat_cycles = hw.l2_hit_cycles
        else:
            mem_lat_cycles = hw.dram_latency_cycles

        lat_penalty = self.latency_bound_penalty(active_warps_per_sm, mem_lat_cycles)

        # ── ECM: max of pipeline stages ────────────────────────────
        ecm_cycles = max(compute_cycles, l2_cycles, dram_cycles, smem_cycles)

        # Apply latency penalty ONLY to the memory-bound fraction.
        # For compute-bound kernels, compute hides memory latency.
        mem_cycles_total = l2_cycles + dram_cycles
        if ecm_cycles > 0 and lat_penalty > 1.0:
            mem_fraction = mem_cycles_total / (compute_cycles + mem_cycles_total) \
                           if (compute_cycles + mem_cycles_total) > 0 else 0.0
            effective_penalty = 1.0 + (lat_penalty - 1.0) * mem_fraction
            ecm_cycles *= effective_penalty
        else:
            effective_penalty = 1.0

        # Add launch overhead
        launch_cycles = hw.launch_overhead_us * 1e-6 * hw.gpu_clock_ghz * 1e9

        # Per-block scheduling overhead: each thread block incurs a small cost
        # for dispatch, instruction cache warming, and register file allocation.
        # This is the primary ranking signal when flops and bytes are constant
        # across candidates but block sizes differ. Calibrated from beam data
        # where grid_blocks universally correlates with actual time (rho=0.60).
        BLOCK_OVERHEAD_NS = 30  # calibrated from beam data sweep (optimal MAPE + rho)
        block_overhead_cycles = grid_blocks * BLOCK_OVERHEAD_NS * 1e-9 * hw.gpu_clock_ghz * 1e9

        total_cycles = ecm_cycles + launch_cycles + block_overhead_cycles

        total_time_s = total_cycles / (hw.gpu_clock_ghz * 1e9)

        # Determine bottleneck
        raw_stages = {
            'compute': compute_cycles,
            'l2_bw': l2_cycles,
            'dram_bw': dram_cycles,
            'smem_bw': smem_cycles,
        }
        bottleneck = max(raw_stages, key=raw_stages.get)
        if lat_penalty > 1.1:
            bottleneck = f'latency({bottleneck})'

        return {
            'time_s': total_time_s,
            'time_us': total_time_s * 1e6,
            'cycles': total_cycles,
            'bottleneck': bottleneck,
            'compute_cycles': compute_cycles,
            'l2_cycles': l2_cycles,
            'dram_cycles': dram_cycles,
            'smem_cycles': smem_cycles,
            'occupancy': occ,
            'latency_penalty': effective_penalty,
            'eff_bandwidth_gbps': eff_bw_gbps,
            'launch_overhead_cycles': launch_cycles,
        }


# ── Convenience: matmul cost function ────────────────────────────────────────

def cost_matmul(M, N, K, tile_m, tile_n, tile_k, hw=None, model=None,
                dtype='fp16', use_tc=True):
    """
    Symbolic cost model for tiled matrix multiply C[M,N] = A[M,K] × B[K,N].

    Parameters
    ----------
    M, N, K : int
        Matrix dimensions.
    tile_m, tile_n, tile_k : int
        Tile sizes in M, N, K dimensions.
    """
    if model is None:
        model = ECMCostModel(hw)
    if hw is None:
        hw = model.hw

    elem_bytes = 2 if dtype in ('fp16', 'int8') else 4
    out_bytes = 4  # accumulator is always f32 or i32

    flops = 2 * M * N * K

    # Tile counts
    n_tiles_m = math.ceil(M / tile_m)
    n_tiles_n = math.ceil(N / tile_n)
    n_tiles_k = math.ceil(K / tile_k)

    # Data movement model:
    # Unique bytes: A[M,K] + B[K,N] + C[M,N]
    a_unique_bytes = M * K * elem_bytes
    b_unique_bytes = K * N * elem_bytes
    c_unique_bytes = M * N * out_bytes

    # Working set per SM: one A tile + one B tile + one C tile in shared mem
    ws_per_tile = (tile_m * tile_k + tile_k * tile_n) * elem_bytes + \
                  tile_m * tile_n * out_bytes

    # L2 reuse model:
    # The key question: how many times does each byte of A/B get loaded from DRAM?
    #
    # For a tiled GEMM iterating over K-strips:
    #   Per K-strip, we touch: A[:,k:k+tile_k] and B[k:k+tile_k,:]
    #   If these fit in L2 together, each K-strip loads unique data once.
    #
    # Per-tile working set in L2:
    #   a_tile = tile_m * tile_k * elem_bytes
    #   b_tile = tile_k * tile_n * elem_bytes
    #   c_tile = tile_m * tile_n * out_bytes
    a_tile_bytes = tile_m * tile_k * elem_bytes
    b_tile_bytes = tile_k * tile_n * elem_bytes
    c_tile_bytes = tile_m * tile_n * out_bytes
    tile_working_set = a_tile_bytes + b_tile_bytes + c_tile_bytes

    # K-strip level: A[M, tile_k] + B[tile_k, N] fit in L2?
    a_strip = M * tile_k * elem_bytes
    b_strip = tile_k * N * elem_bytes
    k_strip_bytes = a_strip + b_strip

    if k_strip_bytes + c_unique_bytes <= hw.l2_size_bytes:
        # Best case: whole K-strip + output fits in L2
        total_read = a_unique_bytes + b_unique_bytes
        total_write = c_unique_bytes
        working_set = k_strip_bytes
    elif k_strip_bytes <= hw.l2_size_bytes:
        # K-strip fits but C doesn't. C tiles are written out per tile.
        # Each matrix loaded ~once from DRAM.
        total_read = a_unique_bytes + b_unique_bytes
        total_write = c_unique_bytes
        working_set = k_strip_bytes
    else:
        # K-strip doesn't fit in L2. Estimate reloading.
        # With good scheduling, B tiles can be reused across M dimension.
        # Number of times B is re-read ≈ n_tiles_m * (b_strip / L2_size)
        b_reuse_factor = max(1, math.ceil(b_strip / hw.l2_size_bytes))
        a_reuse_factor = max(1, math.ceil(a_strip / hw.l2_size_bytes))
        total_read = a_unique_bytes * a_reuse_factor + b_unique_bytes * b_reuse_factor
        total_write = c_unique_bytes
        working_set = min(k_strip_bytes, hw.l2_size_bytes)

    # Threads per block: typically 256 for matmul
    warps_per_tile = math.ceil((tile_m * tile_n) / (hw.warp_size * 16))  # 16 elems per TC
    threads_per_block = min(max(warps_per_tile * hw.warp_size, 32), 1024)

    # Registers per thread estimate
    # TC matmul: ~32 regs for accumulators + ~16 for A/B fragments + ~16 overhead
    regs_per_thread = min(32 + 16 + 16, hw.max_regs_per_thread)

    grid_blocks = n_tiles_m * n_tiles_n

    return model.predict_kernel(
        flops=flops,
        bytes_read=total_read,
        bytes_written=total_write,
        working_set_bytes=working_set,
        threads_per_block=threads_per_block,
        regs_per_thread=regs_per_thread,
        smem_per_block=ws_per_tile,
        grid_blocks=grid_blocks,
        dtype=dtype,
        use_tensor_cores=use_tc,
    )


def cost_elementwise(N, dtype='fp16', op_per_elem=1, hw=None, model=None):
    """
    Cost model for elementwise operations (relu, add, mul, etc.).

    Parameters
    ----------
    N : int
        Number of elements.
    dtype : str
    op_per_elem : int
        FLOPs per element (1 for add, 2 for fma, etc.)
    """
    if model is None:
        model = ECMCostModel(hw)
    if hw is None:
        hw = model.hw

    elem_bytes = 2 if dtype == 'fp16' else 4
    bytes_read = N * elem_bytes
    bytes_written = N * elem_bytes
    flops = N * op_per_elem

    # Typical elementwise: 256 threads/block, 4 elements per thread
    threads_per_block = 256
    elems_per_block = threads_per_block * 4
    grid_blocks = math.ceil(N / elems_per_block)

    return model.predict_kernel(
        flops=flops,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        working_set_bytes=bytes_read + bytes_written,
        grid_blocks=grid_blocks,
        threads_per_block=threads_per_block,
        dtype=dtype,
        use_tensor_cores=False,
    )


def cost_reduce(N, reduce_dim, dtype='fp16', hw=None, model=None):
    """
    Cost model for reduction operations (sum, max, etc.).

    Parameters
    ----------
    N : int
        Total elements before reduction.
    reduce_dim : int
        Size of the dimension being reduced.
    """
    if model is None:
        model = ECMCostModel(hw)
    if hw is None:
        hw = model.hw

    elem_bytes = 2 if dtype == 'fp16' else 4
    output_elems = N // reduce_dim
    bytes_read = N * elem_bytes
    bytes_written = output_elems * elem_bytes
    flops = N  # one op per element in reduction

    # One block per output element (each block reduces reduce_dim elements)
    threads_per_block = min(256, reduce_dim)
    grid_blocks = max(1, output_elems)

    return model.predict_kernel(
        flops=flops,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        working_set_bytes=bytes_read + bytes_written,
        grid_blocks=grid_blocks,
        threads_per_block=threads_per_block,
        dtype=dtype,
        use_tensor_cores=False,
    )


# ── Self-test ────────────────────────────────────────────────────────────────

def _self_test():
    """Quick sanity check of the cost model."""
    print("=" * 60)
    print("ECM Cost Model — Self Test")
    print("=" * 60)

    hw = OrinHWModel()
    model = ECMCostModel(hw)
    print(f"  GPU: {hw.sm_count} SMs @ {hw.gpu_clock_ghz:.2f} GHz")
    print(f"  TC FP16: {hw.tc_fp16_fp32_tflops:.1f} TFLOPS")
    print(f"  DRAM: {hw.dram_read_gbps:.1f} GB/s read")
    print(f"  L2: {hw.l2_bw_gbps:.1f} GB/s, {hw.l2_size_bytes // 1024 // 1024} MB")
    print()

    # Test 1: Small matmul (should be L2-resident, compute-bound)
    print("--- GEMM 256×256×256 (tile 64×64×32) ---")
    r = cost_matmul(256, 256, 256, 64, 64, 32, model=model)
    print(f"  Predicted: {r['time_us']:.1f} us ({r['bottleneck']})")
    print(f"  Compute: {r['compute_cycles']:.0f} cyc, L2: {r['l2_cycles']:.0f} cyc, "
          f"DRAM: {r['dram_cycles']:.0f} cyc")
    print(f"  Occupancy: {r['occupancy']:.2%}, Latency penalty: {r['latency_penalty']:.2f}x")
    print()

    # Test 2: Large matmul (DRAM-heavy)
    print("--- GEMM 4096×4096×4096 (tile 128×128×32) ---")
    r = cost_matmul(4096, 4096, 4096, 128, 128, 32, model=model)
    print(f"  Predicted: {r['time_us']:.1f} us ({r['bottleneck']})")
    print(f"  Compute: {r['compute_cycles']:.0f} cyc, L2: {r['l2_cycles']:.0f} cyc, "
          f"DRAM: {r['dram_cycles']:.0f} cyc")
    print(f"  Occupancy: {r['occupancy']:.2%}, Latency penalty: {r['latency_penalty']:.2f}x")
    print()

    # Test 3: Elementwise (pure memory bound)
    N = 1024 * 1024  # 1M elements
    print(f"--- Elementwise add ({N} FP16 elements = {N*2/1024:.0f} KB) ---")
    r = cost_elementwise(N, dtype='fp16', op_per_elem=1, model=model)
    print(f"  Predicted: {r['time_us']:.1f} us ({r['bottleneck']})")
    print(f"  Eff BW: {r['eff_bandwidth_gbps']:.1f} GB/s")
    print()

    # Test 4: Large elementwise (DRAM-bound)
    N = 64 * 1024 * 1024  # 64M elements
    print(f"--- Elementwise add ({N} FP16 elements = {N*2//1024//1024} MB) ---")
    r = cost_elementwise(N, dtype='fp16', op_per_elem=1, model=model)
    print(f"  Predicted: {r['time_us']:.1f} us ({r['bottleneck']})")
    print(f"  Eff BW: {r['eff_bandwidth_gbps']:.1f} GB/s")
    print()

    # Test 5: Reduction
    print(f"--- Reduce sum (1M → 1K, reduce_dim=1024) ---")
    r = cost_reduce(1024 * 1024, 1024, dtype='fp16', model=model)
    print(f"  Predicted: {r['time_us']:.1f} us ({r['bottleneck']})")
    print()

    # Test 6: Tile size comparison for matmul
    print("--- GEMM 1024×1024×1024 — Tile Size Sweep ---")
    tiles = [(32, 32, 32), (64, 64, 32), (128, 128, 32), (64, 64, 64), (128, 64, 32)]
    for tm, tn, tk in tiles:
        r = cost_matmul(1024, 1024, 1024, tm, tn, tk, model=model)
        print(f"  tile ({tm:3d},{tn:3d},{tk:3d}): {r['time_us']:8.1f} us  "
              f"[{r['bottleneck']:>12s}] occ={r['occupancy']:.0%}")


if __name__ == '__main__':
    _self_test()
