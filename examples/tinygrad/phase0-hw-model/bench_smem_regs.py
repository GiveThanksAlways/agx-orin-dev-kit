"""
bench_smem_regs.py — Shared memory & register file microbenchmarks
===================================================================
Measures:
  1. Shared memory bandwidth (no conflict, various conflict patterns)
  2. Bank conflict penalty
  3. Max shared memory per SM
  4. Register file size & spill cliff
  5. Occupancy vs performance curve
  6. Instruction latencies
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from cuda_micro import (CudaDevice, compile_kernel, load_module, get_function,
                        launch_kernel, time_kernel, c_void_p, c_int, c_size_t, ctypes)

# ── 1. Shared Memory Bandwidth ───────────────────────────────────────────────

SMEM_KERNEL = r"""
extern "C" __global__ void smem_bw_no_conflict(float* __restrict__ out, int iters) {
    __shared__ float smem[1024];  // 4KB
    int tid = threadIdx.x;

    // Initialize
    smem[tid] = (float)tid;
    __syncthreads();

    float acc = 0.f;
    for (int i = 0; i < iters; i++) {
        // No bank conflict: consecutive threads access consecutive addresses
        acc += smem[tid];
        smem[tid] = acc;
        __syncthreads();
    }
    if (tid == 0) out[0] = acc;
}

extern "C" __global__ void smem_bw_stride2(float* __restrict__ out, int iters) {
    __shared__ float smem[2048];
    int tid = threadIdx.x;
    smem[tid * 2] = (float)tid;  // stride-2 → 2-way bank conflict
    __syncthreads();

    float acc = 0.f;
    for (int i = 0; i < iters; i++) {
        acc += smem[tid * 2];
        smem[tid * 2] = acc;
        __syncthreads();
    }
    if (tid == 0) out[0] = acc;
}

extern "C" __global__ void smem_bw_stride4(float* __restrict__ out, int iters) {
    __shared__ float smem[2048];  // 8KB
    int tid = threadIdx.x;
    smem[tid * 4 % 2048] = (float)tid;  // stride-4 → 4-way bank conflict
    __syncthreads();

    float acc = 0.f;
    for (int i = 0; i < iters; i++) {
        acc += smem[tid * 4 % 2048];
        smem[tid * 4 % 2048] = acc;
        __syncthreads();
    }
    if (tid == 0) out[0] = acc;
}

extern "C" __global__ void smem_bw_stride32(float* __restrict__ out, int iters) {
    __shared__ float smem[8192];  // 32KB — fits easily in per-block shared mem
    int tid = threadIdx.x;
    // Stride-32 into the first 1024 floats so tid*32 < 8192 for tid < 256
    smem[tid * 32 % 8192] = (float)tid;  // 32-way bank conflict
    __syncthreads();

    float acc = 0.f;
    for (int i = 0; i < iters; i++) {
        acc += smem[tid * 32 % 8192];
        smem[tid * 32 % 8192] = acc;
        __syncthreads();
    }
    if (tid == 0) out[0] = acc;
}
"""


def bench_shared_memory(dev):
    """Measure shared memory bandwidth with various bank conflict patterns."""
    print("\n=== Shared Memory Bandwidth ===")
    ptx = compile_kernel(SMEM_KERNEL, "smem_bw_no_conflict")
    mod = load_module(dev, ptx)

    out = dev.malloc(4)
    iters = 100000
    block = (256, 1, 1)
    grid = (16, 1, 1)  # 1 block per SM

    results = {}
    configs = [
        ("no_conflict", "smem_bw_no_conflict", 1),
        ("stride_2", "smem_bw_stride2", 2),
        ("stride_4", "smem_bw_stride4", 4),
        ("stride_32", "smem_bw_stride32", 32),
    ]

    for name, func_name, stride in configs:
        fn = get_function(mod, func_name)
        t = time_kernel(dev, fn, grid, block,
                       [c_void_p(out.value), c_int(iters)],
                       shared_mem=0,  # static smem
                       warmup=10, iters=20)
        # Each iteration: 256 threads × (1 read + 1 write) × 4 bytes = 2048 bytes/iter
        bytes_per_iter = block[0] * 2 * 4
        total_bytes = bytes_per_iter * iters * grid[0]
        gbps = total_bytes / t / 1e9
        print(f"  {name:>15s}: {gbps:.1f} GB/s")
        results[name] = round(gbps, 2)

    if 'no_conflict' in results and 'stride_32' in results:
        penalty = results['no_conflict'] / results['stride_32'] if results['stride_32'] > 0 else float('inf')
        print(f"  → Bank conflict penalty (32-way vs no-conflict): {penalty:.1f}x")
        results['bank_conflict_penalty_32way'] = round(penalty, 2)

    dev.free(out)
    return results


# ── 2. Register Spill Cliff ──────────────────────────────────────────────────

# Generate kernels with increasing register pressure
def _make_reg_pressure_kernel(n_regs):
    """Generate a kernel that uses approximately n_regs registers per thread."""
    # Each float variable occupies 1 register
    lines = [f'extern "C" __global__ void reg_pressure_{n_regs}(float* __restrict__ out, int iters) {{']
    for i in range(n_regs):
        lines.append(f'    float r{i} = {1.0 + i * 0.0001}f;')
    lines.append('    for (int i = 0; i < iters; i++) {')
    for i in range(n_regs):
        lines.append(f'        r{i} = fmaf(r{i}, r{(i+1) % n_regs}, r{(i+2) % n_regs});')
    lines.append('    }')
    lines.append(f'    if (threadIdx.x == 0) out[0] = r0;')
    lines.append('}')
    return '\n'.join(lines)


def bench_register_spill(dev):
    """Find the register count where performance drops (spill cliff)."""
    print("\n=== Register Spill Cliff ===")
    out = dev.malloc(4)
    iters = 50000
    block = (256, 1, 1)
    grid = (128, 1, 1)  # many blocks to stress register file

    results = {}
    prev_ns_per_op = None
    spill_cliff = 0

    for n_regs in [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 255]:
        src = _make_reg_pressure_kernel(n_regs)
        try:
            ptx = compile_kernel(src, f"reg_pressure_{n_regs}")
            mod = load_module(dev, ptx)
            fn = get_function(mod, f"reg_pressure_{n_regs}")

            t = time_kernel(dev, fn, grid, block,
                           [c_void_p(out.value), c_int(iters)],
                           warmup=5, iters=15)
            # Normalize: time per register-operation per thread
            ops_per_thread = iters * n_regs
            total_ops = ops_per_thread * block[0] * grid[0]
            ns_per_op = t * 1e9 / total_ops
            print(f"  {n_regs:>3d} regs: {t*1e6:.0f} us total, {ns_per_op:.4f} ns/op")
            results[n_regs] = {'time_us': round(t*1e6, 1), 'ns_per_op': round(ns_per_op, 4)}

            # Detect spill cliff via ns_per_op jump (not raw time, which scales with reg count)
            if prev_ns_per_op is not None and ns_per_op > prev_ns_per_op * 1.4 and spill_cliff == 0:
                spill_cliff = n_regs
                print(f"  → Spill cliff detected at ~{n_regs} registers/thread")

            prev_ns_per_op = ns_per_op
        except RuntimeError as e:
            print(f"  {n_regs:>3d} regs: FAILED ({e})")
            break

    dev.free(out)
    results['spill_cliff'] = spill_cliff
    return results


# ── 3. Occupancy vs Performance ──────────────────────────────────────────────

OCC_KERNEL = r"""
extern "C" __global__ void occ_test(const float4* __restrict__ data,
                                     float4* __restrict__ sink,
                                     int n4, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int r = 0; r < iters; r++) {
        for (int i = idx; i < n4; i += stride) {
            float4 v = data[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (idx == 0) sink[0] = acc;
}
"""

def bench_occupancy_curve(dev):
    """Measure performance at various occupancy levels by varying block size."""
    print("\n=== Occupancy vs Performance ===")
    ptx = compile_kernel(OCC_KERNEL, "occ_test")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "occ_test")

    # 32MB buffer (much > L2)
    buf_bytes = 32 * 1024 * 1024
    n4 = buf_bytes // 16
    data = dev.malloc(buf_bytes)
    sink = dev.malloc(16)
    dev.memset(data, 0, buf_bytes)

    results = {}
    # Vary block dimensions to change occupancy
    for threads_per_block in [32, 64, 128, 256, 512, 1024]:
        blocks = (16 * 2048) // threads_per_block  # target ~2048 warps/SM
        blocks = min(blocks, 65535)
        grid = (blocks, 1, 1)
        block = (threads_per_block, 1, 1)
        iters = max(1, 256 * 1024 * 1024 // buf_bytes)

        t = time_kernel(dev, fn, grid, block,
                       [c_void_p(data.value), c_void_p(sink.value), c_int(n4), c_int(iters)],
                       warmup=5, iters=15)
        total_bytes = buf_bytes * iters
        gbps = total_bytes / t / 1e9
        print(f"  {threads_per_block:>4d} threads/block: {gbps:.1f} GB/s")
        results[threads_per_block] = round(gbps, 2)

    dev.free(data)
    dev.free(sink)
    return results


# ── 4. Instruction Latency ───────────────────────────────────────────────────

LATENCY_KERNEL = r"""
#include <cuda_fp16.h>
// Dependent chain of FMAs — measures instruction latency
extern "C" __global__ void lat_fma_fp32(float* __restrict__ out, int iters) {
    float a = 1.0001f;
    for (int i = 0; i < iters; i++) {
        a = fmaf(a, 1.0f, 0.0f);  // dependent chain, can't pipeline
    }
    out[0] = a;
}

extern "C" __global__ void lat_fma_fp16(half* __restrict__ out, int iters) {
    half a = __float2half(1.0001f);
    half one = __float2half(1.0f);
    half zero = __float2half(0.0f);
    for (int i = 0; i < iters; i++) {
        a = __hfma(a, one, zero);
    }
    out[0] = a;
}

extern "C" __global__ void lat_int_add(int* __restrict__ out, int iters) {
    int a = 1;
    for (int i = 0; i < iters; i++) {
        a = a + 1;  // dependent chain
    }
    out[0] = a;
}

extern "C" __global__ void lat_int_mul(int* __restrict__ out, int iters) {
    int a = 3;
    for (int i = 0; i < iters; i++) {
        a = a * 3;
    }
    out[0] = a;
}

extern "C" __global__ void lat_shared_load(float* __restrict__ out, int iters) {
    __shared__ float smem[32];
    smem[threadIdx.x % 32] = (float)threadIdx.x;
    __syncthreads();

    float a = 0.f;
    for (int i = 0; i < iters; i++) {
        int idx = (int)a % 32;
        if (idx < 0) idx += 32;
        a = smem[idx];  // dependent chain through shared memory
    }
    out[0] = a;
}
"""

def bench_instruction_latency(dev):
    """Measure instruction latency for various operation types."""
    print("\n=== Instruction Latency (single-thread dependent chain) ===")
    ptx = compile_kernel(LATENCY_KERNEL, "lat_fma_fp32")
    mod = load_module(dev, ptx)

    out4 = dev.malloc(4)
    out2 = dev.malloc(2)
    iters = 1000000

    results = {}
    tests = [
        ("fma_fp32", "lat_fma_fp32", out4),
        ("fma_fp16", "lat_fma_fp16", out2),
        ("int_add", "lat_int_add", out4),
        ("int_mul", "lat_int_mul", out4),
        ("shared_load", "lat_shared_load", out4),
    ]

    # Get GPU clock for cycle calculation
    # CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13 (kHz)
    gpu_clock_khz = dev.get_attribute(13)
    gpu_freq_ghz = gpu_clock_khz / 1e6
    print(f"  GPU clock: {gpu_clock_khz/1000:.0f} MHz ({gpu_freq_ghz:.3f} GHz)")

    for name, func_name, out_ptr in tests:
        fn = get_function(mod, func_name)
        t = time_kernel(dev, fn, (1,1,1), (1,1,1),
                       [c_void_p(out_ptr.value), c_int(iters)],
                       warmup=5, iters=15)
        ns_per_op = t * 1e9 / iters
        cycles = ns_per_op * gpu_freq_ghz
        print(f"  {name:>15s}: {ns_per_op:.2f} ns  ({cycles:.1f} cycles)")
        results[name] = {'ns': round(ns_per_op, 3), 'cycles': round(cycles, 1)}

    results['gpu_clock_mhz'] = gpu_clock_khz // 1000
    dev.free(out4)
    dev.free(out2)
    return results


# ── 5. SM & Warp Limits ──────────────────────────────────────────────────────

def query_device_attributes(dev):
    """Query key device attributes via CUDA driver API."""
    print("\n=== Device Attributes ===")
    # CUDA device attribute enums
    attrs = {
        'max_threads_per_block': 1,
        'max_block_dim_x': 2,
        'max_grid_dim_x': 5,
        'max_shared_memory_per_block': 8,
        'total_constant_memory': 9,
        'warp_size': 10,
        'max_registers_per_block': 12,
        'clock_rate_khz': 13,
        'multiprocessor_count': 16,
        'max_threads_per_multiprocessor': 39,
        'max_registers_per_multiprocessor': 82,
        'max_shared_memory_per_multiprocessor': 81,
        'max_blocks_per_multiprocessor': 106,
        'memory_clock_rate_khz': 36,
        'memory_bus_width_bits': 37,
        'l2_cache_size': 38,
    }

    results = {}
    for name, attr_id in attrs.items():
        try:
            val = dev.get_attribute(attr_id)
            print(f"  {name}: {val}")
            results[name] = val
        except RuntimeError:
            print(f"  {name}: N/A")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all():
    print("=" * 60)
    print("Shared Memory, Registers & Scheduling — Orin AGX 64GB")
    print("=" * 60)

    dev = CudaDevice()
    results = {}

    results['device_attrs'] = query_device_attributes(dev)
    results['shared_memory'] = bench_shared_memory(dev)
    results['register_spill'] = bench_register_spill(dev)
    results['occupancy'] = bench_occupancy_curve(dev)
    results['instruction_latency'] = bench_instruction_latency(dev)

    dev.destroy()

    out_path = os.path.join(os.path.dirname(__file__), 'results', 'smem_regs.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results

if __name__ == '__main__':
    run_all()
