"""
bench_memory.py — Memory hierarchy microbenchmarks for Orin AGX
================================================================
Measures:
  1. DRAM sequential bandwidth (read/write)
  2. DRAM strided bandwidth at various strides
  3. L2 cache size verification & bandwidth
  4. L2 hit/miss latency via pointer-chase
  5. L1 cache size & bandwidth
  6. Cache residency curve (working set size vs effective bandwidth)
  7. Memory Level Parallelism (Little's Law)
  8. L2 line size determination
"""
import sys, os, struct, json, time
sys.path.insert(0, os.path.dirname(__file__))
from cuda_micro import (CudaDevice, compile_kernel, load_module, get_function,
                        launch_kernel, time_kernel, c_void_p, c_int, c_size_t, ctypes)

# ── 1. Sequential Bandwidth ───────────────────────────────────────────────────

BW_KERNEL = r"""
extern "C" __global__ void bw_read(const float4* __restrict__ data,
                                    float4* __restrict__ sink,
                                    int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int i = idx; i < n4; i += stride) {
        float4 v = data[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (idx == 0) sink[0] = acc;  // prevent dead code elimination
}

extern "C" __global__ void bw_write(float4* __restrict__ data, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float4 val = {1.f, 1.f, 1.f, 1.f};
    for (int i = idx; i < n4; i += stride) {
        data[i] = val;
    }
}

extern "C" __global__ void bw_strided_read(const float* __restrict__ data,
                                            float* __restrict__ sink,
                                            int n, int element_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    float acc = 0.f;
    for (int i = idx; i < n; i += total_threads) {
        acc += data[(long long)i * element_stride % n];
    }
    if (idx == 0) sink[0] = acc;
}
"""

def bench_sequential_bandwidth(dev):
    """Measure peak sequential DRAM read/write bandwidth."""
    print("\n=== Sequential DRAM Bandwidth ===")
    ptx = compile_kernel(BW_KERNEL, "bw_read")  # compile all kernels
    mod = load_module(dev, ptx)
    fn_read = get_function(mod, "bw_read")
    fn_write = get_function(mod, "bw_write")

    results = {}
    # Use large buffer to exceed L2 (4MB), test at 64 MB
    buf_bytes = 64 * 1024 * 1024
    n4 = buf_bytes // 16  # float4 = 16 bytes

    data = dev.malloc(buf_bytes)
    sink = dev.malloc(16)
    dev.memset(data, 0, buf_bytes)

    grid = (dev.get_attribute(16), 1, 1)  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16... use 256 blocks
    grid = (256, 1, 1)
    block = (256, 1, 1)

    # Read bandwidth
    t = time_kernel(dev, fn_read, grid, block,
                    [c_void_p(data.value), c_void_p(sink.value), c_int(n4)],
                    warmup=10, iters=30)
    read_gbps = buf_bytes / t / 1e9
    print(f"  Read:  {read_gbps:.1f} GB/s  ({t*1e6:.0f} us for {buf_bytes/1e6:.0f} MB)")
    results['sequential_read_gbps'] = round(read_gbps, 2)

    # Write bandwidth
    t = time_kernel(dev, fn_write, grid, block,
                    [c_void_p(data.value), c_int(n4)],
                    warmup=10, iters=30)
    write_gbps = buf_bytes / t / 1e9
    print(f"  Write: {write_gbps:.1f} GB/s  ({t*1e6:.0f} us for {buf_bytes/1e6:.0f} MB)")
    results['sequential_write_gbps'] = round(write_gbps, 2)

    dev.free(data)
    dev.free(sink)
    return results


def bench_strided_bandwidth(dev):
    """Measure bandwidth at various strides to quantify coalescing penalty."""
    print("\n=== Strided DRAM Bandwidth ===")
    ptx = compile_kernel(BW_KERNEL, "bw_strided_read")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "bw_strided_read")

    buf_bytes = 64 * 1024 * 1024
    n = buf_bytes // 4  # float elements
    data = dev.malloc(buf_bytes)
    sink = dev.malloc(4)
    dev.memset(data, 0, buf_bytes)

    grid = (256, 1, 1)
    block = (256, 1, 1)

    results = {}
    for stride in [1, 2, 4, 8, 16, 32, 64, 128]:
        n_accesses = n // stride
        bytes_touched = n_accesses * 4
        t = time_kernel(dev, fn, grid, block,
                        [c_void_p(data.value), c_void_p(sink.value), c_int(n), c_int(stride)],
                        warmup=5, iters=20)
        gbps = bytes_touched / t / 1e9
        print(f"  Stride {stride:>3d} elements ({stride*4:>4d} B): {gbps:.1f} GB/s")
        results[stride * 4] = round(gbps, 2)

    dev.free(data)
    dev.free(sink)
    return results


# ── 2. Pointer-Chase Latency ─────────────────────────────────────────────────

LATENCY_KERNEL = r"""
extern "C" __global__ void pointer_chase(const int* __restrict__ chain,
                                          int* __restrict__ out,
                                          int iters) {
    // Single-thread pointer chase — measures pure memory latency
    int idx = 0;
    for (int i = 0; i < iters; i++) {
        idx = chain[idx];
    }
    out[0] = idx;  // prevent optimization
}
"""

def _make_pointer_chase_chain(n_elements, stride_elements=1):
    """Create a permutation chain that visits all elements with given stride.
    For latency measurement, we create a single long chain that wraps around
    the buffer, ensuring every element is visited exactly once."""
    import random
    # Simple strided chain: idx -> (idx + stride) % n
    # This isolates spatial locality effects
    chain = [0] * n_elements
    for i in range(n_elements):
        chain[i] = (i + stride_elements) % n_elements
    return struct.pack(f'{n_elements}i', *chain)


def _make_random_chase_chain(n_elements):
    """Random permutation for true random-access latency."""
    import random
    perm = list(range(n_elements))
    random.shuffle(perm)
    # Convert to linked list: chain[perm[i]] = perm[i+1]
    chain = [0] * n_elements
    for i in range(n_elements - 1):
        chain[perm[i]] = perm[i + 1]
    chain[perm[-1]] = perm[0]
    return struct.pack(f'{n_elements}i', *chain)


def bench_latency(dev):
    """Measure memory latency at various working set sizes via pointer chase."""
    print("\n=== Memory Latency (Pointer Chase) ===")
    ptx = compile_kernel(LATENCY_KERNEL, "pointer_chase")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "pointer_chase")

    out = dev.malloc(4)
    iters = 1000000  # plenty of chases

    results = {}
    # Test sizes from 4KB to 128MB: should see L1, L2, DRAM transitions
    sizes_kb = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                16384, 32768, 65536, 131072]

    for size_kb in sizes_kb:
        size_bytes = size_kb * 1024
        n_elements = size_bytes // 4  # int = 4 bytes

        # Random chase for true latency measurement
        chain_bytes = _make_random_chase_chain(n_elements)
        chain_ptr = dev.malloc(size_bytes)
        dev.htod(chain_ptr, chain_bytes)

        # Warmup
        for _ in range(3):
            launch_kernel(dev, fn, (1,1,1), (1,1,1),
                         [c_void_p(chain_ptr.value), c_void_p(out.value), c_int(iters)])
        dev.sync()

        # Timed
        t = time_kernel(dev, fn, (1,1,1), (1,1,1),
                       [c_void_p(chain_ptr.value), c_void_p(out.value), c_int(iters)],
                       warmup=3, iters=10)
        latency_ns = t * 1e9 / iters
        print(f"  {size_kb:>7d} KB: {latency_ns:.1f} ns")
        results[size_kb] = round(latency_ns, 2)

        dev.free(chain_ptr)

    dev.free(out)
    return results


# ── 3. L2 Line Size Detection ────────────────────────────────────────────────

def bench_l2_line_size(dev):
    """Detect L2 cache line size by measuring latency at various strides."""
    print("\n=== L2 Cache Line Size Detection ===")
    ptx = compile_kernel(LATENCY_KERNEL, "pointer_chase")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "pointer_chase")

    out = dev.malloc(4)
    iters = 500000
    # Use 2MB buffer (fits in L2) to isolate line-size effect
    buf_bytes = 2 * 1024 * 1024
    n_elements = buf_bytes // 4

    results = {}
    for stride_bytes in [4, 8, 16, 32, 64, 128, 256, 512]:
        stride_elems = stride_bytes // 4
        if stride_elems < 1:
            continue
        chain_bytes = _make_pointer_chase_chain(n_elements, stride_elems)
        chain_ptr = dev.malloc(buf_bytes)
        dev.htod(chain_ptr, chain_bytes)

        t = time_kernel(dev, fn, (1,1,1), (1,1,1),
                       [c_void_p(chain_ptr.value), c_void_p(out.value), c_int(iters)],
                       warmup=5, iters=15)
        latency_ns = t * 1e9 / iters
        print(f"  Stride {stride_bytes:>4d} B: {latency_ns:.1f} ns")
        results[stride_bytes] = round(latency_ns, 2)

        dev.free(chain_ptr)

    dev.free(out)

    # Line size = smallest stride where latency jumps
    # (latency is constant within a cache line, increases when crossing lines)
    prev_lat = None
    line_size = 128  # default
    strides = sorted(results.keys())
    for i, s in enumerate(strides):
        if prev_lat is not None and results[s] > prev_lat * 1.3:
            line_size = s
            break
        prev_lat = results[s]

    print(f"  → Detected L2 line size: {line_size} bytes")
    return {'measurements': results, 'line_size_bytes': line_size}


# ── 4. Cache Residency Curve (the critical one) ──────────────────────────────

BW_SIZED_KERNEL = r"""
extern "C" __global__ void bw_sized(const float4* __restrict__ data,
                                     float4* __restrict__ sink,
                                     int n4, int repeat) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int r = 0; r < repeat; r++) {
        for (int i = idx; i < n4; i += stride) {
            float4 v = data[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (idx == 0) sink[0] = acc;
}
"""

def bench_cache_residency(dev):
    """Measure effective bandwidth vs working set size — the critical curve."""
    print("\n=== Cache Residency Curve (Working Set vs Bandwidth) ===")
    ptx = compile_kernel(BW_SIZED_KERNEL, "bw_sized")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "bw_sized")

    sink = dev.malloc(16)
    grid = (256, 1, 1)
    block = (256, 1, 1)

    # Test from 16KB to 256MB
    sizes_kb = [16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 5120,
                6144, 8192, 16384, 32768, 65536, 131072, 262144]

    results = []
    for size_kb in sizes_kb:
        size_bytes = size_kb * 1024
        n4 = size_bytes // 16

        data = dev.malloc(size_bytes)
        dev.memset(data, 0, size_bytes)

        # Adjust repeat to get stable timing (more repeats for small buffers)
        target_bytes = 256 * 1024 * 1024  # target ~256MB total transfer
        repeat = max(1, target_bytes // size_bytes)

        total_bytes = size_bytes * repeat
        t = time_kernel(dev, fn, grid, block,
                       [c_void_p(data.value), c_void_p(sink.value), c_int(n4), c_int(repeat)],
                       warmup=5, iters=15)
        gbps = total_bytes / t / 1e9
        print(f"  {size_kb:>7d} KB ({size_bytes/1024/1024:>6.1f} MB): {gbps:.1f} GB/s")
        results.append([size_bytes, round(gbps, 2)])

        dev.free(data)

    dev.free(sink)
    return results


# ── 5. Memory Level Parallelism ──────────────────────────────────────────────

MLP_KERNEL = r"""
// Measure how many outstanding memory requests the hardware can sustain
// by having N independent pointer chains running in parallel per thread.
extern "C" __global__ void mlp_chase(const int* __restrict__ chains,
                                      int* __restrict__ out,
                                      int chain_len, int n_chains, int iters) {
    // Each chain is chain_len ints. chains[c * chain_len + idx]
    int results[16];  // max 16 chains
    for (int c = 0; c < n_chains && c < 16; c++) results[c] = 0;

    for (int i = 0; i < iters; i++) {
        for (int c = 0; c < n_chains && c < 16; c++) {
            results[c] = chains[c * chain_len + results[c]];
        }
    }

    // Write all results to prevent DCE
    for (int c = 0; c < n_chains && c < 16; c++) {
        out[c] = results[c];
    }
}
"""

def bench_mlp(dev):
    """Measure Memory Level Parallelism via parallel pointer chains."""
    print("\n=== Memory Level Parallelism (MLP) ===")
    ptx = compile_kernel(MLP_KERNEL, "mlp_chase")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "mlp_chase")

    # Use 8MB working set (2x L2 to force DRAM)
    chain_len = 8 * 1024 * 1024 // 4  # elements per chain
    iters = 100000
    out = dev.malloc(16 * 4)

    results = {}
    for n_chains in [1, 2, 4, 8, 12, 16]:
        total_bytes = chain_len * 4 * n_chains
        chains_data = b''
        for _ in range(n_chains):
            chains_data += _make_random_chase_chain(chain_len)
        chains_ptr = dev.malloc(total_bytes)
        dev.htod(chains_ptr, chains_data)

        t = time_kernel(dev, fn, (1,1,1), (1,1,1),
                       [c_void_p(chains_ptr.value), c_void_p(out.value),
                        c_int(chain_len), c_int(n_chains), c_int(iters)],
                       warmup=3, iters=10)
        # Time per chase = t / iters (all chains execute per iteration)
        ns_per_chase = t * 1e9 / iters
        # Effective throughput = n_chains chases per chase_time
        throughput = n_chains / ns_per_chase  # chases per ns
        print(f"  {n_chains:>2d} chains: {ns_per_chase:.1f} ns/iter, throughput = {throughput:.3f} chases/ns")
        results[n_chains] = round(ns_per_chase, 2)

        dev.free(chains_ptr)

    dev.free(out)

    # MLP = ratio of throughput(N chains) / throughput(1 chain)
    # Single chain latency is the baseline
    if 1 in results:
        baseline = results[1]
        mlp_values = {}
        for n, ns in results.items():
            # If perfectly parallel: ns should stay constant as n increases
            # MLP ≈ n * baseline / ns
            mlp_values[n] = round(n * baseline / ns, 2)
        print(f"  → Effective MLP: {mlp_values}")
        return {'latencies': results, 'mlp': mlp_values}

    return {'latencies': results}


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all():
    print("=" * 60)
    print("Memory Hierarchy Microbenchmarks — Orin AGX 64GB")
    print("=" * 60)

    dev = CudaDevice()
    results = {}

    results['sequential_bw'] = bench_sequential_bandwidth(dev)
    results['strided_bw'] = bench_strided_bandwidth(dev)
    results['latency'] = bench_latency(dev)
    results['l2_line_size'] = bench_l2_line_size(dev)
    results['cache_residency'] = bench_cache_residency(dev)
    results['mlp'] = bench_mlp(dev)

    dev.destroy()

    # Save raw results
    out_path = os.path.join(os.path.dirname(__file__), 'results', 'memory.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results

if __name__ == '__main__':
    run_all()
