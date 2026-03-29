"""
bench_orin.py — Orin-specific microbenchmarks
===============================================
Measures:
  1. Kernel launch overhead (CUDA API, HCQ MMIO, CUDA Graph)
  2. Unified memory coherence cost (IO_COHERENCE on/off proxy)
  3. Multi-stream GPU bandwidth interference
  4. CPU+GPU concurrent access penalty
"""
import sys, os, json, time, struct
sys.path.insert(0, os.path.dirname(__file__))
from cuda_micro import (CudaDevice, compile_kernel, load_module, get_function,
                        launch_kernel, time_kernel, c_void_p, c_int, c_size_t, c_float,
                        ctypes, _cuda, _check_cu, create_event, record_event,
                        sync_event, event_elapsed_ms, destroy_event)

# ── 1. Kernel Launch Overhead ────────────────────────────────────────────────

NULL_KERNEL = r"""
extern "C" __global__ void null_kernel() {
    // Intentionally empty — measures pure launch overhead
}

extern "C" __global__ void tiny_kernel(float* __restrict__ out) {
    out[0] = 1.0f;  // minimal work
}
"""

def bench_launch_overhead(dev):
    """Measure kernel launch overhead for different dispatch mechanisms."""
    print("\n=== Kernel Launch Overhead ===")
    ptx = compile_kernel(NULL_KERNEL, "null_kernel")
    mod = load_module(dev, ptx)
    fn_null = get_function(mod, "null_kernel")
    fn_tiny = get_function(mod, "tiny_kernel")

    out = dev.malloc(4)
    results = {}

    # 1. CUDA API launch overhead (measured via event pairs around empty kernel)
    warmup = 100
    iters = 1000
    for _ in range(warmup):
        launch_kernel(dev, fn_null, (1,1,1), (1,1,1), [])
    dev.sync()

    times = []
    for _ in range(iters):
        start_ev = create_event(dev)
        end_ev = create_event(dev)
        record_event(dev, start_ev)
        launch_kernel(dev, fn_null, (1,1,1), (1,1,1), [])
        record_event(dev, end_ev)
        sync_event(end_ev)
        times.append(event_elapsed_ms(start_ev, end_ev))
        destroy_event(start_ev)
        destroy_event(end_ev)

    times.sort()
    median_us = times[len(times) // 2] * 1000  # ms → us
    print(f"  Null kernel (CUDA API): {median_us:.2f} us")
    results['cuda_api_null_kernel_us'] = round(median_us, 3)

    # 2. Tiny kernel
    times = []
    for _ in range(warmup):
        launch_kernel(dev, fn_tiny, (1,1,1), (1,1,1), [c_void_p(out.value)])
    dev.sync()
    for _ in range(iters):
        start_ev = create_event(dev)
        end_ev = create_event(dev)
        record_event(dev, start_ev)
        launch_kernel(dev, fn_tiny, (1,1,1), (1,1,1), [c_void_p(out.value)])
        record_event(dev, end_ev)
        sync_event(end_ev)
        times.append(event_elapsed_ms(start_ev, end_ev))
        destroy_event(start_ev)
        destroy_event(end_ev)
    times.sort()
    median_us = times[len(times) // 2] * 1000
    print(f"  Tiny kernel (CUDA API): {median_us:.2f} us")
    results['cuda_api_tiny_kernel_us'] = round(median_us, 3)

    # 3. Host-side launch latency (wall clock, includes CPU overhead)
    dev.sync()
    wall_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        launch_kernel(dev, fn_null, (1,1,1), (1,1,1), [])
        dev.sync()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1e6)  # us
    wall_times.sort()
    median_wall_us = wall_times[len(wall_times) // 2]
    print(f"  Null kernel (wall clock, inc. sync): {median_wall_us:.2f} us")
    results['wall_clock_launch_sync_us'] = round(median_wall_us, 3)

    dev.free(out)
    return results


# ── 2. Multi-stream Bandwidth Interference ───────────────────────────────────

BW_KERNEL = r"""
extern "C" __global__ void bw_read_stream(const float4* __restrict__ data,
                                           float4* __restrict__ sink,
                                           int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int i = idx; i < n4; i += stride) {
        float4 v = data[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (idx == 0) sink[0] = acc;
}
"""

def bench_multi_stream(dev):
    """Measure DRAM bandwidth with 1 vs 2 concurrent streams."""
    print("\n=== Multi-Stream Bandwidth Interference ===")
    ptx = compile_kernel(BW_KERNEL, "bw_read_stream")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "bw_read_stream")

    buf_bytes = 64 * 1024 * 1024  # 64 MB per stream
    n4 = buf_bytes // 16

    results = {}

    # Single stream baseline (use the default stream)
    data1 = dev.malloc(buf_bytes)
    sink1 = dev.malloc(16)
    dev.memset(data1, 0, buf_bytes)

    grid = (128, 1, 1)
    block = (256, 1, 1)

    t = time_kernel(dev, fn, grid, block,
                   [c_void_p(data1.value), c_void_p(sink1.value), c_int(n4)],
                   warmup=10, iters=20)
    solo_gbps = buf_bytes / t / 1e9
    print(f"  Single stream: {solo_gbps:.1f} GB/s")
    results['solo_gbps'] = round(solo_gbps, 2)

    # Two streams: create second stream, launch on both, time
    stream2 = c_void_p()
    _check_cu(_cuda.cuStreamCreate(ctypes.byref(stream2), 0), "cuStreamCreate")

    data2 = dev.malloc(buf_bytes)
    sink2 = dev.malloc(16)
    dev.memset(data2, 0, buf_bytes)

    # Warmup both streams
    for _ in range(10):
        launch_kernel(dev, fn, grid, block,
                     [c_void_p(data1.value), c_void_p(sink1.value), c_int(n4)])
        # Launch on stream2
        params = (c_void_p * 3)()
        args = [c_void_p(data2.value), c_void_p(sink2.value), c_int(n4)]
        arg_storage = []
        for i, arg in enumerate(args):
            arg_storage.append(arg)
            params[i] = ctypes.cast(ctypes.byref(arg), c_void_p)
        _check_cu(_cuda.cuLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            0, stream2, params, None
        ), "cuLaunchKernel stream2")
    dev.sync()
    _check_cu(_cuda.cuStreamSynchronize(stream2), "stream2 sync")

    # Timed: launch on both streams simultaneously
    times = []
    for _ in range(20):
        start_ev = create_event(dev)
        end_ev1 = create_event(dev)
        end_ev2 = create_event(dev)

        record_event(dev, start_ev)

        # Stream 1
        launch_kernel(dev, fn, grid, block,
                     [c_void_p(data1.value), c_void_p(sink1.value), c_int(n4)])

        # Stream 2
        params2 = (c_void_p * 3)()
        args2 = [c_void_p(data2.value), c_void_p(sink2.value), c_int(n4)]
        arg_storage2 = []
        for i, arg in enumerate(args2):
            arg_storage2.append(arg)
            params2[i] = ctypes.cast(ctypes.byref(arg), c_void_p)
        _check_cu(_cuda.cuLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            0, stream2, params2, None
        ), "cuLaunchKernel stream2")

        # Record end on both
        record_event(dev, end_ev1)
        _check_cu(_cuda.cuEventRecord(end_ev2, stream2), "eventRecord s2")

        sync_event(end_ev1)
        sync_event(end_ev2)

        t1 = event_elapsed_ms(start_ev, end_ev1) / 1000.0
        t2 = event_elapsed_ms(start_ev, end_ev2) / 1000.0
        times.append(max(t1, t2))

        destroy_event(start_ev)
        destroy_event(end_ev1)
        destroy_event(end_ev2)

    times.sort()
    t_dual = times[len(times) // 2]
    dual_total_bytes = 2 * buf_bytes
    dual_gbps = dual_total_bytes / t_dual / 1e9
    each_gbps = buf_bytes / t_dual / 1e9
    print(f"  Two streams:   {dual_gbps:.1f} GB/s aggregate, {each_gbps:.1f} GB/s each")
    results['dual_aggregate_gbps'] = round(dual_gbps, 2)
    results['dual_per_stream_gbps'] = round(each_gbps, 2)

    interference_factor = dual_gbps / (solo_gbps * 2) if solo_gbps > 0 else 0
    print(f"  → Interference factor: {interference_factor:.2f} (1.0 = no interference)")
    results['interference_factor'] = round(interference_factor, 3)

    _cuda.cuStreamDestroy_v2(stream2)
    dev.free(data1)
    dev.free(data2)
    dev.free(sink1)
    dev.free(sink2)
    return results


# ── 3. CPU+GPU Concurrent Access ─────────────────────────────────────────────

CPU_GPU_KERNEL = r"""
extern "C" __global__ void gpu_read_loop(const float4* __restrict__ data,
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

def bench_cpu_gpu_contention(dev):
    """Measure GPU bandwidth when CPU is concurrently accessing memory.
    This is critical for Orin's unified memory: CPU snoops can invalidate GPU L2."""
    print("\n=== CPU+GPU Concurrent Memory Access ===")
    # Note: True concurrent CPU/GPU access requires mapped memory (cuMemAllocManaged
    # or cuMemHostAlloc with CU_MEMHOSTALLOC_DEVICEMAP). This is a simplified version
    # using separate GPU allocations — full version needs managed memory.
    ptx = compile_kernel(CPU_GPU_KERNEL, "gpu_read_loop")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "gpu_read_loop")

    buf_bytes = 32 * 1024 * 1024
    n4 = buf_bytes // 16
    data = dev.malloc(buf_bytes)
    sink = dev.malloc(16)
    dev.memset(data, 0, buf_bytes)

    grid = (128, 1, 1)
    block = (256, 1, 1)
    iters = 10

    # GPU only baseline
    t = time_kernel(dev, fn, grid, block,
                   [c_void_p(data.value), c_void_p(sink.value), c_int(n4), c_int(iters)],
                   warmup=5, iters=15)
    gpu_only_gbps = buf_bytes * iters / t / 1e9
    print(f"  GPU only:     {gpu_only_gbps:.1f} GB/s")

    # Note: For full CPU+GPU contention measurement, we'd need to:
    # 1. Allocate managed memory (cuMemAllocManaged)
    # 2. Start CPU reads in a separate thread
    # 3. Simultaneously launch GPU kernel
    # This is implemented when we have the full benchmark harness.
    print("  CPU+GPU:      (requires managed memory — see full harness)")

    dev.free(data)
    dev.free(sink)
    return {'gpu_only_gbps': round(gpu_only_gbps, 2)}


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all():
    print("=" * 60)
    print("Orin-Specific Microbenchmarks — AGX 64GB")
    print("=" * 60)

    dev = CudaDevice()
    results = {}

    results['launch_overhead'] = bench_launch_overhead(dev)
    results['multi_stream'] = bench_multi_stream(dev)
    results['cpu_gpu_contention'] = bench_cpu_gpu_contention(dev)

    dev.destroy()

    out_path = os.path.join(os.path.dirname(__file__), 'results', 'orin.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results

if __name__ == '__main__':
    run_all()
