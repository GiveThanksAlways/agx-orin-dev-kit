"""
bench_orin.py — Orin-specific microbenchmarks
===============================================
Measures:
  1. Kernel launch overhead (CUDA API, HCQ MMIO, CUDA Graph)
  2. Unified memory coherence cost (IO_COHERENCE on/off proxy)
  3. Multi-stream GPU bandwidth interference
  4. CPU+GPU concurrent access penalty (managed memory)
"""
import sys, os, json, time, struct, threading
sys.path.insert(0, os.path.dirname(__file__))
from cuda_micro import (CudaDevice, compile_kernel, load_module, get_function,
                        launch_kernel, time_kernel, c_void_p, c_int, c_size_t, c_float,
                        c_uint, ctypes, _cuda, _check_cu, create_event, record_event,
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

def _cpu_reader_thread(host_ptr_val, n_bytes, duration_s, result_holder):
    """CPU thread that continuously reads mapped memory to cause coherence traffic."""
    buf = (ctypes.c_uint32 * (n_bytes // 4)).from_address(host_ptr_val)
    count = 0
    acc = 0
    n_elems = n_bytes // 4
    step = max(1, n_elems // 4096)  # stride to spread across cache lines
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        for i in range(0, min(n_elems, step * 1024), step):
            acc += buf[i]
            count += 1
    elapsed = time.perf_counter() - t0
    result_holder['reads'] = count
    result_holder['elapsed_s'] = elapsed
    result_holder['dummy'] = acc  # prevent optimization


def bench_cpu_gpu_contention(dev):
    """Measure GPU bandwidth degradation under CPU concurrent access.
    Uses cuMemHostAlloc with DEVICEMAP for zero-copy access (safe for concurrent
    CPU+GPU on Jetson Orin, which has concurrentManagedAccess=0).
    This models the IO_COHERENCE penalty on Orin's unified memory."""
    print("\n=== CPU+GPU Concurrent Memory Access (Zero-Copy Mapped) ===")
    ptx = compile_kernel(CPU_GPU_KERNEL, "gpu_read_loop")
    mod = load_module(dev, ptx)
    fn = get_function(mod, "gpu_read_loop")

    grid = (128, 1, 1)
    block = (256, 1, 1)
    gpu_iters = 10
    results = {}

    # Sweep over buffer sizes: L2-resident, L2-spilling, DRAM-resident
    buf_sizes = [
        (1 * 1024 * 1024, "1MB_L2"),
        (8 * 1024 * 1024, "8MB_spill"),
        (32 * 1024 * 1024, "32MB_DRAM"),
        (64 * 1024 * 1024, "64MB_DRAM"),
    ]

    for buf_bytes, label in buf_sizes:
        n4 = buf_bytes // 16

        # ── GPU-only baseline with device memory ──
        data_dev = dev.malloc(buf_bytes)
        sink_dev = dev.malloc(16)
        dev.memset(data_dev, 0, buf_bytes)
        t = time_kernel(dev, fn, grid, block,
                       [c_void_p(data_dev.value), c_void_p(sink_dev.value),
                        c_int(n4), c_int(gpu_iters)],
                       warmup=5, iters=15)
        gpu_only_gbps = buf_bytes * gpu_iters / t / 1e9
        dev.free(data_dev)
        dev.free(sink_dev)

        # ── GPU-only on host-mapped (zero-copy) memory ──
        try:
            host_ptr, dev_ptr = dev.malloc_host_mapped(buf_bytes)
        except RuntimeError as e:
            print(f"  [{label}] cuMemHostAlloc failed: {e}")
            results[label] = {'gpu_only_gbps': round(gpu_only_gbps, 2), 'error': str(e)}
            continue

        sink_mapped = dev.malloc(16)
        # Zero the mapped allocation via CPU
        ctypes.memset(host_ptr, 0, buf_bytes)
        dev.sync()

        # Warmup
        for _ in range(5):
            launch_kernel(dev, fn, grid, block,
                         [c_void_p(dev_ptr.value), c_void_p(sink_mapped.value),
                          c_int(n4), c_int(gpu_iters)])
        dev.sync()

        # Time GPU-only on mapped memory
        times_mapped = []
        for _ in range(15):
            start_ev = create_event(dev)
            end_ev = create_event(dev)
            record_event(dev, start_ev)
            launch_kernel(dev, fn, grid, block,
                         [c_void_p(dev_ptr.value), c_void_p(sink_mapped.value),
                          c_int(n4), c_int(gpu_iters)])
            record_event(dev, end_ev)
            sync_event(end_ev)
            times_mapped.append(event_elapsed_ms(start_ev, end_ev) / 1000.0)
            destroy_event(start_ev)
            destroy_event(end_ev)
        times_mapped.sort()
        t_mapped = times_mapped[len(times_mapped) // 2]
        mapped_only_gbps = buf_bytes * gpu_iters / t_mapped / 1e9

        # ── GPU + CPU concurrent access on mapped memory ──
        # Warmup concurrent access pattern
        for _ in range(3):
            cpu_thread = threading.Thread(target=_cpu_reader_thread,
                                         args=(host_ptr.value, buf_bytes, 0.05, {}))
            cpu_thread.start()
            launch_kernel(dev, fn, grid, block,
                         [c_void_p(dev_ptr.value), c_void_p(sink_mapped.value),
                          c_int(n4), c_int(gpu_iters)])
            dev.sync()
            cpu_thread.join()

        # Timed concurrent runs
        contention_times = []
        for _ in range(10):
            cpu_result_run = {}
            cpu_thread = threading.Thread(target=_cpu_reader_thread,
                                         args=(host_ptr.value, buf_bytes, 0.5, cpu_result_run))
            cpu_thread.start()

            # Give CPU thread a moment to start generating traffic
            time.sleep(0.01)

            start_ev = create_event(dev)
            end_ev = create_event(dev)
            record_event(dev, start_ev)
            launch_kernel(dev, fn, grid, block,
                         [c_void_p(dev_ptr.value), c_void_p(sink_mapped.value),
                          c_int(n4), c_int(gpu_iters)])
            record_event(dev, end_ev)
            sync_event(end_ev)
            contention_times.append(event_elapsed_ms(start_ev, end_ev) / 1000.0)
            destroy_event(start_ev)
            destroy_event(end_ev)

            cpu_thread.join()

        contention_times.sort()
        t_contention = contention_times[len(contention_times) // 2]
        contention_gbps = buf_bytes * gpu_iters / t_contention / 1e9

        # Compute coherence penalty
        coherence_penalty = mapped_only_gbps / max(contention_gbps, 0.01) if contention_gbps > 0 else float('inf')
        mapped_vs_device = mapped_only_gbps / max(gpu_only_gbps, 0.01) if gpu_only_gbps > 0 else 0

        print(f"  [{label}]")
        print(f"    Device-mem GPU-only: {gpu_only_gbps:.1f} GB/s")
        print(f"    Mapped GPU-only:     {mapped_only_gbps:.1f} GB/s (ratio: {mapped_vs_device:.3f})")
        print(f"    Mapped GPU+CPU:      {contention_gbps:.1f} GB/s")
        print(f"    -> Coherence penalty: {coherence_penalty:.3f}x slowdown under CPU load")

        results[label] = {
            'buf_bytes': buf_bytes,
            'gpu_only_device_gbps': round(gpu_only_gbps, 2),
            'gpu_only_mapped_gbps': round(mapped_only_gbps, 2),
            'gpu_with_cpu_gbps': round(contention_gbps, 2),
            'mapped_vs_device_ratio': round(mapped_vs_device, 4),
            'coherence_penalty': round(coherence_penalty, 4),
        }

        dev.free_host(host_ptr)
        dev.free(sink_mapped)

    return results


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
