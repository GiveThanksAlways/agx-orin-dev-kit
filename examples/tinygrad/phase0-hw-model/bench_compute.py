"""
bench_compute.py — Tensor Core & ALU microbenchmarks for Orin AGX
==================================================================
Measures:
  1. Tensor Core throughput via inline PTX mma.sync (FP16→FP32, INT8→INT32)
  2. FP32/FP16 ALU peak throughput
  3. Integer ALU throughput
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from cuda_micro import (CudaDevice, compile_kernel, load_module, get_function,
                        launch_kernel, time_kernel, c_void_p, c_int, ctypes)

# ── 1. Tensor Core Peak Throughput (inline PTX mma.sync) ─────────────────────

# SM 8.7 native mma.sync shapes — no #include <mma.h> needed.
# mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
#   Per warp: 16*8*16*2 = 4096 FLOPs
MMA_SYNC_KERNEL = r"""
extern "C" __global__ void mma_fp16_fp32_peak(float* __restrict__ out, int iters) {
    unsigned int a0 = 0x3C003C00u, a1 = a0, a2 = a0, a3 = a0;
    unsigned int b0 = a0, b1 = a0;
    // 4 independent accumulator sets to hide MMA pipeline latency
    float c0_0=0.f, c0_1=0.f, c0_2=0.f, c0_3=0.f;
    float c1_0=0.f, c1_1=0.f, c1_2=0.f, c1_3=0.f;
    float c2_0=0.f, c2_1=0.f, c2_2=0.f, c2_3=0.f;
    float c3_0=0.f, c3_1=0.f, c3_2=0.f, c3_3=0.f;

    for (int i = 0; i < iters; i++) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c0_0),"+f"(c0_1),"+f"(c0_2),"+f"(c0_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c1_0),"+f"(c1_1),"+f"(c1_2),"+f"(c1_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c2_0),"+f"(c2_1),"+f"(c2_2),"+f"(c2_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c3_0),"+f"(c3_1),"+f"(c3_2),"+f"(c3_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = c0_0 + c1_0 + c2_0 + c3_0;
}

extern "C" __global__ void mma_fp16_fp16_peak(unsigned int* __restrict__ out, int iters) {
    unsigned int a0 = 0x3C003C00u, a1 = a0, a2 = a0, a3 = a0;
    unsigned int b0 = a0, b1 = a0;
    unsigned int c0_0=0, c0_1=0, c1_0=0, c1_1=0;
    unsigned int c2_0=0, c2_1=0, c3_0=0, c3_1=0;

    for (int i = 0; i < iters; i++) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
            : "+r"(c0_0),"+r"(c0_1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
            : "+r"(c1_0),"+r"(c1_1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
            : "+r"(c2_0),"+r"(c2_1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
            : "+r"(c3_0),"+r"(c3_1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = c0_0 + c1_0 + c2_0 + c3_0;
}

// INT8 tensor core: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
extern "C" __global__ void mma_int8_peak(int* __restrict__ out, int iters) {
    unsigned int a0 = 0x01010101u, a1 = a0, a2 = a0, a3 = a0;
    unsigned int b0 = a0, b1 = a0;
    int c0_0=0, c0_1=0, c0_2=0, c0_3=0;
    int c1_0=0, c1_1=0, c1_2=0, c1_3=0;

    for (int i = 0; i < iters; i++) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c0_0),"+r"(c0_1),"+r"(c0_2),"+r"(c0_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c1_0),"+r"(c1_1),"+r"(c1_2),"+r"(c1_3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = c0_0 + c1_0;
}
"""

# Simpler FMA-only kernel that doesn't need wmma (for measuring raw ALU)
FMA_KERNEL = r"""
#include <cuda_fp16.h>
extern "C" __global__ void fma_fp32_peak(float* __restrict__ out, int iters) {
    float a0 = 1.0001f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    float b = 1.0f;
    for (int i = 0; i < iters; i++) {
        a0 = fmaf(a0, b, a0); a1 = fmaf(a1, b, a1);
        a2 = fmaf(a2, b, a2); a3 = fmaf(a3, b, a3);
        a4 = fmaf(a4, b, a4); a5 = fmaf(a5, b, a5);
        a6 = fmaf(a6, b, a6); a7 = fmaf(a7, b, a7);
    }
    if (threadIdx.x == 0) out[0] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

extern "C" __global__ void fma_fp16_peak(half* __restrict__ out, int iters) {
    half2 a0 = {__float2half(1.0f), __float2half(1.0f)};
    half2 a1 = a0, a2 = a0, a3 = a0;
    half2 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    half2 b = {__float2half(1.0f), __float2half(1.0f)};
    for (int i = 0; i < iters; i++) {
        a0 = __hfma2(a0, b, a0); a1 = __hfma2(a1, b, a1);
        a2 = __hfma2(a2, b, a2); a3 = __hfma2(a3, b, a3);
        a4 = __hfma2(a4, b, a4); a5 = __hfma2(a5, b, a5);
        a6 = __hfma2(a6, b, a6); a7 = __hfma2(a7, b, a7);
    }
    if (threadIdx.x == 0) out[0] = __low2half(a0);
}

extern "C" __global__ void int_add_peak(int* __restrict__ out, int iters) {
    int a0 = 1, a1 = 2, a2 = 3, a3 = 4;
    int a4 = 5, a5 = 6, a6 = 7, a7 = 8;
    for (int i = 0; i < iters; i++) {
        a0 += a1; a1 += a2; a2 += a3; a3 += a4;
        a4 += a5; a5 += a6; a6 += a7; a7 += a0;
    }
    if (threadIdx.x == 0) out[0] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
"""


def bench_alu_peak(dev):
    """Measure peak FP32, FP16, and INT ALU throughput."""
    print("\n=== ALU Peak Throughput ===")
    ptx = compile_kernel(FMA_KERNEL, "fma_fp32_peak")
    mod = load_module(dev, ptx)
    fn_fp32 = get_function(mod, "fma_fp32_peak")
    fn_fp16 = get_function(mod, "fma_fp16_peak")
    fn_int = get_function(mod, "int_add_peak")

    sm_count = 16
    results = {}
    iters = 100000
    block = (256, 1, 1)
    grid = (sm_count * 8, 1, 1)  # 8 blocks per SM
    total_threads = grid[0] * block[0]

    out_fp32 = dev.malloc(4)
    out_fp16 = dev.malloc(2)
    out_int = dev.malloc(4)

    # FP32: 8 FMA per iter per thread = 16 FLOP/iter/thread
    t = time_kernel(dev, fn_fp32, grid, block, [c_void_p(out_fp32.value), c_int(iters)],
                    warmup=10, iters=20)
    fp32_flops = total_threads * iters * 8 * 2  # 8 FMAs, each = 2 FLOPs
    fp32_tflops = fp32_flops / t / 1e12
    print(f"  FP32 FMA: {fp32_tflops:.3f} TFLOPS")
    results['fp32_fma_tflops'] = round(fp32_tflops, 3)

    # FP16: 8 HFMA2 per iter per thread = 32 FLOP/iter/thread (2 elements per half2)
    t = time_kernel(dev, fn_fp16, grid, block, [c_void_p(out_fp16.value), c_int(iters)],
                    warmup=10, iters=20)
    fp16_flops = total_threads * iters * 8 * 4  # 8 HFMA2, each = 4 FLOPs (2 elements × 2 ops)
    fp16_tflops = fp16_flops / t / 1e12
    print(f"  FP16 FMA: {fp16_tflops:.3f} TFLOPS")
    results['fp16_fma_tflops'] = round(fp16_tflops, 3)

    # INT: 8 adds per iter per thread
    t = time_kernel(dev, fn_int, grid, block, [c_void_p(out_int.value), c_int(iters)],
                    warmup=10, iters=20)
    int_ops = total_threads * iters * 8
    int_gops = int_ops / t / 1e9
    print(f"  INT ADD:  {int_gops:.1f} GOPS")
    results['int_add_gops'] = round(int_gops, 1)

    dev.free(out_fp32)
    dev.free(out_fp16)
    dev.free(out_int)
    return results


def bench_tensor_core_throughput(dev):
    """Measure Tensor Core peak throughput via inline PTX mma.sync."""
    print("\n=== Tensor Core Throughput (mma.sync) ===")

    ptx = compile_kernel(MMA_SYNC_KERNEL, "mma_fp16_fp32_peak")
    mod = load_module(dev, ptx)
    fn_fp16_fp32 = get_function(mod, "mma_fp16_fp32_peak")
    fn_fp16_fp16 = get_function(mod, "mma_fp16_fp16_peak")
    fn_int8 = get_function(mod, "mma_int8_peak")

    sm_count = 16  # Orin AGX
    results = {}
    iters = 50000

    # We need warp-aligned launches (32 threads per warp, mma.sync is a warp op)
    # Maximize occupancy: 48 warps per SM = 1536 threads/SM
    n_warps = sm_count * 48
    n_threads = n_warps * 32
    block = (256, 1, 1)  # 8 warps per block
    grid = (n_threads // 256, 1, 1)

    # Allocate output buffers (one float per thread for store-to-global DCE prevention)
    out_f32 = dev.malloc(n_threads * 4)
    out_u32 = dev.malloc(n_threads * 4)
    out_i32 = dev.malloc(n_threads * 4)

    # FP16→FP32: m16n8k16, 16*8*16*2 = 4096 FLOPs per mma per warp, 4 mmas per iter
    t = time_kernel(dev, fn_fp16_fp32, grid, block,
                    [c_void_p(out_f32.value), c_int(iters)], warmup=10, iters=20)
    total_flops = n_warps * iters * 4096 * 4
    tflops = total_flops / t / 1e12
    print(f"  FP16→FP32 (m16n8k16): {tflops:.2f} TFLOPS  ({t*1e3:.3f} ms)")
    results['fp16_fp32_m16n8k16_tflops'] = round(tflops, 3)

    # FP16→FP16
    t = time_kernel(dev, fn_fp16_fp16, grid, block,
                    [c_void_p(out_u32.value), c_int(iters)], warmup=10, iters=20)
    total_flops = n_warps * iters * 4096 * 4
    tflops = total_flops / t / 1e12
    print(f"  FP16→FP16 (m16n8k16): {tflops:.2f} TFLOPS  ({t*1e3:.3f} ms)")
    results['fp16_fp16_m16n8k16_tflops'] = round(tflops, 3)

    # INT8: m16n8k32, 16*8*32*2 = 8192 IOPs per mma per warp, 2 mmas per iter
    t = time_kernel(dev, fn_int8, grid, block,
                    [c_void_p(out_i32.value), c_int(iters)], warmup=10, iters=20)
    total_ops = n_warps * iters * 8192 * 2
    tops = total_ops / t / 1e12
    print(f"  INT8→INT32 (m16n8k32): {tops:.2f} TOPS  ({t*1e3:.3f} ms)")
    results['int8_int32_m16n8k32_tops'] = round(tops, 3)

    dev.free(out_f32)
    dev.free(out_u32)
    dev.free(out_i32)
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all():
    print("=" * 60)
    print("Compute Microbenchmarks — Orin AGX 64GB")
    print("=" * 60)

    dev = CudaDevice()
    results = {}

    results['alu_peak'] = bench_alu_peak(dev)
    results['tensor_core'] = bench_tensor_core_throughput(dev)

    dev.destroy()

    out_path = os.path.join(os.path.dirname(__file__), 'results', 'compute.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results

if __name__ == '__main__':
    run_all()
