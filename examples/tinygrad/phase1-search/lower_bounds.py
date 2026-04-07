#!/usr/bin/env python3
"""lower_bounds.py — Communication complexity lower bounds for TCN kernels.

Phase 1D of the v2 roadmap: compute the theoretical minimum data movement
for each kernel type. These are "speed of light" bounds — no optimization
by anyone can beat them.

Math: Hong-Kung (1981) red-blue pebble game bounds + extensions.

Usage:
  python3 lower_bounds.py                       # analyze TCN kernels
  python3 lower_bounds.py --cache-size 4194304  # custom L2 size
"""
import math, argparse, json

# ===========================================================================
# Hong-Kung Bounds for Standard Operations
# ===========================================================================

def matmul_lower_bound(M, N, K, S, dtype_bytes=2):
    """Minimum data movement for C[M,N] = A[M,K] @ B[K,N] with cache S bytes.

    Hong-Kung (1981): Q* >= 2*M*N*K / sqrt(S/dtype_bytes) - M*N
    This is TIGHT for standard algorithms.
    """
    S_elements = S // dtype_bytes
    sqrt_S = math.sqrt(S_elements)
    Q_elements = max(0, 2 * M * N * K / sqrt_S - M * N)
    Q_bytes = Q_elements * dtype_bytes
    flops = 2 * M * N * K  # multiply + accumulate
    return {
        "op": "matmul",
        "shape": f"({M},{K}) @ ({K},{N})",
        "flops": flops,
        "min_data_movement_bytes": Q_bytes,
        "min_data_movement_elements": Q_elements,
        "input_bytes": (M * K + K * N) * dtype_bytes,
        "output_bytes": M * N * dtype_bytes,
        "total_io_bytes": (M * K + K * N + M * N) * dtype_bytes,
        "arithmetic_intensity_achieved": flops / max(1, Q_bytes),
        "arithmetic_intensity_naive": flops / max(1, (M * K + K * N + M * N) * dtype_bytes),
    }


def conv1d_lower_bound(batch, C_in, C_out, L, K, S, dtype_bytes=2, dilation=1):
    """Minimum data movement for 1D convolution.

    Conv1d: output[b, c_out, l] = sum_k sum_c_in input[b, c_in, l + k*dilation] * weight[c_out, c_in, k]

    Treat as matrix multiply: im2col view is (batch*L_out, C_in*K) @ (C_in*K, C_out)
    Hong-Kung bound applies to this equivalent matmul.
    """
    L_out = L - (K - 1) * dilation
    # Equivalent matmul: M=batch*L_out, K_dim=C_in*K, N=C_out
    M = batch * L_out
    K_dim = C_in * K
    N = C_out
    flops = 2 * M * K_dim * N

    S_elements = S // dtype_bytes
    sqrt_S = math.sqrt(S_elements)
    Q_elements = max(0, 2 * M * K_dim * N / sqrt_S - M * N)
    Q_bytes = Q_elements * dtype_bytes

    return {
        "op": "conv1d",
        "shape": f"batch={batch}, C_in={C_in}, C_out={C_out}, L={L}, K={K}, dil={dilation}",
        "equivalent_matmul": f"({M},{K_dim}) @ ({K_dim},{N})",
        "flops": flops,
        "L_out": L_out,
        "min_data_movement_bytes": Q_bytes,
        "input_bytes": (batch * C_in * L + C_out * C_in * K) * dtype_bytes,
        "output_bytes": (batch * C_out * L_out) * dtype_bytes,
        "total_io_bytes": (batch * C_in * L + C_out * C_in * K + batch * C_out * L_out) * dtype_bytes,
        "arithmetic_intensity_achieved": flops / max(1, Q_bytes),
    }


def elementwise_lower_bound(n_elements, n_inputs, n_outputs, flops_per_element, dtype_bytes=2):
    """Lower bound for elementwise ops (GELU, ReLU, add, etc.).

    These are trivially memory-bound: must read all inputs and write all outputs.
    There's no reuse to exploit, so the lower bound IS the naive cost.
    """
    read_bytes = n_elements * n_inputs * dtype_bytes
    write_bytes = n_elements * n_outputs * dtype_bytes
    total_bytes = read_bytes + write_bytes
    flops = n_elements * flops_per_element

    return {
        "op": "elementwise",
        "shape": f"{n_elements} elements, {n_inputs}→{n_outputs}",
        "flops": flops,
        "min_data_movement_bytes": total_bytes,  # no reuse possible
        "total_io_bytes": total_bytes,
        "arithmetic_intensity_achieved": flops / max(1, total_bytes),
        "note": "Elementwise is trivially memory-bound; lower bound = naive cost",
    }


def reduce_lower_bound(n_elements, reduce_dim, dtype_bytes=2):
    """Lower bound for reduction (sum, mean, etc.).

    Must read all elements, write reduced output. Parallelism limited by
    reduction tree depth = log2(reduce_dim).
    """
    output_elements = n_elements // reduce_dim
    read_bytes = n_elements * dtype_bytes
    write_bytes = output_elements * dtype_bytes
    flops = n_elements  # one add per element

    return {
        "op": "reduce",
        "shape": f"{n_elements} → {output_elements} (reduce dim={reduce_dim})",
        "flops": flops,
        "min_data_movement_bytes": read_bytes + write_bytes,
        "total_io_bytes": read_bytes + write_bytes,
        "arithmetic_intensity_achieved": flops / max(1, read_bytes + write_bytes),
        "parallel_depth": math.ceil(math.log2(reduce_dim)),
    }


def linear_lower_bound(batch, in_features, out_features, S, dtype_bytes=2):
    """Lower bound for Linear layer: Y[batch, out] = X[batch, in] @ W[in, out] + bias[out]."""
    # This is just a matmul
    result = matmul_lower_bound(batch, out_features, in_features, S, dtype_bytes)
    result["op"] = "linear"
    result["shape"] = f"batch={batch}, in={in_features}, out={out_features}"
    # Add bias cost
    result["flops"] += batch * out_features  # bias addition
    return result


# ===========================================================================
# Fused Subgraph Bounds (Novel)
# ===========================================================================

def fused_conv_activation_lower_bound(batch, C_in, C_out, L, K, S, dtype_bytes=2, dilation=1):
    """Lower bound for fused Conv1d → Activation (GELU/ReLU).

    Key insight: fusing eliminates the intermediate materialization.
    The unfused cost would be conv1d + elementwise.
    The fused lower bound is just the conv1d bound (activation reuses data in registers).
    """
    conv = conv1d_lower_bound(batch, C_in, C_out, L, K, S, dtype_bytes, dilation)
    L_out = L - (K - 1) * dilation

    # Fused: activation uses conv output still in registers/L1, no extra DRAM traffic
    # Lower bound is SAME as conv alone (activation is "free" when fused)
    conv_flops = conv["flops"]
    activation_flops = batch * C_out * L_out * 8  # GELU ~ 8 FLOPs per element

    result = dict(conv)
    result["op"] = "fused_conv_activation"
    result["flops"] = conv_flops + activation_flops
    result["note"] = "Fused: activation reuses conv output in registers"
    result["unfused_penalty_bytes"] = batch * C_out * L_out * dtype_bytes * 2  # read+write intermediate
    return result


def fused_temporal_block_lower_bound(batch, C_in, C_out, L, K, S, dtype_bytes=2, dilation=1):
    """Lower bound for a full TemporalBlock (Cioffi TCN architecture).

    TemporalBlock = Conv1d(pad) → Chomp → GELU → Conv1d(pad) → Chomp → GELU + residual → ReLU

    Cioffi TCN uses causal padding: padding=(K-1)*dilation, then chomp removes
    trailing elements, so output length = input length for every block.

    With perfect fusion, only need to read input and write output.
    Intermediate tensors stay in L2/registers.
    """
    L_out = L  # causal padding → output length = input length

    # First conv + GELU (input padded, output chomped to L_out)
    conv1_flops = 2 * batch * L_out * C_in * K * C_out
    gelu1_flops = batch * C_out * L_out * 8

    # Second conv + GELU (C_out → C_out, same causal padding → L_out)
    conv2_flops = 2 * batch * L_out * C_out * K * C_out
    gelu2_flops = batch * C_out * L_out * 8

    # Residual + ReLU
    relu_flops = batch * C_out * L_out * 1

    total_flops = conv1_flops + gelu1_flops + conv2_flops + gelu2_flops + relu_flops

    # With perfect fusion: only read input + weights, write output
    input_bytes = batch * C_in * L * dtype_bytes
    weight1_bytes = C_out * C_in * K * dtype_bytes
    weight2_bytes = C_out * C_out * K * dtype_bytes
    output_bytes = batch * C_out * L_out * dtype_bytes

    # Downsample weights if C_in != C_out
    downsample_bytes = 0
    if C_in != C_out:
        downsample_bytes = C_out * C_in * dtype_bytes  # 1x1 conv weight

    min_bytes = input_bytes + weight1_bytes + weight2_bytes + output_bytes + downsample_bytes

    # Actual minimum with cache constraint (Hong-Kung on the two convolutions)
    # The convolutions share intermediate data, so bound is tighter than sum
    S_elements = S // dtype_bytes
    sqrt_S = math.sqrt(S_elements)

    M1, K1, N1 = batch * L_out, C_in * K, C_out
    Q1 = max(0, 2 * M1 * K1 * N1 / sqrt_S - M1 * N1) * dtype_bytes

    M2, K2, N2 = batch * L_out, C_out * K, C_out
    Q2 = max(0, 2 * M2 * K2 * N2 / sqrt_S - M2 * N2) * dtype_bytes

    # If intermediate fits in cache, second conv reads from L2 (not DRAM)
    intermediate_bytes = batch * C_out * L_out * dtype_bytes
    intermediate_fits_l2 = intermediate_bytes <= S

    return {
        "op": "temporal_block",
        "shape": f"batch={batch}, C_in={C_in}, C_out={C_out}, L={L}, K={K}, dil={dilation}",
        "flops": total_flops,
        "min_data_movement_bytes": min_bytes,  # perfectly fused lower bound
        "conv1_hong_kung_bytes": Q1,
        "conv2_hong_kung_bytes": Q2,
        "intermediate_bytes": intermediate_bytes,
        "intermediate_fits_l2": intermediate_fits_l2,
        "unfused_extra_bytes": intermediate_bytes * 2,  # materialization penalty
        "total_io_bytes_unfused": min_bytes + intermediate_bytes * 2,
        "L_out": L_out,
    }


# ===========================================================================
# TCN-Specific Analysis
# ===========================================================================

def analyze_cioffi_tcn(S, dtype_bytes=2):
    """Compute lower bounds for every layer in the Cioffi TCN.

    Architecture: 7 TemporalBlocks + Linear
    Channels: [6] → [64, 64, 64, 64, 128, 128, 128]
    Kernel size: 2, dilations: [1, 2, 4, 8, 16, 32, 64]
    """
    batch = 1
    L = 50
    K = 2
    channels = [6, 64, 64, 64, 64, 128, 128, 128]
    dilations = [1, 2, 4, 8, 16, 32, 64]

    results = []
    total_flops = 0
    total_min_bytes = 0
    total_unfused_bytes = 0

    for i in range(7):
        block = fused_temporal_block_lower_bound(
            batch, channels[i], channels[i + 1], L, K, S, dtype_bytes, dilations[i]
        )
        block["block_idx"] = i
        results.append(block)
        total_flops += block["flops"]
        total_min_bytes += block["min_data_movement_bytes"]
        total_unfused_bytes += block.get("total_io_bytes_unfused", block["min_data_movement_bytes"])

    # Final linear: 128 → 3
    linear = linear_lower_bound(batch, 128, 3, S, dtype_bytes)
    linear["block_idx"] = 7
    results.append(linear)
    total_flops += linear["flops"]
    total_min_bytes += linear["min_data_movement_bytes"]

    # Compute time bounds
    peak_tc_tflops = 26.0e12  # FP16 tensor core
    peak_fma_tflops = 3.3e12  # FP16 non-TC
    dram_bw = 163.82e9
    l2_bw = 1344.97e9

    min_compute_time_s = total_flops / peak_tc_tflops
    min_memory_time_dram_s = total_min_bytes / dram_bw
    min_memory_time_l2_s = total_min_bytes / l2_bw

    # If everything fits in L2, memory time uses L2 bandwidth
    all_intermediates_fit = all(r.get("intermediate_fits_l2", True) for r in results)

    summary = {
        "model": "Cioffi TCN (250K params, FP16)",
        "total_flops": total_flops,
        "total_min_bytes_fused": total_min_bytes,
        "total_bytes_unfused": total_unfused_bytes,
        "fusion_savings_bytes": total_unfused_bytes - total_min_bytes,
        "min_compute_time_us": min_compute_time_s * 1e6,
        "min_memory_time_dram_us": min_memory_time_dram_s * 1e6,
        "min_memory_time_l2_us": min_memory_time_l2_s * 1e6,
        "theoretical_min_us": max(min_compute_time_s, min_memory_time_dram_s) * 1e6,
        "all_intermediates_fit_l2": all_intermediates_fit,
        "cache_size_bytes": S,
        "blocks": results,
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Communication complexity lower bounds")
    parser.add_argument("--cache-size", type=int, default=4 * 1024 * 1024, help="L2 cache size in bytes")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    print("=" * 70)
    print("  COMMUNICATION COMPLEXITY LOWER BOUNDS — Cioffi TCN")
    print(f"  Cache: {args.cache_size / 1024:.0f} KB ({args.cache_size / 1024 / 1024:.1f} MB)")
    print("=" * 70)

    analysis = analyze_cioffi_tcn(args.cache_size)

    # Print block-level analysis
    print(f"\n  {'Block':>6s} {'FLOPs':>12s} {'Min Bytes':>12s} {'Intermed':>10s} {'Fits L2':>8s}")
    print("  " + "-" * 55)

    for block in analysis["blocks"]:
        fits = block.get("intermediate_fits_l2", True)
        intermed = block.get("intermediate_bytes", 0)
        print(f"  {block['block_idx']:6d} {block['flops']:12,d} {block['min_data_movement_bytes']:12,.0f} "
              f"{intermed:10,.0f} {'YES' if fits else 'NO':>8s}")

    print("  " + "-" * 55)
    print(f"  {'TOTAL':>6s} {analysis['total_flops']:12,d} {analysis['total_min_bytes_fused']:12,.0f}")

    # Speed of light
    print(f"\n  SPEED OF LIGHT ANALYSIS:")
    print(f"    Total FLOPs:               {analysis['total_flops']:>12,d}")
    print(f"    Min data movement (fused):  {analysis['total_min_bytes_fused']:>12,.0f} bytes")
    print(f"    Min data movement (unfused):{analysis['total_bytes_unfused']:>12,.0f} bytes")
    print(f"    Fusion saves:               {analysis['fusion_savings_bytes']:>12,.0f} bytes")
    print(f"    All intermediates fit L2:   {analysis['all_intermediates_fit_l2']}")
    print()
    print(f"    Min compute time (TC):      {analysis['min_compute_time_us']:>10.3f} µs")
    print(f"    Min memory time (DRAM):     {analysis['min_memory_time_dram_us']:>10.3f} µs")
    print(f"    Min memory time (L2):       {analysis['min_memory_time_l2_us']:>10.3f} µs")
    print(f"    THEORETICAL MINIMUM:        {analysis['theoretical_min_us']:>10.3f} µs")
    print()

    # Context
    trt_cuda_graph = 291.0
    tinygrad_hybrid = 366.5
    print(f"    TRT CUDA Graph:             {trt_cuda_graph:>10.1f} µs  ({trt_cuda_graph / analysis['theoretical_min_us']:.1f}x over theory)")
    print(f"    TinyGrad hybrid:            {tinygrad_hybrid:>10.1f} µs  ({tinygrad_hybrid / analysis['theoretical_min_us']:.1f}x over theory)")
    print(f"    Headroom to theory (TRT):   {trt_cuda_graph - analysis['theoretical_min_us']:>10.1f} µs")
    print(f"    Headroom to theory (TG):    {tinygrad_hybrid - analysis['theoretical_min_us']:>10.1f} µs")

    # Save
    output_path = args.output or "lower_bounds.json"
    with open(output_path, "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\n  Results saved to {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
