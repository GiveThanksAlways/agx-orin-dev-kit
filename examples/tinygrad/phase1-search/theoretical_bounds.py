#!/usr/bin/env python3
"""Compute theoretical bounds and cuBLAS estimates for GPT-2 on Orin."""

peak_tc = 26.0    # TFLOPS FP16
peak_bw = 163.82  # GB/s DRAM
l2_bw = 1344.97   # GB/s L2
l2_size = 4 * 1024 * 1024  # 4 MB

dim, heads, seq = 768, 12, 128
hd = dim // heads

gemms = [
    ("QKV proj",       seq, dim, 3*dim),
    ("Attn QK^T",      heads*seq, hd, seq),
    ("Attn scores@V",  heads*seq, seq, hd),
    ("Out proj",       seq, dim, dim),
    ("FFN up",         seq, dim, 4*dim),
    ("FFN down",       seq, 4*dim, dim),
]

measured = {
    "QKV proj": 1139.6, "Out proj": 956.0,
    "FFN up": 758.8, "FFN down": 1352.8,
    "Attn QK^T": 376.4, "Attn scores@V": 376.4,
}

print(f"GPT-2 124M, dim={dim} heads={heads} seq={seq}, 12 layers")
print(f"Hardware: 16 SMs, {peak_tc} TFLOPS TC, {peak_bw} GB/s DRAM, {l2_bw} GB/s L2, 4 MB L2")
print()

hdr = f"{'Op':<18} {'M':>5} {'K':>5} {'N':>5}  {'GFLOP':>7}  {'Bytes':>10}  {'AI':>6}  {'Theory':>8}  {'Meas':>8}  {'Gap':>5}"
print(hdr)
print("-" * len(hdr))

total_gflop = 0
total_theory = 0
total_meas = 0

for name, M, K, N in gemms:
    flops = 2 * M * K * N
    gflop = flops / 1e9
    mem_bytes = (M*K + K*N + M*N) * 2
    ai = flops / mem_bytes
    compute_us = flops / (peak_tc * 1e12) * 1e6
    mem_us = mem_bytes / (peak_bw * 1e9) * 1e6
    if mem_bytes <= l2_size:
        mem_us_l2 = mem_bytes / (l2_bw * 1e9) * 1e6
        theory_us = max(compute_us, mem_us_l2)
    else:
        theory_us = max(compute_us, mem_us)
    meas = measured.get(name, 0)
    gap = meas / theory_us if theory_us > 0 and meas > 0 else 0
    total_gflop += gflop
    total_theory += theory_us
    total_meas += meas
    print(f"{name:<18} {M:>5} {K:>5} {N:>5}  {gflop:>7.3f}  {mem_bytes:>10,}  {ai:>6.1f}  {theory_us:>7.2f}u  {meas:>7.1f}u  {gap:>4.0f}x")

# Non-GEMM
ln_bytes = 2 * 2 * seq * dim * 2 * 3
softmax_bytes = heads * seq * seq * 2 * 3
gelu_bytes = seq * 4*dim * 2 * 2
residual_bytes = 2 * seq * dim * 2 * 2
bw_bytes = ln_bytes + softmax_bytes + gelu_bytes + residual_bytes
bw_theory = bw_bytes / (peak_bw * 1e9) * 1e6
print(f"{'Non-GEMM (BW)':<18} {'':>5} {'':>5} {'':>5}  {'':>7}  {bw_bytes:>10,}  {'':>6}  {bw_theory:>7.2f}u")

print()
layer_theory = total_theory + bw_theory
print(f"Per-layer: {total_gflop:.3f} GFLOP, theory = {layer_theory:.1f} us")
print(f"12 layers: {total_gflop*12:.2f} GFLOP, theory = {layer_theory*12:.0f} us")
print(f"+ launch overhead: 169 x 2us = 338 us")
floor = layer_theory*12 + 338
print(f"Realistic FLOOR: {floor:.0f} us")
print()
print(f"Measured (GPT-2 full, BEAM=0): 14,976 us")
print(f"Gap to floor: {14976/floor:.1f}x")
print()

# cuBLAS estimate
for eff_pct in [50, 65, 80]:
    eff = eff_pct / 100
    # total_gflop is per-layer in GFLOP (1e9). peak_tc is TFLOPS (1e12).
    # time = GFLOP * 1e9 / (TFLOPS * 1e12 * eff) = GFLOP / (TFLOPS * eff) * 1e-3 seconds
    gemm_us = (total_gflop * 1e9) / (peak_tc * 1e12 * eff) * 1e6 * 12  # us for 12 layers
    bw_us = bw_theory * 12
    launch_us = 338
    total_us = gemm_us + bw_us + launch_us
    print(f"cuBLAS @ {eff_pct}% TC + BW-bound + launch: {total_us:.0f} us ({gemm_us:.0f} + {bw_us:.0f} + {launch_us})")
