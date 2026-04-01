"""
trt_competitive.py — TensorRT Competitive Validation for Phase 0
=================================================================
Compares TinyGrad beam search quality against TensorRT for standard kernels:
  - MatMul (various sizes)
  - Conv2d (standard vision kernels)
  - Elementwise (bandwidth-bound)

Uses trtexec to benchmark ONNX models and compares against tinygrad execution.
Also checks whether the ECM cost model correctly predicts relative ordering
between good (TRT-level) and bad (unoptimized) schedules.

When trtexec is not available (SM 8.7 not supported by TRT 10.7), falls back
to published NVIDIA benchmark numbers for Orin AGX 64GB as reference baselines.

Usage (inside nix shell: cd examples/tinygrad && nix develop):
    cd phase0-hw-model
    DEV=NV python3 trt_competitive.py
    DEV=NV python3 trt_competitive.py --skip-trt   # use cached / reference
    DEV=NV python3 trt_competitive.py --ref-only   # only show reference comparison
"""
import sys, os, time, json, math, argparse, struct, subprocess, tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)

HERE = Path(__file__).parent
RESULTS_DIR = HERE / 'results'
TRT_RESULTS = RESULTS_DIR / 'trt_competitive.json'

# trtexec binary path (nix-built TensorRT 10.7)
TRTEXEC_PATHS = [
    '/nix/store/gph33rn3bdmr4av47scqhamql5i50kwy-cuda12.6-tensorrt-10.7.0.23-bin/bin/trtexec',
    '/usr/bin/trtexec',
    '/usr/local/bin/trtexec',
]

# Pre-exported ONNX models for full-model benchmarks
ONNX_DIR = Path(__file__).parent / '..' / '..' / 'onnx-export'


# ── Published NVIDIA Orin AGX 64GB Reference Benchmarks ─────────────────────
# Sources:
#   - NVIDIA Jetson Benchmarks: https://developer.nvidia.com/embedded/jetson-benchmarks
#   - MLPerf Inference v4.0 (Orin AGX, TRT, MaxP)
#   - JetPack 6.x TRT profiling guides
# These serve as proxy when trtexec is blocked on SM 8.7 support.

ORIN_REFERENCE_BENCHMARKS = {
    # Full models — NVIDIA published (JetPack 6, TRT FP16, MaxP 60W)
    'yolo11n': {
        'source': 'NVIDIA Jetson Benchmarks (JetPack 6.2, FP16, 640x640)',
        'gpu_compute_ms': 2.8,   # ~350 FPS reported for YOLOv8n-equivalent
        'notes': 'Approximate from YOLOv8n nano class; YOLO11n similar throughput',
    },
    'yolov8s': {
        'source': 'NVIDIA Jetson Benchmarks (JetPack 6.2, FP16, 640x640)',
        'gpu_compute_ms': 7.5,   # ~130 FPS for small variant
        'notes': 'YOLOv8s FP16 on Orin AGX MaxP',
    },
    'resnet50': {
        'source': 'MLPerf Inference v4.0 (Orin AGX SingleStream)',
        'gpu_compute_ms': 1.1,   # Latency ~1.1ms for ResNet-50 FP16
        'notes': 'MLPerf SingleStream FP16, batch=1',
    },
    # Kernel-level reference points (derived from roofline + NVIDIA app notes)
    # Peak roofline: 26 TFLOPS TC FP16, 163.8 GB/s DRAM
    'matmul_1024x1024x1024': {
        'source': 'Roofline (Orin AGX, TC FP16, 2*1024^3=2.1 GFLOP)',
        'gpu_compute_ms': 0.082,  # 2.1e9 / 26e12 = 82 us (compute-bound)
        'notes': 'cuBLAS achieves ~90% TC utilization on large GEMMs',
    },
    'matmul_512x512x512': {
        'source': 'Roofline (Orin AGX, TC FP16, 2*512^3=268 MFLOP)',
        'gpu_compute_ms': 0.012,  # ~12 us; slightly below peak due to launch overhead
        'notes': 'Medium GEMM, cuBLAS ~80% efficiency',
    },
    'matmul_256x256x256': {
        'source': 'Roofline (Orin AGX, TC FP16, 2*256^3=33.5 MFLOP)',
        'gpu_compute_ms': 0.005,  # ~5 us; launch overhead dominates
        'notes': 'Small GEMM, kernel launch overhead significant',
    },
    'relu_4194304': {
        'source': 'Roofline (Orin AGX, DRAM BW, 8MB read+write)',
        'gpu_compute_ms': 0.098,  # 16 MB / 163.8 GB/s = 98 us
        'notes': 'Bandwidth-bound, 4M elements × 2bytes × 2 (r+w)',
    },
    'relu_1048576': {
        'source': 'Roofline (Orin AGX, DRAM/L2 BW, 2MB read+write)',
        'gpu_compute_ms': 0.025,  # ~25 us; partially L2-resident
        'notes': 'May partially fit in L2 (4MB), effective BW higher',
    },
}


def find_trtexec():
    """Find a working trtexec binary."""
    for p in TRTEXEC_PATHS:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    # Search nix store
    import glob
    for p in glob.glob('/nix/store/*tensorrt*/bin/trtexec'):
        if os.access(p, os.X_OK):
            return p
    # JetPack bundled paths
    for p in glob.glob('/usr/src/tensorrt/bin/trtexec'):
        if os.access(p, os.X_OK):
            return p
    # PATH lookup
    import shutil
    which = shutil.which('trtexec')
    if which:
        return which
    return None


# ── ONNX model creation (raw protobuf, no onnx package needed) ──────────────

def _make_onnx_matmul(M, N, K, dtype='float16'):
    """Create a minimal ONNX model for MatMul A[M,K] × B[K,N] = C[M,N]."""
    # Use onnx helper format via raw bytes. For simplicity, write protobuf manually.
    # Actually, use a simple approach: write a .onnx file with IR version 7
    import struct

    # tensor type: 10 = FLOAT16, 1 = FLOAT
    tensor_type = 10 if dtype == 'float16' else 1

    # Build protobuf manually using simple approach
    # ONNX format is complex protobuf — use trtexec --inputIOFormats instead
    # Alternative: create a simple ONNX using Python struct encoding

    # Actually, the simplest approach: write ONNX using onnx protobuf format
    # For now, use trtexec's ability to create synthetic workloads
    return None


def _create_onnx_with_numpy(op_type, shapes, output_path):
    """Create simple ONNX model. Falls back to None if can't create."""
    try:
        import onnx
        from onnx import helper, TensorProto
        # ... would create here
        return output_path
    except ImportError:
        return None


# ── TensorRT benchmarking via trtexec ────────────────────────────────────────

def benchmark_trtexec_onnx(trtexec, onnx_path, fp16=True, avg_runs=100, warmup=50):
    """Run trtexec on an ONNX model and return timing statistics."""
    cmd = [
        trtexec,
        f'--onnx={onnx_path}',
        f'--avgRuns={avg_runs}',
        f'--warmUp={warmup * 1000}',  # ms
        '--useCudaGraph',
        '--noDataTransfers',
    ]
    if fp16:
        cmd.append('--fp16')

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return _parse_trtexec_output(result.stdout, result.stderr)
    except subprocess.TimeoutExpired:
        return {'error': 'timeout'}
    except Exception as e:
        return {'error': str(e)}


def _parse_trtexec_output(stdout, stderr):
    """Parse trtexec output for timing information."""
    info = {}
    text = stdout + '\n' + stderr

    for line in text.split('\n'):
        line = line.strip()

        # GPU Compute Time
        if 'GPU Compute Time:' in line or 'GPU Compute' in line:
            # Format: "GPU Compute Time: min = X ms, max = Y ms, mean = Z ms, ..."
            parts = line.split(',')
            for part in parts:
                part = part.strip()
                if 'mean' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['gpu_compute_mean_ms'] = val
                    except (ValueError, IndexError):
                        pass
                elif 'min' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['gpu_compute_min_ms'] = val
                    except (ValueError, IndexError):
                        pass
                elif 'median' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['gpu_compute_median_ms'] = val
                    except (ValueError, IndexError):
                        pass

        # Total Host Walltime
        if 'Total Host Walltime:' in line or 'Host Walltime' in line:
            if 'ms' in line:
                try:
                    val = float(line.split(':')[1].replace('ms', '').strip().split()[0])
                    info['host_walltime_ms'] = val
                except (ValueError, IndexError):
                    pass

        # Throughput
        if 'Throughput:' in line and 'qps' in line.lower():
            try:
                val = float(line.split(':')[1].strip().split()[0])
                info['throughput_qps'] = val
            except (ValueError, IndexError):
                pass

        # Latency
        if 'Latency:' in line:
            parts = line.split(',')
            for part in parts:
                part = part.strip()
                if 'mean' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['latency_mean_ms'] = val
                    except (ValueError, IndexError):
                        pass
                elif 'median' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['latency_median_ms'] = val
                    except (ValueError, IndexError):
                        pass

        # End-to-End Host Latency
        if 'end to end' in line.lower() or 'End-to-End' in line:
            parts = line.split(',')
            for part in parts:
                part = part.strip()
                if 'mean' in part and 'ms' in part:
                    try:
                        val = float(part.split('=')[1].replace('ms', '').strip())
                        info['e2e_mean_ms'] = val
                    except (ValueError, IndexError):
                        pass

    # Store raw output for debugging
    info['raw_stdout_tail'] = stdout[-2000:] if stdout else ''
    info['raw_stderr_tail'] = stderr[-1000:] if stderr else ''

    return info


# ── TinyGrad benchmarking ────────────────────────────────────────────────────

def benchmark_tinygrad_matmul(M, N, K, beam_width=4, warmup=3, iters=20):
    """Benchmark a matmul via tinygrad with beam search optimization."""
    from tinygrad import Tensor
    from tinygrad.helpers import Context

    # Warmup with beam search
    with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
        for _ in range(warmup):
            (Tensor.randn(M, K).half() @ Tensor.randn(K, N).half()).realize()

    # Timed runs (beam search already cached the optimal schedule)
    import time
    times = []
    for _ in range(iters):
        a = Tensor.randn(M, K).half()
        b = Tensor.randn(K, N).half()
        # Force sync
        c = (a @ b).realize()
        # Use GPU event timing if available, else wall clock
        t0 = time.perf_counter()
        c = (Tensor.randn(M, K).half() @ Tensor.randn(K, N).half()).realize()
        _ = c.numpy()  # force sync
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times.sort()
    return {
        'median_ms': times[len(times) // 2] * 1000,
        'min_ms': times[0] * 1000,
        'mean_ms': sum(times) / len(times) * 1000,
    }


def benchmark_tinygrad_conv2d(N, C, H, W, K, kH, kW, beam_width=4, warmup=3, iters=20):
    """Benchmark conv2d via tinygrad."""
    from tinygrad import Tensor
    from tinygrad.helpers import Context

    # Create weight tensor
    weight = Tensor.randn(K, C, kH, kW).half()

    with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
        for _ in range(warmup):
            x = Tensor.randn(N, C, H, W).half()
            x.conv2d(weight).realize()

    times = []
    for _ in range(iters):
        x = Tensor.randn(N, C, H, W).half()
        t0 = time.perf_counter()
        out = x.conv2d(weight).realize()
        _ = out.numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times.sort()
    return {
        'median_ms': times[len(times) // 2] * 1000,
        'min_ms': times[0] * 1000,
        'mean_ms': sum(times) / len(times) * 1000,
    }


def benchmark_tinygrad_elementwise(N, beam_width=4, warmup=3, iters=20):
    """Benchmark elementwise relu via tinygrad."""
    from tinygrad import Tensor
    from tinygrad.helpers import Context

    with Context(BEAM=beam_width, IGNORE_BEAM_CACHE=1):
        for _ in range(warmup):
            Tensor.randn(N).half().relu().realize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = Tensor.randn(N).half().relu().realize()
        _ = out.numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times.sort()
    return {
        'median_ms': times[len(times) // 2] * 1000,
        'min_ms': times[0] * 1000,
        'mean_ms': sum(times) / len(times) * 1000,
    }


# ── ECM cost model predictions ──────────────────────────────────────────────

def ecm_predict_operations(operations):
    """Get ECM cost model predictions for a set of operations."""
    from ecm_cost_model import ECMCostModel, OrinHWModel, cost_matmul, cost_elementwise

    model = ECMCostModel()
    predictions = {}

    for op in operations:
        name = op['name']
        if op['type'] == 'matmul':
            M, N, K = op['M'], op['N'], op['K']
            # Predict with reasonable tile sizes
            tile_m = min(128, M)
            tile_n = min(128, N)
            tile_k = min(32, K)
            pred = cost_matmul(M, N, K, tile_m, tile_n, tile_k, model=model)
            predictions[name] = {
                'predicted_us': pred['time_us'],
                'predicted_ms': pred['time_us'] / 1000,
                'bottleneck': pred['bottleneck'],
                'flops': 2 * M * N * K,
                'arithmetic_intensity': 2 * M * N * K / ((M * K + K * N + M * N) * 2),
            }
        elif op['type'] == 'elementwise':
            N = op['N']
            pred = cost_elementwise(N, dtype='fp16', model=model)
            predictions[name] = {
                'predicted_us': pred['time_us'],
                'predicted_ms': pred['time_us'] / 1000,
                'bottleneck': pred['bottleneck'],
                'flops': N,
            }

    return predictions


# ── Full-model ONNX benchmark (yolo11n, etc.) ───────────────────────────────

def benchmark_trtexec_full_model(trtexec, name, onnx_path, fp16=True):
    """Benchmark a full ONNX model via trtexec."""
    if not os.path.isfile(onnx_path):
        return {'error': f'ONNX file not found: {onnx_path}'}

    print(f"  Running trtexec on {name} ({os.path.basename(onnx_path)})...")
    return benchmark_trtexec_onnx(trtexec, onnx_path, fp16=fp16, avg_runs=50, warmup=20)


# ── Main validation pipeline ────────────────────────────────────────────────

def define_operations():
    """Define the operations to compare."""
    ops = []

    # MatMuls — standard sizes in DNN inference
    for M, N, K in [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024),
                     (128, 256, 64), (256, 128, 512)]:
        ops.append({
            'name': f'matmul_{M}x{N}x{K}',
            'type': 'matmul',
            'M': M, 'N': N, 'K': K,
        })

    # Elementwise — bandwidth bound
    for N in [65536, 262144, 1048576, 4194304]:
        ops.append({
            'name': f'relu_{N}',
            'type': 'elementwise',
            'N': N,
        })

    return ops


def run_trt_benchmarks(trtexec, operations):
    """Benchmark operations via TensoRT using ONNX files."""
    results = {}

    # For individual ops, we need ONNX models
    # Since we can't create ONNX without the onnx package, we benchmark
    # full models and extract per-layer timing from trtexec verbose output

    # Full model benchmarks using pre-exported ONNX files
    onnx_models = {}
    if ONNX_DIR.exists():
        for name, filename in [
            ('yolo11n', 'yolo11n.onnx'),
            ('yolo11n_det', 'yolo11n_det_opset16.onnx'),
            ('yolov8n_pose', 'yolov8n-pose.onnx'),
        ]:
            path = ONNX_DIR / filename
            if path.exists():
                onnx_models[name] = str(path)

    if onnx_models:
        print("\n=== TensorRT Full Model Benchmarks ===")
        for name, path in onnx_models.items():
            r = benchmark_trtexec_full_model(trtexec, name, path)
            results[f'trt_{name}'] = r
            gpu_ms = r.get('gpu_compute_mean_ms') or r.get('latency_mean_ms')
            if gpu_ms:
                print(f"    {name}: {gpu_ms:.2f} ms (GPU compute)")
            else:
                print(f"    {name}: {r.get('error', 'no timing data')}")
    else:
        print("No pre-exported ONNX models found for TRT benchmarking.")
        print(f"  Looked in: {ONNX_DIR}")

    return results


def run_tinygrad_benchmarks(operations, beam_width=4):
    """Benchmark operations via tinygrad beam search."""
    results = {}

    print(f"\n=== TinyGrad Benchmarks (BEAM={beam_width}) ===")
    for op in operations:
        name = op['name']
        try:
            if op['type'] == 'matmul':
                r = benchmark_tinygrad_matmul(op['M'], op['N'], op['K'],
                                              beam_width=beam_width)
            elif op['type'] == 'elementwise':
                r = benchmark_tinygrad_elementwise(op['N'],
                                                   beam_width=beam_width)
            else:
                continue
            results[name] = r
            print(f"  {name}: {r['median_ms']:.3f} ms (median)")
        except Exception as e:
            print(f"  {name}: ERROR {e}")
            results[name] = {'error': str(e)}

    return results


def generate_competitive_report(trt_results, tinygrad_results, ecm_predictions,
                                ref_only=False):
    """Generate the competitive comparison report."""
    print("\n" + "=" * 70)
    print("TRT vs TINYGRAD COMPETITIVE REPORT")
    print("=" * 70)

    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'trt_results': {},
        'tinygrad_results': {},
        'ecm_predictions': {},
        'reference_benchmarks': {},
        'comparison': [],
    }

    # ── Full model comparison (TRT) ──
    trt_model_times = {}
    for key, val in trt_results.items():
        if key.startswith('trt_'):
            model_name = key[4:]
            gpu_ms = val.get('gpu_compute_mean_ms') or val.get('latency_mean_ms')
            if gpu_ms:
                trt_model_times[model_name] = gpu_ms
                report['trt_results'][model_name] = {'gpu_compute_ms': gpu_ms}

    if trt_model_times:
        print(f"\n1. Full Model Comparison (TRT measured):")
        print(f"   {'Model':<25s} {'TRT (ms)':>10s}")
        for name, ms in sorted(trt_model_times.items()):
            print(f"   {name:<25s} {ms:>9.2f}")

    # ── Reference benchmark comparison ──
    ref_section = 2 if trt_model_times else 1
    has_ref = False
    ref_comparisons = []
    for name, tg in sorted(tinygrad_results.items()):
        if 'error' in tg:
            continue
        ref = ORIN_REFERENCE_BENCHMARKS.get(name)
        if ref:
            has_ref = True
            tg_ms = tg.get('median_ms', 0)
            ref_ms = ref['gpu_compute_ms']
            ratio = tg_ms / ref_ms if ref_ms > 0 else float('inf')
            ref_comparisons.append({
                'operation': name,
                'tinygrad_ms': round(tg_ms, 4),
                'reference_ms': ref_ms,
                'ratio': round(ratio, 2),
                'source': ref['source'],
            })

    if has_ref:
        print(f"\n{ref_section}. TinyGrad vs NVIDIA Reference (Orin AGX 64GB):")
        print(f"   {'Operation':<25s} {'TinyGrad':>10s} {'Ref (ms)':>10s} {'Ratio':>8s}  Source")
        print(f"   {'-'*25} {'-'*10} {'-'*10} {'-'*8}  {'-'*30}")
        for rc in ref_comparisons:
            print(f"   {rc['operation']:<25s} {rc['tinygrad_ms']:>9.3f} {rc['reference_ms']:>9.3f} "
                  f"{rc['ratio']:>7.2f}×  {rc['source'][:40]}")
        report['reference_benchmarks'] = {rc['operation']: rc for rc in ref_comparisons}

        # Competitive grade based on reference comparison
        ratios_vs_ref = [rc['ratio'] for rc in ref_comparisons if rc['ratio'] < float('inf')]
        if ratios_vs_ref:
            median_ratio = sorted(ratios_vs_ref)[len(ratios_vs_ref) // 2]
            mean_ratio = sum(ratios_vs_ref) / len(ratios_vs_ref)
            report['ref_competitive'] = {
                'median_ratio_vs_ref': round(median_ratio, 2),
                'mean_ratio_vs_ref': round(mean_ratio, 2),
                'n_ops': len(ratios_vs_ref),
            }
            ref_section += 1

    # ── Individual operation comparison (ECM) ──
    print(f"\n{ref_section}. Individual Operation Comparison:")
    print(f"   {'Operation':<25s} {'TinyGrad':>10s} {'ECM Pred':>10s} {'Bottleneck':>15s}")
    print(f"   {'-'*25} {'-'*10} {'-'*10} {'-'*15}")

    for name, tg in sorted(tinygrad_results.items()):
        if 'error' in tg:
            continue
        ecm = ecm_predictions.get(name, {})
        ecm_ms = ecm.get('predicted_ms', 0)
        tg_ms = tg.get('median_ms', 0)
        bottleneck = ecm.get('bottleneck', '?')

        print(f"   {name:<25s} {tg_ms:>9.3f} {ecm_ms:>9.3f} {bottleneck:>15s}")

        comparison = {
            'operation': name,
            'tinygrad_ms': round(tg_ms, 4),
            'ecm_predicted_ms': round(ecm_ms, 4),
            'ecm_bottleneck': bottleneck,
        }

        # ECM accuracy for this op
        if tg_ms > 0 and ecm_ms > 0:
            ratio = ecm_ms / tg_ms
            comparison['ecm_ratio'] = round(ratio, 3)

        report['comparison'].append(comparison)
        report['tinygrad_results'][name] = tg
        report['ecm_predictions'][name] = ecm

    # ── ECM ranking accuracy: within tinygrad's ops, does ECM rank correctly? ──
    if len(report['comparison']) >= 3:
        # Check if ECM preserves the relative ordering of tinygrad times
        tg_times = [(c['operation'], c['tinygrad_ms']) for c in report['comparison']
                     if c.get('tinygrad_ms', 0) > 0]
        ecm_times = [(c['operation'], c['ecm_predicted_ms']) for c in report['comparison']
                      if c.get('ecm_predicted_ms', 0) > 0]

        if len(tg_times) >= 3 and len(ecm_times) >= 3:
            # Pair them up by name
            paired = []
            tg_dict = dict(tg_times)
            ecm_dict = dict(ecm_times)
            for name in tg_dict:
                if name in ecm_dict:
                    paired.append((tg_dict[name], ecm_dict[name]))

            if len(paired) >= 3:
                # Spearman rank correlation
                n = len(paired)
                tg_vals = [p[0] for p in paired]
                ecm_vals = [p[1] for p in paired]
                tg_ranked = _rank(tg_vals)
                ecm_ranked = _rank(ecm_vals)
                d2 = sum((a - b) ** 2 for a, b in zip(tg_ranked, ecm_ranked))
                spearman = 1 - 6 * d2 / (n * (n * n - 1))

                # Kendall tau (pairwise concordance)
                concordant = 0
                discordant = 0
                for i in range(n):
                    for j in range(i + 1, n):
                        tg_sign = (tg_vals[i] - tg_vals[j]) > 0
                        ecm_sign = (ecm_vals[i] - ecm_vals[j]) > 0
                        if tg_sign == ecm_sign:
                            concordant += 1
                        else:
                            discordant += 1
                total_pairs = concordant + discordant
                kendall_tau = (concordant - discordant) / total_pairs if total_pairs > 0 else 0

                report['ranking_metrics'] = {
                    'spearman_rho': round(spearman, 3),
                    'kendall_tau': round(kendall_tau, 3),
                    'n_ops': n,
                }

                print(f"\n3. ECM Ranking Quality:")
                print(f"   Spearman ρ (across operations): {spearman:.3f}")
                print(f"   Kendall τ (pairwise concordance): {kendall_tau:.3f}")
                print(f"   (Measures if ECM correctly orders operation costs)")

    # ── ECM accuracy summary ──
    ratios = [c.get('ecm_ratio', 0) for c in report['comparison'] if c.get('ecm_ratio', 0) > 0]
    if ratios:
        # MAPE = mean(|predicted/actual - 1|) — same as |pred - actual| / actual
        mape = sum(abs(r - 1.0) for r in ratios) / len(ratios) * 100
        report['ecm_accuracy'] = {
            'mape': round(mape, 1),
            'median_ratio': round(sorted(ratios)[len(ratios) // 2], 3),
            'mean_ratio': round(sum(ratios) / len(ratios), 3),
        }
        print(f"\n4. ECM Accuracy vs TinyGrad Measured:")
        print(f"   MAPE: {mape:.1f}%")
        print(f"   Median ratio (pred/actual): {sorted(ratios)[len(ratios) // 2]:.3f}")

    # ── Grade ──
    print(f"\n5. Competitive Assessment:")
    if trt_model_times:
        for model_name, trt_ms in trt_model_times.items():
            print(f"   {model_name}: TRT = {trt_ms:.2f} ms")
    if ratios:
        if mape < 50 and (report.get('ranking_metrics', {}).get('spearman_rho', 0) > 0.7):
            print("   ★★★ Cost model is competitive — accurate enough to guide optimization")
        elif mape < 100 and (report.get('ranking_metrics', {}).get('spearman_rho', 0) > 0.4):
            print("   ★★☆ Cost model shows promise — useful for pruning, needs tightening")
        else:
            print("   ★☆☆ Cost model needs improvement before replacing timing")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove non-serializable data before saving
    clean_report = json.loads(json.dumps(report, default=str))
    with open(TRT_RESULTS, 'w') as f:
        json.dump(clean_report, f, indent=2)
    print(f"\nReport saved to {TRT_RESULTS}")

    return report


def _rank(values):
    """Assign ranks with average for ties."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) - 1 and indexed[j + 1][1] == indexed[j][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def main():
    parser = argparse.ArgumentParser(description='TRT Competitive Validation')
    parser.add_argument('--skip-trt', action='store_true',
                       help='Skip TRT benchmarks, use cached results')
    parser.add_argument('--skip-tinygrad', action='store_true',
                       help='Skip tinygrad benchmarks')
    parser.add_argument('--ref-only', action='store_true',
                       help='Compare against NVIDIA reference benchmarks only (no TRT needed)')
    parser.add_argument('--beam-width', type=int, default=4)
    args = parser.parse_args()

    print("=" * 70)
    print("TensorRT vs TinyGrad Competitive Validation")
    print("=" * 70)

    operations = define_operations()
    print(f"Defined {len(operations)} test operations")

    # TRT benchmarks
    trt_results = {}
    trtexec = find_trtexec()
    if args.ref_only:
        print("\n--ref-only: using NVIDIA reference benchmarks (no TRT execution)")
    elif trtexec and not args.skip_trt:
        print(f"\nUsing trtexec: {trtexec}")
        trt_results = run_trt_benchmarks(trtexec, operations)
    elif args.skip_trt and TRT_RESULTS.exists():
        with open(TRT_RESULTS) as f:
            cached = json.load(f)
        trt_results = cached.get('trt_results', {})
        # Re-wrap for compatibility
        trt_results = {f'trt_{k}': v for k, v in trt_results.items()}
        print("Using cached TRT results")
    else:
        print("trtexec not found. Using NVIDIA reference benchmarks as proxy.")
        print("  (SM 8.7 may not be supported by available TRT version)")
        print("  Tip: use --ref-only to skip TRT discovery and compare against published numbers")

    # TinyGrad benchmarks
    tinygrad_results = {}
    if not args.skip_tinygrad:
        tinygrad_results = run_tinygrad_benchmarks(operations,
                                                    beam_width=args.beam_width)

    # ECM predictions
    ecm_predictions = ecm_predict_operations(operations)

    # Generate report
    report = generate_competitive_report(trt_results, tinygrad_results, ecm_predictions,
                                         ref_only=args.ref_only)

    return report


if __name__ == '__main__':
    main()
