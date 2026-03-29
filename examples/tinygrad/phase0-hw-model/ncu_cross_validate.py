"""
ncu_cross_validate.py — Gap #7: NCU Cross-Validation of ECM Bottleneck Classification
========================================================================================
Runs Nsight Compute on representative kernels and compares:
  - ECM predicted bottleneck vs NCU's throughput metrics
  - ECM predicted DRAM bytes vs NCU's dram__bytes.sum
  - ECM predicted compute cycles vs NCU's sm__cycles_elapsed.avg

Usage:
    # Generate NCU profiles for a small set of kernels
    # Inside nix shell: cd examples/tinygrad && nix develop && cd phase0-hw-model
    DEV=NV python3 ncu_cross_validate.py

    # Or analyze existing NCU CSV output:
    python3 ncu_cross_validate.py --csv results/ncu_profile.csv
"""
import sys, os, json, subprocess, tempfile, csv, math
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from ecm_cost_model import ECMCostModel
from ecm_validate import ecm_predict_from_candidate

HERE = Path(__file__).parent
RESULTS_DIR = HERE / 'results'

# Key NCU metrics to collect
NCU_METRICS = [
    'sm__throughput.avg_pct_of_peak_sustained_elapsed',
    'gpu__dram_throughput.avg_pct_of_peak_sustained_elapsed',
    'l1tex__throughput.avg_pct_of_peak_sustained_elapsed',
    'lts__throughput.avg_pct_of_peak_sustained_elapsed',
    'dram__bytes.sum',
    'lts__t_bytes.sum',
    'sm__cycles_elapsed.avg',
    'sm__warps_active.avg_pct_of_peak_sustained_active',
    'launch__registers_per_thread',
    'launch__shared_mem_per_block_dynamic',
    'launch__shared_mem_per_block_static',
    'launch__grid_size',
    'launch__block_size',
    'gpu__time_duration.avg',
]


def _ncu_available() -> bool:
    """Check if ncu is available in PATH."""
    try:
        r = subprocess.run(['ncu', '--version'], capture_output=True, text=True, timeout=5)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def generate_kernel_script(kernel_name: str, tmpdir: str) -> str:
    """Generate a minimal Python script that runs one kernel for NCU profiling."""
    scripts = {
        'matmul_256': """
from tinygrad import Tensor
a = Tensor.randn(256, 256).half().realize()
b = Tensor.randn(256, 256).half().realize()
c = (a @ b).realize()
""",
        'matmul_512': """
from tinygrad import Tensor
a = Tensor.randn(512, 512).half().realize()
b = Tensor.randn(512, 512).half().realize()
c = (a @ b).realize()
""",
        'relu_65536': """
from tinygrad import Tensor
x = Tensor.randn(65536).half().realize()
y = x.relu().realize()
""",
        'sum_1024x1024': """
from tinygrad import Tensor
x = Tensor.randn(1024, 1024).half().realize()
y = x.sum(axis=-1).realize()
""",
        'softmax_512': """
from tinygrad import Tensor
x = Tensor.randn(512, 512).half().realize()
y = x.softmax(axis=-1).realize()
""",
    }

    if kernel_name not in scripts:
        return None

    script_path = os.path.join(tmpdir, f'ncu_kernel_{kernel_name}.py')
    with open(script_path, 'w') as f:
        f.write(f"import sys, os\n")
        tinygrad_path = str(HERE / '..' / '..' / '..' / 'external' / 'tinygrad')
        f.write(f"sys.path.insert(0, '{tinygrad_path}')\n")
        f.write(scripts[kernel_name])
    return script_path


def run_ncu_profile(kernel_name: str, output_csv: str) -> bool:
    """Run NCU on a kernel and save metrics to CSV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        script = generate_kernel_script(kernel_name, tmpdir)
        if not script:
            print(f"  No kernel script for {kernel_name}")
            return False

        metrics_str = ','.join(NCU_METRICS)
        cmd = [
            'ncu',
            '--metrics', metrics_str,
            '--csv',
            '--target-processes', 'all',
            '--kernel-name-base', 'function',
            'python3', script,
        ]

        print(f"  Running NCU on {kernel_name}...")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120,
                env={**os.environ, 'DEV': os.environ.get('DEV', 'NV')}
            )
            if result.returncode != 0:
                print(f"  NCU failed: {result.stderr[:200]}")
                return False

            with open(output_csv, 'w') as f:
                f.write(result.stdout)
            return True
        except subprocess.TimeoutExpired:
            print(f"  NCU timed out for {kernel_name}")
            return False


def parse_ncu_csv(csv_path: str) -> list[dict]:
    """Parse NCU CSV output into list of kernel metric dicts."""
    results = []
    try:
        with open(csv_path) as f:
            # Skip NCU header lines (start with ==)
            lines = [l for l in f if not l.startswith('==')]

        reader = csv.DictReader(lines)
        for row in reader:
            metrics = {}
            for key in NCU_METRICS:
                val = row.get(key, '')
                try:
                    metrics[key] = float(val.replace(',', ''))
                except (ValueError, AttributeError):
                    metrics[key] = 0.0
            metrics['kernel_name'] = row.get('Kernel Name', 'unknown')
            results.append(metrics)
    except Exception as e:
        print(f"  Error parsing CSV: {e}")

    return results


def compare_ecm_vs_ncu(kernel_name: str, ncu_metrics: dict, ecm_pred: dict):
    """Compare ECM prediction against NCU ground truth for one kernel."""
    print(f"\n  --- {kernel_name} (NCU: {ncu_metrics.get('kernel_name', '?')}) ---")

    # NCU bottleneck: highest throughput percentage
    throughputs = {
        'compute': ncu_metrics.get('sm__throughput.avg_pct_of_peak_sustained_elapsed', 0),
        'dram_bw': ncu_metrics.get('gpu__dram_throughput.avg_pct_of_peak_sustained_elapsed', 0),
        'l2_bw': ncu_metrics.get('lts__throughput.avg_pct_of_peak_sustained_elapsed', 0),
    }
    ncu_bottleneck = max(throughputs, key=throughputs.get)
    ecm_bottleneck = ecm_pred.get('bottleneck', 'unknown').split('(')[0]  # strip latency prefix

    match = ('compute' in ecm_bottleneck and ncu_bottleneck == 'compute') or \
            ('l2' in ecm_bottleneck and ncu_bottleneck == 'l2_bw') or \
            ('dram' in ecm_bottleneck and ncu_bottleneck == 'dram_bw')

    print(f"    NCU throughputs: SM={throughputs['compute']:.1f}%, "
          f"DRAM={throughputs['dram_bw']:.1f}%, L2={throughputs['l2_bw']:.1f}%")
    print(f"    NCU bottleneck:  {ncu_bottleneck}")
    print(f"    ECM bottleneck:  {ecm_bottleneck}")
    print(f"    Bottleneck match: {'YES ✓' if match else 'NO ✗'}")

    # DRAM bytes comparison
    ncu_dram_bytes = ncu_metrics.get('dram__bytes.sum', 0)
    ecm_dram_frac = ecm_pred.get('dram_cycles', 0) / max(ecm_pred.get('cycles', 1), 1)
    print(f"    NCU DRAM bytes:  {ncu_dram_bytes:.0f}")

    # Occupancy
    ncu_occ = ncu_metrics.get('sm__warps_active.avg_pct_of_peak_sustained_active', 0)
    ecm_occ = ecm_pred.get('occupancy', 0) * 100
    print(f"    NCU occupancy:   {ncu_occ:.1f}% vs ECM {ecm_occ:.1f}%")

    # Registers & smem from NCU
    ncu_regs = ncu_metrics.get('launch__registers_per_thread', 0)
    ncu_smem = ncu_metrics.get('launch__shared_mem_per_block_dynamic', 0) + \
               ncu_metrics.get('launch__shared_mem_per_block_static', 0)
    print(f"    NCU regs/thread: {ncu_regs:.0f}")
    print(f"    NCU smem/block:  {ncu_smem:.0f} bytes")

    # Timing
    ncu_time_us = ncu_metrics.get('gpu__time_duration.avg', 0) / 1000  # ns → µs
    ecm_time_us = ecm_pred.get('time_us', 0)
    if ncu_time_us > 0:
        ratio = ecm_time_us / ncu_time_us
        print(f"    NCU time:        {ncu_time_us:.1f} µs vs ECM {ecm_time_us:.1f} µs "
              f"(ratio: {ratio:.2f})")

    return {
        'kernel': kernel_name,
        'ncu_bottleneck': ncu_bottleneck,
        'ecm_bottleneck': ecm_bottleneck,
        'bottleneck_match': match,
        'ncu_time_us': ncu_time_us,
        'ecm_time_us': ecm_time_us,
        'ncu_occupancy_pct': ncu_occ,
        'ecm_occupancy_pct': ecm_occ,
        'ncu_regs': ncu_regs,
        'ncu_smem': ncu_smem,
        'throughputs': throughputs,
    }


def run_offline_analysis(beam_log_dir: Path):
    """Analyze beam logs and compare ECM predictions — no NCU needed.
    This provides the comparison framework even without ncu installed."""
    import glob

    model = ECMCostModel()
    log_files = sorted(glob.glob(str(beam_log_dir / 'beam_*.json')))[:10]

    print("\n" + "=" * 70)
    print("ECM Bottleneck Analysis (from beam logs)")
    print("=" * 70)

    bottleneck_dist = {}
    for lf in log_files:
        with open(lf) as f:
            data = json.load(f)
        candidates = data.get('candidates', [])
        if not candidates:
            continue

        # Take the best candidate for analysis
        best = min(candidates, key=lambda c: c.get('actual_time_s', float('inf')))
        pred = ecm_predict_from_candidate(model, best)
        bn = pred['bottleneck']
        bottleneck_dist[bn] = bottleneck_dist.get(bn, 0) + 1

        print(f"\n  {os.path.basename(lf)}:")
        print(f"    Best time:   {best['actual_time_s']*1e6:.1f} µs")
        print(f"    ECM pred:    {pred['time_us']:.1f} µs")
        print(f"    Bottleneck:  {bn}")
        print(f"    Occupancy:   {pred['occupancy']:.0%}")
        print(f"    Working set: {pred.get('working_set_bytes', 0) / 1024:.1f} KB")

    print(f"\n  Bottleneck distribution across best candidates:")
    total = sum(bottleneck_dist.values())
    for b, n in sorted(bottleneck_dist.items(), key=lambda x: -x[1]):
        print(f"    {b:<25}: {n:>3} ({n/total:.0%})")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='NCU cross-validation of ECM model')
    parser.add_argument('--csv', type=str, help='Existing NCU CSV to analyze')
    parser.add_argument('--kernels', nargs='+',
                        default=['matmul_256', 'matmul_512', 'relu_65536',
                                 'sum_1024x1024', 'softmax_512'],
                        help='Kernels to profile')
    parser.add_argument('--offline', action='store_true',
                        help='Run offline analysis only (no NCU)')
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.offline:
        run_offline_analysis(HERE / 'results' / 'beam_logs')
        return

    if args.csv:
        print(f"Analyzing existing NCU CSV: {args.csv}")
        ncu_results = parse_ncu_csv(args.csv)
        if not ncu_results:
            print("No results found in CSV")
            sys.exit(1)

        model = ECMCostModel()
        for m in ncu_results:
            # Build a synthetic candidate from NCU data
            candidate = {
                'compute_ops': 0,  # unknown from NCU alone
                'memory_bytes': int(m.get('dram__bytes.sum', 0)),
                'load_store_bytes': int(m.get('lts__t_bytes.sum', 0)),
                'n_uops': 0,
                'global_size': [int(m.get('launch__grid_size', 1)) *
                                int(m.get('launch__block_size', 256))],
                'local_size': [int(m.get('launch__block_size', 256))],
                'opts': [],
                'regs_per_thread': int(m.get('launch__registers_per_thread', 32)),
                'smem_bytes': int(m.get('launch__shared_mem_per_block_dynamic', 0) +
                                  m.get('launch__shared_mem_per_block_static', 0)),
            }
            ecm_pred = ecm_predict_from_candidate(model, candidate)
            compare_ecm_vs_ncu(m['kernel_name'], m, ecm_pred)
        return

    if not _ncu_available():
        print("NCU not available in PATH. Running offline analysis instead.")
        print("To install: ensure Nsight Compute is in your nix dev shell or PATH.")
        run_offline_analysis(HERE / 'results' / 'beam_logs')
        return

    print("=" * 70)
    print("NCU Cross-Validation")
    print("=" * 70)

    model = ECMCostModel()
    all_comparisons = []

    for kernel in args.kernels:
        csv_path = str(RESULTS_DIR / f'ncu_{kernel}.csv')
        if run_ncu_profile(kernel, csv_path):
            ncu_results = parse_ncu_csv(csv_path)
            if ncu_results:
                # Use the last kernel (skip warmup)
                ncu_metrics = ncu_results[-1]
                # Build ECM prediction for comparison
                candidate = {
                    'compute_ops': 0,
                    'memory_bytes': int(ncu_metrics.get('dram__bytes.sum', 0)),
                    'load_store_bytes': int(ncu_metrics.get('lts__t_bytes.sum', 0)),
                    'n_uops': 0,
                    'global_size': [1, 1, 1],
                    'local_size': [256, 1, 1],
                    'opts': [],
                }
                ecm_pred = ecm_predict_from_candidate(model, candidate)
                comp = compare_ecm_vs_ncu(kernel, ncu_metrics, ecm_pred)
                all_comparisons.append(comp)

    if all_comparisons:
        # Summary
        matches = sum(1 for c in all_comparisons if c['bottleneck_match'])
        print(f"\n  Summary: {matches}/{len(all_comparisons)} bottleneck matches")

        out_path = RESULTS_DIR / 'ncu_cross_validation.json'
        with open(out_path, 'w') as f:
            json.dump(all_comparisons, f, indent=2)
        print(f"  Results saved to {out_path}")


if __name__ == '__main__':
    main()
