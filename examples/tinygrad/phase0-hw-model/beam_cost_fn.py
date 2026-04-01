"""
beam_cost_fn.py — Plug the trained cost model into tinygrad beam search
=========================================================================
Replaces _time_program with ECM+residual prediction to skip GPU timing.
This can 10-100x speed up beam search at the cost of prediction accuracy.

Three modes:
  1. PREDICT_ONLY:  use cost model exclusively (fastest, least accurate)
  2. HYBRID:        use cost model for pruning, time only top-k (balanced)
  3. VALIDATE:      time everything but also predict, log correlation

Usage:
    # Inside nix shell: cd examples/tinygrad && nix develop && cd phase0-hw-model
    DEV=NV BEAM=4 BEAM_COST_MODE=hybrid python3 -c "
    from beam_cost_fn import install; install()
    from tinygrad import Tensor
    (Tensor.randn(256,256).half() @ Tensor.randn(256,256).half()).realize()
    "
"""
import sys, os, math, json, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
TINYGRAD_ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad')
if os.path.isdir(TINYGRAD_ROOT):
    sys.path.insert(0, TINYGRAD_ROOT)

from ecm_cost_model import ECMCostModel
from residual_corrector import ResidualCorrector

HERE = Path(__file__).parent
MODEL_PATH = HERE / 'results' / 'residual_model.json'


class BeamCostFunction:
    """Cost function that predicts kernel time without GPU execution."""

    def __init__(self, mode='hybrid'):
        self.ecm = ECMCostModel()
        self.corrector = ResidualCorrector(self.ecm)
        self.mode = mode

        # Load trained model if available
        if MODEL_PATH.exists():
            self.corrector.load(str(MODEL_PATH))
            print(f"[BEAM_COST_FN] Loaded trained model from {MODEL_PATH}")
        else:
            print(f"[BEAM_COST_FN] No trained model found, using raw ECM")

        self._original_time_program = None
        self._stats = {'predicted': 0, 'timed': 0, 'skipped': 0}

    def _extract_kernel_attrs(self, lib) -> tuple[int, int]:
        regs_per_thread = 32
        smem_bytes = 0
        try:
            if hasattr(lib, 'func') and hasattr(lib.func, 'num_regs'):
                regs_per_thread = int(lib.func.num_regs)
            elif hasattr(lib, 'regs'):
                regs_per_thread = int(lib.regs)
            if hasattr(lib, 'func') and hasattr(lib.func, 'shared_mem'):
                smem_bytes = int(lib.func.shared_mem)
            elif hasattr(lib, 'shared'):
                smem_bytes = int(lib.shared)
        except Exception:
            pass
        return regs_per_thread, smem_bytes

    def predict_from_program_spec(self, p, lib, var_vals) -> float:
        """Predict execution time from a ProgramSpec."""
        from tinygrad.uop.ops import sym_infer

        est = p.estimates
        ops = sym_infer(est.ops, var_vals) if hasattr(est.ops, 'ssimplify') else int(est.ops)
        lds = sym_infer(est.lds, var_vals) if hasattr(est.lds, 'ssimplify') else int(est.lds)
        mem = sym_infer(est.mem, var_vals) if hasattr(est.mem, 'ssimplify') else int(est.mem)

        regs_per_thread, smem_bytes = self._extract_kernel_attrs(lib)
        uses_tensor_cores = any('TC' in str(o) for o in (p.applied_opts or []))

        # Build candidate dict
        candidate = {
            'compute_ops': int(ops),
            'memory_bytes': int(mem),
            'load_store_bytes': int(lds),
            'n_uops': len(p.uops) if p.uops else 0,
            'global_size': [sym_infer(s, var_vals) if not isinstance(s, int) else s
                            for s in p.global_size],
            'local_size': ([sym_infer(s, var_vals) if not isinstance(s, int) else s
                            for s in p.local_size] if p.local_size else None),
            'opts': [str(o) for o in (p.applied_opts or [])],
            'regs_per_thread': regs_per_thread,
            'smem_bytes': smem_bytes,
            'uses_tensor_cores': uses_tensor_cores,
        }

        predicted_time = self.corrector.predict(candidate)
        self._stats['predicted'] += 1
        return predicted_time

    def make_time_program_predict_only(self):
        """Create a _time_program replacement that uses prediction only."""

        def _predicted_time_program(p, lib, var_vals, rawbufs, **kwargs):
            predicted = self.predict_from_program_spec(p, lib, var_vals)
            cnt = kwargs.get('cnt', 3)
            return [predicted] * cnt

        return _predicted_time_program

    def make_time_program_hybrid(self, top_k=8):
        """Create a _time_program replacement that predicts first, then
        actually times only the top-k candidates per beam iteration.

        Uses a rolling window: within each batch of beam_width candidates,
        always time the first top_k and predict the rest."""

        _self = self
        _original = self._original_time_program
        batch_size = max(int(os.getenv('BEAM', '1')), 1)
        timed_per_batch = min(top_k, batch_size)
        state = {'position': 0}

        def _hybrid_time_program(p, lib, var_vals, rawbufs, **kwargs):
            predicted = _self.predict_from_program_spec(p, lib, var_vals)

            idx_in_batch = state['position'] % batch_size
            state['position'] += 1

            if idx_in_batch < timed_per_batch:
                _self._stats['timed'] += 1
                actual = _original(p, lib, var_vals, rawbufs, **kwargs)
                return actual

            _self._stats['skipped'] += 1
            cnt = kwargs.get('cnt', 3)
            return [predicted] * cnt

        return _hybrid_time_program

    def make_time_program_validate(self):
        """Create a _time_program replacement that times everything AND predicts,
        logging correlation data."""

        _self = self
        _original = self._original_time_program
        _pairs = []

        def _validate_time_program(p, lib, var_vals, rawbufs, **kwargs):
            predicted = _self.predict_from_program_spec(p, lib, var_vals)
            tms = _original(p, lib, var_vals, rawbufs, **kwargs)
            actual = min(tms)

            _self._stats['timed'] += 1
            _pairs.append({
                'predicted_s': predicted,
                'actual_s': actual,
                'ratio': predicted / actual if actual > 0 else float('inf'),
            })

            return tms

        _validate_time_program._pairs = _pairs
        return _validate_time_program

    def print_stats(self):
        print(f"\n[BEAM_COST_FN] Stats:")
        print(f"  Predicted: {self._stats['predicted']}")
        print(f"  Timed:     {self._stats['timed']}")
        print(f"  Skipped:   {self._stats['skipped']}")


def install(mode=None):
    """Install cost function into tinygrad beam search.

    mode: 'predict' | 'hybrid' | 'validate' (default from BEAM_COST_MODE env)
    """
    if mode is None:
        mode = os.getenv('BEAM_COST_MODE', 'validate')

    import tinygrad.codegen.opt.search as sm

    cost_fn = BeamCostFunction(mode=mode)
    cost_fn._original_time_program = sm._time_program

    if mode == 'predict':
        sm._time_program = cost_fn.make_time_program_predict_only()
        print(f"[BEAM_COST_FN] Installed predict-only mode (no GPU timing)")
    elif mode == 'hybrid':
        top_k = int(os.getenv('BEAM_COST_TOP_K', '8'))
        sm._time_program = cost_fn.make_time_program_hybrid(top_k=top_k)
        print(f"[BEAM_COST_FN] Installed hybrid mode (top-{top_k} timed)")
    elif mode == 'validate':
        sm._time_program = cost_fn.make_time_program_validate()
        print(f"[BEAM_COST_FN] Installed validate mode (timing + prediction)")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    import atexit
    atexit.register(cost_fn.print_stats)

    return cost_fn


# ── Self-test ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import os
    # BEAM must be set as env var, Context alone doesn't work for initial schedule
    if not os.getenv('BEAM'):
        os.environ['BEAM'] = '2'
    if not os.getenv('DEV'):
        os.environ['DEV'] = 'NV'
    if not os.getenv('IGNORE_BEAM_CACHE'):
        os.environ['IGNORE_BEAM_CACHE'] = '1'

    print("=" * 60)
    print("Beam Cost Function — Self Test")
    print("=" * 60)

    cost_fn = install(mode='validate')

    from tinygrad import Tensor, Device
    from tinygrad.helpers import Context

    print(f"\nDevice: {Device.DEFAULT}")

    a = Tensor.randn(128, 128).half()
    b = Tensor.randn(128, 128).half()
    c = (a @ b).realize()

    cost_fn.print_stats()
