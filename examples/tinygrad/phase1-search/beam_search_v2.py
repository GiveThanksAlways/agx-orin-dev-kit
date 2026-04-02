"""
beam_search_v2.py — Phase 1 Enhanced Beam Search Integration
==============================================================
Hooks the abstract interval model and pairwise ranker into tinygrad's
batch-level beam search.

The key integration detail is that Phase 1 ranking needs to see the whole
candidate set for a beam iteration. Patching `_time_program` is too late and
too narrow, so this module patches `beam_search` itself.
"""
import functools, math, multiprocessing, os, sys, time
from pathlib import Path

HERE = Path(__file__).parent
PHASE0 = HERE.parent / 'phase0-hw-model'
TINYGRAD_ROOT = HERE.parent.parent.parent / 'external' / 'tinygrad'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE0))
if TINYGRAD_ROOT.is_dir():
    sys.path.insert(0, str(TINYGRAD_ROOT))

from tinygrad.uop.ops import AxisType
from ecm_cost_model import ECMCostModel
from ecm_cost_model import DEFAULT_REGS_PER_THREAD, extract_kernel_resources
from abstract_cost import AbstractCostModel, CostInterval
from pairwise_ranker import PairwiseRanker, classify_candidate_family

MODEL_PATH = HERE / 'pairwise_model.json'
GBDT_MODEL_PATH = HERE / 'gbdt_model.json'


class EnhancedBeamCost:
    """Batch-aware Phase 1 beam-search wrapper."""

    def __init__(self, top_k: int = 8, mode: str = 'enhanced'):
        self.ecm = ECMCostModel()
        self.abstract = AbstractCostModel(self.ecm.hw)
        self.ranker = None  # will be set below
        self.ranker_type = 'none'
        self.mode = mode
        self.top_k = max(int(top_k), 1)
        self.enable_abstract_prune = bool(int(os.getenv('BEAM_V2_ENABLE_ABSTRACT_PRUNE', '1')))
        self.enable_precompile_filter = bool(int(os.getenv('BEAM_V2_ENABLE_PRECOMPILE_FILTER', '1')))
        self.score_margin = float(os.getenv('BEAM_V2_SCORE_MARGIN', '0.0'))
        self.max_timed = max(self.top_k, int(os.getenv('BEAM_V2_MAX_TIMED', str(max(self.top_k * 2, self.top_k + 4)))))
        self.interval_guard = float(os.getenv('BEAM_V2_INTERVAL_GUARD', '1.0'))
        self.precompile_score_margin = float(os.getenv('BEAM_V2_PRECOMPILE_SCORE_MARGIN', '0.25'))
        self.max_compiled = max(
            self.max_timed,
            int(os.getenv('BEAM_V2_MAX_COMPILED', str(self.max_timed + 4))),
        )
        # max_prepared controls how many candidates get the expensive get_program call.
        # On NV backend, get_program already includes compilation, so max_prepared
        # and max_compiled are effectively the same gate.
        # Offline beam-pruning shows K=20 is 1.001x median regret with the GBDT
        # ranker, so max_prepared slightly above max_timed is safe.
        self.max_prepared = max(
            self.max_compiled,
            int(os.getenv('BEAM_V2_MAX_PREPARED', str(self.max_compiled))),
        )
        # If the candidate set already fits inside the compiled shortlist, use
        # full timing/pruning bypass. Approximating tiny pools or near-tiny
        # pools saves little but can perturb the beam trajectory a lot.
        self.full_enumeration_below = max(
            1,
            int(os.getenv('BEAM_V2_FULL_ENUMERATION_BELOW', str(self.max_compiled))),
        )

        # Try GBDT ranker first (higher accuracy), fall back to linear
        if GBDT_MODEL_PATH.exists():
            from gbdt_ranker import GBDTRanker
            self.ranker = GBDTRanker()
            self.ranker.load(str(GBDT_MODEL_PATH))
            self.ranker_type = 'gbdt'
            print(f"[BEAM_V2] Loaded GBDT ranker from {GBDT_MODEL_PATH}")
        elif MODEL_PATH.exists():
            self.ranker = PairwiseRanker()
            self.ranker.load(str(MODEL_PATH))
            self.ranker_type = 'linear'
            print(f"[BEAM_V2] Loaded linear pairwise ranker from {MODEL_PATH}")
        else:
            print("[BEAM_V2] No ranker model — will time all candidates")

        self._original_time_program = None
        self._original_beam_search = None
        self._stats = {
            'iterations': 0,
            'prepare_skipped': 0,
            'programs_built': 0,
            'compiled': 0,
            'total': 0,
            'pruned': 0,
            'compile_skipped': 0,
            'predicted': 0,
            'timed': 0,
            'full_enum_iters': 0,
            'build_time_s': 0.0,
            'compile_time_s': 0.0,
            'rank_time_s': 0.0,
            'timing_time_s': 0.0,
        }
        self._records = []
        self._kernel_records = []  # list of per-kernel record lists
        self._current_kernel_records = []  # records for the current beam_search call
        self._kernel_count = 0
        self._var_vals = {}
        self._best_timed_s = math.inf
        self._best_timed_opts = None
        self._last_best_opts = None
        self._last_best_estimate_s = None
        # Per-kernel best tracking for regret calculation
        self._per_kernel_best = []  # list of (best_actual_s, best_opts) per kernel
        self._per_kernel_returned = []  # list of (returned_opts, estimate_s) per kernel

    def _shape_bound(self, value) -> int:
        if isinstance(value, int):
            return max(value, 1)
        vmax = getattr(value, 'vmax', None)
        if vmax is not None:
            return max(int(vmax) + 1, 1)
        try:
            return max(int(value), 1)
        except (TypeError, ValueError):
            return 1

    def _scheduler_priority(self, scheduler) -> tuple[float, int]:
        opts = list(scheduler.applied_opts)
        axis_types = list(scheduler.axis_types)
        full_shape = [self._shape_bound(dim) for dim in scheduler.full_shape]

        local_volume, upcast_volume, reduce_volume = 1, 1, 1
        for dim, axis_type in zip(full_shape, axis_types):
            if axis_type in {AxisType.LOCAL, AxisType.WARP, AxisType.THREAD}:
                local_volume *= dim
            elif axis_type in {AxisType.UPCAST, AxisType.UNROLL}:
                upcast_volume *= dim
            elif axis_type is AxisType.GROUP_REDUCE:
                reduce_volume *= dim

        has_tc = any('TC' in str(opt) for opt in opts)
        local_log = math.log2(max(local_volume, 1))
        upcast_log = math.log2(max(upcast_volume, 1))
        reduce_log = math.log2(max(reduce_volume, 1))
        warp_fill = min(local_volume, self.ecm.hw.warp_size) / max(self.ecm.hw.warp_size, 1)

        score = 0.0
        score -= 4.0 if has_tc else 0.0
        score -= min(len(opts), 5) * 0.35
        score += abs(local_log - 5.0) * 0.45
        score += abs(warp_fill - 1.0) * 0.9
        score += max(upcast_log - 4.0, 0.0) * 0.6
        score += max(reduce_log - 5.0, 0.0) * 0.3
        if local_volume > 1024:
            score += 2.5
        if upcast_volume > 16:
            score += 1.5
        return score, len(opts)

    def _select_schedulers_to_prepare(self, schedulers: list) -> tuple[list, list]:
        if self.mode in {'validate', 'abstract_only'}:
            return schedulers, []
        if not self.enable_precompile_filter or self.ranker is None or not self.ranker.trained:
            return schedulers, []
        if len(schedulers) <= self.max_prepared:
            return schedulers, []

        grouped = {}
        for scheduler in schedulers:
            group = scheduler.applied_opts[-1].op.name if scheduler.applied_opts else 'ROOT'
            grouped.setdefault(group, []).append(scheduler)

        quota = max(2, self.max_prepared // max(len(grouped), 1))
        selected = []
        selected_ids = set()

        for group_schedulers in grouped.values():
            ranked = sorted(group_schedulers, key=self._scheduler_priority)
            for scheduler in ranked[:quota]:
                sid = id(scheduler)
                if sid not in selected_ids:
                    selected.append(scheduler)
                    selected_ids.add(sid)

        if len(selected) < self.max_prepared:
            remaining = [scheduler for scheduler in schedulers if id(scheduler) not in selected_ids]
            remaining.sort(key=self._scheduler_priority)
            for scheduler in remaining[:max(self.max_prepared - len(selected), 0)]:
                selected.append(scheduler)
                selected_ids.add(id(scheduler))

        selected = sorted(selected, key=self._scheduler_priority)[:self.max_prepared]
        selected_ids = {id(scheduler) for scheduler in selected}
        skipped = [scheduler for scheduler in schedulers if id(scheduler) not in selected_ids]
        return selected, skipped

    def _extract_candidate(self, p, var_vals, lib=None) -> dict:
        from tinygrad.uop.ops import sym_infer

        est = p.estimates
        ops = sym_infer(est.ops, var_vals) if hasattr(est.ops, 'ssimplify') else int(est.ops)
        lds = sym_infer(est.lds, var_vals) if hasattr(est.lds, 'ssimplify') else int(est.lds)
        mem = sym_infer(est.mem, var_vals) if hasattr(est.mem, 'ssimplify') else int(est.mem)

        if lib is not None:
            regs_per_thread, smem_bytes = extract_kernel_resources(
                lib, default_regs_per_thread=DEFAULT_REGS_PER_THREAD)
        else:
            regs_per_thread, smem_bytes = DEFAULT_REGS_PER_THREAD, 0

        uses_tc = any('TC' in str(opt) for opt in (p.applied_opts or []))

        return {
            'compute_ops': int(ops),
            'memory_bytes': int(mem),
            'load_store_bytes': int(lds),
            'n_uops': len(p.uops) if p.uops else 0,
            'global_size': [sym_infer(sz, var_vals) if not isinstance(sz, int) else sz for sz in p.global_size],
            'local_size': ([sym_infer(sz, var_vals) if not isinstance(sz, int) else sz for sz in p.local_size] if p.local_size else None),
            'opts': [str(opt) for opt in (p.applied_opts or [])],
            'regs_per_thread': regs_per_thread,
            'smem_bytes': smem_bytes,
            'uses_tensor_cores': uses_tc,
        }

    def _build_entry(self, scheduler, p, lib, compile_et, var_vals, build_et: float = 0.0) -> dict:
        candidate = self._extract_candidate(p, var_vals, lib=lib)
        family = classify_candidate_family(candidate)
        interval = self.abstract.bound(candidate)

        return {
            'scheduler': scheduler,
            'program': p,
            'lib': lib,
            'build_et': build_et,
            'compile_et': compile_et,
            'candidate': candidate,
            'family': family,
            'interval': interval,
            'interval_lo': interval.lo,
            'interval_hi': interval.hi,
            'interval_mid': (interval.lo + interval.hi) / 2.0,
            'rank_score': float('inf'),
        }

    def _prepare_entry(self, scheduler, p, var_vals, build_et: float) -> dict:
        return self._build_entry(scheduler, p, None, 0.0, var_vals, build_et=build_et)

    def _rank_entries(self, entries: list[dict]) -> list[dict]:
        st = time.perf_counter()
        if self.ranker is not None and self.ranker.trained and entries:
            candidates = [entry['candidate'] for entry in entries]
            families = [entry['family'] for entry in entries]
            if hasattr(self.ranker, 'score_many'):
                scores = self.ranker.score_many(candidates, self.ecm, families=families)
            else:
                scores = [self.ranker.score(candidate, self.ecm, family)
                          for candidate, family in zip(candidates, families)]
            for entry, score in zip(entries, scores):
                entry['rank_score'] = float(score)

        self._stats['rank_time_s'] += time.perf_counter() - st
        if self.ranker is not None and self.ranker.trained:
            return sorted(entries, key=lambda entry: (entry['rank_score'], entry['interval_mid']))
        return sorted(entries, key=lambda entry: entry['interval_mid'])

    def _maybe_prune(self, entries: list[dict]) -> tuple[list[dict], list[dict]]:
        if self.mode == 'validate' or not self.enable_abstract_prune or len(entries) <= 1:
            return entries, []
        if len(entries) <= self.full_enumeration_below:
            return entries, []

        best_hi = min(entry['interval_hi'] for entry in entries)
        kept, pruned = [], []
        for entry in entries:
            if entry['interval_lo'] > best_hi:
                pruned.append(entry)
            else:
                kept.append(entry)
        return kept, pruned

    def _timing_budget(self, ranked_entries: list[dict]) -> int:
        if self.mode in {'validate', 'abstract_only'}:
            return len(ranked_entries)
        if self.ranker is None or not self.ranker.trained:
            return len(ranked_entries)
        if len(ranked_entries) <= self.full_enumeration_below:
            self._stats['full_enum_iters'] += 1
            return len(ranked_entries)
        return min(self.top_k, len(ranked_entries))

    def _compile_budget(self, ranked_entries: list[dict]) -> int:
        if self.mode in {'validate', 'abstract_only'}:
            return len(ranked_entries)
        if not self.enable_precompile_filter or self.ranker is None or not self.ranker.trained:
            return len(ranked_entries)
        return min(self.max_compiled, len(ranked_entries))

    def _select_entries_to_compile(self, ranked_entries: list[dict], compile_budget: int) -> tuple[list[dict], list[dict]]:
        if compile_budget >= len(ranked_entries):
            return ranked_entries, []

        selected = list(ranked_entries[:compile_budget])
        if selected and self.precompile_score_margin > 0.0:
            kth_score = selected[-1]['rank_score']
            shortlist_hi = min(entry['interval_hi'] for entry in selected)
            for entry in ranked_entries[compile_budget:]:
                within_score = entry['rank_score'] <= kth_score + self.precompile_score_margin
                interval_competitive = entry['interval_lo'] <= shortlist_hi * self.interval_guard
                if within_score or interval_competitive:
                    if len(selected) >= self.max_compiled:
                        break
                    selected.append(entry)

        selected_ids = {id(entry) for entry in selected}
        skipped = [entry for entry in ranked_entries if id(entry) not in selected_ids]
        return selected, skipped

    def _select_entries_to_time(self, ranked_entries: list[dict], timing_budget: int) -> tuple[list[dict], list[dict]]:
        if timing_budget >= len(ranked_entries):
            return ranked_entries, []

        selected = list(ranked_entries[:timing_budget])
        if selected and self.interval_guard >= 1.0 and self.max_timed > len(selected):
            shortlist_hi = min(entry['interval_hi'] for entry in selected)
            competitive = [entry for entry in ranked_entries[timing_budget:]
                           if entry['interval_lo'] <= shortlist_hi * self.interval_guard]
            extra_room = max(self.max_timed - len(selected), 0)
            if extra_room > 0 and competitive:
                selected.extend(competitive[:extra_room])
                selected_ids = {id(entry) for entry in selected}
                skipped = [entry for entry in ranked_entries if id(entry) not in selected_ids]
                return sorted(selected, key=lambda entry: (entry['rank_score'], entry['interval_mid'])), skipped

        return ranked_entries[:timing_budget], ranked_entries[timing_budget:]

    def _time_entry(self, entry: dict, rawbufs, *, early_stop, allow_test_size, clear_l2, dev_timeout) -> float:
        st = time.perf_counter()
        tms = self._original_time_program(
            entry['program'], entry['lib'], self._var_vals, rawbufs,
            early_stop=early_stop,
            allow_test_size=allow_test_size,
            clear_l2=clear_l2,
            dev_timeout=dev_timeout,
        )
        self._stats['timed'] += 1
        actual = min(tms)
        self._stats['timing_time_s'] += time.perf_counter() - st
        if actual < self._best_timed_s:
            self._best_timed_s = actual
            self._best_timed_opts = tuple(str(opt) for opt in entry['scheduler'].applied_opts)
        return actual

    def _record_validate(self, entry: dict, actual_s: float):
        record = {
            'actual_s': actual_s,
            'interval_lo': entry['interval_lo'],
            'interval_hi': entry['interval_hi'],
            'interval_mid': entry['interval_mid'],
            'rank_score': entry['rank_score'],
            'family': entry['family'],
            'build_et': entry.get('build_et', 0.0),
            'compile_et': entry.get('compile_et', 0.0),
            'candidate': entry.get('candidate', {}),
            'opts': [str(opt) for opt in entry['scheduler'].applied_opts],
            'within_interval': entry['interval_lo'] <= actual_s <= entry['interval_hi'],
            'kernel_id': self._kernel_count,
        }
        self._records.append(record)
        self._current_kernel_records.append(record)

    def make_beam_search(self, sm):
        """Create a batch-aware replacement for tinygrad's `beam_search`."""
        _self = self

        def _enhanced_beam_search(s, rawbufs, amt, allow_test_size=True, disable_cache=sm.IGNORE_BEAM_CACHE.value):
            key = {
                'ast': s.ast.key,
                'amt': amt,
                'allow_test_size': allow_test_size,
                'device': s.ren.device,
                'suffix': s.ren.suffix,
            }
            use_cache = (not disable_cache) and sm.CACHELEVEL >= 1 and _self.mode == 'validate'
            if use_cache and (val := sm.diskcache_get('beam_search', key)) is not None:
                ret = s.copy()
                for opt in val[len(s.applied_opts):]:
                    ret.apply_opt(opt)
                return ret

            beam = [(s, float('inf'))]
            seen_libs = set()

            default_parallel = multiprocessing.cpu_count() if s.ren.device in {'CUDA', 'AMD', 'NV', 'METAL', 'HIP'} else 0
            if sm.beam_pool is None and (workers := sm.getenv('PARALLEL', default_parallel)):
                sm.beam_pool = multiprocessing.get_context('spawn').Pool(
                    workers, sm._init_worker, (), sm.getenv('BEAM_MAX_TASKS_PER_CHILD', 16),
                )

                import atexit

                @atexit.register
                def close_pool():
                    if sm.beam_pool is not None:
                        sm.beam_pool.close()

            min_progress = sm.getenv('BEAM_MIN_PROGRESS', 0.01) / 1e6
            if sm.BEAM_DEBUG:
                print('BEAM_SEARCH_V2:')
                print(sm.pyrender(s.ast.replace(arg=None)))
            if sm.DEBUG >= 2:
                print(f"   0.00s:                from   1 ->   1 actions {s.colored_shape()}")

            try:
                rawbufs = sm._ensure_buffer_alloc(rawbufs)
                _self._var_vals = {k.expr: int(k.vmax + k.vmin) // 2 for k in s.ast.variables()}
                _self._iteration_records = []  # track per-iteration records for Spearman
                _self._current_kernel_records = []  # fresh per-kernel record list
                _self._kernel_count += 1
                kernel_best_s = math.inf
                kernel_best_opts = None
                exiting, st = False, time.perf_counter()
                dev = sm.Device[s.ren.device]

                while not exiting:
                    _self._stats['iterations'] += 1
                    candidates = sm.flatten([sm.get_kernel_actions(si, include_0=False).values() for si, _ in beam])
                    candidate_pool, skipped_prepare = _self._select_schedulers_to_prepare(candidates)
                    _self._stats['prepare_skipped'] += len(skipped_prepare)
                    prepared_entries = []
                    compiled_entries = []
                    timed = []
                    least_compute_ops = math.inf
                    seen_programs = set()
                    uops_max = sm.getenv('BEAM_UOPS_MAX', 3000)

                    # In enhanced mode, sort candidates by scheduler priority
                    # so the most promising ones get built first, enabling
                    # early-stopping once we have enough quality candidates.
                    is_enhanced = _self.mode not in {'validate', 'abstract_only'}
                    if is_enhanced and len(candidate_pool) > _self.max_compiled:
                        candidate_pool = sorted(candidate_pool, key=_self._scheduler_priority)

                    for i, scheduler in enumerate(candidate_pool):
                        # Early stopping: once we've successfully built enough
                        # programs, skip the remaining low-priority candidates.
                        if is_enhanced and len(prepared_entries) >= _self.max_prepared:
                            _self._stats['prepare_skipped'] += len(candidate_pool) - i
                            break

                        build_st = time.perf_counter()
                        try:
                            p = sm.get_program(scheduler.copy().get_optimized_ast(name_override='test'), scheduler.ren)
                        except RuntimeError:
                            continue
                        except Exception as exc:
                            if sm.getenv('BEAM_STRICT_MODE'):
                                raise exc
                            continue
                        build_et = time.perf_counter() - build_st
                        _self._stats['build_time_s'] += build_et

                        if p.uops is None or (len(p.uops) >= uops_max > 0):
                            continue

                        least_compute_ops = min(this_compute_ops := sm.sym_infer(p.estimates.ops, _self._var_vals), least_compute_ops)
                        if least_compute_ops * 1000 < this_compute_ops:
                            continue

                        program_key = p.lib if p.lib is not None else p.src
                        if program_key in seen_programs:
                            continue
                        seen_programs.add(program_key)
                        try:
                            prepared_entries.append(_self._prepare_entry(scheduler, p, _self._var_vals, build_et))
                        except Exception:
                            prepared_entries.append({
                                'scheduler': scheduler,
                                'program': p,
                                'lib': None,
                                'build_et': build_et,
                                'compile_et': 0.0,
                                'candidate': {},
                                'family': 'unknown',
                                'interval': CostInterval(0.0, float('inf')),
                                'interval_lo': 0.0,
                                'interval_hi': float('inf'),
                                'interval_mid': float('inf'),
                                'rank_score': 0.0,
                            })

                    _self._stats['programs_built'] += len(prepared_entries)
                    _self._stats['total'] += len(prepared_entries)

                    ranked_prepared = _self._rank_entries(prepared_entries)
                    compile_budget = _self._compile_budget(ranked_prepared)
                    to_compile, skipped_compile = _self._select_entries_to_compile(ranked_prepared, compile_budget)
                    _self._stats['compile_skipped'] += len(skipped_compile)

                    for entry in to_compile:
                        p = entry['program']
                        try:
                            compile_st = time.perf_counter()
                            lib = p.lib if p.lib is not None else dev.compiler.compile(p.src)
                            compile_et = time.perf_counter() - compile_st
                        except RuntimeError:
                            continue
                        _self._stats['compile_time_s'] += compile_et
                        if lib in seen_libs:
                            continue
                        seen_libs.add(lib)
                        try:
                            compiled_entries.append(_self._build_entry(
                                entry['scheduler'], p, lib, compile_et, _self._var_vals, build_et=entry.get('build_et', 0.0)))
                        except Exception:
                            compiled_entries.append({
                                'scheduler': entry['scheduler'],
                                'program': p,
                                'lib': lib,
                                'build_et': entry.get('build_et', 0.0),
                                'compile_et': compile_et,
                                'candidate': {},
                                'family': 'unknown',
                                'interval': CostInterval(0.0, float('inf')),
                                'interval_lo': 0.0,
                                'interval_hi': float('inf'),
                                'interval_mid': float('inf'),
                                'rank_score': 0.0,
                            })

                    _self._stats['compiled'] += len(compiled_entries)

                    kept_entries, pruned_entries = _self._maybe_prune(compiled_entries)
                    _self._stats['pruned'] += len(pruned_entries)

                    ranked_entries = _self._rank_entries(kept_entries)
                    timing_budget = _self._timing_budget(ranked_entries)
                    if _self.ranker is not None and _self.ranker.trained and timing_budget < len(ranked_entries) and _self.score_margin > 0.0:
                        kth_score = ranked_entries[timing_budget - 1]['rank_score'] if timing_budget > 0 else float('inf')
                        extra = timing_budget
                        while extra < len(ranked_entries) and ranked_entries[extra]['rank_score'] <= kth_score + _self.score_margin:
                            extra += 1
                        timing_budget = extra

                    to_time, skipped = _self._select_entries_to_time(ranked_entries, timing_budget)

                    iter_records = []
                    for entry in to_time:
                        try:
                            actual = _self._time_entry(
                                entry, rawbufs,
                                early_stop=beam[0][1] * 3 if len(beam) else 1.0,
                                allow_test_size=allow_test_size,
                                clear_l2=hasattr(dev, 'invalidate_caches'),
                                dev_timeout=sm.getenv('BEAM_DEV_TIMEOUT', 1),
                            )
                        except Exception as exc:
                            if sm.BEAM_DEBUG:
                                print(f"BEAM_V2 failed for opts: {entry['scheduler'].applied_opts}\n{exc}")
                            if isinstance(exc, RuntimeError):
                                continue
                            raise

                        timed.append((entry['scheduler'], actual))
                        if _self.mode == 'validate':
                            _self._record_validate(entry, actual)
                        iter_records.append({'rank_score': entry['rank_score'], 'actual_s': actual})
                    if iter_records:
                        _self._iteration_records.append(iter_records)

                    worst_timed = max((tm for _, tm in timed), default=beam[0][1] * 3 if len(beam) else 1.0)
                    if not math.isfinite(worst_timed):
                        worst_timed = beam[0][1] * 3 if len(beam) and math.isfinite(beam[0][1]) else 1.0

                    for pos, entry in enumerate(skipped, start=1):
                        surrogate = worst_timed * (1.0 + 0.01 * pos)
                        if math.isfinite(entry['interval_mid']):
                            surrogate = max(surrogate, entry['interval_mid'])
                        timed.append((entry['scheduler'], surrogate))
                        _self._stats['predicted'] += 1

                    for pos, entry in enumerate(skipped_compile, start=1):
                        surrogate = worst_timed * (1.05 + 0.02 * pos)
                        if math.isfinite(entry['interval_mid']):
                            surrogate = max(surrogate, entry['interval_mid'])
                        timed.append((entry['scheduler'], surrogate))
                        _self._stats['predicted'] += 1

                    for pos, scheduler in enumerate(skipped_prepare, start=1):
                        timed.append((scheduler, worst_timed * (1.25 + 0.05 * pos)))
                        _self._stats['predicted'] += 1

                    for entry in pruned_entries:
                        timed.append((entry['scheduler'], math.inf))

                    opts = sorted(timed, key=lambda item: item[1])
                    exiting = len(opts) == 0 or (opts[0][1] < min_progress) or (len(beam) > 0 and ((beam[0][1] - opts[0][1]) < min_progress))
                    if not exiting:
                        beam = opts[:amt]
                    elif len(opts) > 0 and opts[0][1] < beam[0][1]:
                        beam = opts[:1]

                    if len(beam) > 0:
                        _self._last_best_opts = tuple(str(opt) for opt in beam[0][0].applied_opts)
                        _self._last_best_estimate_s = beam[0][1]

                    if sm.DEBUG >= 2 and len(beam) > 0:
                        print(
                            f"\r{time.perf_counter() - st:7.2f}s:",
                            sm.colored(sm.time_to_str(beam[0][1], w=12), 'green' if exiting else None),
                            f"from {len(candidates):3d} -> {len(opts):3d} actions\033[K",
                            beam[0][0].colored_shape(),
                        )
            except KeyboardInterrupt as exc:
                if sm.beam_pool is not None:
                    sm.beam_pool.terminate()
                raise exc
            except Exception:
                # Restore original beam_search on unexpected failure
                if _self._original_beam_search is not None:
                    sm.beam_search = _self._original_beam_search
                raise

            if use_cache:
                sm.diskcache_put('beam_search', key, beam[0][0].applied_opts)
            if sm.BEAM_DEBUG:
                print(f"BEAM_SEARCH_V2: final tm={sm.time_to_str(beam[0][1], w=0)}, applied_opts={beam[0][0].applied_opts}")

            # Finalize per-kernel tracking
            returned_opts = tuple(str(opt) for opt in beam[0][0].applied_opts) if beam else None
            returned_estimate = beam[0][1] if beam else None
            _self._per_kernel_returned.append((returned_opts, returned_estimate))
            _self._kernel_records.append(list(_self._current_kernel_records))
            # Track per-kernel oracle (best timed across all validate records for this kernel)
            if _self._current_kernel_records:
                kr_best = min(_self._current_kernel_records, key=lambda r: r['actual_s'])
                _self._per_kernel_best.append((kr_best['actual_s'], tuple(kr_best['opts'])))
            else:
                _self._per_kernel_best.append((math.inf, None))

            return beam[0][0]

        _enhanced_beam_search._records = self._records
        return _enhanced_beam_search

    def print_stats(self):
        stats = self._stats
        print("\n[BEAM_V2] Stats:")
        print(f"  Iterations:           {stats['iterations']}")
        print(f"  Prepare skipped:      {stats['prepare_skipped']}")
        print(f"  Programs built:       {stats['programs_built']}")
        print(f"  Candidates compiled:  {stats['compiled']}")
        print(f"  Total candidates:     {stats['total']}")
        print(f"  Pruned (heuristic):   {stats['pruned']}")
        print(f"  Compile skipped:      {stats['compile_skipped']}")
        print(f"  Predicted (skipped):  {stats['predicted']}")
        print(f"  Timed on GPU:         {stats['timed']}")
        print(f"  Full-enum iters:      {stats['full_enum_iters']}")
        print(f"  Build time:           {stats['build_time_s']:.3f}s")
        print(f"  Compile time:         {stats['compile_time_s']:.3f}s")
        print(f"  Rank time:            {stats['rank_time_s']:.3f}s")
        print(f"  Timing time:          {stats['timing_time_s']:.3f}s")
        if stats['total'] > 0:
            save_pct = (stats['pruned'] + stats['predicted']) / stats['total'] * 100
            print(f"  GPU timing avoided:   {save_pct:.1f}%")


def install(mode: str = None, top_k: int = None):
    """Install the Phase 1 beam-search wrapper into tinygrad."""
    if mode is None:
        mode = os.getenv('BEAM_V2_MODE', 'enhanced')
    if top_k is None:
        top_k = int(os.getenv('BEAM_V2_TOP_K', '8'))

    import tinygrad.codegen.opt.search as sm

    cost = EnhancedBeamCost(top_k=top_k, mode=mode)
    cost._original_time_program = sm._time_program
    cost._original_beam_search = sm.beam_search
    sm.beam_search = cost.make_beam_search(sm)

    print(f"[BEAM_V2] Installed {mode} mode on beam_search (top_k={top_k})")

    import atexit
    atexit.register(cost.print_stats)
    return cost


if __name__ == '__main__':
    if not os.getenv('BEAM'):
        os.environ['BEAM'] = '2'
    if not os.getenv('DEV'):
        os.environ['DEV'] = 'NV'
    if not os.getenv('IGNORE_BEAM_CACHE'):
        os.environ['IGNORE_BEAM_CACHE'] = '1'

    print('=' * 60)
    print('Phase 1 Enhanced Beam Search — Self Test')
    print('=' * 60)

    cost = install(mode='validate')

    from tinygrad import Device, Tensor

    print(f"\nDevice: {Device.DEFAULT}")
    a = Tensor.randn(128, 128).half()
    b = Tensor.randn(128, 128).half()
    (a @ b).realize()

    cost.print_stats()

    import tinygrad.codegen.opt.search as sm

    records = getattr(sm.beam_search, '_records', None)
    if records:
        n_within = sum(1 for record in records if record['within_interval'])
        print(f"\n[VALIDATION] {len(records)} candidates timed")
        print(f"  Within abstract interval: {n_within}/{len(records)} ({n_within/len(records)*100:.1f}%)")

        # Per-iteration Spearman: the ranker's job is to rank within each
        # beam iteration, not across the entire search. Computing rho across
        # all iterations mixes different optimization stages and gives a
        # misleadingly low number.
        def _rank_values(vals):
            indexed = sorted(enumerate(vals), key=lambda x: x[1])
            ranks = [0.0] * len(vals)
            i = 0
            while i < len(indexed):
                j = i
                while j < len(indexed) - 1 and indexed[j+1][1] == indexed[j][1]:
                    j += 1
                avg_rank = (i + j) / 2.0 + 1
                for k in range(i, j + 1):
                    ranks[indexed[k][0]] = avg_rank
                i = j + 1
            return ranks

        def _spearman(x, y):
            n = len(x)
            if n < 2:
                return 0.0
            rx, ry = _rank_values(x), _rank_values(y)
            d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
            return 1 - 6 * d_sq / (n * (n ** 2 - 1))

        # Compute per-iteration Spearman from iteration_records
        iter_records = getattr(cost, '_iteration_records', [])
        iter_rhos = []
        for irec in iter_records:
            if len(irec) >= 3:
                scores = [r['rank_score'] for r in irec]
                actuals = [r['actual_s'] for r in irec]
                iter_rhos.append(_spearman(scores, actuals))

        if iter_rhos:
            avg_rho = sum(iter_rhos) / len(iter_rhos)
            print(f"  Ranking Spearman rho:    {avg_rho:.3f}  (avg over {len(iter_rhos)} iterations with ≥3 candidates)")
        else:
            # Fallback: global Spearman if no per-iteration data
            scores = [record['rank_score'] for record in records]
            actuals = [record['actual_s'] for record in records]
            rho = _spearman(scores, actuals)
            print(f"  Ranking Spearman rho:    {rho:.3f}  (global — no per-iteration data)")
    else:
        print('\n[VALIDATION] No records captured (beam search may not have run)')
