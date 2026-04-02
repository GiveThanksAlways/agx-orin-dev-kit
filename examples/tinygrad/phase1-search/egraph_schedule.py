"""
egraph_schedule.py — Phase 1A: E-Graph Equality Saturation for Schedule Optimization
=====================================================================================
Replaces greedy beam search with equality-saturation-based exploration of the
schedule action space.

Key insight: beam search is ORDER-DEPENDENT. Applying UPCAST@0:4 before LOCAL@1:8
may reach a different (worse) optimum than the reverse order. An e-graph explores
all orderings simultaneously, finding the globally cheapest schedule.

Architecture:
    1. E-Graph data structure with union-find for equivalence classes
    2. E-nodes represent scheduler states (full_shape + axis_types + applied_opts)
    3. Edges are OptOps actions (UPCAST, LOCAL, TC, etc.)
    4. Saturation: apply all valid actions from all frontier states
    5. Extraction: use abstract cost model to find cheapest leaf state
    6. Verification: timing top-K extracted candidates on real hardware

This is NOT classical equality saturation (which merges semantically equivalent
terms). Schedule states produce different programs. Instead, we use the e-graph
structure to:
    - Detect when two action sequences reach the SAME compiled program (merge)
    - Systematically explore the action space without beam-width truncation
    - Prune dominated branches early using abstract cost bounds

The e-graph stops growing when:
    - No new unique states are discovered (action-space exhaustion)
    - Abstract cost pruning eliminates all remaining frontiers
    - A configurable depth/size limit is reached

Usage:
    from egraph_schedule import EGraphScheduleSearch
    searcher = EGraphScheduleSearch(abstract_cost_model=acm)
    best_scheduler = searcher.search(scheduler, rawbufs)
"""
import math, time, hashlib, functools
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

# ── Union-Find with path compression and union by rank ──────────────────

class UnionFind:
    """Weighted quick-union with path compression."""
    __slots__ = ('parent', 'rank')

    def __init__(self):
        self.parent: dict[int, int] = {}
        self.rank: dict[int, int] = {}

    def make_set(self, x: int):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: int) -> int:
        # Path compression (iterative to avoid stack overflow)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> int:
        """Merge sets containing a and b; return new representative."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra

    def same_set(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)


# ── E-Node: a scheduler state in the e-graph ────────────────────────────

@dataclass(frozen=True, slots=True)
class ScheduleFingerprint:
    """Compact identity for a scheduler state. Two schedulers with the same
    fingerprint will produce the same compiled kernel.

    Includes (full_shape, axis_types, reduce_signature).

    reduce_signature = (n_GROUP, n_GROUPTOP): GROUP and GROUPTOP are
    semantically different operations that can produce identical
    (shape, axis_types) but vastly different kernels (10× runtime gap).
    Counting them prevents false merges. All other opt types (LOCAL,
    UPCAST, UNROLL, TC) produce the same kernel when the final
    shape/types match, so they're NOT included — keeping full
    commutative-order merge ability for GEMM and eltwise paths."""
    full_shape: tuple
    axis_types: tuple
    reduce_signature: tuple  # (n_GROUP, n_GROUPTOP)

    @staticmethod
    def from_scheduler(s) -> 'ScheduleFingerprint':
        n_group = sum(1 for o in s.applied_opts if o.op.name == 'GROUP')
        n_grouptop = sum(1 for o in s.applied_opts if o.op.name == 'GROUPTOP')
        return ScheduleFingerprint(
            full_shape=tuple(s.full_shape),
            axis_types=tuple(s.axis_types),
            reduce_signature=(n_group, n_grouptop),
        )


@dataclass
class ENode:
    """A node in the schedule e-graph."""
    id: int
    scheduler: object  # Scheduler instance
    fingerprint: ScheduleFingerprint
    depth: int  # number of opts applied from root
    children: dict  # action_key -> child ENode id
    cost_lo: float = float('inf')  # abstract cost lower bound (cycles)
    cost_hi: float = float('inf')  # abstract cost upper bound (cycles)
    timed: Optional[float] = None  # actual GPU timing (seconds), None if not timed


# ── E-Graph: the main data structure ─────────────────────────────────────

class ScheduleEGraph:
    """E-graph over schedule states. Merges states that produce identical
    compiled kernels (same fingerprint) via union-find."""

    def __init__(self, max_depth: int = 6, max_nodes: int = 5000):
        self.uf = UnionFind()
        self.nodes: dict[int, ENode] = {}
        self.fingerprint_to_id: dict[ScheduleFingerprint, int] = {}
        self.next_id = 0
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self._frontier: list[int] = []  # nodes to expand next

    def _alloc_id(self) -> int:
        nid = self.next_id
        self.next_id += 1
        return nid

    def add(self, scheduler, depth: int = 0) -> int:
        """Add a scheduler state. Returns its e-class representative.
        If an equivalent state exists, merges and returns the existing rep."""
        fp = ScheduleFingerprint.from_scheduler(scheduler)

        # Check if equivalent state already exists
        if fp in self.fingerprint_to_id:
            existing_id = self.fingerprint_to_id[fp]
            return self.uf.find(existing_id)

        nid = self._alloc_id()
        self.uf.make_set(nid)
        self.nodes[nid] = ENode(
            id=nid,
            scheduler=scheduler,
            fingerprint=fp,
            depth=depth,
            children={},
        )
        self.fingerprint_to_id[fp] = nid
        self._frontier.append(nid)
        return nid

    def merge(self, a: int, b: int) -> int:
        """Merge two e-classes. The more-optimized one becomes representative."""
        return self.uf.union(a, b)

    def get_node(self, nid: int) -> ENode:
        return self.nodes[self.uf.find(nid)]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_classes(self) -> int:
        return len(set(self.uf.find(nid) for nid in self.nodes))

    def pop_frontier(self) -> list[int]:
        """Get current frontier and reset it."""
        f = self._frontier
        self._frontier = []
        return f

    def all_leaf_nodes(self) -> list[ENode]:
        """Get all nodes with no children (leaf states = final schedules)."""
        return [n for n in self.nodes.values() if not n.children]

    def all_nodes_by_cost(self) -> list[ENode]:
        """Get all nodes sorted by abstract cost lower bound."""
        return sorted(self.nodes.values(), key=lambda n: n.cost_lo)


# ── Schedule Search Engine ───────────────────────────────────────────────

class EGraphScheduleSearch:
    """E-graph-based schedule search. Drop-in replacement for beam_search().

    Key differences from beam search:
    1. Explores ALL valid action orderings (not just beam-width best)
    2. Uses abstract cost model for pruning (not just compilation + timing)
    3. Merges equivalent states (avoids redundant compilation)
    4. Only times top candidates on real hardware at the end
    """

    def __init__(self, abstract_cost_model=None, max_depth=6, max_nodes=5000,
                 max_time_candidates=32, prune_ratio=10.0,
                 enable_abstract_pruning=True, verbose=False):
        """
        Args:
            abstract_cost_model: AbstractCostModel instance for cost bounds
            max_depth: Maximum number of sequential Opt actions to explore
            max_nodes: Maximum e-graph nodes before stopping saturation
            max_time_candidates: How many top candidates to time on hardware
            prune_ratio: Prune nodes whose cost_lo > best_cost_hi * prune_ratio
            enable_abstract_pruning: Whether to use abstract cost for pruning
            verbose: Print exploration stats
        """
        self.acm = abstract_cost_model
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.max_time_candidates = max_time_candidates
        self.prune_ratio = prune_ratio
        self.enable_abstract_pruning = enable_abstract_pruning
        self.verbose = verbose

        # Statistics
        self.stats = {
            'nodes_created': 0,
            'nodes_merged': 0,
            'nodes_pruned': 0,
            'actions_tried': 0,
            'actions_valid': 0,
            'saturation_rounds': 0,
            'candidates_timed': 0,
            'wall_time_saturate': 0.0,
            'wall_time_compile': 0.0,
            'wall_time_time': 0.0,
        }

    def _compute_abstract_cost(self, scheduler) -> tuple[float, float]:
        """Compute abstract cost interval for a scheduler state.
        Returns (lo, hi) in estimated cycles."""
        if self.acm is None:
            return (0.0, float('inf'))
        try:
            # Build candidate dict from scheduler state
            candidate = self._scheduler_to_candidate(scheduler)
            interval = self.acm.bound(candidate)
            return (interval.lo, interval.hi)
        except Exception:
            return (0.0, float('inf'))

    def _scheduler_to_candidate(self, scheduler) -> dict:
        """Convert Scheduler state to the dict format AbstractCostModel expects."""
        from tinygrad.uop.ops import AxisType
        shape = list(scheduler.full_shape)
        types = list(scheduler.axis_types)

        # Extract schedule parameters
        global_size = []
        local_size = []
        upcast_size = []
        reduce_size = []
        has_tc = False

        for s, t in zip(shape, types):
            if t == AxisType.LOOP:
                global_size.append(s)
            elif t in (AxisType.LOCAL, AxisType.WARP):
                local_size.append(s)
            elif t == AxisType.UPCAST:
                upcast_size.append(s)
            elif t in (AxisType.REDUCE, AxisType.UNROLL):
                reduce_size.append(s)
            elif t == AxisType.GROUP_REDUCE:
                reduce_size.append(s)

        total_global = max(1, math.prod(global_size)) if global_size else 1
        total_local = max(1, math.prod(local_size)) if local_size else 1
        total_upcast = max(1, math.prod(upcast_size)) if upcast_size else 1
        total_reduce = max(1, math.prod(reduce_size)) if reduce_size else 1

        # Check for tensor core usage
        for opt in scheduler.applied_opts:
            if opt.op.name == 'TC':
                has_tc = True

        return {
            'full_shape': tuple(shape),
            'axis_types': tuple(str(t) for t in types),
            'global_size': total_global,
            'local_size': total_local,
            'upcast_size': total_upcast,
            'reduce_size': total_reduce,
            'has_tc': has_tc,
            'block_size': total_local,
            'grid_size': total_global,
            'n_ops': total_global * total_local * total_upcast * total_reduce,
            'applied_opts': [str(o) for o in scheduler.applied_opts],
        }

    def _heuristic_cost(self, scheduler) -> float:
        """Fast heuristic cost estimate for priority queue ordering.

        v5: categorical-only signals. Removed per-element upcast/unroll scaling
        and per-opt depth bonus — these accidentally rank deep-but-bad candidates
        above shallow-but-good ones (e.g., 8× upcast on wrong axis > 4× on right
        axis). Only categorical features (has_tc, has_local, multi-axis, etc.)
        drive the heuristic. This makes extraction depth-neutral.

        UPCAST/UNROLL bonuses conditional on LOCAL coverage (2+ axes) or TC.
        """
        from tinygrad.uop.ops import AxisType
        from collections import Counter
        shape = list(scheduler.full_shape)
        types = list(scheduler.axis_types)

        # Count opt types and per-axis distribution
        opt_names = [o.op.name for o in scheduler.applied_opts]
        has_tc = 'TC' in opt_names
        has_local = 'LOCAL' in opt_names
        has_upcast = 'UPCAST' in opt_names
        has_unroll = 'UNROLL' in opt_names
        has_thread = 'THREAD' in opt_names
        has_group = any(n in ('GROUP', 'GROUPTOP') for n in opt_names)

        local_axes = set(o.axis for o in scheduler.applied_opts if o.op.name == 'LOCAL')
        multi_axis_local = len(local_axes) >= 2

        # Per-axis repetition counts
        local_axis_counts = Counter(o.axis for o in scheduler.applied_opts if o.op.name == 'LOCAL')
        upcast_axis_counts = Counter(o.axis for o in scheduler.applied_opts if o.op.name == 'UPCAST')

        total_local = 1
        total_upcast = 1

        for s, t in zip(shape, types):
            if t in (AxisType.LOCAL, AxisType.WARP):
                total_local *= s
            elif t == AxisType.UPCAST:
                total_upcast *= s

        cost = 0.0

        # ── TC: mandatory for GEMM performance ──
        if has_tc:
            cost -= 10000.0

        # ── LOCAL/THREAD: distributes work across SMs ──
        if has_local or has_thread:
            cost -= 2000.0
            if total_local >= 32:
                cost -= 500.0
            if total_local >= 128:
                cost -= 300.0

        # ── UPCAST: conditional on LOCAL coverage ──
        if has_upcast:
            if has_tc or multi_axis_local:
                cost -= 1500.0
            else:
                cost -= 300.0
        # Hard penalty for extreme upcast without enough threads
        if total_upcast > 32:
            cost += (total_upcast - 32) * 100.0

        # ── UNROLL: conditional on LOCAL coverage ──
        if has_unroll:
            if has_tc or multi_axis_local:
                cost -= 2000.0
            else:
                cost -= 500.0

        # ── GROUP/GROUPTOP: parallel reduction restructuring ──
        if has_group:
            cost -= 1500.0

        # ── Completeness bonus: having LOCAL + UPCAST + UNROLL + GROUP ──
        strategy_types = sum([has_local or has_thread, has_upcast, has_unroll, has_group])
        cost -= strategy_types * 800.0

        # ── Axis diversity: strongly reward LOCAL across axes ──
        if multi_axis_local:
            cost -= 1500.0

        # ── Axis repetition penalty: discourage stacking on one axis ──
        for axis, count in local_axis_counts.items():
            if count > 1:
                cost += (count - 1) * 500.0
        for axis, count in upcast_axis_counts.items():
            if count > 1:
                cost += (count - 1) * 300.0

        # ── Occupancy balance: high upcast needs proportional local threads ──
        if total_upcast > 8 and total_local < 256 and not has_tc:
            cost += (total_upcast - 8) * 50.0

        # ── Penalize UOp explosion risk ──
        if not has_local and not has_thread:
            est_work = total_upcast
            if est_work > 64:
                cost += est_work * 10.0

        # ── Tiebreaker: prefer higher local parallelism ──
        # Tiny bonus (max ~5 points) to break ties when categorical features
        # match. E.g., LOCAL@1:16 (512 threads) vs LOCAL@1:4 (128 threads).
        cost -= total_local * 0.01

        return cost

    def saturate(self, egraph: ScheduleEGraph, get_actions_fn) -> None:
        """Priority-based saturation: expand most-promising nodes first (A*-like).

        Instead of BFS (expand all frontier), uses a priority queue ordered by
        a cost heuristic. This focuses exploration on the most promising part
        of the schedule space, avoiding the combinatorial explosion of BFS.

        Args:
            egraph: The ScheduleEGraph to saturate
            get_actions_fn: Function(scheduler) -> dict of valid actions
        """
        import heapq

        st = time.perf_counter()
        best_cost_hi = float('inf')
        round_num = 0

        # Priority queue: (heuristic_cost, node_id)
        pq: list[tuple[float, int]] = []

        total_new = 0
        total_merged = 0
        total_pruned = 0

        # ── Phase 0: BFS for depths 0-1 ──────────────────────────────────
        # Opt application order matters in tinygrad — LOCAL@1:16 then
        # LOCAL@0:32 produces a DIFFERENT kernel than LOCAL@0:32 then
        # LOCAL@1:16 (different shapes, different axis orderings, 10x perf
        # difference). Force-expanding all depth-0 and depth-1 nodes
        # ensures all first-opt orderings are explored before the priority
        # queue narrows focus.
        frontier = egraph.pop_frontier()
        depth1_nodes = []

        for nid in frontier:
            node = egraph.nodes[nid]
            round_num += 1
            try:
                actions = get_actions_fn(node.scheduler)
            except Exception:
                continue
            for action_key, child_scheduler in actions.items():
                if action_key == 0:
                    continue
                self.stats['actions_tried'] += 1
                child_fp = ScheduleFingerprint.from_scheduler(child_scheduler)
                is_new = child_fp not in egraph.fingerprint_to_id
                child_id = egraph.add(child_scheduler, depth=node.depth + 1)
                if is_new:
                    total_new += 1
                    self.stats['actions_valid'] += 1
                    depth1_nodes.append(child_id)
                else:
                    total_merged += 1
                    self.stats['nodes_merged'] += 1
                node.children[action_key] = child_id

        # Expand all depth-1 nodes (BFS)
        for d1_nid in depth1_nodes:
            d1_node = egraph.nodes.get(d1_nid)
            if d1_node is None or d1_node.depth >= self.max_depth:
                continue
            round_num += 1
            try:
                actions = get_actions_fn(d1_node.scheduler)
            except Exception:
                continue
            for action_key, child_scheduler in actions.items():
                if action_key == 0:
                    continue
                self.stats['actions_tried'] += 1
                child_fp = ScheduleFingerprint.from_scheduler(child_scheduler)
                is_new = child_fp not in egraph.fingerprint_to_id
                child_id = egraph.add(child_scheduler, depth=d1_node.depth + 1)
                if is_new:
                    total_new += 1
                    self.stats['actions_valid'] += 1
                    child_node = egraph.nodes[child_id]
                    h = self._heuristic_cost(child_scheduler)
                    child_node.cost_lo = h
                    heapq.heappush(pq, (h, child_id))
                else:
                    total_merged += 1
                    self.stats['nodes_merged'] += 1
                d1_node.children[action_key] = child_id
                if egraph.num_nodes >= self.max_nodes:
                    break
            if egraph.num_nodes >= self.max_nodes:
                break

        if self.verbose:
            print(f"  [egraph] BFS phase: {len(depth1_nodes)} depth-1 nodes expanded, "
                  f"{egraph.num_nodes} total nodes, pq={len(pq)}")

        # ── Phase 1: A*-like priority expansion for depth 2+ ─────────────
        while pq and egraph.num_nodes < self.max_nodes:
            round_num += 1
            priority, nid = heapq.heappop(pq)

            node = egraph.nodes.get(nid)
            if node is None:
                continue
            if node.depth >= self.max_depth:
                continue

            # Abstract cost pruning
            if self.enable_abstract_pruning and self.acm is not None:
                cost_lo, cost_hi = self._compute_abstract_cost(node.scheduler)
                node.cost_lo = cost_lo
                node.cost_hi = cost_hi
                if cost_hi < best_cost_hi:
                    best_cost_hi = cost_hi
                if cost_lo > best_cost_hi * self.prune_ratio:
                    total_pruned += 1
                    self.stats['nodes_pruned'] += 1
                    continue

            # Get all valid actions
            try:
                actions = get_actions_fn(node.scheduler)
            except Exception:
                continue

            batch_new = 0
            for action_key, child_scheduler in actions.items():
                if action_key == 0:
                    continue
                self.stats['actions_tried'] += 1

                child_fp = ScheduleFingerprint.from_scheduler(child_scheduler)
                is_new = child_fp not in egraph.fingerprint_to_id

                child_id = egraph.add(child_scheduler, depth=node.depth + 1)

                if is_new:
                    batch_new += 1
                    total_new += 1
                    self.stats['actions_valid'] += 1

                    child_node = egraph.nodes[child_id]
                    h = self._heuristic_cost(child_scheduler)
                    child_node.cost_lo = h
                    heapq.heappush(pq, (h, child_id))
                else:
                    total_merged += 1
                    self.stats['nodes_merged'] += 1

                node.children[action_key] = child_id

                if egraph.num_nodes >= self.max_nodes:
                    break

            if self.verbose and round_num % 50 == 0:
                print(f"  [egraph] Expanded {round_num} nodes: "
                      f"{egraph.num_nodes} total, {total_new} new, "
                      f"{total_merged} merged, {total_pruned} pruned, "
                      f"pq={len(pq)}")

        self.stats['saturation_rounds'] = round_num
        self.stats['nodes_created'] = egraph.num_nodes
        self.stats['wall_time_saturate'] = time.perf_counter() - st

        if self.verbose:
            print(f"  [egraph] Saturation done: {round_num} expansions, "
                  f"{egraph.num_nodes} nodes, {egraph.num_classes} classes, "
                  f"{total_new} new, {total_merged} merged, {total_pruned} pruned "
                  f"in {self.stats['wall_time_saturate']:.2f}s")

    def extract(self, egraph: ScheduleEGraph, top_k: int = None) -> list[ENode]:
        """Extract the top-K cheapest schedule states from the e-graph.

        Uses depth-stratified sampling to guarantee representation from each
        depth level, then fills remaining slots from overall ranking.
        This prevents deep-but-bad candidates from crowding out good shallow ones.
        """
        if top_k is None:
            top_k = self.max_time_candidates

        candidates = list(egraph.nodes.values())

        # Score by heuristic only (no depth bonus — v5 heuristic is depth-neutral)
        scored = []
        for node in candidates:
            h = self._heuristic_cost(node.scheduler)
            node.cost_lo = h
            scored.append((h, node))
        scored.sort(key=lambda x: x[0])

        seen_fps = set()
        unique = []

        # Phase 1: Depth-stratified extraction with strategy diversity at each depth.
        # Within each depth bucket, pick up to per_depth candidates with max 2 per
        # strategy (opt-type multiset). This ensures GROUP vs GROUPTOP variants
        # both get compiled, while leaving budget for deep TC/GEMM candidates.
        from collections import defaultdict, Counter
        depth_buckets = defaultdict(list)
        for score, node in scored:
            if node.fingerprint not in seen_fps:
                depth_buckets[node.depth].append((score, node))

        per_depth = max(4, top_k // max(1, len(depth_buckets)))
        for depth in sorted(depth_buckets.keys()):
            strategies_this_depth: dict[frozenset, int] = {}
            added_this_depth = 0
            for _, node in depth_buckets[depth]:
                if added_this_depth >= per_depth:
                    break
                if node.fingerprint in seen_fps:
                    continue
                # Strategy = multiset of opt type names
                opt_counts = Counter(o.op.name for o in node.scheduler.applied_opts)
                strategy = frozenset(opt_counts.items())
                strat_count = strategies_this_depth.get(strategy, 0)
                if strat_count >= max(3, per_depth // 2):
                    continue
                strategies_this_depth[strategy] = strat_count + 1
                seen_fps.add(node.fingerprint)
                unique.append(node)
                added_this_depth += 1
                if len(unique) >= top_k:
                    break
            if len(unique) >= top_k:
                break

        # Phase 2: Fill remaining from overall best (with strategy diversity)
        seen_strategies: dict[frozenset, int] = {}
        max_per_strategy = max(4, top_k // 2)

        for _, node in scored:
            if len(unique) >= top_k:
                break
            if node.fingerprint in seen_fps:
                continue
            seen_fps.add(node.fingerprint)

            opt_counts = Counter(o.op.name for o in node.scheduler.applied_opts)
            strategy = frozenset(opt_counts.items())
            count = seen_strategies.get(strategy, 0)
            if count >= max_per_strategy:
                continue
            seen_strategies[strategy] = count + 1

            unique.append(node)

        return unique

    def search(self, scheduler, rawbufs, get_actions_fn=None,
               time_fn=None, compile_fn=None) -> object:
        """Full e-graph schedule search. Drop-in for beam_search().

        Args:
            scheduler: Initial Scheduler state
            rawbufs: Raw buffers for timing
            get_actions_fn: Function to get valid actions (default: tinygrad's)
            time_fn: Function to time a compiled program
            compile_fn: Function to compile a scheduler state

        Returns:
            Best Scheduler state (timed on real hardware)
        """
        from tinygrad.codegen.opt.search import get_kernel_actions, _time_program
        from tinygrad.device import Device
        from tinygrad.uop.ops import sym_infer

        if get_actions_fn is None:
            get_actions_fn = lambda s: get_kernel_actions(s, include_0=False)

        st_total = time.perf_counter()

        # ── Phase 1: Saturation ──────────────────────────────────────────
        egraph = ScheduleEGraph(
            max_depth=self.max_depth,
            max_nodes=self.max_nodes,
        )

        # Add root state
        root_id = egraph.add(scheduler, depth=0)
        root_node = egraph.nodes[root_id]
        root_node.cost_lo, root_node.cost_hi = self._compute_abstract_cost(scheduler)

        if self.verbose:
            print(f"[egraph] Starting saturation from root shape={scheduler.full_shape}")
            print(f"[egraph] Root abstract cost: [{root_node.cost_lo:.0f}, {root_node.cost_hi:.0f}]")

        self.saturate(egraph, get_actions_fn)

        if self.verbose:
            print(f"[egraph] Saturation complete: {egraph.num_nodes} nodes, "
                  f"{egraph.num_classes} classes, "
                  f"{self.stats['saturation_rounds']} rounds in "
                  f"{self.stats['wall_time_saturate']:.2f}s")

        # ── Phase 2: Extract top candidates ──────────────────────────────
        candidates = self.extract(egraph)
        if self.verbose:
            print(f"[egraph] Extracted {len(candidates)} candidates for timing")

        if not candidates:
            if self.verbose:
                print("[egraph] No candidates found, returning original scheduler")
            return scheduler

        # ── Phase 3: Compile and time on real hardware ───────────────────
        #
        # Sequential compilation + timing (matching beam_search's per-candidate flow)
        st_compile = time.perf_counter()
        dev = Device[scheduler.ren.device]
        var_vals = {k.expr: int(k.vmax + k.vmin) // 2 for k in scheduler.ast.variables()}
        from tinygrad.codegen import get_program
        from tinygrad.codegen.opt.search import _ensure_buffer_alloc
        rawbufs = _ensure_buffer_alloc(rawbufs)

        timed_results = []
        seen_libs = set()
        compile_failures = 0
        consecutive_failures = 0  # abort early on GPU hang cascade

        for ci, node in enumerate(candidates):
            try:
                s = node.scheduler.copy()
                if self.verbose:
                    print(f"  [compile {ci+1}/{len(candidates)}] depth={node.depth} "
                          f"shape={s.full_shape} opts={node.scheduler.applied_opts}")
                p = get_program(s.get_optimized_ast(name_override="egraph_test"), s.ren)
                if p.uops is None:
                    compile_failures += 1
                    if self.verbose:
                        print(f"    FAIL: uops is None")
                    continue
                if len(p.uops) >= 3000:
                    compile_failures += 1
                    if self.verbose:
                        print(f"    FAIL: too many uops ({len(p.uops)})")
                    continue

                lib = p.lib if p.lib is not None else dev.compiler.compile(p.src)
                lib_hash = hash(lib) if isinstance(lib, bytes) else id(lib)
                if lib_hash in seen_libs:
                    if self.verbose:
                        print(f"    SKIP: duplicate lib")
                    continue
                seen_libs.add(lib_hash)

                tms = _time_program(p, lib, var_vals, rawbufs,
                                    early_stop=timed_results[0][1] * 3 if timed_results else None,
                                    allow_test_size=True,
                                    clear_l2=hasattr(dev, 'invalidate_caches'),
                                    cnt=3)
                best_time = min(tms)
                timed_results.append((node.scheduler, best_time))
                node.timed = best_time
                self.stats['candidates_timed'] += 1
                consecutive_failures = 0  # reset on success

                if self.verbose:
                    from tinygrad.helpers import time_to_str
                    print(f"    OK: {time_to_str(best_time)} "
                          f"(inf={best_time == float('inf')})")

            except Exception as e:
                compile_failures += 1
                consecutive_failures += 1
                if self.verbose:
                    print(f"    EXCEPTION: {type(e).__name__}: {e}")
                if consecutive_failures >= 3:
                    if self.verbose:
                        print(f"  [egraph] Aborting: {consecutive_failures} consecutive failures (GPU hang?)")
                    break
                continue

        self.stats['wall_time_compile'] = time.perf_counter() - st_compile
        self.stats['compile_failures'] = compile_failures

        if not timed_results:
            if self.verbose:
                print("[egraph] All candidates failed compilation/timing, returning original")
            return scheduler

        # Sort by actual timing
        timed_results.sort(key=lambda x: x[1])
        best_scheduler, best_time = timed_results[0]

        if self.verbose:
            from tinygrad.helpers import time_to_str
            print(f"[egraph] Best schedule: {time_to_str(best_time)} "
                  f"opts={best_scheduler.applied_opts}")
            print(f"[egraph] Total search time: {time.perf_counter() - st_total:.2f}s "
                  f"({self.stats['candidates_timed']} timed out of "
                  f"{egraph.num_nodes} explored)")

        return best_scheduler


# ── Convenience wrapper matching beam_search() signature ─────────────────

def egraph_search(s, rawbufs, amt=64, allow_test_size=True, disable_cache=False,
                  abstract_cost_model=None, verbose=False, max_depth=5,
                  max_nodes=3000, max_time_candidates=None):
    """Drop-in replacement for tinygrad's beam_search().

    Args:
        s: Scheduler state
        rawbufs: Buffer list
        amt: Beam width (used to set max_time_candidates)
        allow_test_size: Whether to use test sizes for timing
        disable_cache: Whether to skip cache lookups
        abstract_cost_model: Optional AbstractCostModel for pruning
        verbose: Print exploration stats
        max_depth: Maximum optimization depth
        max_nodes: Maximum e-graph nodes
        max_time_candidates: Override for number of candidates to time

    Returns:
        Best Scheduler state
    """
    if max_time_candidates is None:
        max_time_candidates = min(amt, 64)

    searcher = EGraphScheduleSearch(
        abstract_cost_model=abstract_cost_model,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_time_candidates=max_time_candidates,
        verbose=verbose,
    )

    return searcher.search(s, rawbufs)


# ── Hybrid: E-graph discovers diverse starts, beam refines each ──────────

def hybrid_search(s, rawbufs, egraph_nodes=500, egraph_depth=3,
                  num_starts=5, beam_width=4, verbose=False,
                  _original_beam=None):
    """Hybrid e-graph + beam search.

    Phase 1: Quick e-graph saturation (shallow depth, few nodes) discovers
    diverse starting points — different opt orderings that beam would miss.
    Phase 2: Run mini beam search from each starting point to refine deeply.

    This combines e-graph's ordering diversity with beam's deep refinement.
    """
    if _original_beam is None:
        from tinygrad.codegen.opt.search import beam_search
        _original_beam = beam_search

    st_total = time.perf_counter()

    # ── Phase 1: E-graph discovers diverse starting points ───────────
    # Shallow saturation: depth 2-3, few nodes, extract by strategy diversity
    searcher = EGraphScheduleSearch(
        max_depth=egraph_depth,
        max_nodes=egraph_nodes,
        max_time_candidates=num_starts * 4,  # extract more, pick best per strategy
        enable_abstract_pruning=False,
        verbose=verbose,
    )

    egraph = ScheduleEGraph(max_depth=egraph_depth, max_nodes=egraph_nodes)
    root_id = egraph.add(s.copy(), depth=0)

    from tinygrad.codegen.opt.search import get_kernel_actions
    get_actions = lambda sched: get_kernel_actions(sched, include_0=False)
    searcher.saturate(egraph, get_actions)

    # Extract multi-strategy candidates
    candidates = searcher.extract(egraph, top_k=num_starts * 4)

    # Deduplicate by strategy (pick best heuristic score per strategy type)
    from collections import Counter
    strategy_best: dict[frozenset, tuple[float, object]] = {}
    for node in candidates:
        if node.depth == 0:
            continue  # skip root — beam from root is just normal beam search
        opt_counts = Counter(o.op.name for o in node.scheduler.applied_opts)
        strategy = frozenset(opt_counts.items())
        h = searcher._heuristic_cost(node.scheduler)
        if strategy not in strategy_best or h < strategy_best[strategy][0]:
            strategy_best[strategy] = (h, node.scheduler)

    # Sort by heuristic and pick top-N diverse starts
    diverse_starts = sorted(strategy_best.values(), key=lambda x: x[0])[:num_starts]

    if verbose:
        print(f"[hybrid] Phase 1: e-graph found {len(diverse_starts)} diverse starts "
              f"from {egraph.num_nodes} nodes in {time.perf_counter() - st_total:.1f}s")
        for i, (h, sched) in enumerate(diverse_starts):
            print(f"  start {i+1}: heuristic={h:.0f} opts={sched.applied_opts}")

    # Always include root as a baseline start
    all_starts = [(0, s.copy())] + diverse_starts

    # ── Phase 2: Beam refine from each start ─────────────────────────
    best_scheduler = s
    best_time = float('inf')

    for i, (h, start_sched) in enumerate(all_starts):
        try:
            label = "root" if i == 0 else f"start-{i}"
            if verbose:
                print(f"[hybrid] Phase 2: beam from {label} "
                      f"(opts={start_sched.applied_opts})")

            result = _original_beam(start_sched.copy(), rawbufs,
                                    amt=beam_width, allow_test_size=True,
                                    disable_cache=True)

            # Time the result
            from tinygrad.codegen.opt.search import _time_program
            from tinygrad.codegen import get_program
            from tinygrad.device import Device

            p = get_program(result.copy().get_optimized_ast(name_override=f"hybrid_{label}"),
                            result.ren)
            dev = Device[result.ren.device]
            var_vals = {k.expr: int(k.vmax + k.vmin) // 2 for k in s.ast.variables()}
            lib = p.lib if p.lib is not None else dev.compiler.compile(p.src)
            tms = _time_program(p, lib, var_vals, rawbufs,
                                allow_test_size=True,
                                clear_l2=hasattr(dev, 'invalidate_caches'),
                                cnt=3)
            t = min(tms)

            if verbose:
                from tinygrad.helpers import time_to_str
                print(f"  → {time_to_str(t)} opts={result.applied_opts}")

            if t < best_time:
                best_time = t
                best_scheduler = result

        except Exception as e:
            if verbose:
                print(f"  → FAILED: {type(e).__name__}: {e}")
            continue

    total_time = time.perf_counter() - st_total
    if verbose:
        from tinygrad.helpers import time_to_str
        print(f"[hybrid] Best: {time_to_str(best_time)} in {total_time:.1f}s "
              f"({len(all_starts)} starts × beam={beam_width})")

    return best_scheduler


# ── Install: monkey-patch tinygrad's search module ───────────────────────

def install(abstract_cost_model=None, verbose=False, max_depth=5,
            max_nodes=3000, max_time_candidates=32, mode="egraph",
            hybrid_nodes=500, hybrid_depth=3, hybrid_starts=5, hybrid_beam=4):
    """Replace tinygrad's beam_search with e-graph or hybrid search.

    Args:
        mode: "egraph" for pure e-graph, "hybrid" for e-graph+beam hybrid
        hybrid_*: Parameters for hybrid mode
    """
    import tinygrad.codegen.opt.search as search_module
    original_beam = search_module.beam_search

    if mode == "hybrid":
        def patched_beam(s, rawbufs, amt, allow_test_size=True, disable_cache=False):
            return hybrid_search(
                s, rawbufs,
                egraph_nodes=hybrid_nodes,
                egraph_depth=hybrid_depth,
                num_starts=hybrid_starts,
                beam_width=hybrid_beam,
                verbose=verbose,
                _original_beam=original_beam,
            )
    else:
        def patched_beam(s, rawbufs, amt, allow_test_size=True, disable_cache=False):
            return egraph_search(
                s, rawbufs, amt=amt,
                allow_test_size=allow_test_size,
                disable_cache=disable_cache,
                abstract_cost_model=abstract_cost_model,
                verbose=verbose,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_time_candidates=max_time_candidates,
            )

    search_module.beam_search = patched_beam
    return original_beam  # return original for restore
