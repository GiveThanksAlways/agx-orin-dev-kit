# TinyGrad Optimization Roadmap

## The Problem Statement

TensorRT's optimizer reasons *algebraically* over the space of legal kernel schedules. TinyGrad's beam search *samples* that space empirically. The gap isn't intelligence — it's mathematical structure. Beam search over a combinatorial space without pruning guarantees will always converge slower and miss optima that an algebraically-guided search finds directly.

The goal of this roadmap: give TinyGrad the mathematical machinery to close that gap, ordered by impact and tractability, building from first principles.

---

## Phase 0: Foundations (Do First — Everything Else Depends on This)

### 0A. Hardware Performance Model via Microbenchmarking

**Why first**: Every optimization technique below needs a cost function. Without knowing what the hardware actually does, you're optimizing against a phantom. This is pure engineering — no research risk.

**What to build**:

- L2 cache size, line size, associativity, hit/miss latency (pointer-chase microbenchmark)
- Tensor Core throughput: peak TFLOPS for each supported matrix shape (WMMA microkernels)
- Shared memory bandwidth and bank conflict penalty (controlled stride patterns)
- DRAM bandwidth (sequential vs strided vs random)
- Warp scheduler behavior: dual-issue capability, instruction latency hiding
- Register file size per SM and spill cost

**Orin-specific parameters** (unique to your hardware, not published by Nvidia):

- Unified memory coherence latency (`IO_COHERENCE` on vs off)
- CPU→GPU cache snoop cost (relevant for D2D pipelines)
- L2 partition behavior under concurrent kernel execution
- Memory controller contention under multi-stream async

**Method**: Write minimal CUDA kernels that isolate one variable. Measure with `ncu` (Nsight Compute). Cross-validate with PTX/SASS inspection via `nvdisasm`. Build a JSON/TOML parameter file that any downstream optimizer can consume.

**Deliverable**: `orin_hw_model.toml` — a machine-readable hardware parameter file. Plus the benchmark suite that generated it (rerun per architecture).

**Math prerequisite**: None. This is measurement science.

**Time estimate**: 1–2 weeks of focused work.

---

### 0B. Instrument TinyGrad's Beam Search

**Why**: Before improving the search, you need to understand where it wastes time. This is the diagnostic step.

**What to measure**:

- How many candidates does beam search evaluate per kernel?
- What fraction are semantically illegal (would produce wrong results)?
- What fraction are legal but obviously dominated (provably worse than another candidate)?
- What is the variance in runtime across the top-k candidates?
- Where in the UOp graph does the search spend the most wall-clock time?

**Deliverable**: A profiling wrapper around beam search that logs candidate counts, timings, and legality status. This data tells you exactly which Phase 1–4 technique will have the most impact *for your specific workloads*.

**Time estimate**: 2–3 days.

---

## Phase 1: Highest-Impact Improvements (Weeks 1–6)

### 1A. Equality Saturation via E-Graphs

**The idea**: Instead of applying UOp rewrites sequentially (where ordering matters and you get stuck in local optima), represent *all equivalent forms simultaneously* in an e-graph, then extract the cheapest.

**Why this is the single highest-leverage technique**:

TinyGrad's UOp graph is already a term rewrite system. Beam search is trying to find the best rewrite sequence. E-graphs eliminate the sequencing problem entirely. You don't search over orderings — you saturate all rewrites, then extract.

**The math (first principles)**:

An e-graph is a data structure for maintaining equivalence classes over terms. Given a set of rewrite rules `l → r`, you:

1. Match `l` against all subterms in the e-graph
2. For each match, add `r` to the same equivalence class
3. Propagate: if `f(a) = f(b)` and `a ≡ b`, merge the classes
4. Repeat until no new merges (saturation)
5. Extract: find the cheapest representative from each class using your cost function

The key theorem: equality saturation is *confluent* — the result doesn't depend on the order you apply rules. This is exactly what beam search lacks.

**Concrete path**:

- Study `egg` (Rust library for e-graphs): https://egraphs-good.github.io/
- Study TENSAT (UW paper applying e-graphs to tensor program optimization)
- Map TinyGrad's UOp rewrite rules into e-graph rewrite rules
- The cost function is where your hardware model (Phase 0A) plugs in
- Start with a single kernel (e.g., a GEMM or conv2d) and compare e-graph extraction vs beam search: same quality? Faster?

**What to watch for**:

- E-graph blowup: saturation can explode if rewrite rules are too general. You need to carefully choose which rewrites to include
- Extraction with non-linear cost models is NP-hard in general, but ILP-based extraction works well in practice (TENSAT showed this)
- Phase ordering between e-graph saturation and hardware-specific lowering

**Research references**:

- "egg: Fast and Extensible Equality Saturation" (Willsey et al., 2021)
- "Equality Saturation for Tensor Graph Superoptimization" (Yang et al., MLSYS 2021) — this is TENSAT
- "Sketch-Guided Equality Saturation" (Thomas et al., 2024) — addresses e-graph blowup

**Math prerequisites**: Universal algebra (equivalence relations, congruence closure), term rewriting systems, basic lattice theory (the e-graph lattice). You already have the equivalence relation background from your handoff doc.

**Time estimate**: 2–3 weeks to prototype on a single kernel. Longer to integrate into TinyGrad's pipeline.

---

### 1B. Abstract Interpretation for Cost Bounds

**The idea**: Before timing a candidate schedule on hardware, compute *sound upper and lower bounds* on its cost using abstract interpretation. If candidate A's lower bound exceeds candidate B's upper bound, prune A without benchmarking.

**Why this matters**: Beam search spends most of its time benchmarking candidates that are obviously bad. Even loose bounds eliminate the bottom 90%.

**The math (first principles)**:

Abstract interpretation defines an *abstract domain* — a simplified representation of program behavior. For our purposes:

- Concrete domain: actual cycle count of a kernel on Orin hardware
- Abstract domain: interval `[min_cycles, max_cycles]`

For each UOp, define a transfer function in the abstract domain:

```
abstract_cost(LOAD, size, stride) = 
  if stride == 1:  [size * DRAM_BW_BEST, size * DRAM_BW_WORST]  # coalesced range
  else:            [size * DRAM_BW_BEST, size * stride * DRAM_BW_WORST]  # strided range

abstract_cost(MUL, n) = [n / TENSOR_CORE_PEAK, n / ALU_PEAK]

abstract_cost(FUSE(a, b)) = 
  lower: max(a.lower, b.lower)  # limited by slower op
  upper: a.upper + b.upper       # worst case: no overlap
```

Compose these through the UOp graph. The result is a sound interval for total kernel cost. Soundness means: the actual hardware cost is *guaranteed* to lie within the interval. Width of the interval depends on how precise your transfer functions are.

**Key insight**: You don't need tight bounds to be useful. Even 10x-wide intervals prune most of the search space, because the candidate space has enormous variance. A candidate that's provably 100x slower than the best known candidate should never be benchmarked.

**Concrete path**:

- Define abstract domains for memory traffic, compute cycles, and occupancy
- Implement transfer functions for each UOp type using Phase 0A hardware parameters
- Wrap beam search: before benchmarking a candidate, compute abstract cost; skip if dominated
- Measure: what fraction of candidates does this prune? How much wall-clock speedup?

**Advantage over learned cost models**: No training data. No generalization risk. Works on the first kernel you ever compile. Sound by construction.

**Disadvantage**: Intervals may be too wide for subtle optimization decisions. Best used as a coarse filter, not a replacement for benchmarking the top candidates.

**Math prerequisites**: Lattice theory (abstract domains form a lattice), Galois connections (the formal relationship between concrete and abstract domains), fixed-point theory (how abstract interpretation converges).

**Time estimate**: 1–2 weeks for a prototype. Iterative tightening of transfer functions is ongoing.

---

### 1C. Learned Cost Model (Bayesian Optimization)

**The idea**: Train a cheap surrogate model to predict kernel runtime from schedule features. Use it to filter candidates: model predicts top 1%, benchmark only those.

**Why include this alongside abstract interpretation**: Abstract interpretation gives sound bounds (never wrong, but loose). Learned models give tight predictions (often accurate, but no guarantees). They're complementary — use abstract interpretation to prune the obviously bad, learned model to rank the survivors, benchmark only the finalists.

**The math**:

Bayesian optimization with Gaussian Process (GP) surrogate:

1. Encode a schedule as a feature vector: tile sizes, loop order (as permutation), fusion decisions (bitmask), memory levels for each buffer
2. Run a few dozen schedules on hardware to get (features, runtime) pairs
3. Fit a GP: `f(x) ~ GP(μ(x), k(x, x'))` where `k` is a kernel (e.g., Matérn 5/2)
4. Acquisition function (Expected Improvement): pick the next candidate to benchmark as `argmax EI(x) = E[max(f* - f(x), 0)]`
5. Iterate: benchmark → update GP → pick next → benchmark → ...

This is proven technology. Ansor (TVM's autoscheduler) demonstrated it works for tensor compilers. The trick is feature engineering: what aspects of a schedule predict runtime?

**Features that matter** (from the literature and first principles):

- Arithmetic intensity (FLOPs / bytes moved) — this is the roofline model
- Occupancy (active warps / max warps) — function of register and shared memory usage
- Memory coalescing ratio (fraction of loads that are coalesced)
- Reuse distance of each buffer (higher reuse = more cache hits)
- Loop trip counts at each level

**Concrete path**:

- Start with Ansor's feature set as a baseline
- Adapt to TinyGrad's UOp representation
- Use scikit-learn or GPyTorch for the GP
- Integrate as a filter stage in beam search

**Time estimate**: 2–3 weeks.

---

## Phase 2: Algebraic Optimization (Weeks 4–10)

### 2A. Polyhedral Legality Analysis

**The idea**: For affine loop nests (the vast majority of tensor operations), use the polyhedral model to *prove* whether a transformation is legal, rather than discovering illegality by running the kernel and getting wrong results.

**The math (first principles)**:

A loop nest like:
```
for i in range(N):
  for j in range(M):
    C[i][j] = A[i][k] * B[k][j]
```

has an iteration domain `{(i,j) : 0 ≤ i < N, 0 ≤ j < M}` — an integer polyhedron.

Each memory access is an affine function of loop indices: `A[i][k]` maps `(i,j,k) → (i,k)`.

A schedule maps each iteration point to a time (when it executes) and a space (which thread runs it). Legal schedules must preserve data dependencies: if iteration `(i1,j1)` writes a value that `(i2,j2)` reads, then `(i1,j1)` must execute before `(i2,j2)`.

Checking this is integer linear programming: does the schedule's affine map preserve the partial order defined by dependencies? ILP over polyhedra is well-studied — tools like `isl` (Integer Set Library) solve it efficiently for typical compiler problems.

**What this gives TinyGrad**:

- Before beam search evaluates a candidate schedule, check legality via polyhedral analysis
- Currently, beam search discovers illegality empirically (wrong outputs) or never discovers it (silent bugs)
- With polyhedral legality: zero illegal candidates enter the benchmark phase

**Concrete path**:

- The `isl` library (C, with Python bindings `islpy`) implements the full polyhedral model
- MLIR's affine dialect is built on `isl`
- Minimal integration: for each candidate schedule, extract the affine access patterns from UOps, build the dependency polyhedron, check legality via `isl`
- You don't need to rewrite TinyGrad in MLIR — just use `isl`/`islpy` as a legality oracle

**What this does NOT give you**: Performance ranking. Polyhedral analysis tells you "this schedule is legal" but not "this schedule is fast." You still need the cost model (Phase 0A) and search (Phase 1) for that.

**Math prerequisites**: Linear algebra over integers, convex geometry (polyhedra, Minkowski–Weyl theorem), integer linear programming basics.

**Time estimate**: 2–3 weeks.

---

### 2B. LLL Lattice Reduction for Tile Size Selection

**The idea**: Instead of beam-searching over tile sizes `{16, 32, 64, 128}`, formulate tile selection as a lattice problem and solve it analytically in polynomial time.

**The math (first principles)**:

A *lattice* (in the mathematical sense) is a discrete subgroup of ℝⁿ. A tiling of a loop nest IS a lattice: if your tile is 32×64, the tile origins form the lattice generated by basis vectors (32, 0) and (0, 64).

The optimization problem: find the lattice (tile shape) that maximizes data reuse subject to fitting in a bounded region (cache/shared memory).

Formally: given a cache of size `S` bytes and a set of array accesses with known reuse patterns, find basis vectors `b1, ..., bn` such that:
- `vol(parallelepiped(b1,...,bn)) ≤ S` (tile fits in cache)
- The number of unique cache lines touched per tile is minimized (maximizes reuse)

The LLL algorithm (Lenstra–Lenstra–Lovász, 1982) finds a *reduced basis* for a lattice in polynomial time: `O(n^5 * log(B)^2)` where `n` is dimension and `B` bounds the entries. A reduced basis has short, nearly orthogonal vectors — these correspond to "good" tile shapes.

**Why this is underexplored**:

Compiler researchers think of tiling as a discrete search problem. Mathematicians know it's a lattice problem. The communities haven't fully connected. LLL is polynomial time — it sidesteps the NP-hardness that makes general tile search hard.

**Concrete path**:

- For a given kernel, extract the memory access pattern as vectors in ℤⁿ
- Formulate the cache constraint as a bound on the fundamental domain volume
- Run LLL (available in SageMath, fpLLL, or NTL) to get a reduced basis
- The reduced basis vectors ARE your tile sizes
- Compare against beam search tile selection: same quality? Faster?

**Limitation**: LLL gives approximately optimal tile shapes (within a factor of `2^((n-1)/2)` of the shortest vector). For 2D–4D tiling, this factor is small enough to be useful. For very high-dimensional problems, you may need enumeration on top of LLL.

**Math prerequisites**: Linear algebra, lattice theory basics (basis, fundamental domain, Gram–Schmidt), the geometry of numbers (Minkowski's theorem).

**Time estimate**: 1–2 weeks for the mathematical formulation and prototype. This could be a high-impact contribution if it works well.

---

### 2C. SMT / Constraint Programming for Critical Subgraphs

**The idea**: For small, performance-critical kernels (a single matmul, a single attention block), encode the *entire* schedule optimization problem as logical constraints and solve exactly.

**The math**:

Encode as a constraint satisfaction problem:
- Variables: tile sizes (integers), loop order (permutation), fusion decisions (booleans), memory level assignments
- Constraints:
  - Tile sizes must divide loop bounds (or handle remainders)
  - Tile sizes must be powers of 2 (Tensor Core alignment)
  - Shared memory usage ≤ 48KB (or 96KB with reduced occupancy)
  - Register usage per thread ≤ 255
  - All dependencies preserved (polyhedral legality from 2A)
- Objective: minimize estimated cycles (from cost model in 0A)

Z3 (Microsoft) or CP-SAT (Google OR-Tools) can solve this for individual kernels. Google XLA uses variants of this internally.

**Practical limit**: Doesn't scale to full computation graphs (thousands of ops). Use for the kernels that matter most — the ones on the critical path of your inference pipeline.

**Concrete path**:

- Identify the top 3–5 kernels by execution time in your YOLOv8n pipeline
- Encode each as a Z3/CP-SAT problem
- Solve for provably optimal schedule
- Compare against beam search result

**Time estimate**: 1–2 weeks per kernel.

---

## Phase 3: Orin-Specific Optimization (Weeks 6–12)

### 3A. Unified Memory Cost Model

**The idea**: Build a cost model that captures the Orin's unified memory architecture, where CPU and GPU share physical DRAM and the cost landscape is *continuous* rather than the discrete "on-GPU / off-GPU" model that TensorRT assumes.

**Why this matters**: TensorRT's cost model was designed for discrete GPUs and adapted to Orin. A cost model *built for* Orin's architecture could beat TensorRT on Orin specifically, even if TinyGrad loses on discrete GPUs.

**Key architectural differences to model**:

- No PCIe boundary: "host" and "device" memory are the same DRAM, just with different cache paths
- GPU L2 sits in front of shared DRAM — cache residency determines latency, not memory location
- `IO_COHERENCE` is a cache policy selector that changes the coherence protocol
- CPU snoops can invalidate GPU L2 lines — concurrent CPU/GPU access has measurable cost
- Multiple memory clients (GPU, DLA, PVA, ISP) compete for DRAM bandwidth

**The model** (formalize as a parametric cost function):

```
cost(access) = f(data_size, stride, cache_residency, coherence_mode, concurrent_clients)
```

Where `cache_residency` is a probability (0 = guaranteed miss, 1 = guaranteed hit) determined by:
- Working set size vs L2 size
- Access pattern (sequential, strided, random)
- Reuse distance
- Eviction pressure from other SMs / other engines

This is more nuanced than "DRAM bandwidth × bytes" — it's a queueing-theory-flavored model where memory controller contention matters.

**Concrete path**:

- Extend the microbenchmark suite from Phase 0A with Orin-specific tests
- Measure cache residency curves (plot latency vs working set size)
- Measure bandwidth under concurrent engine load (GPU + DLA simultaneously)
- Fit the parametric model to measurements
- Plug into the cost function used by Phases 1–2

**Time estimate**: 2–3 weeks.

---

### 3B. Orin-Specific Fusion Heuristics

**The idea**: On discrete GPUs, operator fusion is almost always profitable because avoiding a round-trip through DRAM is a massive win. On Orin, the calculus is different.

**Key insight**: Since "not fusing" on Orin just means the intermediate tensor stays in L2 (shared DRAM, not a separate pool), the fusion penalty is much lower. Sometimes it's better to NOT fuse if:

- Fusion would reduce occupancy (more registers per fused kernel = fewer concurrent warps)
- The unfused kernels can overlap execution via multi-stream async
- The intermediate tensor fits in L2 anyway (no bandwidth penalty for materializing it)

**Formalize as a graph partitioning problem**:

Given the UOp graph, partition into subgraphs (kernels). The cost of a partition is:

```
total_cost = Σ kernel_cost(subgraph_i) + Σ materialization_cost(edge_ij)
```

On discrete GPU: `materialization_cost ≈ DRAM_BW × tensor_size` (expensive).
On Orin: `materialization_cost ≈ L2_miss_rate × DRAM_BW × tensor_size` (cheap if tensor fits in L2).

This means the optimal partition is different. You might prefer *more, smaller* kernels on Orin vs *fewer, larger* kernels on discrete GPU.

**Concrete path**:

- Measure materialization cost vs tensor size on Orin (does it fit in L2?)
- Modify the fusion cost model in TinyGrad to account for this
- Compare fused vs unfused execution for specific kernel pairs in your YOLOv8n pipeline
- This directly impacts your 87 Hz sustained rate — if unfusing certain ops improves occupancy, you might push past 90 Hz

**Time estimate**: 1–2 weeks.

---

## Phase 4: Advanced Mathematical Techniques (Weeks 10+)

### 4A. Convex Relaxation for Schedule Optimization

**The idea**: Relax integer tile sizes to real numbers, solve the continuous optimization problem (which is convex for many objectives), then round back to integers.

**The math**:

Arithmetic intensity `I(t1, t2) = FLOPs(t1,t2) / Bytes(t1,t2)` is often a ratio of polynomials in tile sizes that is *concave* in the tile variables (for standard tensor operations). Maximizing a concave function over a convex set is a convex optimization problem — solvable in polynomial time to arbitrary precision.

Steps:
1. Write `cost(t1, ..., tn)` as a function of real-valued tile sizes
2. Add convex constraints: `0 < ti ≤ N`, `Π ti ≤ cache_size`
3. Solve with SciPy or CVXPY
4. Round to nearest power of 2
5. Benchmark the rounded solution vs beam search

**Limitation**: Rounding loses optimality. The gap between continuous and integer optima can be significant when the feasible region is small.

**Advantage**: Gives a *lower bound* on the achievable cost (the continuous solution can't be beaten by any integer solution). This lower bound tells you how close your beam search result is to optimal.

**Time estimate**: 1 week.

---

### 4B. Gröbner Bases for Aliasing Analysis

**The idea**: When memory accesses are polynomial (not just affine) functions of loop indices, the polyhedral model doesn't apply. Gröbner bases extend dependency analysis to polynomial access patterns.

**When this matters**: Indirect indexing (`A[B[i]]`), strided convolutions with dilation, and attention mechanisms with variable-length sequences all produce non-affine access patterns that the polyhedral model can't handle.

**The math**:

Two memory accesses `f(i,j)` and `g(i',j')` alias iff the system `f(i,j) = g(i',j')` has a solution over the integers. This is equivalent to asking whether the polynomial `f - g` has an integer root — an ideal membership problem.

Gröbner basis computation gives a canonical form for the ideal generated by these polynomials. In the canonical form, checking whether two accesses can alias reduces to polynomial division.

**Practical limit**: Gröbner basis computation is doubly exponential worst-case. For small numbers of variables (2–4 loop indices), it's fast. For deeply nested loops with many index variables, it's intractable.

**Concrete path**:

- Identify kernels in your workload with non-affine access patterns
- Implement using SymPy's Gröbner basis module
- Use as a legality oracle for those specific kernels (complement to polyhedral analysis for affine cases)

**Time estimate**: 2–3 weeks for the math + implementation. Research-flavored.

---

### 4C. Category-Theoretic Compiler Correctness

**The idea**: Make illegal transformations syntactically impossible rather than detected after the fact. If the UOp graph and its transformations are expressed in a categorical framework, the type system enforces correctness.

**Why this is the longest-term bet with the highest ceiling**:

Current approach: generate candidate, check legality, discard if illegal. Categorical approach: the *type* of a transformation encodes what it's allowed to do. An illegal fusion literally cannot be expressed. This means zero wasted work on illegal candidates — ever.

**The math**:

- Objects in the category: tensor types (shape, dtype, memory layout)
- Morphisms: operations (matmul, conv, reduce, reshape)
- A schedule transformation is a *functor* between categories of programs
- Functors that preserve semantics are "full and faithful" — they map equivalences to equivalences
- Composition of sound transformations is automatically sound

This is the Curry-Howard-Lambek correspondence you've already studied, applied to compiler IRs instead of proof assistants.

**Status**: Research-stage. Futhark and Dex compilers are the closest to this vision. No production tensor compiler uses it fully. But it's the "correct" long-term architecture.

**Concrete path**:

- Study Futhark's IR design (it's the most categorically-informed array language compiler)
- Study the "Functional Array Fusion" literature (principled rewrite rules derived from category theory)
- This informs how you *design* UOp rewrite rules rather than how you *apply* them

**Time estimate**: Ongoing reading/study. Not a near-term deliverable but shapes long-term thinking.

---

### 4D. Formal Verification of Transformations via Lean 4

**The idea**: Use your Aeneas/Lean 4 expertise to *prove* that specific UOp rewrite rules preserve semantics. This replaces empirical testing with mathematical certainty.

**What this gives you**:

- For each rewrite rule in TinyGrad, a Lean proof that applying the rule preserves input/output behavior
- The e-graph (Phase 1A) only applies *proven-correct* rewrites — no silent miscompilation
- For Saronic's safety-critical context (DO-178C), this is exactly the kind of formal guarantee regulators want

**What this does NOT give you**: Performance guarantees. Lean proves correctness, not speed. You still need the cost model for that.

**Concrete path**:

- Start with the simplest UOp rewrites (constant folding, dead code elimination)
- Express the UOp semantics in Lean 4 as a denotational semantics (each UOp maps to a mathematical function on tensors)
- Prove that each rewrite rule preserves the denotation
- Gradually expand to more complex rewrites (fusion, tiling, loop reordering)

**Connection to Aeneas**: If TinyGrad's UOp graph manipulations were expressed in Rust, Aeneas could translate them to Lean for verification. This is a long bridge to build but it connects your existing Aeneas work to the compiler optimization space.

**Time estimate**: Ongoing. Start with 1–2 simple rewrites as proof of concept.

---

## Phase 5: Techniques Not Yet Discussed

### 5A. Superoptimization via Stochastic Search (STOKE-style)

**The idea**: Instead of searching over high-level schedule parameters (tile sizes, loop orders), search over *instruction sequences* directly. Start with a correct but slow kernel, randomly mutate instructions, keep mutations that are both correct and faster.

**The math**: Markov Chain Monte Carlo (MCMC) over the space of instruction sequences, with a Metropolis-Hastings acceptance criterion based on both correctness (tested via random inputs) and performance.

**Why this is interesting for TinyGrad**: TinyGrad already generates code at a low level. STOKE-style search operates at that same level. It could find micro-optimizations that high-level schedule search misses — things like instruction reordering for latency hiding, register allocation tricks, specific memory access patterns that exploit Orin's cache hierarchy.

**Limitation**: Only practical for short instruction sequences (< 100 instructions). Use for hot inner loops, not full kernels.

**Research reference**: "STOKE: Stochastic Optimization of x86 Binaries" (Schkufza et al., 2013). Adapting to PTX/SASS rather than x86.

**Time estimate**: 2–3 weeks for a prototype. Research-flavored.

---

### 5B. Spectral Methods for Data Locality Analysis

**The idea**: Analyze memory access patterns using the Discrete Fourier Transform to identify periodic reuse patterns that tiling should exploit.

**The math (first principles)**:

An access pattern is a function `addr(t)` from iteration index to memory address. The DFT of this function reveals periodic components: a strong frequency at `f = 1/k` means every `k` iterations, the same cache line is reused.

Optimal tile size for a given loop level = period of the dominant reuse frequency for that level's accesses. This is analytically extractable from the DFT rather than discovered by search.

**Why this is novel**: Nobody (to my knowledge) has applied spectral analysis to tile size selection in tensor compilers. It's a different mathematical lens on the same problem that LLL addresses (Phase 2B), and the two could validate each other.

**Concrete path**:

- For a given kernel, trace memory addresses as a function of iteration index
- Compute FFT
- Dominant frequencies → candidate tile sizes
- Compare against LLL results and beam search results

**Time estimate**: 1 week to prototype. If it works, it's a paper.

---

### 5C. Information-Theoretic Lower Bounds

**The idea**: Use communication complexity theory to prove *lower bounds* on data movement for a given computation. These bounds are independent of any specific schedule — they tell you the minimum possible memory traffic.

**The math**:

For matrix multiplication `C = A × B` with `A` an `M×K` matrix and `B` a `K×N` matrix, using a cache of size `S`:

```
minimum_data_movement ≥ Ω(M·N·K / √S)
```

This is the Hong-Kung bound (1981), proven via a pebble game on the computation DAG.

**Why this matters**: If your best schedule achieves `X` bytes of data movement and the lower bound is `X/2`, you know you're within 2x of optimal. If the bound is `X/100`, there's massive room for improvement. This guides where to invest optimization effort.

**Concrete path**:

- Compute Hong-Kung bounds for each kernel in your workload
- Compare against actual data movement (measurable via `ncu`)
- Focus optimization effort on kernels with the largest gap between actual and theoretical minimum

**Time estimate**: 1 week for the analysis. No implementation needed — this is a diagnostic tool.

---

### 5D. Automatic Differentiation of the Cost Model

**The idea**: If your cost model (Phase 0A) is differentiable with respect to schedule parameters, you can use gradient descent instead of discrete search.

**The math**:

Make tile sizes and other schedule parameters continuous (relaxation). Define:

```
cost(θ) = compute_cycles(θ) + memory_cycles(θ) + launch_overhead(θ)
```

where `θ = (tile_size_1, tile_size_2, ..., loop_order_as_softmax, ...)`.

If each component is differentiable (or has a differentiable surrogate), compute `∇_θ cost(θ)` via autodiff and descend. Round to integers at the end.

**This is essentially a continuous version of Phase 4A** (convex relaxation), but more general: it doesn't require the objective to be convex, just differentiable. Use Adam or L-BFGS to find local optima, run from multiple initializations.

**Advantage over beam search**: Gradient descent in a continuous space is dramatically more sample-efficient than discrete search. Instead of 10,000 benchmarks, you might need 100 gradient steps.

**Limitation**: The landscape may have many local optima. Rounding artifacts. Some schedule parameters are inherently discrete (fusion yes/no) and don't relax cleanly.

**Time estimate**: 1–2 weeks.

---

## Summary: Execution Order

| Priority | Phase | Technique | Type | Time |
|----------|-------|-----------|------|------|
| **NOW** | 0A | Hardware microbenchmarking | Engineering | 1–2 weeks |
| **NOW** | 0B | Instrument beam search | Engineering | 2–3 days |
| **HIGH** | 1A | E-graphs (equality saturation) | Math + Engineering | 2–3 weeks |
| **HIGH** | 1B | Abstract interpretation (cost bounds) | Math | 1–2 weeks |
| **HIGH** | 1C | Learned cost model (Bayesian opt) | ML + Engineering | 2–3 weeks |
| **HIGH** | 2A | Polyhedral legality (`isl`) | Math + Engineering | 2–3 weeks |
| **HIGH** | 2B | LLL lattice reduction for tiling | Math | 1–2 weeks |
| **MEDIUM** | 2C | SMT solvers for critical kernels | Engineering | 1–2 weeks/kernel |
| **MEDIUM** | 3A | Orin unified memory cost model | Engineering | 2–3 weeks |
| **MEDIUM** | 3B | Orin-specific fusion heuristics | Engineering | 1–2 weeks |
| **MEDIUM** | 4A | Convex relaxation | Math | 1 week |
| **MEDIUM** | 5C | Information-theoretic lower bounds | Math (diagnostic) | 1 week |
| **LOWER** | 5B | Spectral methods for locality | Math (novel) | 1 week |
| **LOWER** | 5D | Autodiff of cost model | Math + ML | 1–2 weeks |
| **LOWER** | 5A | STOKE-style superoptimization | Research | 2–3 weeks |
| **LOWER** | 4B | Gröbner bases (polynomial aliasing) | Math (research) | 2–3 weeks |
| **LONG-TERM** | 4C | Category-theoretic correctness | Research | Ongoing |
| **LONG-TERM** | 4D | Lean 4 verification of rewrites | Research | Ongoing |

---

## Dependencies Between Phases

```
0A (HW model) ──→ 1B (abstract interp) ──→ 1C (learned model)
                │                              │
                ├──→ 2A (polyhedral) ──────────┤
                │                              │
                ├──→ 2B (LLL tiling) ──────────┤
                │                              ▼
                ├──→ 2C (SMT) ──────────→ 3A (Orin cost model)
                │                              │
                └──→ 3B (Orin fusion) ─────────┘
                
0B (instrument) ──→ tells you which of 1A–2C to prioritize

1A (e-graphs) is independent — can start immediately in parallel with 0A
4D (Lean) can start immediately on simple rewrites
5C (info-theoretic bounds) can start immediately as diagnostic
```

---

## What Success Looks Like

**Near-term (3 months)**: TinyGrad with e-graph-based rewrite + abstract interpretation pruning + polyhedral legality generates kernels within 90% of TensorRT performance on standard models, with 10x less search time.

**Medium-term (6 months)**: Orin-specific cost model + LLL tiling + SMT-solved critical kernels means TinyGrad *beats* TensorRT on Orin for the specific workloads Saronic cares about (YOLOv8n, depth estimation, MOT).

**Long-term (12+ months)**: Formally verified rewrite rules (Lean 4) + categorical IR design make TinyGrad the most mathematically principled tensor compiler in existence, with correctness guarantees no other compiler can match. This is the pitch for safety-critical autonomous systems — not just "fast" but "provably correct and fast."

---

## Open Research Questions

- Has anyone applied LLL lattice reduction to GPU tile selection? If not, this is a publishable result.
- Can spectral analysis (5B) and LLL (2B) be unified? They're both extracting periodicity from access patterns, just with different mathematical tools.
- What's the tightest known communication complexity bound for fused attention (FlashAttention-style)? If we can prove it's communication-optimal, that's a strong result.
- Can e-graph extraction (1A) be made Orin-aware by plugging the unified memory cost model (3A) into the extraction cost function?
- Is there a polynomial-time algorithm for optimal fusion on DAGs with bounded treewidth? Most inference graphs have low treewidth.
- Can abstract interpretation (1B) be made precise enough to replace benchmarking entirely for simple kernels? What's the theoretical limit on interval width?