# Code Review Handoff: libsbf-rs Formal Verification

This document is a guide for code-reviewing the formal verification work on Saronic's `libsbf-rs` Septentrio Binary Format parser. All changes live on the `going-for-gold` branch of `external/libsbf-rs`.

---

## 1. What Changed (Overview)

We added a `formal-verification/` directory inside `libsbf-rs` containing:

- A **pure Rust crate** (`sbf-core/`) that isolates the 11 public functions responsible for all byte-level arithmetic in the SBF parser.
- An **auto-generated Lean 4 model** (`SbfCore/`) produced by first running Charon (Rust → LLBC) and then Aeneas (LLBC → Lean).
- **58 hand-written, machine-checked proofs** across 4 Lean modules (`Proofs/`) — plus 2 `sorry` stubs for CRC polynomial equivalence.
- A **DO-333 traceability matrix** in the README mapping each theorem to a formal-methods objective.
- A **Nix flake** (`flake.nix`) that provides a reproducible dev shell with pinned Charon, Aeneas, and Lean toolchain.
- **Aeneas patches** (`aeneas-patches/`) that fix OCaml exceptions on large Rust codebases — candidates for upstream contribution.

### Commit log (master..going-for-gold)

```
0f06274 formal-verification: save aeneas patches for upstream
57e5fe7 feat(formal-verification): 20→60 theorems, close sorry #24, split into 4 modules
f24de69 going-for-gold: 25 proved theorems + 3 attempt models
ade8958 formal-verification: 15→20 theorems — CRC conformance + streaming parser
6812d3f formal-verification: DO-333 compliance — theorems 14-15, traceability matrix
7aeb874 formal-verification: add theorems 11-13, proptest, cleanup
4e77fe8 feat: formal verification of SBF parser via Aeneas + Lean 4
```

---

## 2. File Locations

All paths are relative to `external/libsbf-rs/formal-verification/`.

| Path | What | Edit? |
|------|------|-------|
| `sbf-core/src/lib.rs` | Pure Rust — 11 `pub fn` functions, 27+ tests (unit + proptest) | Review |
| `SbfCore/Types.lean` | Auto-generated Lean types (Aeneas output) | Do not edit |
| `SbfCore/Funs.lean` | Auto-generated Lean function bodies (Aeneas output) | Do not edit |
| `SbfCore/FunsExternal.lean` | External function stubs (Aeneas output) | Do not edit |
| `Proofs/Safety.lean` | 30 theorems: totality, no-error, bounds checking | **Heavy review** |
| `Proofs/Correctness.lean` | 14 theorems: specs, roundtrips, agreement | **Heavy review** |
| `Proofs/Streaming.lean` | 8 theorems: consume_step characterization | **Heavy review** |
| `Proofs/Models.lean` | 8 theorems + 2 sorry: CRC models, PVT parsing | **Heavy review** |
| `lakefile.lean` | Lake build config (requires `aeneas` submodule) | Glance |
| `flake.nix` | Nix dev shell (pins Aeneas at `ff8d980`) | Glance |
| `README.md` | DO-333 traceability, verification boundary, usage | Read first |
| `aeneas-patches/*.patch` | Aeneas crash fixes (Translate.ml, LlbcAstUtils.ml) | Review for upstream |
| `lean-toolchain` | Pins Lean 4 v4.28.0-rc1 | Note |

### Functions under verification (sbf-core)

```rust
pub fn is_sync(bytes: &[u8; 2]) -> bool
pub fn find_sync(data: &[u8]) -> Option<usize>
pub fn crc16_xmodem(data: &[u8]) -> u16
pub fn parse_header(bytes: &[u8]) -> Option<SbfHeader>
pub fn block_number(block_id: u16) -> u16
pub fn block_revision(block_id: u16) -> u16
pub fn length_is_valid(length: u16) -> bool
pub fn crc_is_valid(block: &[u8], header: &SbfHeader) -> bool
pub fn locate_block(buf: &[u8]) -> LocateResult
pub fn frame_block(buf: &[u8]) -> FrameResult
pub fn consume_step(buf: &[u8]) -> ConsumeAction
```

These are the **only** functions that touch raw bytes in libsbf-rs. The production library calls `frame_block` as its entry point; everything else is composed underneath.

---

## 3. Code Review: Rust (`sbf-core`)

Review `sbf-core/src/lib.rs` for:

- **Faithfulness to production**: `sbf-core` must be a faithful extraction of the byte-handling logic from the main `libsbf-rs` crate. Any drift between the two means the proofs don't apply to production.
- **`no_std` compatibility**: The crate should remain `no_std` so it can deploy on embedded targets.
- **Test coverage**: 27+ tests (18 unit, 9 proptest). Check that proptests cover edge cases the proofs don't (e.g., random payloads, malformed headers).
- **Soundness of the verification boundary**: Only `sbf-core` functions are verified. Message deserialization (binrw-based), UDP buffer management, and trait impls live outside this boundary.

---

## 4. Proof Review (Heavy)

This is the most important section. The proofs are the deliverable.

### 4.1 How the proof architecture works

1. **Charon** compiles `sbf-core` from Rust to LLBC (a typed intermediate representation).
2. **Aeneas** translates LLBC into Lean 4 code (`SbfCore/Funs.lean`, `Types.lean`). This is a weakest-precondition (WP) encoding: each Rust function becomes a Lean function returning `Result T Error`, where `Error` means a panic/overflow.
3. **Hand-written proofs** (`Proofs/*.lean`) import the generated model and prove properties. The proofs use Aeneas's `progress` tactic to step through the WP encoding.

Because the Lean model is **auto-generated from Rust source**, the proofs apply to the actual implementation (modulo Aeneas/Charon correctness, which is the TCB).

### 4.2 What to verify in each proof module

**Safety.lean (30 theorems)** — the foundation:
- Every `pub fn` should have a `_total` or `_no_error` theorem proving it never panics and always terminates.
- `frame_block_ok_bounds` is the **key safety theorem**: when `frame_block` returns `Ok`, all byte-range indices are within bounds. This is what prevents buffer overflows in production.
- `consume_step_total` proves the streaming parser always terminates.
- Check that totality proofs cover all branches (especially `find_sync_loop_total` and `crc16_xmodem_outer_total` which prove loop termination via decreasing fuel/index arguments).

**Correctness.lean (14 theorems)** — functional specs:
- `find_sync_correctness` + `find_sync_minimal`: together prove find_sync returns the *first* occurrence of `$@` in the buffer (or none). Check both directions of the iff.
- `is_sync_spec`: bidirectional — `true ↔ (bytes[0] = '$' ∧ bytes[1] = '@')`.
- `crc_is_valid_spec`: CRC validation result equals `(crc16_xmodem(block[2..]) == header.crc)`.
- `block_id_roundtrip`: bit-field extraction roundtrip — `block_number(id) ||| (block_revision(id) <<< 13) = id`. Check the bit widths are correct (13 + 3 = 16).
- `frame_block_locate_block_agreement`: structural agreement between the two main entry points.

**Streaming.lean (8 theorems)** — consume_step characterization:
- `consume_step_exhaustive`: every return value is `Yield`, `NeedMore`, or `Skip`. This is essentially a case analysis — check it's truly exhaustive against the `ConsumeAction` enum.
- `consume_step_deterministic` and `frame_block_deterministic`: same input ⟹ same output. These prove functional purity (no hidden state).
- `consume_step_yields_bounds`: when a `Yield` is returned, all frame byte ranges are in-bounds.

**Models.lean (8 theorems + 2 sorry)** — conformance and domain models:
- `crc16_xmodem_empty`: `crc16_xmodem([]) = 0` (standard CRC-16/XMODEM initial value).
- `crc16_xmodem_poly_value`: CRC polynomial is `0x1021`.
- PVT header parsing theorems (`parse_pvt_header_*`): field extraction matches little-endian byte layout.
- **The 2 `sorry` theorems** (`crc16_xmodem_inner_bit_spec`, `crc16_xmodem_poly_equiv`) attempt to prove that the CRC implementation matches a pure mathematical CRC model. These are the hardest proofs — they require BitVec reasoning and loop induction over U16 XOR/shift. Review the proof *approach* even though they're incomplete.

### 4.3 What to look for (proof quality)

- **Vacuous truths**: A theorem that proves `P → Q` is vacuous if `P` is always false. Check that preconditions in `_spec` theorems are satisfiable. For example, `parse_header_some_when_long` should require `bytes.len ≥ 6`, not `bytes.len ≥ 999`.
- **Weakly stated postconditions**: A theorem that proves "this function returns ok" is weaker than one that also constrains the return value. Check that `_spec` theorems actually say something useful about the output.
- **Missing branches**: If a function has 3 branches (e.g., `ConsumeAction` has `Yield | NeedMore | Skip`), there should be theorems covering all 3. Check `consume_step_*` covers each variant.
- **`sorry` audit**: There should be exactly 2 `sorry` in `Models.lean`, nowhere else. Run `grep -r sorry Proofs/` to confirm. Any additional `sorry` is a red flag.
- **Tactic brittleness**: Proofs using long `simp` chains or `omega` may break if the generated model changes. Note any proofs that seem fragile.
- **Theorem naming**: Names should follow the pattern `<function>_<property>` (e.g., `find_sync_no_error`, `crc_is_valid_spec`). Flag inconsistencies.

### 4.4 Trust assumptions (TCB)

The proofs are only as strong as:
1. **Charon** correctly translates Rust → LLBC (no semantic gaps).
2. **Aeneas** correctly translates LLBC → Lean (WP encoding is faithful).
3. **Lean 4 kernel** is sound.
4. **`sbf-core` matches production**: the functions in `sbf-core/src/lib.rs` must be identical to their counterparts in the main libsbf-rs crate.

Items 1-3 are standard for the Aeneas ecosystem. Item 4 is the biggest practical risk and should be checked manually.

---

## 5. Improvements and Future Work

### Near-term (high value)

- **Close the 2 `sorry` theorems**: `crc16_xmodem_inner_bit_spec` and `crc16_xmodem_poly_equiv` in `Models.lean`. These require BitVec loop induction — consider using Lean's `BitVec` library tactics or an external SMT solver via `bv_omega`.
- **Upstream Aeneas patches**: The two OCaml patches in `aeneas-patches/` fix crash bugs. Submit as PR to `aeneasverif/aeneas` so future users benefit and we can drop local patches.
- **Automate sbf-core ↔ production drift detection**: A CI check (or even a `diff` script) that verifies the functions in `sbf-core/src/lib.rs` match their counterparts in the main crate. Without this, proofs could silently stop applying to production code.
- **Regeneration script**: A single `./regenerate.sh` that runs Charon → Aeneas → deposits output in `SbfCore/`. Currently the pipeline is manual. Document exact commands with absolute paths (Charon's `--dest-file` silently fails with relative paths in v0.1.174).

### Medium-term (extend coverage)

- **Message deserialization proofs**: The binrw-based message parsing (PVTCartesian, PVTGeodetic, etc.) is outside the verification boundary. Aeneas currently can't handle binrw's proc-macro output (causes Stack_overflow). Options:
  - Write pure-Rust deserialization for critical message types and verify those.
  - Wait for Aeneas to improve proc-macro support.
- **Multi-frame streaming invariants**: Prove that calling `consume_step` in a loop over a growing buffer eventually yields all complete frames — i.e., no frames are silently dropped. The `consume_loop_terminates` model in `Models.lean` is a start.
- **Property-based test ↔ proof alignment**: Map each proptest in `sbf-core` to the theorem it informally tests. This creates a DO-333-friendly traceability from test to proof.

### Long-term (Saronic-wide)

- **Extend to other Saronic crates**: The Charon/Aeneas pipeline works on any safe Rust. Candidate crates: `libsbf-rs` main (once binrw is handled), navigation filters, control-law implementations.
- **CI integration**: Run `lake build` in CI to ensure proofs stay valid as `sbf-core` evolves. A failing `lake build` means a proof broke — treat as a blocking CI failure.
- **DO-178C / DO-333 certification package**: The traceability matrix in the README is a start. A full certification package would include:
  - Tool qualification documents for Charon, Aeneas, and Lean (DO-330).
  - Verification plan mapping each requirement to theorems.
  - Test procedures for the Rust code (already partially done with proptest).
- **Lean 4 version pinning strategy**: Currently pinned at `v4.28.0-rc1`. Lean evolves fast — have a plan for upgrading (or staying pinned) as the Aeneas ecosystem moves.

---

## 6. How to Build and Check Proofs

```bash
cd external/libsbf-rs/formal-verification
nix develop   # provides charon, aeneas, elan (Lean)
lake build    # type-checks all proofs — takes ~2 min first time
```

If `lake build` succeeds with no errors, all 58 non-sorry theorems are machine-verified. The 2 `sorry` will produce warnings but not errors.

To check for sorry count:
```bash
grep -rn sorry Proofs/
# Expected: exactly 2 hits, both in Proofs/Models.lean
```

To run Rust tests:
```bash
cd sbf-core && cargo test
# 27+ tests should pass
```

---

## 7. Quick Reference

| Metric | Value |
|--------|-------|
| Theorems (complete) | 58 |
| Theorems (sorry) | 2 |
| Proof modules | 4 (Safety, Correctness, Streaming, Models) |
| Rust functions verified | 11 (100% of sbf-core pub fns) |
| Rust tests | 27+ (18 unit + 9 proptest) |
| Lean version | v4.28.0-rc1 |
| Aeneas commit | `ff8d980` |
| Branch | `going-for-gold` |
| Key safety theorem | `frame_block_ok_bounds` |
