# Code Audit: libsbf-rs Formal Verification

**Date:** 2026-03-27
**Scope:** `external/libsbf-rs/formal-verification/` — sbf-core Rust crate, 4 Lean proof modules, Aeneas pipeline, production integration
**Branch:** `going-for-gold`

---

## Verdict: Ship it

The formal verification of `sbf-core` is well-structured, the proofs are non-vacuous, and the production crate genuinely delegates to the verified functions. Two issues worth flagging and a handful of nits.

---

## What's good

1. **Production integration is real.** The main `libsbf-rs` `Cargo.toml` depends on `sbf-core` at path. Both `parse_message()` and `parse_datagram()` in `src/parser.rs` call `sbf_core::frame_block()` directly and use its `FramedBlock` ranges for all slice indexing. The proofs actually protect production code.

2. **No extra `sorry`s.** Confirmed exactly 2, both in `Proofs/Models.lean` (lines 63, 83) for CRC polynomial equivalence. Everything else is machine-checked.

3. **Key safety theorem is strong.** `frame_block_ok_bounds` proves 7 conjuncts on the `Ok` path — `crc_start ≤ block_end ≤ buf.len`, exact offset equalities, and length invariants. Not vacuous: preconditions are just the Rust allocation invariant (`buf.len + 8 ≤ usize::MAX`).

4. **Correctness proofs go both directions.** `is_sync_spec` is a true iff. `find_sync_correctness` + `find_sync_minimal` together characterize `find_sync` as returning the *first* `$@` occurrence. These aren't just "it returns ok" statements.

5. **`block_id_roundtrip`** uses `bv_decide` on the 16-bit bitvector identity — clean and correct (13 + 3 = 16 bits).

6. **README and DO-333 traceability matrix** are thorough and accurate against the actual theorems.

---

## Issues

### Issue 1 (Medium): `consume_loop_terminates` is a placeholder

The `consume_loop_pure` function in `Proofs/Models.lean` (line ~97) returns `([], buf)` for all non-empty inputs — it's a stub, not an actual recursive model. The "termination" proof is trivially true for a function that doesn't recurse. The theorem name overclaims.

The README correctly describes this as "a start" but the theorem statement itself is misleading. Either rename to `consume_loop_stub_terminates` or implement the actual recursive model.

### Issue 2 (Low): `consume_step` Skip semantic — doc gap

The `consume_step` model maps `NoSync` → `Skip` (advance 1 byte). The production `SbfParser::consume` in `src/parser.rs` drains `0..1` for all error variants (InvalidCRC, InvalidHeader, InvalidPayload, SyncNotFound). The semantics actually agree — no bug — but `consume_step` doesn't model the fact that on `Yield`, the production parser consumes `f.block_end` bytes (which includes noise before sync). A doc comment on `consume_step` noting this would prevent future confusion.

---

## Nits

### Determinism proofs are trivial

`consume_step_deterministic` and `frame_block_deterministic` in `Proofs/Streaming.lean` just exploit `ok.inj` on `h1 ▸ h2`. They follow from Lean being a pure functional language — they aren't proving absence of hidden state, just that the `ok` constructor is injective. The README calls them "functional purity" proofs, which is a stretch.

### PVT model theorems are disconnected from the Rust code

The `parse_pvt_header_*` family in `Proofs/Models.lean` proves properties of a hand-written Lean definition, not the Aeneas-generated code. There's no theorem linking `parse_pvt_header` to any function in `SbfCore/Funs.lean`. They're correct as standalone specs but there's no chain of trust to the Rust implementation. The README should note this explicitly.

### `consume_step_total` referenced in README but doesn't exist by that name

README row 18 references `consume_step_total`. The actual totality for `consume_step` is obtained indirectly through `consume_step_exhaustive` and the underlying `frame_block_total`. Minor README inaccuracy — either add a `consume_step_total` wrapper theorem or fix the README.

### Missing `block_revision_spec`

`block_number_spec` gives the exact equation (`block_number id = ok (id &&& 8191)`). There's no corresponding `block_revision_spec` — only `block_revision_bounded`. The roundtrip theorem covers it indirectly but a direct spec would be symmetric.

### Tactic fragility

Several proofs use long `step as ⟨_, _⟩` chains that mirror the Aeneas-generated monadic bind structure. If the generated code changes (e.g., Aeneas reorders binds or a new version changes the WP encoding), these proofs will break. This is inherent to the approach, not a fixable flaw, but worth noting for maintenance — re-running Aeneas will likely require proof touch-ups.

---

## Sorry audit

```
$ grep -rn sorry Proofs/
Proofs/Models.lean:63:  sorry
Proofs/Models.lean:83:  sorry -- Full proof requires loop induction connecting implementation to pure model
```

**2 sorry total.** Both are CRC polynomial model theorems:
- `crc16_xmodem_inner_bit_spec` — inner loop body matches `crc16_xmodem_pure_bit`
- `crc16_xmodem_poly_equiv` — full implementation = pure functional CRC model

These require BitVec loop induction connecting U16 arithmetic to the pure model. Hard proofs, reasonable to defer. No sorry anywhere else.

---

## Vacuous truth check

| Theorem | Precondition | Satisfiable? |
|---------|-------------|-------------|
| `parse_header_some_when_long` | `6 ≤ Slice.len bytes` | Yes — any ≥6 byte slice |
| `frame_block_ok_bounds` | `buf.len + 8 ≤ Usize.max` | Yes — Rust allocation invariant |
| `locate_block_ok_bounds` | `buf.len + 6 ≤ Usize.max` | Yes — same |
| `crc_is_valid_spec` | `2 ≤ Slice.len block` | Yes — any ≥2 byte slice |
| `consume_step_yields_bounds` | `buf.len + 8 ≤ Usize.max` | Yes |
| `consume_step_empty` | `Slice.len buf = 0` | Yes — empty slice |

All preconditions checked. No vacuous truths found.

---

## Branch coverage

| Function | Branches | Theorems covering |
|----------|---------|-------------------|
| `is_sync` | true, false | `is_sync_total`, `is_sync_spec` (iff) |
| `find_sync` | Some, None | `find_sync_correctness`, `find_sync_minimal` (both cases) |
| `parse_header` | Some, None | `parse_header_none_when_short`, `parse_header_some_when_long` |
| `length_is_valid` | true, false | `length_is_valid_iff` (iff) |
| `crc_is_valid` | true, false, short | `crc_is_valid_false_when_short`, `crc_is_valid_spec` |
| `locate_block` | NoSync, Incomplete, InvalidLength, Ok | `locate_block_total`, `locate_block_ok_bounds` |
| `frame_block` | NoSync, Incomplete, InvalidLength, InvalidCrc, Ok | `frame_block_total`, `frame_block_ok_bounds` |
| `consume_step` | Yield, NeedMore, Skip | `consume_step_exhaustive`, `consume_step_yields_bounds`, `consume_step_skip_nonempty`, `consume_step_empty` |
| `crc16_xmodem` | empty, non-empty | `crc16_xmodem_empty`, `crc16_xmodem_no_error` |
| `block_number` | — (pure mask) | `block_number_spec`, `block_number_bounded` |
| `block_revision` | — (pure mask) | `block_revision_bounded`, `block_id_roundtrip` |

All 11 functions have at least one totality/no-error theorem. All branch variants of enum-returning functions are covered.

---

## Production faithfulness

The production `src/parser.rs` calls `sbf_core::frame_block()` directly (line ~79 and ~444). All byte-range arithmetic (`f.payload_start..f.block_end`) comes from the verified `FramedBlock` struct — no manual index calculations in the production code.

**Drift risk:** There is no automated CI check that sbf-core functions match production. Currently manual audit only. The handoff doc recommends a diff script or CI check — this should be prioritized.

sbf-core is a Cargo workspace member (`Cargo.toml` line 22: `sbf-core = { path = "./formal-verification/sbf-core" }`), so Rust compilation will catch function signature drift. However, if someone copies logic into the production crate instead of calling sbf-core, the proofs silently stop applying.

---

## Summary table

| Area | Grade | Notes |
|------|-------|-------|
| Production integration | **A** | sbf-core is a real Cargo dep, both parsers delegate to it |
| Proof quality | **A-** | Strong specs, non-vacuous, 2 understandable sorry |
| Sorry audit | **Pass** | Exactly 2, both CRC polynomial model, both in Models.lean |
| Vacuous truth check | **Pass** | All preconditions satisfiable |
| Branch coverage | **A-** | All enum variants covered; `consume_loop` is a stub |
| README accuracy | **B+** | `consume_step_total` name mismatch, determinism overclaimed |
| Drift risk | **B** | No automated sbf-core ↔ production diff check |
| DO-333 traceability | **A** | Matrix is thorough and matches actual theorems |

---

## Additional independent review notes

This section is an additive second pass so the original audit above remains intact.

### Additional findings

#### Finding A (Medium): `sbf-core` is not currently enforced as `no_std`

The review handoff calls out `no_std` compatibility as a requirement for `sbf-core`, and the production crate itself uses `#![cfg_attr(not(feature = "std"), no_std)]`. However, `formal-verification/sbf-core/src/lib.rs` does not currently declare `#![no_std]` or an equivalent gated attribute.

That is not a proof soundness issue, but it is a real packaging/integration gap: the extracted crate can silently drift into `std` usage without CI or the compiler enforcing the intended embedded boundary.

#### Finding B (Medium): README DO-333 / tool-qualification language is stronger than the evidence shown

The README's traceability matrix is useful, but the FM.5 row marks tool qualification as complete based on Lean's small kernel and Aeneas being peer-reviewed. That supports trust arguments, not actual DO-330-style tool qualification evidence.

This is primarily a documentation/compliance framing issue, not a code bug. Still, if this material is going in front of certification-minded reviewers, the wording should be tightened.

### Correction to one nit above

The note saying `consume_step_total` does not exist is not correct. There is a theorem with that exact name in `Proofs/Safety.lean`.

The broader point still stands that some README language around the newer characterization theorems is stronger than necessary, but this specific theorem-name mismatch is not an actual issue.

### Independent validation notes

- Confirmed exactly 2 `sorry` sites in `Proofs/Models.lean`, matching the main audit above.
- Confirmed `sbf-core` Rust tests pass: 27 unit tests passed, 0 failed.
- I was not able to independently rerun `lake build` in this checkout as-is because the local ignored `.lake/packages/` directory contains broken symlinks from a prior environment. This appears to be local generated state, not tracked branch content.

### Net assessment from this second pass

The core review conclusion is still positive: the central safety story around `frame_block`, `FramedBlock`, and production parser delegation looks real. The main additions from this pass are:

1. `sbf-core` should not be described as embedded-ready until `no_std` is actually enforced.
2. The consume-loop model remains a placeholder and should not be oversold.
3. The DO-333/tooling language should be presented as traceability/supporting evidence, not as completed qualification.

### Actionable Next Steps (TL;DR Additions)

Based on the initial code review handoff and environment tests, the following improvements should be prioritized for the `going-for-gold` branch:
1. **Upstream Aeneas Patches**: The `aeneas-patches/` directory contains two critical fixes for OCaml `Stack_overflow` and `Failure` exceptions. These should be submitted as PRs to the `aeneasverif/aeneas` repository to benefit the ecosystem and remove local maintenance burden.
2. **Automate Re-extraction**: The Charon/Aeneas pipeline is currently manual. A `regenerate.sh` script should be created to automate running Charon and Aeneas, ensuring absolute paths are used (to avoid Charon path resolution bugs).
3. **Automate Drift Detection**: As highlighted above, a CI check or diff script is needed to strictly enforce that `sbf-core` function bodies remain perfectly identical to the production counterparts, ensuring the proofs continuously apply to the shipping code.
