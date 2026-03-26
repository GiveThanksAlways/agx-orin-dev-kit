# Lean Proof Handoff: Finish the Four `sorry` Theorems

**Target file**: `verification/libsbf/Proofs/SbfCoreProofs.lean`

This document explains everything an AI agent needs to:
1. Understand the project and its current state.
2. Reproduce the build from scratch.
3. Replace the four `sorry` placeholders with complete Lean 4 proofs.

---

## 1. Project Overview

We have a formal verification pipeline for the Septentrio Binary Format (SBF) GPS parser:

```
sbf-core (pure Rust, zero deps)
      │
      ▼  (Charon)
sbf_core.llbc          (510 KB IR)
      │
      ▼  (Aeneas)
SbfCore/Funs.lean      (auto-generated, do not edit)
SbfCore/Types.lean     (auto-generated, do not edit)
      │
      ▼  (hand-written)
Proofs/SbfCoreProofs.lean   ← YOU are working here
```

The tool chain is:
- **Rust** source: `verification/libsbf/sbf-core/src/lib.rs`
- **Charon**: converts Rust → LLBC (Low-Level Borrow Calculus)
- **Aeneas**: converts LLBC → Lean 4 (auto-generates pure functional model)
- **Lake**: the Lean package manager, builds everything

---

## 2. Quick Build Verification

```bash
cd /home/agent/agx-orin-dev-kit/verification/libsbf
lake build
# Expected: Build completed successfully (1628 jobs)
# There will be 4 warning lines saying "declaration uses 'sorry'"
# That is the current state — these are the proofs you must finish.
```

If `lake build` fails entirely, something is broken. The 4 `sorry` warnings are expected and harmless for all other theorems.

---

## 3. Environment and Paths

| Item | Path |
|------|------|
| Lean toolchain | `leanprover/lean4:v4.28.0-rc1` (in `verification/libsbf/lean-toolchain`) |
| Aeneas Lean library | `external/aeneas/backends/lean/` |
| WP lemmas | `external/aeneas/backends/lean/Aeneas/Std/WP.lean` |
| Scalar tactics | `external/aeneas/backends/lean/Aeneas/Std/Scalar/` |
| Proof file | `verification/libsbf/Proofs/SbfCoreProofs.lean` |
| Generated functions | `verification/libsbf/SbfCore/Funs.lean` |
| Generated types | `verification/libsbf/SbfCore/Types.lean` |
| Lake packages | Symlinked from `external/aeneas/tests/lean/.lake/packages/` |

The `open` imports at the top of the proof file are:
```lean
open Aeneas Aeneas.Std Result ControlFlow Error sbf_core WP
```

---

## 4. Key Aeneas Proof Primitives

### 4.1 WP-style specifications (the `⦃ ... ⦄` notation)

Aeneas uses a Weakest Precondition style. A spec like:
```lean
f args ⦃ r => P r ⦄
```
means: `f args` terminates with `ok r` for some `r`, and `P r` holds.

### 4.2 `spec_imp_exists` — extract `= ok r` from a WP proof

```lean
theorem spec_imp_exists {m : Result α} {P : Post α} :
  spec m P → ∃ y, m = ok y ∧ P y
```

Usage pattern (seen throughout the existing proofs):
```lean
obtain ⟨v, hv, _⟩ := spec_imp_exists (Slice.index_usize_spec data i (by scalar_tac))
-- hv : Slice.index_usize data i = ok v
```

### 4.3 `step` tactic

The `step` tactic resolves one step of the WP computation. Use it in sequence to unfold a `do` chain:
```lean
unfold some_function
step as ⟨x, hx⟩   -- resolves the first `← ...` bind
step as ⟨y, hy⟩   -- resolves the next bind
```
Or `step*` to resolve all remaining steps automatically.

### 4.4 `loop.spec_decr_nat` — prove a `loop` terminates

This is the **core tool** for the 4 sorry theorems. Full signature:

```lean
-- In external/aeneas/backends/lean/Aeneas/Std/WP.lean
theorem loop.spec_decr_nat {α : Type u} {β : Type v}
  (measure : α → Nat)
  (inv : α → Prop)
  (post : β → Prop)
  (body : α → Result (ControlFlow α β)) (x : α)
  (hBody : ∀ x, inv x → body x ⦃ r =>
    match r with
    | .done y => post y
    | .cont x' => inv x' ∧ measure x' < measure x ⦄)
  (hInv : inv x) :
  loop body x ⦃ post ⦄
```

To use it:
1. Pick a `measure : α → Nat` that decreases each iteration.
2. Pick an `inv : α → Prop` that is preserved each iteration.
3. Prove each case of `body`'s branching maintains the invariant/measure.
4. Show `inv` holds for the initial state.

### 4.5 Useful scalar tactics

- `scalar_tac` — discharges linear arithmetic goals over scalar types (`Usize`, `U16`, etc.)
- `scalar_decr_tac` — proves `measure x' < measure x` goals from loop bounds
- `simp [scalar_tac_simps]` — normalises scalar value expressions

---

## 5. Auto-Generated Loop Definitions (from `SbfCore/Funs.lean`)

### 5.1 `find_sync` — scan for `$@` preamble

```lean
-- Loop body: state = Usize (the index i)
def find_sync_loop.body (data : Slice U8) (i : Usize)
    : Result (ControlFlow Usize (Option Usize)) := do
  let i1 ← i + 1#usize
  let i2 := Slice.len data
  if i1 < i2 then
    let i3 ← Slice.index_usize data i
    if i3 = 36#u8 then
      let i4 ← Slice.index_usize data i1
      if i4 = 64#u8 then ok (done (some i)) else ok (cont i1)
    else ok (cont i1)
  else ok (done none)

def find_sync_loop (data : Slice U8) (i : Usize) : Result (Option Usize) :=
  loop (fun i1 => find_sync_loop.body data i1) i

def find_sync (data : Slice U8) : Result (Option Usize) := do
  let i := Slice.len data
  if i < 2#usize then ok none
  else find_sync_loop data 0#usize
```

Key observations:
- State type `α = Usize` (just the index).
- Every `cont` path does `i1 ← i + 1#usize` then returns `cont i1`.
- Measure: `(Slice.len data).val - i.val` — decreases by 1 each `cont`.
- Invariant: `i.val ≤ (Slice.len data).val`.

### 5.2 `crc16_xmodem` inner loop — process one bit

```lean
-- Loop body: state = U16 × Usize (crc, bit). Runs bit from 0 to 7.
def crc16_xmodem_loop0_loop0.body (crc : U16) (bit : Usize)
    : Result (ControlFlow (U16 × Usize) U16) := do
  if bit < 8#usize then
    let i ← lift (crc &&& 32768#u16)
    let crc1 ← if i != 0#u16 then
        let i1 ← crc <<< 1#i32; ok (i1 ^^^ CRC16_XMODEM_POLY)
      else crc <<< 1#i32
    let bit1 ← bit + 1#usize
    ok (cont (crc1, bit1))
  else ok (done crc)

def crc16_xmodem_loop0_loop0 (crc : U16) (bit : Usize) : Result U16 :=
  loop (fun (crc1, bit1) => crc16_xmodem_loop0_loop0.body crc1 bit1) (crc, bit)
```

Key observations:
- State type `α = U16 × Usize`.
- Every `cont` path increments `bit` by 1; terminates when `bit ≥ 8`.
- Measure: `fun (_, bit) => 8 - bit.val` (cast to `Nat`).
- Invariant: `fun (_, bit) => bit.val ≤ 8`.
- `lift` is **always pure**: `lift x = ok x` (no failure path).

### 5.3 `crc16_xmodem` outer loop — process one byte

```lean
-- Loop body: state = U16 × Usize (crc, i). Iterates over bytes.
def crc16_xmodem_loop0.body (data : Slice U8) (crc : U16) (i : Usize)
    : Result (ControlFlow (U16 × Usize) U16) := do
  let i1 := Slice.len data
  if i < i1 then
    let i2 ← Slice.index_usize data i
    let i3 ← lift (UScalar.cast .U16 i2)
    let i4 ← i3 <<< 8#i32
    let crc1 ← lift (crc ^^^ i4)
    let crc2 ← crc16_xmodem_loop0_loop0 crc1 0#usize   -- inner loop call
    let i5 ← i + 1#usize
    ok (cont (crc2, i5))
  else ok (done crc)

def crc16_xmodem_loop0 (data : Slice U8) (crc : U16) (i : Usize) : Result U16 :=
  loop (fun (crc1, i1) => crc16_xmodem_loop0.body data crc1 i1) (crc, i)

@[reducible]
def crc16_xmodem (data : Slice U8) : Result U16 :=
  crc16_xmodem_loop0 data 0#u16 0#usize
```

Key observations:
- State type `α = U16 × Usize`.
- Every `cont` path increments `i` by 1; terminates when `i ≥ Slice.len data`.
- Measure: `fun (_, i) => (Slice.len data).val - i.val`.
- Invariant: `fun (_, i) => i.val ≤ (Slice.len data).val`.
- The inner loop (`crc16_xmodem_loop0_loop0`) must be shown total (always returns `ok`) in the body case — use `crc16_xmodem_inner_no_error` as a helper lemma.

### 5.4 `crc_is_valid` — the short-case is already proved; long case needs `crc16_xmodem`

```lean
def crc_is_valid (block : Slice U8) (header : SbfHeader) : Result Bool := do
  let i := Slice.len block
  if i < 2#usize then ok false
  else
    let covered ←
      core.slice.index.Slice.index
        (core.slice.index.SliceIndexRangeFromUsizeSlice U8) block
        { start := 2#usize }
    let i1 ← crc16_xmodem covered
    ok (i1 = header.crc)
```

### 5.5 `locate_block` — uses `find_sync`, `parse_header`, `length_is_valid`

```lean
def locate_block (buf : Slice U8) : Result LocateResult := do
  let o ← find_sync buf
  match o with
  | none => ok LocateResult.NoSync
  | some off =>
    let i := Slice.len buf
    let i1 ← off + MIN_BLOCK_SIZE
    if i < i1 then ok LocateResult.Incomplete
    else
      let i2 ← off + 2#usize
      let i3 ← off + 8#usize
      let header_bytes ←
        core.slice.index.Slice.index
          (core.slice.index.SliceIndexRangeUsizeSlice U8) buf
          { start := i2, «end» := i3 }
      let o1 ← parse_header header_bytes
      match o1 with
      | none => ok LocateResult.Incomplete
      | some h =>
        let b ← length_is_valid h.length
        if b then
          let i4 ← lift (UScalar.cast .Usize h.length)
          ok (LocateResult.Ok off i4)
        else ok LocateResult.InvalidLength
```

---

## 6. Current Proof File State

The file `Proofs/SbfCoreProofs.lean` currently has 16 theorems.

**12 are fully proved (no sorry)**:
- `is_sync_total`, `is_sync_no_error`
- `parse_header_none_when_short`, `parse_header_some_when_long`, `parse_header_no_error`, `parse_header_total`
- `length_is_valid_iff`, `length_is_valid_no_error`
- `block_number_spec`, `block_number_bounded`
- `block_revision_bounded`
- `crc_is_valid_false_when_short`

**4 have `sorry`** (lines 166, 172, 178, 186):

```lean
theorem find_sync_no_error (data : Slice U8) :
    ∃ r, find_sync data = ok r := by sorry

theorem crc16_xmodem_no_error (data : Slice U8) :
    ∃ crc, crc16_xmodem data = ok crc := by sorry

theorem crc_is_valid_no_error (block : Slice U8) (header : SbfHeader) :
    ∃ b, crc_is_valid block header = ok b := by
  by_cases h : Slice.len block < 2#usize
  · exact ⟨false, crc_is_valid_false_when_short block header h⟩
  · sorry    -- ← only this branch needs work

theorem locate_block_no_error (buf : Slice U8) :
    ∃ r, locate_block buf = ok r := by sorry
```

---

## 7. Proof Strategy — Step by Step

Work in this order (each builds on the previous):

### Step 1: `crc16_xmodem_inner_no_error` (new helper lemma)

Prove the inner loop is total. Use `loop.spec_decr_nat` directly:

```lean
-- Helper: inner CRC loop is total for any starting bit index ≤ 8
theorem crc16_xmodem_inner_no_error (crc : U16) (bit : Usize)
    (hbit : bit.val ≤ 8) :
    crc16_xmodem_loop0_loop0 ⦃ _ => True ⦄ := by
  -- Equivalently, prove ∃ r, crc16_xmodem_loop0_loop0 crc bit = ok r
  sorry
```

The WP version is more useful here. To prove termination, apply `loop.spec_decr_nat`:

```lean
theorem crc16_xmodem_inner_total (crc0 : U16) (bit0 : Usize)
    (hbit0 : bit0.val ≤ 8) :
    crc16_xmodem_loop0_loop0 crc0 bit0 ⦃ _ => True ⦄ := by
  unfold crc16_xmodem_loop0_loop0
  simp only [bind_ok]
  apply loop.spec_decr_nat
       (measure := fun (_, bit) => 8 - bit.val)
       (inv    := fun (_, bit) => bit.val ≤ 8)
       (post   := fun _ => True)
  · intro ⟨crc, bit⟩ hinv
    unfold crc16_xmodem_loop0_loop0.body
    simp only [bind_ok]
    by_cases hlt : bit < 8#usize
    · -- cont branch: bit increments
      simp only [hlt, ↓reduceIte]
      -- lift is pure, <<< and ^^^ succeed by scalar_tac
      step as ⟨i, _⟩     -- lift (crc &&& ...)
      step as ⟨crc1, _⟩  -- the if/else shift+xor
      step as ⟨bit1, _⟩  -- bit + 1
      simp only [ControlFlow.cont]
      exact ⟨by scalar_tac, by scalar_tac⟩
    · -- done branch
      simp only [hlt, ↓reduceIte]
      trivial
  · exact hbit0
```

**Notes on the `cont` branch sub-goals**:
- `inv (crc1, bit1)` reduces to `bit1.val ≤ 8`. Since `bit1 = bit + 1` and `bit.val < 8`, `scalar_tac` closes it.
- `measure (crc1, bit1) < measure (crc, bit)` reduces to `8 - bit1.val < 8 - bit.val`. Since `bit1.val = bit.val + 1`, `scalar_tac` closes it.
- All arithmetic operations (`<<<`, `^^^`, `+`) succeed because `scalar_tac` can show the results are in range.

Once you have the WP version, get the existential form:
```lean
theorem crc16_xmodem_inner_no_error (crc : U16) (bit : Usize)
    (hbit : bit.val ≤ 8) :
    ∃ r, crc16_xmodem_loop0_loop0 crc bit = ok r :=
  spec_imp_exists (crc16_xmodem_inner_total crc bit hbit) |>.imp (fun _ ⟨h, _⟩ => ⟨h⟩)
```
Or more simply:
```lean
  obtain ⟨r, hr, _⟩ := spec_imp_exists (crc16_xmodem_inner_total crc bit hbit)
  exact ⟨r, hr⟩
```

### Step 2: `find_sync_no_error`

```lean
theorem find_sync_loop_total (data : Slice U8) (i : Usize)
    (hi : i.val ≤ (Slice.len data).val) :
    find_sync_loop data i ⦃ _ => True ⦄ := by
  unfold find_sync_loop
  simp only [bind_ok]
  apply loop.spec_decr_nat
       (measure := fun i => (Slice.len data).val - i.val)
       (inv    := fun i => i.val ≤ (Slice.len data).val)
       (post   := fun _ => True)
  · intro i hinv
    unfold find_sync_loop.body
    by_cases hlt : i + 1#usize < Slice.len data
    · -- i + 1 < len: cont branch
      step as ⟨i1, hi1⟩   -- i + 1#usize
      simp only [hlt, ↓reduceIte]
      -- Two slice accesses: i and i+1
      obtain ⟨b0, hb0, _⟩ := spec_imp_exists (Slice.index_usize_spec data i (by scalar_tac))
      obtain ⟨b1, hb1, _⟩ := spec_imp_exists (Slice.index_usize_spec data i1 (by scalar_tac))
      simp only [hb0, hb1, bind_ok]
      split_ifs
      · -- found $@: done
        trivial
      · -- cont i1
        exact ⟨by scalar_tac, by scalar_tac⟩
      · -- cont i1
        exact ⟨by scalar_tac, by scalar_tac⟩
    · -- i + 1 >= len: done
      push_neg at hlt
      step as ⟨i1, hi1⟩
      simp only [show ¬(i1 < Slice.len data) from by scalar_tac, ↓reduceIte]
      trivial
  · exact hi

theorem find_sync_no_error (data : Slice U8) :
    ∃ r, find_sync data = ok r := by
  simp only [find_sync]
  by_cases h : Slice.len data < 2#usize
  · simp only [h, ↓reduceIte]; exact ⟨none, rfl⟩
  · push_neg at h
    obtain ⟨r, hr, _⟩ := spec_imp_exists
      (find_sync_loop_total data 0#usize (by scalar_tac))
    exact ⟨r, hr⟩
```

**Notes**:
- The `split_ifs` on the byte comparisons produces three goals: `b0 = 36` and `b1 = 64` (found), `b0 = 36` and `b1 ≠ 64` (cont), `b0 ≠ 36` (cont).
- In both cont sub-goals the invariant/measure follow from `i1 = i + 1` and `i1.val < (Slice.len data).val` (which `scalar_tac` can prove from `hlt`).
- Alternatively, use `step*` on the easy sub-goals and only manually handle the `split_ifs`.

### Step 3: `crc16_xmodem_no_error`

```lean
-- Outer loop WP lemma
theorem crc16_xmodem_outer_total (data : Slice U8) (crc0 : U16) (i0 : Usize)
    (hi0 : i0.val ≤ (Slice.len data).val) :
    crc16_xmodem_loop0 data crc0 i0 ⦃ _ => True ⦄ := by
  unfold crc16_xmodem_loop0
  simp only [bind_ok]
  apply loop.spec_decr_nat
       (measure := fun (_, i) => (Slice.len data).val - i.val)
       (inv    := fun (_, i) => i.val ≤ (Slice.len data).val)
       (post   := fun _ => True)
  · intro ⟨crc, i⟩ hinv
    unfold crc16_xmodem_loop0.body
    by_cases hlt : i < Slice.len data
    · simp only [hlt, ↓reduceIte]
      obtain ⟨byte, hbyte, _⟩ := spec_imp_exists
        (Slice.index_usize_spec data i (by scalar_tac))
      simp only [hbyte, bind_ok, lift]
      -- lift (UScalar.cast .U16 byte) : always ok
      -- i3 <<< 8 : shift result ≤ U16.max by scalar_tac
      -- lift (crc ^^^ i4) : always ok
      step as ⟨crc1_val, _⟩  -- after unfolding all the pure lifts
      -- Now need: crc16_xmodem_loop0_loop0 crc1_val 0 = ok something
      obtain ⟨crc2, hcrc2⟩ := crc16_xmodem_inner_no_error crc1_val 0#usize (by scalar_tac)
      simp only [hcrc2, bind_ok]
      step as ⟨i1, hi1⟩   -- i + 1
      simp only [ControlFlow.cont]
      exact ⟨by scalar_tac, by scalar_tac⟩
    · push_neg at hlt
      simp only [show ¬(i < Slice.len data) from by scalar_tac, ↓reduceIte]
      trivial
  · exact hi0

theorem crc16_xmodem_no_error (data : Slice U8) :
    ∃ crc, crc16_xmodem data = ok crc := by
  simp only [crc16_xmodem]
  obtain ⟨r, hr, _⟩ := spec_imp_exists
    (crc16_xmodem_outer_total data 0#u16 0#usize (by scalar_tac))
  exact ⟨r, hr⟩
```

**Notes on the `cont` branch**:
- `lift (UScalar.cast .U16 byte)` — `lift x = ok x`, always succeeds.
- `i3 <<< 8#i32` — left shift by 8. The result is `U16`; `scalar_tac` can prove it's in range (a `U8` value shifted left by 8 fits in `U16`).
- `lift (crc ^^^ i4)` — XOR, always succeeds.
- You may need `simp only [lift, bind_ok]` to unfold the `lift` definitions before `step` can proceed.
- `scalar_tac` for the measure/invariant sub-goals: `i1.val = i.val + 1` and `i.val < (Slice.len data).val` suffice for both.

### Step 4: `crc_is_valid_no_error` — the long-block branch

```lean
-- The existing sorry branch:
| · -- Slice.len block ≥ 2
  simp only [crc_is_valid, show ¬(Slice.len block < 2#usize) from by push_neg; exact h,
             ↓reduceIte]
  -- The slice operation Slice.index with RangeFrom always succeeds
  -- (the range [2..) is always valid when len ≥ 2)
  -- Need: ∃ covered, core.slice.index.Slice.index ... block {start:=2} = ok covered
  -- Use the spec lemma for RangeFrom indexing, then apply crc16_xmodem_no_error
  sorry
```

The key is that slicing with a `RangeFrom` (`buf[2..]`) always succeeds when `2 ≤ len`. Look for:

```lean
-- Search for this in the Aeneas std library:
core.slice.index.SliceIndexRangeFromUsizeSlice.index.step_spec
-- or try: step as ⟨covered, hcovered⟩  -- may work directly if the slice spec is @[step]
```

A robust approach:
```lean
  -- After the if branch dispatching:
  have hle : ¬(Slice.len block < 2#usize) := by push_neg; exact h
  simp only [crc_is_valid, hle, ↓reduceIte, Std.bind]
  -- Try `step as ⟨covered, hcovered⟩` to resolve the slice operation
  step as ⟨covered, hcovered⟩
  obtain ⟨crc_val, hcrc⟩ := crc16_xmodem_no_error covered
  simp only [hcrc, bind_ok]
  exact ⟨_, rfl⟩
```

If `step` can't resolve the slice, use `spec_imp_exists` with the range-from spec:
```lean
  -- Look up the correct lemma name:
  #check @core.slice.index.SliceIndexRangeFromUsizeSlice.index.spec
  -- or search: example (s : Slice U8) (h : 2 ≤ (Slice.len s).val) :
  --   ∃ t, core.slice.index.Slice.index
  --         (core.slice.index.SliceIndexRangeFromUsizeSlice U8) s {start := 2#usize} = ok t
  --   := ?
```

### Step 5: `locate_block_no_error`

Once the above three are proved, this follows by unfolding and case-splitting:

```lean
theorem locate_block_no_error (buf : Slice U8) :
    ∃ r, locate_block buf = ok r := by
  simp only [locate_block]
  obtain ⟨o, ho⟩ := find_sync_no_error buf
  simp only [ho, bind_ok]
  match o with
  | none =>
    exact ⟨LocateResult.NoSync, rfl⟩
  | some off =>
    simp only
    by_cases hlt : Slice.len buf < off + MIN_BLOCK_SIZE
    · step as ⟨i1, hi1⟩    -- off + MIN_BLOCK_SIZE
      simp only [hlt, ↓reduceIte]
      exact ⟨LocateResult.Incomplete, rfl⟩
    · push_neg at hlt
      step as ⟨i1, hi1⟩    -- off + MIN_BLOCK_SIZE
      simp only [show ¬(Slice.len buf < i1) from by scalar_tac, ↓reduceIte]
      step as ⟨i2, hi2⟩    -- off + 2
      step as ⟨i3, hi3⟩    -- off + 8
      -- Slice header_bytes from buf[i2..i3]
      step as ⟨header_bytes, hheader⟩
      -- parse_header header_bytes
      obtain ⟨o1, ho1⟩ := parse_header_no_error header_bytes
      simp only [ho1, bind_ok]
      match o1 with
      | none => exact ⟨LocateResult.Incomplete, rfl⟩
      | some h =>
        simp only
        obtain ⟨b, hb⟩ := length_is_valid_no_error h.length  -- use existing theorem
        simp only [hb, bind_ok]
        by_cases hvalid : b
        · simp only [hvalid, ↓reduceIte, lift]
          exact ⟨LocateResult.Ok off _, rfl⟩
        · simp only [hvalid, ↓reduceIte]
          exact ⟨LocateResult.InvalidLength, rfl⟩
```

**Notes**:
- `length_is_valid_no_error` already exists in the proof file as a WP theorem. Use `spec_imp_exists` to get the existential, or add a `length_is_valid_no_error'` variant returning `∃ b, length_is_valid h.length = ok b`.
- `lift (UScalar.cast .Usize h.length)` — always pure.

---

## 8. Iterative Development Workflow

The best way to develop these proofs is interactively:

```bash
cd /home/agent/agx-orin-dev-kit/verification/libsbf

# Check a single file quickly
lake env lean Proofs/SbfCoreProofs.lean

# Or build only the Proofs target
lake build Proofs

# Check for errors inline
lake env lean --stdin <<'EOF'
import Aeneas
import SbfCore
open Aeneas Aeneas.Std Result ControlFlow Error sbf_core WP

-- Paste your proof here
EOF
```

When a tactic fails, use `#check`, `#print`, and `simp?` to explore:
```lean
-- Find out what a binder name is:
set_option pp.all false in
#check @Slice.index_usize_spec

-- See what simp lemmas apply:
simp? [crc16_xmodem_loop0_loop0.body]

-- Check if a type annotation is needed:
#check @loop.spec_decr_nat
```

---

## 9. Common Gotchas

1. **`loop` unfolds weirdly**: The `loop` definition is `@[irreducible]` in some configs.
   Use `unfold find_sync_loop; simp only [bind_ok]` before applying `loop.spec_decr_nat`.

2. **`lift` confusion**: `lift x = ok x` — it is always `ok`, not a potential failure.
   You do NOT need a spec lemma for `lift`; just use `simp only [lift]` or `step as ⟨_, _⟩`.

3. **Step count on `cont` branch**: After `apply loop.spec_decr_nat`, the resulting goal for
   `hBody` is `∀ x, inv x → body x ⦃ ...⦄`. When you `intro ⟨crc, i⟩ hinv` and unfold the body,
   the `⦃ r => match r with | .done y => ... | .cont x' => ...⦄` is a WP goal.
   The `step` tactic handles each `← bind` inside the body.

4. **Scalar arithmetic on `Usize` subtraction**: `(Slice.len data).val - i.val` can underflow
   as a `Nat`. Make sure your invariant ensures `i.val ≤ len` so the subtraction is meaningful.
   Then `scalar_tac` (or `omega`) closes the `< ` goals.

5. **`by_cases` on `U16`/`Usize` inequality**: Use `by_cases h : a < b` (using `<`
   directly). Aeneas uses `Decidable` instances for scalar comparisons.

6. **The `⦃ r => ... ⦄` notation**: This is `WP.spec` notation. The outer `r` is the
   result type. Inside `loop.spec_decr_nat`'s `hBody`, the match is on `ControlFlow α β`.

---

## 10. File Dependency Order

To avoid name-collision warnings, add the helper lemmas **before** the sorry theorems in
`Proofs/SbfCoreProofs.lean`, in this order:

```
[existing proved section 1–6 theorems]

-- Section 7: new helpers (replace the current sorry block)
theorem crc16_xmodem_inner_total ...
theorem crc16_xmodem_inner_no_error ...
theorem find_sync_loop_total ...
theorem find_sync_no_error ...       -- replaces sorry
theorem crc16_xmodem_outer_total ...
theorem crc16_xmodem_no_error ...    -- replaces sorry
theorem crc_is_valid_no_error ...    -- replaces sorry (long branch)
theorem locate_block_no_error ...    -- replaces sorry
```

---

## 11. Verifying Completion

When all 4 sorries are removed:

```bash
cd /home/agent/agx-orin-dev-kit/verification/libsbf
lake build
# Expected: Build completed successfully
# Expected: no "declaration uses 'sorry'" warnings
```

Also verify no `#check` or output commands were accidentally left:
```bash
grep -n "sorry\|#check\|#print\|#eval" Proofs/SbfCoreProofs.lean
# Should return nothing
```

---

## 12. What These Proofs Mean (Context for the Reviewer)

These four theorems complete the **totality proof** for the SBF block locator:

| Theorem | What it guarantees |
|--------- |--------------------|
| `find_sync_no_error` | The sync-byte scanner never panics (no index out of bounds, no overflow). |
| `crc16_xmodem_no_error` | The CRC computation always completes (the inner and outer loops always terminate). |
| `crc_is_valid_no_error` | CRC validation always returns ok (not an error). |
| `locate_block_no_error` | The full block locator always produces a result — it is impossible for the function to return `Err(...)`. |

Together with the 12 already-proved theorems, this gives us a machine-checked guarantee that **the SBF parser never panics on any input**, which is a strong safety property for embedded/autonomous navigation software.
