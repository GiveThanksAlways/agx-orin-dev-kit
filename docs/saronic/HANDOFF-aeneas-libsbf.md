# Handoff: Aeneas + Lean Formal Verification of libsbf-rs

## Goal

Use Aeneas to translate Saronic's `libsbf-rs` (Septentrio Binary Format GPS/GNSS parser, pure safe Rust, `no_std`) into Lean 4, then write machine-checked proofs of parser safety properties.

**IMPORTANT: Before following the detailed plan in `docs/saronic/prompt-lean.md`, you must complete the sanity-check steps below.** The previous agent jumped ahead into patching Aeneas before confirming the baseline toolchain even builds. Back up and verify each step works before making changes.

---

## Platform

- **Nvidia Jetson AGX Orin 64GB**, `aarch64-linux`, NixOS
- Nix 2.31.2 with flakes enabled
- Everything stays **local** — no pushing, no remote branches, stealth mode

## Workspace Layout

```
agx-orin-dev-kit/
├── external/
│   ├── aeneas/          # git submodule — aeneasverif/aeneas (currently clean, commit ff8d980)
│   ├── libsbf-rs/       # git submodule — saronic-technologies/libsbf-rs (commit 0dfa5ab)
│   └── ...
├── verification/
│   └── libsbf/          # Lean 4 project scaffold (created but NOT verified working)
├── docs/saronic/
│   ├── prompt-lean.md   # Detailed plan for ALL Saronic crates — READ AFTER sanity checks pass
│   └── lean-exploration.md  # Background research doc
└── .gitmodules          # libsbf-rs registered as submodule
```

## The Pipeline

```
Rust source  →  Charon (rustc driver)  →  .llbc (JSON IR)  →  Aeneas  →  Lean 4 code
```

Both **Charon** and **Aeneas** live in the `aeneasverif/aeneas` repo (monorepo). They can be run via:
- `nix run github:aeneasverif/aeneas#charon -- ...` (Charon from upstream)
- `nix run github:aeneasverif/aeneas -- ...` (Aeneas from upstream)
- Or built from the local clone: `nix build ./external/aeneas#charon` / `nix build ./external/aeneas`

---

## SANITY CHECK STEPS (do these first!)

### Step 0: Confirm aeneas submodule is clean

```bash
cd external/aeneas && git status && git diff --stat
# Should show NOTHING modified. If dirty, reset: git checkout -- .
```

### Step 1: Build Aeneas + Charon from source (UNPATCHED)

This is the most important sanity check. Previous agent never confirmed a clean build before patching.

```bash
cd /home/agent/agx-orin-dev-kit/external/aeneas

# Build Charon (the rustc driver that produces .llbc)
nix build .#charon --no-link --print-out-paths
# Expected: prints a /nix/store path, no errors
# NOTE: First build takes 15-30 min on aarch64 (heavy OCaml + Rust compilation)

# Build Aeneas (the .llbc → Lean translator)  
nix build . --no-link --print-out-paths
# Expected: prints a /nix/store path, no errors
```

If either build fails, **stop and fix** before proceeding. The flake supports `aarch64-linux` (uses `eachDefaultSystem`).

### Step 2: Run Charon on libsbf-rs

```bash
cd /home/agent/agx-orin-dev-kit/external/libsbf-rs

# Clean any previous artifacts
rm -f libsbf.llbc libsbf-clean.llbc

# Run Charon (no Charon.toml config yet — baseline first)
nix run ../aeneas#charon -- cargo --preset=aeneas 2>&1 | tee /tmp/charon-output.log
# Expected: produces libsbf.llbc (will be ~95-100MB JSON)
# Known: Charon needs a C compiler. If it fails with "cc not found", try:
#   nix develop ../aeneas -c charon cargo --preset=aeneas
# or provide CC explicitly
```

Charon will emit many warnings about binrw/tracing/etc — that's fine. Look for the `.llbc` output file.

### Step 3: Run Aeneas on the .llbc (unpatched, expect failure)

```bash
cd /home/agent/agx-orin-dev-kit/external/libsbf-rs

nix run ../aeneas -- -backend lean -split-files libsbf.llbc 2>&1 | tee /tmp/aeneas-output.log
```

**Expected result:** This will likely FAIL. Known issues from previous attempt:

1. **NameMatcher crash** — Aeneas throws an uncaught OCaml `Failure` exception on complex binrw generic types. The crash is in `src/llbc/LlbcAstUtils.ml` function `name_to_pattern` which catches `Not_found` but not `Failure` from `ty_to_pattern_aux`.

2. **Stack overflow** — Even if the NameMatcher crash is fixed, Aeneas hits a stack overflow around item 2088/2918 (likely the 44-variant `parse_message` match). This happens in parallel worker threads where `ulimit -s` doesn't help. Aeneas has a `-sequential` flag that may help.

**The goal here is to see the exact error message yourself**, not to assume the previous agent's diagnosis was correct.

### Step 4: Controlled fixes (only after Steps 1-3 pass/fail as expected)

If the NameMatcher crash occurs, there are two approaches:

**Option A: Use Charon.toml to exclude problematic items**

A `Charon.toml` already exists in `external/libsbf-rs/` with exclude/opaque rules for binrw. Previous agent found this alone wasn't enough — Aeneas crashed on remaining references.

**Option B: Patch Aeneas**

Previous agent's patches are saved at `/tmp/aeneas-patches.diff` (139 lines). They fix:
- `src/llbc/LlbcAstUtils.ml`: catch `Failure` alongside `Not_found` in `name_to_pattern`
- `src/Translate.ml`: catch `Failure` alongside `CFailure` at 10 call sites + catch `Stack_overflow`

**Do NOT apply these patches blindly.** Read each one, understand why it's needed, and verify the fix is correct before applying.

---

## libsbf-rs Details

- **Crate:** `libsbf` v0.15.3, `no_std`, safe Rust, sans-io architecture
- **Source:** https://github.com/saronic-technologies/libsbf-rs
- **Size:** ~2.3K lines, 44 SBF message types in a big match (parse_message)
- **Dependencies:** `binrw` (proc-macro binary parser), `heapless`, `bitflags`, `crc16`, `tracing`
- **Key issue for Aeneas:** `binrw` generates complex HKT/const-generic impls via proc macros that Aeneas can't handle. The libsbf-rs code itself is simple safe Rust — it's the binrw expansion that causes problems.

## Properties to Prove (from prompt-lean.md §2)

1. **Parser safety / totality** — any byte sequence → valid `Message` or error, never panic
2. **CRC invariants** — `validate_crc(msg) = true` ↔ message integrity holds
3. **Length field consistency** — header length == bytes consumed
4. **Round-trip correctness** — serialize → parse → same message (if serialize exists)
5. **No-std safety** — no heap allocation ever occurs

## Lean Project Scaffold

`verification/libsbf/` was created but NOT verified working. Contains:
- `lakefile.toml`, `lean-toolchain`, `Libsbf.lean`, `Proofs.lean`
- `flake.nix` — Lean 4 dev shell
- `README.md`, `inspect_llbc.py`

These need validation. The Lean toolchain version should match what Aeneas generates.

---

## What NOT to Do

- **Don't push anything** — all branches local only
- **Don't follow prompt-lean.md blindly** — it assumes the toolchain works. Verify first.
- **Don't patch Aeneas before confirming it builds clean** — that was the previous mistake
- **Don't try to verify ALL of libsbf-rs at once** — start with one simple type/function, get the pipeline working end-to-end, then expand
- **Don't remove the Charon.toml** — it's useful, but verify Charon works both with and without it

## Recommended Approach

1. Complete sanity checks above
2. If baseline Aeneas fails on full libsbf-rs, try a **minimal subset** — extract one simple SBF message parser into a tiny standalone crate and run the full pipeline on that
3. Once the pipeline works end-to-end on a subset, scale up with Charon.toml exclusions and/or targeted Aeneas patches
4. Then follow the broader plan in `prompt-lean.md`

---

## Key References

- Aeneas repo: https://github.com/AeneasVerif/aeneas
- Aeneas tutorial: look for `tests/lean/Tutorial/` in the aeneas repo
- Charon: lives in `charon/` dir within the aeneas monorepo
- Previous patches: `/tmp/aeneas-patches.diff` (may not survive reboot — copy if needed)
- Full Saronic verification plan: `docs/saronic/prompt-lean.md`
