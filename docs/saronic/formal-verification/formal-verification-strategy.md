# Saronic Formal Verification Strategy — AI Working Prompt

## Context

I am building a formal verification strategy for Saronic Technologies, an autonomous surface vessel (ASV) company with a $392M Navy production contract scaling to hundreds then thousands of vessels. Their public GitHub (`saronic-technologies`) is a Rust-first, `no_std`, NixOS-deployed autonomy stack. The key library of immediate interest is `libsbf-rs` — a `no_std` streaming parser for the Septentrio Binary Format (SBF), which carries GPS/GNSS/INS navigation data directly used for vessel positioning and control.

The stack uses:
- `binrw` for binary parsing via derive macros
- `bitflags`, `heapless`, `crc16` as core deps
- `proptest` + `cargo-afl` fuzzing already in place
- NixOS/Nix flakes for all builds
- `libpid-rs` (PID controller), `smcan-rs`/`umcan-rs` (CAN bus), `foxglove-ws-rs` (telemetry), `starlink-grpc-client`

**I have already written LEAN 4 proofs** for some properties. These are valuable future assets and should be preserved and built on — but LEAN/Aeneas is not the immediate deployment path due to toolchain maturity constraints around `binrw` and external dependency modeling.

---

## The Core Goal (Most Important — Read This First)

**The primary objective is not certification. The primary objective is genuinely resilient, robust software that cannot be broken by malformed input, adversarial byte streams, integer edge cases, or unexpected state combinations.**

DO-333 certification is a secondary goal — it is the formal evidence artifact that proves the primary goal has been achieved, and it unlocks higher-value Navy contracts. But the order of priority is:

1. Software that actually cannot fail in the ways that matter for autonomous naval operations
2. Mathematical proof that this is true (the formal verification work)
3. DO-333 certification evidence package (the compliance artifact)

If we do (1) and (2) correctly, (3) follows naturally. If we chase (3) without (1) and (2), we get paperwork that doesn't make the vessels safer.

---

## Regulatory Framework

- **DO-333**: Formal Methods Supplement to DO-178C. Accepts three technique classes: theorem proving, model checking, abstract interpretation.
- **DO-330**: Tool Qualification. LEAN/Kani/Verus would need TQL-5 qualification arguments for formal certification credit.
- **MIL-STD-882E**: System safety — overlaps with DO-333 for DoD/Navy contracts.
- Target software level: **DAL B or higher** for navigation-critical components (`libsbf-rs`, `libpid-rs`).

---

## What Already Exists

### Existing LEAN 4 Proofs
I have written LEAN 4 proofs covering some properties of the SBF parser and related components. These should be:
- Preserved exactly as written
- Catalogued with the DO-178C requirement they address
- Included in the eventual Formal Methods Plan as theorem-proving evidence
- Extended over time as Aeneas matures and `binrw` modeling becomes tractable

**Do not discard or rewrite these. They are real DO-333 evidence.**

### Existing Testing
- `cargo-afl` fuzzing harness in `sbf-parser-fuzz/`
- `proptest` property-based tests
- `arbitrary` crate for structured fuzzing

These are good but not sufficient — fuzzing finds bugs, it doesn't prove their absence.

---

## Immediate Action Plan (Do This Now)

### Step 1 — Kani on `libsbf-rs`

Install Kani (`cargo install --locked kani-verifier`) and write proof harnesses targeting the core parser API:

**Target 1 — No panic on any input:**
```rust
#[cfg(kani)]
#[kani::proof]
fn verify_consume_no_panic() {
    let mut parser = SbfParser::new();
    let input: Vec<u8> = kani::vec::any_vec::<u8, 256>();
    let _ = parser.consume(&input);
}
```

**Target 2 — `parse_datagram` never panics:**
```rust
#[cfg(kani)]
#[kani::proof]
fn verify_datagram_no_panic() {
    let buf: [u8; 512] = kani::any();
    let len: usize = kani::any_where(|&l| l <= 512);
    let _ = libsbf::parse_datagram(&buf[..len]);
}
```

**Target 3 — CRC validation is always checked before payload access:**
This requires writing a harness that models the header parsing path and verifies the CRC check precedes any payload slice operation.

**Target 4 — `msg_length` field is range-checked before use:**
```rust
#[cfg(kani)]
#[kani::proof]  
fn verify_length_bounds() {
    let mut parser = SbfParser::new();
    // Construct a header with adversarial length field
    let mut buf = [0u8; 256];
    buf[0] = b'$'; buf[1] = b'@';  // sync bytes
    let length: u16 = kani::any();  // ANY possible length value
    buf[4..6].copy_from_slice(&length.to_le_bytes());
    let _ = parser.consume(&buf);
    // Kani proves: no out-of-bounds regardless of length field value
}
```

**Why this matters beyond certification:** A malformed SBF packet from a spoofed GPS signal or a corrupted serial link cannot cause a panic or out-of-bounds access on any Saronic vessel. This is a real operational resilience property.

### Step 2 — Verus for Functional Correctness

Install Verus and add specifications directly to `libsbf-rs` source (in a separate verification layer, not touching production code).

**Target 1 — Parser state machine invariant:**
```rust
// After consuming bytes, parser is always in a valid state
fn consume(&mut self, input: &[u8]) -> Option<Messages>
    requires input.len() <= MAX_UDP_PAYLOAD
    ensures self.is_valid_state()
```

**Target 2 — CRC correctness:**
For every successfully parsed message, the CRC stored in the header equals the CRC computed over bytes 4..length.

**Target 3 — Message type exhaustiveness:**
The `Messages` enum dispatch is total — every valid SBF block ID maps to exactly one variant, and no valid message is silently dropped.

**Target 4 — Round-trip property (most valuable):**
For every message that parses successfully, the parsed fields are internally consistent (e.g., `PVTGeodetic` latitude is always in `[-90.0, 90.0]`, longitude in `[-180.0, 180.0]`).

**Why this matters beyond certification:** If GPS spoofing or sensor corruption produces a `PVTGeodetic` message with latitude 200.0, the vessel's navigation stack should reject it at the parser boundary, not propagate garbage coordinates to the autonomy stack.

### Step 3 — Extend to Other Critical Libraries

After `libsbf-rs`, apply the same pattern to:

- **`libpid-rs`**: Prove stability bounds on the PID controller. This is control theory — prove the output never exceeds actuator limits, prove the integral term doesn't wind up unboundedly. This is where Mathlib in LEAN becomes genuinely powerful long-term.
- **`smcan-rs`/`umcan-rs`**: CAN bus message parsers follow the same pattern as SBF — binary protocols, safety-critical, well-defined formats. Kani harnesses directly applicable.
- **`foxglove-ws-rs`**: WebSocket telemetry — less safety-critical but verify no panics on malformed messages from ground control.

---

## Medium-Term Plan (1–6 Months)

### Build the DO-333 Evidence Package

For each verified component, produce:

1. **Formal Properties Document**: Human-readable + machine-checkable specification of what was proved. Maps each property to a DO-178C high-level requirement.

2. **Traceability Matrix**: Every Kani/Verus proof → HLR it satisfies. Every LEAN proof → HLR it satisfies. Certifier checks this matrix.

3. **Tool Qualification Arguments**:
   - Kani: TQL-5 argument. AWS developed and uses it on the Rust standard library. Document the version, installation in Nix flake, validation test suite.
   - Verus: TQL-5 argument. Industrial use at Microsoft and Amazon. Same documentation pattern.
   - LEAN: TQL-5 argument. Trusted kernel ~10k lines, Lean4Lean independent checker, sound axioms documented. More work than Kani/Verus but achievable.

4. **Formal Methods Plan (FMP)**: The DO-333 master document. States which formal methods are used, which objectives they satisfy, soundness arguments for each tool, configuration management of proof scripts.

5. **PSAC Amendment**: Add formal methods section to the Plan for Software Aspects of Certification.

### Integrate Into CI/CD

All Kani and Verus proofs run in the Nix-based CI pipeline on every commit. A proof regression (code change breaks a proof) is treated identically to a failing unit test — blocks merge. This is the key operational discipline that turns formal verification from a one-time certification exercise into an ongoing software quality practice.

```nix
# In flake.nix devShell
kani = pkgs.rustPlatform.buildRustPackage { ... };
verus = pkgs.verus;
```

Proof run times should be tracked. Kani harnesses that exceed 5 minutes need bounds adjustment or decomposition.

---

## Long-Term Plan (6+ Months)

### LEAN + Aeneas When Ready

As Aeneas matures and `binrw` modeling becomes tractable (the team is actively working on external dependency support), migrate the most mathematically demanding properties to LEAN:

- CRC16 correctness proof (pure math, perfect for LEAN)
- PID controller stability proof (Mathlib has Lyapunov stability theorems)
- Navigation coordinate invariants (real arithmetic, Mathlib covers this)
- Protocol determinism proofs (parser returns same result for same input always)

The LEAN proofs already written feed directly into this — they are the head start on the eventual complete theorem-proving evidence layer.

### Model Checking for Autonomy Stack

For the state machines that cannot be addressed by theorem proving or abstract interpretation — specifically swarm coordination logic, collision avoidance state machines, COLREGS rule compliance — use TLA+:

- Model the `SbfParser` state machine formally in TLA+
- Verify safety property: parser never outputs a message with invalid CRC
- Verify liveness property: parser always eventually consumes a valid frame
- These proofs directly address DO-333 model checking objectives

---

## What Success Looks Like

**For software resilience (primary goal):**
- `libsbf-rs` provably cannot panic, buffer-overflow, or produce invalid navigation data regardless of what bytes arrive on the wire
- `libpid-rs` provably cannot command actuator outputs outside safe bounds
- CAN bus parsers provably handle all malformed frames gracefully
- These properties hold mathematically, not just empirically from testing

**For Navy contracts (secondary goal):**
- DO-333 Formal Methods Plan exists and is defensible to a DER
- TQL-5 qualification arguments exist for Kani, Verus, and LEAN
- Traceability matrix maps every proof to every HLR
- CI/CD enforces proof maintenance — no regression possible

**For competitive positioning:**
- Saronic can demonstrate to the Navy that their navigation-critical parsing code has been mathematically verified to handle adversarial inputs — relevant given GPS spoofing threats in contested environments
- This is a genuine technical moat that no traditional defense contractor currently has for Rust-based ASV software
- As the program scales from Corsair to Marauder to the full fleet, the verification suite scales with it — proofs written for shared library code apply to every vessel class simultaneously

---

## Technical Notes for AI Assistant

When helping with this work:

- The Rust code lives at `github.com/saronic-technologies/libsbf-rs`. The parser API is `SbfParser::consume(&mut self, input: &[u8]) -> Option<Messages>` and `parse_datagram(buf: &[u8]) -> Result<Messages, DatagramError>`.
- Dependencies are `binrw ^0.15`, `bitflags ^2`, `crc16 ^0.4`, `heapless ^0.8`, `tracing ^0.1`. Dev deps include `proptest`, `arbitrary`, `cargo-afl`.
- The build environment is NixOS with Nix flakes. All tooling should integrate via `flake.nix`.
- LEAN proofs already exist — do not suggest rewriting them. Suggest extending them.
- The goal ordering is: (1) genuine software robustness, (2) mathematical proof, (3) certification artifact. Never optimize for (3) at the expense of (1).
- When suggesting Kani harnesses, account for the `no_std` nature of the library — some standard library assumptions don't apply.
- When suggesting Verus specifications, keep them in a separate verification crate that imports `libsbf` as a dependency — do not modify production source.