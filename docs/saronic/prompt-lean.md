# Aeneas + Lean Formal Verification for Saronic Technologies

## Context: Why This Matters for Saronic

Saronic Technologies builds autonomous surface vessels (ASVs) for the U.S. Navy — unmanned ships ranging from 6-foot recon drones to 180-foot logistics platforms. These vessels navigate open ocean autonomously, making real-time decisions about heading, speed, obstacle avoidance, and mission execution. A bug in the PID controller, a parsing error in GPS data, or an overflow in a CAN bus message doesn't just crash a program — it can lose a multi-million dollar vessel or create a safety incident.

Rust already gives Saronic memory safety. **Aeneas + Lean adds _functional correctness_** — machine-checked mathematical proofs that algorithms do what they're supposed to do, layered on top of existing unit and integration tests.

### How Aeneas Works

Aeneas translates safe Rust code into pure functional models in the Lean theorem prover via this pipeline:

```
Rust source → Charon (rustc driver) → LLBC (intermediate repr) → Aeneas → Lean 4 code
```

The key insight is that Aeneas leverages Rust's ownership/borrow system to **eliminate memory reasoning entirely** — the generated Lean code is pure math, no pointers, no addresses. You write proofs about the _logic_ of your code, not about memory layout.

**Important constraints:** Aeneas currently targets safe, sequential Rust. It cannot handle `unsafe` blocks or interior mutability. This is actually a good fit for Saronic's pure-algorithm libraries.

---

## Ranked Opportunities (Highest Value First)

---

### 1. `libpid-rs` — PID Controller

**Value: ★★★★★ Critical**
**Aeneas Feasibility: Excellent**

**What it is:** A Rust crate implementing a PID (Proportional-Integral-Derivative) controller — the core feedback loop that controls heading, throttle, and other actuators on every Saronic vessel.

**Why formal verification matters here:**

PID controllers are deceptively simple in concept but have subtle failure modes that unit tests often miss: integral windup causing actuator saturation, derivative kick on setpoint changes, numerical overflow/underflow with floating-point accumulation over long missions, and output clamping edge cases. A PID bug on an autonomous vessel in open ocean could cause oscillation, runaway behavior, or loss of control.

**What you can prove in Lean:**

- **Output boundedness:** For any sequence of inputs, the PID output always stays within `[output_min, output_max]`. This guarantees the controller never commands an actuator beyond its physical limits.
- **Monotonicity of error response:** When error decreases monotonically, the integral term remains bounded (no windup).
- **Anti-windup correctness:** If clamping is implemented, prove that the integral accumulator is properly limited — i.e., `|integral| ≤ integral_max` is an invariant.
- **No panic / no overflow:** Prove that no arithmetic operation in the update loop can panic or overflow for the specified input domain.
- **Setpoint step response properties:** For a step change in setpoint with known plant dynamics, prove settling time bounds or overshoot bounds.

**Aeneas fit:** PID controllers are pure computation — no `unsafe`, no async, no interior mutability. This is squarely in Aeneas's sweet spot. The library is small (~31 commits, pure Rust with Nix), making it an ideal first target. You can likely translate and verify the core `update()` function in days, not weeks.

**Concrete sketch — what the Lean proof looks like:**

```lean
-- After Aeneas translation, you'd get something like:
def pid_update (state : PidState) (error : Float) (dt : Float) : Result PidState :=
  let p_term := state.kp * error
  let new_integral := state.integral + error * dt
  let d_term := state.kd * (error - state.prev_error) / dt
  let output := p_term + state.ki * new_integral + d_term
  let clamped := clamp output state.output_min state.output_max
  ...

-- Then you prove:
theorem pid_output_bounded (s : PidState) (e : Float) (dt : Float) :
  ∀ result, pid_update s e dt = .ok result →
    result.output_min ≤ result.last_output ∧ result.last_output ≤ result.output_max
```

---

### 2. `libsbf-rs` — Septentrio Binary Format (GPS/GNSS) Parser

**Value: ★★★★★ Critical**
**Aeneas Feasibility: Excellent**

**What it is:** A `no_std` parser for SBF (Septentrio Binary Format) — the binary protocol used by Septentrio GNSS receivers to deliver GPS position, velocity, and timing data. This is ~2.3K lines of Rust, published on crates.io, uses a sans-io architecture, and already has fuzz testing.

**Why formal verification matters here:**

This parser is the first thing that touches raw GPS data from the antenna. If it misparses a position fix, the vessel thinks it's in the wrong place. Parsing binary formats is a notorious source of bugs: off-by-one errors in length fields, incorrect byte-order handling, buffer overruns on malformed input, and incorrect CRC validation. Saronic already fuzzes this library — formal verification goes further by proving properties hold for **all** possible inputs, not just randomly generated ones.

**What you can prove in Lean:**

- **Parser safety / totality:** For any byte sequence, the parser either returns a valid `Message` or an error — it never panics, never reads out of bounds, never enters an infinite loop.
- **Round-trip correctness:** If you serialize a valid SBF message and parse it back, you get the same message (if the library supports serialization).
- **CRC invariants:** Prove that `validate_crc(msg) = true` implies the message content matches its checksum — and that bit-flips are detected with the protocol's specified probability.
- **Length field consistency:** Prove that the declared length in the SBF header matches the actual bytes consumed during parsing.
- **No-std safety:** Prove that no allocation ever occurs (relevant for embedded deployment on smaller Saronic vessels).

**Aeneas fit:** `no_std` parsers are almost always pure, safe Rust with no async or `unsafe`. The sans-io design means no I/O side effects. This is a textbook Aeneas target. The existing fuzz testing infrastructure provides great test vectors to validate the Lean model against.

---

### 3. `smcan-rs` / `umcan-rs` — CAN Bus Communication

**Value: ★★★★☆ High**
**Aeneas Feasibility: Good (Rust layer)**

**What they are:** Rust libraries for sending/receiving CAN and CAN-FD frames via Linux SocketCAN. `smcan-rs` handles CAN-FD (flexible data rate), `umcan-rs` handles standard CAN. CAN bus is how the vessel's embedded systems (motor controllers, sensors, actuators) communicate with the autonomy software.

**Why formal verification matters here:**

CAN bus is the nervous system of the vessel. A malformed CAN frame, an incorrect ID filter, or a message priority inversion can cause actuators to receive wrong commands. In defense applications, protocol-level bugs can be exploited. The message encoding/decoding and frame construction logic are prime targets for verification.

**What you can prove in Lean:**

- **Frame well-formedness:** Every constructed CAN frame has a valid ID (11 or 29 bits), valid DLC, and payload that doesn't exceed the DLC-specified length.
- **CAN-FD DLC mapping correctness:** CAN-FD has a non-linear DLC-to-length mapping (DLC 9→12 bytes, 10→16, etc.). Prove this mapping is correctly implemented and its inverse is consistent.
- **ID filtering correctness:** If the library implements message filtering, prove that the filter accepts exactly the specified set of IDs — no more, no less.
- **No truncation:** Prove that serializing a message and deserializing it yields the original message (no silent data loss).

**Aeneas fit:** The pure message construction/parsing layers are good targets. The SocketCAN system call layer involves `unsafe` and FFI, which Aeneas cannot handle — but you can verify the protocol logic above the syscall boundary and treat the I/O layer as an axiomatized interface.

---

### 4. `libmedium-rs` — Hardware Sensor Monitoring (lm-sensors)

**Value: ★★★★☆ High**
**Aeneas Feasibility: Good (with caveats)**

**What it is:** A Rust library for reading hardware sensors (temperature, voltage, fan speed, power) via the Linux sysfs/hwmon interface. Features include async support, virtual sensors, and the `uom` crate for type-safe units.

**Why formal verification matters here:**

Saronic vessels operate in harsh maritime environments. Thermal monitoring triggers critical decisions: throttle back engines, shut down electronics, or abort a mission. If the library misreads a temperature sensor (wrong unit conversion, wrong scale factor), the autonomy system could overheat hardware or unnecessarily abort.

**What you can prove in Lean:**

- **Unit conversion correctness:** Prove that sysfs millidegree-Celsius values are correctly converted to Celsius/Fahrenheit. Prove voltage readings in millivolts convert correctly.
- **Threshold logic:** If the library supports alarm thresholds, prove that `value > threshold` triggers correctly with no off-by-one or floating-point comparison bugs.
- **Parsing safety:** Prove that reading a sysfs file that contains an unexpected string (non-numeric, empty, negative) always returns an error, never a wrong value.

**Aeneas fit:** The pure parsing and unit-conversion logic is a great target. The sysfs I/O and async features would need to be abstracted away for verification. The `uom` crate integration is interesting — you could potentially verify dimensional analysis properties.

---

### 5. `libinfer` — TensorRT Inference Engine (Rust/C++ via CXX)

**Value: ★★★★☆ High**
**Aeneas Feasibility: Limited (Rust wrapper only)**

**What it is:** A Rust interface to NVIDIA TensorRT for running neural network inference on GPU. Used for perception (object detection, classification) on Saronic's camera feeds. The library is ~62% C++, 30% Rust, bridged via the `cxx` crate.

**Why formal verification matters here:**

The inference pipeline feeds into autonomy decisions — if the perception system misclassifies an obstacle or produces garbage output, the vessel could collide with another ship. While you can't verify the neural network itself, you can verify the **data pipeline** around it.

**What you can prove in Lean:**

- **Input dimension validation:** Prove that the Rust code always checks that input tensor dimensions match the engine's expected dimensions before calling inference.
- **Data type correctness:** Prove that UINT8 inputs are never sent to FP32 engines and vice versa.
- **Output post-processing:** If there's Rust-side post-processing (NMS, bounding box decoding, confidence thresholding), verify that outputs are well-formed — e.g., bounding box coordinates are within image dimensions, confidence scores are in [0, 1].
- **Batch size invariants:** Prove that dynamic batch size handling never exceeds the engine's max batch size.

**Aeneas fit:** Only the pure Rust portions are translatable. The C++ core and CUDA interactions are out of scope. Focus on the Rust API surface: input validation, output parsing, and any post-processing logic. This is still valuable because these are exactly the places where bugs cause silent data corruption.

---

### 6. Coordinate / Navigation Math (via `georust` + `nalgebra`)

**Value: ★★★★☆ High**
**Aeneas Feasibility: Moderate**

**What it is:** Saronic lists `georust` and `nalgebra` as key dependencies. These provide geodesic calculations (great-circle distance, bearing between GPS coordinates, coordinate transforms) and linear algebra (rotation matrices, quaternions, Kalman filter math).

**Why formal verification matters here:**

Navigation math errors are insidious. A wrong haversine implementation, an incorrect WGS84 ellipsoid parameter, or a quaternion normalization bug can put the vessel miles off course. These errors often don't show up in testing because test cases use "nice" coordinates.

**What you can prove in Lean:**

- **Haversine / Vincenty correctness:** Prove the distance calculation matches the mathematical definition to within a specified epsilon.
- **Coordinate transform invertibility:** Prove that converting lat/lon → ECEF → lat/lon yields the original coordinates (within floating-point tolerance).
- **Quaternion normalization:** Prove that after any rotation composition, re-normalization produces a unit quaternion.
- **Bearing range:** Prove that computed bearings are always in [0°, 360°).

**Aeneas fit:** Saronic likely has internal navigation code that wraps these libraries. The wrapping code is the target — verify that the application correctly uses the library APIs and that coordinate transforms are composed correctly. Pure math functions translate well to Lean; you can leverage Lean's Mathlib for the underlying mathematical theorems.

---

### 7. `foxglove-protos` / `foxglove-ws-rs` — Telemetry Serialization

**Value: ★★★☆☆ Moderate**
**Aeneas Feasibility: Good**

**What they are:** Protobuf code generation for Rust (foxglove-protos) and WebSocket protocol implementation (foxglove-ws-rs) used for logging and visualization of vessel telemetry data via Foxglove Studio.

**Why verification could help:**

Telemetry integrity matters for post-incident analysis and real-time monitoring. If a protobuf serialization bug silently corrupts a position message, operators see wrong data. The serialization/deserialization layer is a good target for round-trip proofs.

**What you can prove:** Message round-trip correctness, field ordering consistency, no silent data loss on schema evolution.

---

### 8. `starlink-grpc-client` — Starlink Communication Link

**Value: ★★★☆☆ Moderate**
**Aeneas Feasibility: Limited**

**What it is:** A Rust gRPC client for communicating with SpaceX Starlink terminals — likely used for satellite connectivity on Saronic's vessels at sea.

**Why it matters:** Link quality parsing and failover logic could be verified, but this is largely a network client with async I/O, which limits Aeneas applicability. The value is in verifying any signal-quality decision logic (e.g., "switch to backup comms if SNR drops below threshold").

---

## Implementation Roadmap

### Phase 1: Quick Win (1-2 weeks)

**Target: `libpid-rs`**

1. Install Aeneas + Charon toolchain
2. Run Charon on `libpid-rs` to generate LLBC
3. Run Aeneas with `--backend lean` to generate Lean model
4. Write Lean proof of output boundedness
5. Write Lean proof of no-panic for bounded inputs

This is small, self-contained, and immediately demonstrable to stakeholders. The PID controller is a universal concept that non-experts can understand the value of.

### Phase 2: High-Impact (2-4 weeks)

**Target: `libsbf-rs`**

1. Translate the core SBF parser with Aeneas
2. Prove parser totality (never panics on any input)
3. Prove CRC validation correctness
4. Cross-validate Lean model against existing fuzz corpus

This is the highest-impact target because GPS data integrity is existential for an autonomous vessel.

### Phase 3: Broader Coverage (1-2 months)

**Targets: CAN bus message logic, sensor unit conversions, inference input validation**

Build out a verification library that covers the data flow from sensors → parsing → computation → actuator commands.

---

## What Aeneas + Lean Gives You That Tests Don't

| Property | Unit Tests | Fuzz Testing | Formal Verification |
|---|---|---|---|
| Works for tested inputs | ✅ | ✅ | ✅ |
| Works for random inputs | ❌ | ✅ (probabilistic) | ✅ (all inputs) |
| Works for ALL inputs | ❌ | ❌ | ✅ |
| Proves absence of panics | ❌ | Partial | ✅ |
| Proves mathematical properties | ❌ | ❌ | ✅ |
| Survives refactoring | Fragile | Moderate | ✅ (re-run Aeneas) |
| Defense/regulatory confidence | Low | Moderate | **Very high** |

For a defense contractor building autonomous vessels under a $392M Navy OTA, the ability to say "we have machine-checked mathematical proofs that our PID controller never saturates and our GPS parser never crashes" is a significant competitive and safety advantage.

---

## Key References

- **Aeneas GitHub:** github.com/AeneasVerif/aeneas
- **Aeneas Paper (ICFP 2022):** "Aeneas: Rust Verification by Functional Translation" — Son Ho, Jonathan Protzenko
- **Lean backend tutorial:** Available in the Aeneas repository
- **Microsoft SymCrypt precedent:** Microsoft is using Aeneas to formally verify their cryptographic library (SymCrypt) as they port it from C to Rust — the same toolchain, applied to similarly safety-critical code
- **Aeneas Lean backend:** Recommended over F*/Coq for partial function support and specialized monadic tactics