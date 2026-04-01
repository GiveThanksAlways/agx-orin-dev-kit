# Swift is no longer state-of-the-art for autonomous drone racing

**MonoRace, not Swift, is the system to beat.** TU Delft's MAVLab team won the April 2025 A2RL championship using a monocular-only system that defeated three human world champions under organizer-controlled conditions — a more rigorous test than Swift's 2023 lab demonstration. Since Swift's Nature publication, Scaramuzza's own lab has published **15+ papers** systematically replacing every component of the original architecture. For the Anduril AI Grand Prix specifically — which mandates a single FPV camera, IMU, ~100 TOPS onboard compute, and unknown track layouts — Swift's stereo-dependent, track-specific pipeline would fail outright. The field has moved decisively toward monocular vision, direct motor control, and world-model-based learning, and any competitive entry must incorporate these advances.

---

## The AI Grand Prix demands capabilities Swift never had

The Anduril AI Grand Prix, announced January 27, 2026, imposes constraints that expose Swift's deepest weaknesses. Competitors receive identical Neros Technologies drones with a **single ~12MP FPV camera, IMU, and ~100 TOPS compute** (likely NVIDIA Jetson-class). There is no GPS, no LiDAR, no stereo cameras, and no motion capture. The drone does not "know" the track — it must detect gates visually and navigate autonomously. The competition runs in three phases: virtual qualification (May–July 2026) in DCL's simulator, a physical qualifier (September, Southern California), and head-to-head finals (November, Columbus, Ohio). Teams submit Python-based algorithms. Over **1,000 teams** registered within 24 hours.

Swift relied on an Intel RealSense T265 stereo VIO system, was trained for a single fixed track layout, and degraded catastrophically under changing illumination. It won only **60% of races** against humans despite having the fastest individual laps, because it frequently crashed trying to complete three consecutive laps. The AI Grand Prix's monocular-only, unknown-track, variable-lighting format would require replacing virtually every component of Swift's original pipeline.

---

## MonoRace sets the new competition benchmark

The most immediately relevant system for the AI Grand Prix is **MonoRace** (Bahnam et al., TU Delft MAVLab, January 2026), which won the A2RL championship in Abu Dhabi on April 14, 2025, under constraints nearly identical to the AI Grand Prix. MonoRace uses a monocular rolling-shutter camera plus IMU only, running fully onboard on an NVIDIA Jetson Orin NX. Its architecture retains a modular structure — CNN gate segmentation (U-Net-based GateSeg rather than corner detection), state estimation, and RL control — but with critical upgrades over Swift.

The most significant architectural change is the **Guidance-and-Control Network (G&CNet)**: a compact 3-layer MLP (64 units per layer, ReLU activation) trained with PPO that outputs **motor commands directly at 500 Hz**, eliminating the inner-loop PID controller entirely. This is a fundamentally different control interface than Swift's bodyrate commands. MonoRace also handles IMU saturation (a real problem above ~4g) with model-based acceleration prediction and includes offline calibration refinement using only onboard data. It achieved a peak speed of **28.23 m/s (~102 km/h)** and beat 13 AI teams plus 3 former DCL world champions.

MonoRace's proven competition record under organizer-controlled hardware makes it the strongest known baseline for the AI Grand Prix. However, its gate segmentation still requires rectangular gate geometry assumptions, and it has not demonstrated generalization to entirely unseen track layouts without some adaptation.

---

## Three post-Swift paradigms are competing for dominance

The research landscape since 2023 has fractured into three distinct paradigms, each with different risk-reward profiles for competition:

**Paradigm 1: Improved modular pipelines (MonoRace, MPCC++).** These retain the perception → state estimation → control structure but upgrade each component. MPCC++ (Krinner et al., RSS 2024, UZH RPG) achieves **100% success rate** by adding safety constraints and learned aerodynamic residuals, matching RL lap times with MPC. The "On Your Own" system (A2RL/UZH, October 2025) demonstrated pro-level racing in uninstrumented arenas needing only **80 images** for fine-tuning to new tracks. This paradigm is the lowest-risk path: proven to win competitions, well-understood failure modes, easier to debug and iterate.

**Paradigm 2: End-to-end vision-to-control via world models (SkyDreamer, Dream to Fly).** SkyDreamer (Verraest et al., TU Delft, October 2025) uses an Informed DreamerV3 architecture that maps pixels directly to motor commands without any explicit state estimation. The world model decodes to privileged information during training, creating an **implicit state estimator** that is interpretable and adaptive. It reaches **21 m/s with 6g accelerations** running fully onboard. Dream to Fly (Romero et al., UZH RPG, January 2025) showed that PPO fails entirely when learning from raw pixels, while DreamerV3 succeeds — a foundational result. This paradigm is higher-risk but eliminates the perception pipeline entirely, potentially offering better robustness to visual diversity. No world-model approach has yet won a competition.

**Paradigm 3: Hybrid MPC-RL (Actor-Critic MPC, differentiable physics).** AC-MPC (Romero et al., IEEE T-RO 2025) embeds differentiable MPC within actor-critic RL, combining short-term model-based planning with long-term learned optimization. It achieves **21 m/s** with better out-of-distribution robustness than pure model-free RL, handling mass and inertia changes without retraining. Separately, Zhang et al. (Nature Machine Intelligence, 2025) showed that backpropagating through a differentiable point-mass physics model trains agile flight policies **10× faster** than PPO with **90% success rates** and zero-shot sim-to-real transfer — including multi-agent swarm capability. These approaches add structural inductive biases that improve sample efficiency and robustness.

---

## What Scaramuzza's lab has built since Swift

UZH RPG has systematically dismantled and rebuilt every element of the Swift architecture across **15+ papers from 2023–2025**. The progression reveals their research strategy and the field's direction:

The perception pipeline (CNN → PnP → EKF) has been replaced three ways: Geles et al. (RSS 2024) demonstrated agile flight from pixels without state estimation at **40 km/h**, using gate edge abstraction with asymmetric actor-critic training. Xing et al. (CoRL 2024) combined imitation learning with RL fine-tuning for vision-based flight, outperforming either approach alone. Romero et al. (January 2025) showed DreamerV3 learning visuomotor policies from raw pixels where PPO fails. The PPO training algorithm has been augmented or replaced by AC-MPC (TRO 2025) for hybrid control, DreamerV3 (January 2025) for pixel-based learning, and preference-based RL (August 2025) for reward design. Track generalization was addressed by Wang et al. (ICRA 2025) with "Environment as Policy," using a secondary RL agent to dynamically adjust training environments so a single racing policy generalizes to unseen tracks. Scene transfer robustness was solved by Xing et al. (ICRA 2024) using contrastive learning for zero-shot transfer to new visual environments.

The lab also published a comprehensive survey (Hanover et al., IEEE T-RO, 2024) that serves as the definitive reference for the field and received the **IEEE Kiyo Tomiyasu Award 2024** partly based on this body of work.

---

## The competition's technical constraints favor specific approaches

The AI Grand Prix's constraints create a clear design space. The **~100 TOPS compute budget** (Jetson-class) is sufficient for CNN inference, lightweight world models, and RL policies, but not for large vision-language models or expensive planning algorithms. The **Python interface** with possible C/Cython extensions means performance-critical inference paths should use compiled backends (PyTorch with CUDA, or ONNX). The **monocular FPV camera** rules out stereo-dependent approaches and demands robust monocular depth/gate estimation. The **unknown track layout** with gates that must be detected visually means the system must generalize — Swift's track-specific training would fail immediately.

The two-round virtual qualification structure is revealing: Round 1 features simplified visuals with highlighted gates (testing basic navigation and control), while Round 2 uses **3D-scanned real environments** with visual complexity (testing perception robustness and sim-to-real readiness). This progression rewards systems that separate core control competence from visual robustness, suggesting a modular or semi-modular approach where perception can be upgraded independently between rounds.

The physical qualifier adds real-world disturbances — variable lighting, obstacles, spectator cameras and flash — that specifically test the robustness properties where Swift historically failed. Systems with learned visual invariances (contrastive learning, domain randomization) or world-model-based implicit estimation will have significant advantages.

---

## Critical honest assessment and recommended strategy

**Is Swift still the best starting point?** No. Swift is a historical milestone but an outdated architecture for this competition. Its stereo dependency, track specificity, and lighting fragility are disqualifying. However, its core insight — that RL-trained neural controllers can achieve superhuman agility — remains valid and is preserved in all successor systems.

**The recommended baseline is a MonoRace-style architecture** adapted for the AI Grand Prix's specific constraints. This means: monocular gate detection (U-Net segmentation or learned edge features), lightweight state estimation (EKF with learned inertial odometry as backup), and a G&CNet-style RL policy outputting direct motor commands trained via PPO with domain randomization. This architecture is proven to win competitions under nearly identical sensor constraints and has the lowest implementation risk.

**The most promising upgrades beyond this baseline**, ranked by expected impact-to-risk ratio:

- **Contrastive learning for visual robustness** (Xing et al., ICRA 2024) — directly addresses the Round 2 and physical qualifier's visual complexity with minimal architectural change. Low risk, high impact.
- **Environment-as-Policy training** (Wang et al., ICRA 2025) — enables single-policy generalization to unseen tracks, critical since the AI Grand Prix tracks are unknown. Medium risk, high impact.
- **DreamerV3 world model as a parallel development track** — if the modular pipeline hits perception limitations in Round 2's complex environments, an end-to-end approach eliminates the perception bottleneck entirely. SkyDreamer's **12M-parameter model** fits within the compute budget. High risk, potentially transformative.
- **Differentiable physics for training acceleration** (Zhang et al., NMI 2025) — 10× faster training iteration enables more experimentation during the May–July qualification window. Medium risk, medium impact.

**Biggest risks by approach:**

| Approach | Primary risk | Mitigation |
|----------|-------------|------------|
| MonoRace-style modular | Gate detection fails in complex visual scenes (Round 2) | Add domain randomization, contrastive learning; fall back to depth-based detection |
| DreamerV3 end-to-end | Sim-to-real gap for world model; no competition track record | Use Informed Dreamer (SkyDreamer) with privileged decoding for interpretability; validate on diverse sim environments |
| AC-MPC hybrid | Requires differentiable dynamics model matched to competition drone | Characterize drone dynamics early in physical qualifier; use learned residuals |
| Pure PPO model-free | Proven to fail on pixel-to-control (Dream to Fly); needs privileged state | Only viable with explicit state estimation pipeline; combine with teacher-student distillation |

**The single most important unknown** is the DCL simulator platform, whose specifications were scheduled for release in late March 2026. The simulator's fidelity, available APIs, rendering quality, and physics engine will determine which training approaches are feasible. Teams that can rapidly adapt their training pipeline to this simulator will have a decisive advantage in the May–July qualification window.

---

## The competitive landscape is deeper than it appears

Beyond the research labs, the competition ecosystem has matured significantly. MAVLab (TU Delft) has won **every major autonomous drone racing competition** since AlphaPilot 2019 — AlphaPilot ($1M), A2RL Season 1 (beat humans), and A2RL Season 2 Multi-Drone Gold Race — making them the team to beat if they enter. TII Racing (Abu Dhabi) recorded the fastest autonomous lap at A2RL Season 2 (**12.032 seconds**), suggesting access to significant compute and testing infrastructure. Multiple Chinese university labs (SJTU, Tsinghua) and European labs are publishing competitive work.

The defense context matters: Anduril explicitly frames this competition as a **recruitment pipeline** for autonomous systems engineering. The winner bypasses standard recruiting to interview directly with Anduril hiring managers. Anduril's Fury CCA drone achieved first autonomous flight in October 2025, and their Arsenal-1 facility in Columbus — where the finals will be held — is producing autonomous weapons systems. This means Anduril likely has internal expertise in agile autonomous flight that could advantage sponsored teams or inform the competition's technical structure.

Key open-source resources that reduce barrier to entry include the **Agilicious** flight stack (UZH RPG, open-source hardware + software), **lsy_drone_racing** framework (TUM/UTIAS), **gym-pybullet-drones**, and the new **Isaac Drone Racer** for massively parallel RL training. The **awesome-autonomous-drone-racing** GitHub repository aggregates community resources specifically for the AI Grand Prix.

---

## Conclusion

The autonomous drone racing field has advanced dramatically since Swift. Three findings matter most for the AI Grand Prix: First, **MonoRace's architecture — not Swift's — is the proven competition template**, validated under constraints matching the AI Grand Prix (monocular, IMU-only, unknown track, organizer hardware). Second, **world-model approaches (DreamerV3/SkyDreamer) are the most promising frontier** for eliminating fragile perception pipelines, but carry higher implementation risk since no world-model system has won a competition yet. Third, **the May 2026 simulator release is the critical path item** — teams that can rapidly port their training pipeline and begin iteration will dominate qualification. The optimal strategy is a dual-track approach: a MonoRace-derived modular system for reliable qualification, with a parallel DreamerV3-based end-to-end system as the high-ceiling alternative for the physical finals where visual complexity will be maximal.