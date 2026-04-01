# Competing in the Anduril AI Grand Prix: a solo developer's technical roadmap

**The Anduril AI Grand Prix is a $500,000 autonomous drone racing competition launching its virtual qualifier in May 2026, where all teams fly identical Neros drones using only a Python-based autonomy stack with a single monocular FPV camera and IMU — no LiDAR, no GPS, no external tracking.** This levels the playing field dramatically: the only competitive variable is software. For a solo developer on an NVIDIA Jetson AGX Orin 64GB running NixOS (via Anduril's own `jetpack-nixos`), the proven path to competitive performance combines gate segmentation with reinforcement-learned control, trained in massively parallel simulation and deployed via TensorRT-optimized inference. The two state-of-the-art systems to study — TU Delft's MonoRace (28.23 m/s, direct motor commands at 500 Hz) and their SkyDreamer (Informed DreamerV3, 21 m/s, implicit state estimation) — both ran on Jetson Orin NX hardware nearly identical to the competition platform. Over 1,000 teams registered within 24 hours of the January 2026 announcement, and established labs like TU Delft MAVLab and UZH RPG are near-certain competitors.

---

## MonoRace: the architecture that beat world champions

TU Delft MAVLab's MonoRace system won the A2RL Drone Championship in April 2025, defeating three DCL world champion FPV pilots in head-to-head knockout rounds at **28.23 m/s** (101.6 km/h) — the fastest fully onboard autonomous flight ever recorded. Understanding its architecture is essential because the AI Grand Prix uses the same DCL partnership, similar drone hardware (966g frame, IMX219 camera, Jetson Orin NX), and identical constraints: monocular vision, no external positioning.

The perception pipeline begins with **adaptive cropping** of 820×616 images at 90 Hz down to **384×384 pixels**, guided by predicted gate locations from the state estimate. A U-Net-style encoder-decoder (**GateSeg**) produces binary segmentation masks with five multi-scale output maps supervised by combined Dice and BCE losses. From these masks, a classical **QuAdGate** module runs Line Segment Detector (LSD) to find line segments, computes intersections for corner candidates, matches them against predicted positions using handcrafted descriptors, and applies RANSAC-based outlier rejection. Multiple gates' corners feed a single **PnP optimization** for pose estimation, with fallback strategies when fewer than 6 corners are detected or gate distance falls outside 2–5 m.

The control network (**G&CNet**) is remarkably small: a **3-layer MLP with 64 neurons per layer** outputting 4 raw motor commands in [0,1] — no PID, no inner-loop controller. It runs at **500 Hz on an STM32H743 microcontroller** (480 MHz, 32-bit ARM). Input is a gate-centric state vector containing relative positions, velocities, attitudes, and angular rates for current and next gates. Six model variants (M16 through M23) traded speed for reliability: M16 achieved the fastest 16.56-second two-lap time while M23 posted an **88.4% success rate** across 43 flights.

State estimation uses a **16-dimensional Extended Kalman Filter** tracking position (3), velocity (3), quaternion orientation (4), accelerometer biases (3), and gyroscope biases (3). Critically, **no VIO pipeline is used** — the EKF fuses IMU propagation with gate-based PnP measurements. For IMU saturation handling (the accelerometer maxes out at ±16g during aggressive maneuvers), when the norm between filtered model-predicted and measured accelerations exceeds **22 m/s²**, the EKF switches to model-predicted accelerations and inflates Kalman uncertainty. This single fix raised success rates from 50% to **100%** on saturation-prone flights. The system also survived 50% frame corruption from electromagnetic interference via three-layer defense: GateSeg ignoring corrupted regions, RANSAC rejecting erroneous corners, and KF rejecting outlier measurements.

PPO training used extensive domain randomization at **40–50%** of nominal values for thrust coefficients, drag parameters, motor time constants, and inertia — deliberately exceeding the 30% test-time variation. Reward components include progress toward the target gate, gate passage bonuses (0–30), angular rate penalties, gate offset penalties, perception penalties for losing sight of the next gate (beyond π/3 off-axis), motor smoothness penalties, and crash penalties (λ=10). **No open-source code has been released**, though the paper's Table 1 provides complete hyperparameters for all six model variants.

---

## SkyDreamer and the model-based alternative

SkyDreamer, also from TU Delft MAVLab, takes a fundamentally different approach: an **Informed DreamerV3 world model** (~12 million parameters) that combines perception, state estimation, and control into a single learned system. Where MonoRace uses separate modules for segmentation, corner detection, PnP, EKF, and control, SkyDreamer maps binary segmentation masks + gyroscope body rates + motor RPMs directly to four motor commands at **90 Hz** on the same Jetson Orin NX hardware.

The architecture builds on the standard DreamerV3 RSSM (Recurrent State-Space Model) with a **GRU-based sequence model**, 32 categorical variables with 32 classes each forming a 1024-dimensional discrete stochastic state, and crucially, an **Informed Dreamer decoder** that reconstructs privileged information instead of images. During training only, the world model decodes: world-frame and gate-frame position and velocity, roll/pitch/yaw, ground-truth body rates and propeller speeds, **camera extrinsics** (eliminating manual calibration), and **drone dynamics parameters** (enabling automatic adaptation to battery depletion and motor wear). This makes the world model simultaneously an implicit state estimator and a system identifier.

Training requires approximately **17–35 million environment steps over ~50 hours on an NVIDIA A100**. SkyDreamer achieved **21 m/s** on a large track with 100% success rate on small tracks (25 laps each) and demonstrated real-time parameter estimation convergence within 50–100 timesteps. A separate **StochGAN** augments training segmentation masks with realistic noise for sim-to-real transfer. The deliberate exclusion of accelerometer data (which saturates under high-g) is a design choice shared with the competition constraints.

UZH RPG's **Dream to Fly** (arXiv 2501.14377) is the comparison point: standard DreamerV3 trained from raw RGB pixels with PyTorch, outputting CTBR (collective thrust + body rates) requiring an inner-loop controller. It proved that DreamerV3 can learn from pixels where **PPO completely fails** (10M+ steps, zero reward), but only achieved 8 m/s and required offboard computation with hardware-in-the-loop rendering — no true visual sim-to-real transfer. SkyDreamer's use of binary segmentation masks as input and privileged decoding (rather than image reconstruction) represent the critical advances.

---

## What we know about the competition platform

The AI Grand Prix, announced January 27, 2026, is organized by Anduril Industries in partnership with DCL and Neros Technologies. Registration is free, open to teams of 1–8, and over 1,000 teams signed up within 24 hours. The timeline runs: **virtual qualification rounds May–July 2026**, physical qualifier in Southern California in September, and championship finals in Columbus, Ohio in November. Interface specifications were scheduled for late March 2026, and the **simulator releases in May 2026**.

All teams use identical Neros drones equipped with DCL's AI vector module. Based on available information and the A2RL precedent, expect: a **single wide-angle FPV camera** (~12MP), accelerometer, gyroscope, motor RPM readouts, and likely an **NVIDIA Jetson Orin NX** compute module. No LiDAR, no GPS, no absolute position data beyond a possible starting position. The physical course is indoor with consistent lighting, obstacles, visual distractions, and at the finals, spectator interference (cameras, flash). Teams submit **Python-based algorithms** that must fly fully autonomously — using Wi-Fi/Bluetooth for piloting means disqualification.

Virtual Round 1 is intentionally simple: few gates, desaturated environment with visually highlighted gates, no wind. Round 2 escalates dramatically: a real **3D-scanned environment**, visually complex course, and more gates. The drone will not know the track layout in advance — gate detection and potentially SLAM are required. Scoring is primarily time-based, but **all gates must be passed** for a valid run. This creates the fundamental speed-vs-reliability tension that defined MonoRace's M16-to-M23 spectrum.

Key unknowns as of April 2026: the simulator engine (likely DCL's custom platform, possibly based on their existing "DCL – The Game"), the exact Python API specification (function signatures, callbacks, I/O format), detailed drone specs, and how many teams advance from virtual to physical qualification. Participants retain full IP ownership of their code. Generative AI and open-source tools are permitted with disclosure.

---

## UZH RPG's post-Swift research toolkit

The Robotics and Perception Group at UZH has published a cascade of advances since Swift (Nature 2023) that map directly to competition approaches. **Actor-Critic MPC** (Romero et al., IEEE T-RO 2025) embeds a differentiable MPC inside PPO's actor-critic framework, achieving 21 m/s with **better out-of-distribution robustness** than standard MLP policies — it maintains high success rates under mass, inertia, and body-rate-limit variations without retraining. The open-source code at `github.com/uzh-rpg/acmpc_public` includes the complete differentiable quadrotor dynamics model.

The **Bootstrapping RL with Imitation** pipeline (Xing et al., CoRL 2024) solves the exploration problem for vision-based policies through three phases: train a privileged state-based PPO teacher, distill to a vision-based student via DAgger (using Temporal Convolutional Networks for both visual embedding and IMU history with a 2-layer, 512-hidden-dim MLP), then **adaptively fine-tune with RL** so the student surpasses the teacher. This is the most practical pipeline for a solo developer who can't afford the compute for DreamerV3.

For **visual sim-to-real transfer**, the contrastive learning approach (Xing et al., ICRA 2024) trains a ResNet50 encoder with an adaptive multi-pair contrastive loss to produce **128-dimensional embeddings** with 0.99 mean cosine similarity across different visual environments, enabling **64% zero-shot success** in unseen scenes (all baselines: 0%). The novel adaptive temperature τ scales with both position difference and quaternion angle difference.

**Environment as Policy** (Wang et al., ICRA 2025) addresses track generalization through a secondary RL agent that dynamically designs training environments based on the racing agent's current performance — automatic curriculum learning that outperforms manual domain randomization. **Back to Newton's Laws** (Zhang et al., Nature Machine Intelligence 2025) demonstrates **10× faster training** than standard RL by backpropagating analytical gradients through a differentiable point-mass physics model, achieving 90% success rates versus 60% for standard RL baselines.

TII Abu Dhabi's **"On Your Own"** system (Bosello et al., arXiv 2510.13644) is directly competition-relevant: it achieves pro-level racing in uninstrumented arenas using model distillation from **Grounding DINO fine-tuned on only 80 manually labeled frames**, which then auto-labels data for real-time YOLO gate detection. This reached 21.157 m/s and earned 2nd place at the A2RL Grand Challenge plus 1st at the Multi-Drone Challenge.

---

## Training infrastructure for a resource-constrained solo developer

The fastest path to competitive PPO training combines **Crazyflow** (UTIAS DSL's JAX-based GPU simulator achieving ~100 million steps/second on RTX 4090 with 1 million parallel environments) with **lsy_drone_racing** (which wraps Crazyflow with TOML-defined gate tracks and Gymnasium-compatible racing environments). However, **JAX GPU support on Jetson is problematic** — multiple developers report unresolved build failures on ARM aarch64. The Jetson AGX Orin 64GB, with 2,048 CUDA cores (Ampere) at 1.3 GHz and 204.8 GB/s memory bandwidth, is roughly **8× fewer cores and 5× less bandwidth** than an RTX 4090. NVIDIA and the community consensus: Jetson is primarily for inference, not training.

The recommended architecture is **cloud training + Jetson inference**: rent an RTX 4090 or A100 on Lambda Labs, Vast.ai, or RunPod ($0.50–$2/hour), train with Crazyflow/lsy_drone_racing, export the policy to ONNX, convert to TensorRT FP16, and deploy on the Jetson. For the competition specifically, you'll train against the DCL simulator (releasing May) on a cloud instance and deploy the Python stack to the competition drone.

- **Crazyflow + lsy_drone_racing**: Best for RL training throughput. JAX-native, 100M steps/sec, TOML gate configs, Gymnasium API. Cloud-only for GPU acceleration.
- **Isaac Drone Racer** (`github.com/kousheekc/isaac_drone_racer`): Purpose-built for drone racing RL with 4,096 parallel environments on Isaac Lab. Trains racing policies "within minutes." Cannot run on Jetson — requires desktop RTX GPU.
- **gym-pybullet-drones**: Easiest local setup (PyBullet + PyTorch both work on Jetson) but CPU-only physics at ~5 kHz and no built-in racing environments.
- **rl-tools** ("Learning to Fly"): C++ header-only library that trains a full quadrotor control policy in **18 seconds** on a laptop M1. Pure C++ with microcontroller deployment. Excellent for rapid iteration but limited to hover/trajectory tracking, no gate racing.

For NixOS on Jetson, `github.com/anduril/jetpack-nixos` (Anduril's own repository, 358 stars) supports Orin AGX with JetPack 5 and 6, auto-configures CUDA via `hardware.nvidia-jetpack.enable = true` and `hardware.nvidia-jetpack.som = "orin-agx"`. Set `cudaCapabilities = ["8.7"]` for Orin's Ampere architecture. Container support via `nvidia-container-toolkit` lets you run Ubuntu-based Docker images for any software that resists Nix packaging.

---

## Practical implementation: perception, control, and optimization

**PPO implementation**: Start with **CleanRL's `ppo_continuous_action.py`** (~340 lines, single-file, fully transparent). It's the best starting point for a solo developer who needs to understand and modify every detail. Stable-Baselines3 is faster to prototype but harder to customize for asymmetric actor-critic or domain-specific tricks. For JAX-native training with Crazyflow, CleanRL also provides `ppo_atari_envpool_xla_jax_scan.py` as a JAX PPO reference.

**Gate segmentation on Jetson**: Target sub-5ms inference at 320×240 with TensorRT FP16. Recommended architectures ranked by speed-accuracy tradeoff:

- **MobileNetV3-Small encoder + lightweight U-Net decoder**: 3–5ms at 320×240 with TRT FP16 on AGX Orin
- **BiSeNet V2**: Designed for real-time segmentation, 107+ FPS at edge
- **YOLOv8-seg Nano**: 137+ FPS on Jetson Orin Nano in PyTorch; substantially faster with TRT
- **PencilNet**: Lightweight backbone on pencil filter with zero-shot sim-to-real transfer, robust to illumination

For domain randomization in synthetic gate data, randomize: background textures (30+ diverse textures), floor textures, gate textures and shapes, ambient and emissive lighting (uniform [0,1]), gate positions and orientations, camera noise models, and drone dynamics (10–50% parameter variation). UZH RPG's foundational "Deep Drone Racing" paper showed that **0% randomization completely fails sim-to-real transfer**, while 10–30% dramatically improves robustness. MonoRace used 40–50% and SkyDreamer used extensive dynamics randomization. Tools: Gazebo/Unity/Blender for offline dataset generation; the competition's DCL simulator for in-distribution augmentation once released.

**Deployment pipeline**: PyTorch → `torch.onnx.export()` → ONNX → TensorRT via `trtexec`. FP16 gives **2–3× speedup** over FP32 with negligible accuracy loss (under 1%). INT8 adds another 2–4× but requires a calibration dataset of 100–1000 representative images. For the MLP control network (3×64, ~12K parameters), inference is sub-microsecond — the bottleneck is perception, not control. **JAX-to-PyTorch bridging** via DLPack provides zero-copy GPU tensor transfer: `torch.utils.dlpack.from_dlpack(jax.dlpack.to_dlpack(jax_array))`. But the simpler approach is training entirely in JAX and exporting the final policy to ONNX.

---

## Novel approaches worth exploring as a competitive edge

**Preference-based RL** (UZH RPG, arXiv 2508.18817, August 2025) offers the most immediately applicable novel technique. Their **REC (Reward Ensemble under Confidence)** framework achieves 88.4% of hand-crafted reward performance versus only 55.2% for standard Preference PPO — and hand-crafted rewards agree with human judgment only 60.7% of the time. The pipeline collects human comparisons between trajectory segment pairs, trains an ensemble of distributional reward models with per-timestep uncertainty, and uses confidence-weighted rewards for policy optimization. This transfers zero-shot from sim to real. For drone racing, this could capture subjective racing quality — smooth cornering, efficient lines, safe margins — that traditional reward engineering misses.

**3D Gaussian Splatting for track reconstruction** is the highest-impact sim-to-real technique available. FalconGym demonstrated zero-shot sim-to-real transfer of visual control policies learned in NeRF environments for quadrotor gate racing. SOUS VIDE (IROS 2025) integrates 3DGS into end-to-end visual policy learning with photorealistic real-time rendering. For the AI Grand Prix, the strategy is: capture the competition track during the physical qualifier's two-week training window, build a photorealistic 3DGS reconstruction, and fine-tune policies in this reconstructed environment. This collapses the visual sim-to-real gap.

**DINOv2 knowledge distillation** could solve visual transfer more elegantly than contrastive learning. Use DINOv2 as a frozen teacher to extract universal visual features from diverse environments, then train a small student network (deployable on Jetson) via feature matching. This leverages foundation model generalization without the runtime cost — DINOv2 ViT models are too large for real-time Jetson inference, but a distilled MobileNet student isn't.

**Diffusion models for trajectory generation** (demonstrated for aerobatic flight in 2025) can produce diverse, dynamically-feasible racing trajectories for imitation learning warmstarts — addressing the bootstrapping problem of RL from scratch. The limitation is inference speed (multiple denoising steps), making them suitable for **offline trajectory banks** rather than real-time planning.

**Curriculum RL via Environment as Policy** (UZH, ICRA 2025) is directly applicable: a secondary RL agent designs progressively harder track layouts based on the racing agent's current ability, outperforming manual domain randomization for track generalization. Since the AI Grand Prix uses unknown tracks, this is a strong generalization strategy.

---

## Competition intelligence and strategic positioning

The competitive landscape is dominated by two labs. **TU Delft MAVLab** has won AlphaPilot 2019 ($1M) and A2RL 2025 ($1M) using G&CNet-based approaches, and their system was built on the exact DCL-partnered platform the AI Grand Prix uses. **UZH RPG** created Swift (Nature 2023), the first AI to beat human racing champions, and has the deepest research pipeline in vision-based agile flight. Both are near-certain competitors. **CTU Prague (MRS Group/Fly4Future)** placed 3rd/4th at A2RL 2025. **TII Abu Dhabi** took 2nd at A2RL with their YOLO+VIO stack. A team using a **cultured mouse brain biological computer** has been confirmed by Palmer Luckey. No official team roster exists yet.

The `awesome-autonomous-drone-racing` GitHub repository aggregates the full ecosystem: simulators (Aerial Gym, Isaac Gym, Crazyflow, Flightmare), frameworks (CleanRL, SB3, rl-tools, acados), key papers, datasets (UZH-FPV, Blackbird, EuRoC), and hardware references (A2RL/TII open design at ~966g).

**No official AI Grand Prix starter kit, example code, or Discord community** exists yet. The DCL simulator and API documentation release in May 2026. Updates come via weekly newsletters from `theaigrandprix.com`.

---

## Recommended phased roadmap

**Phase 1 (April – early May): Foundation.** Set up jetpack-nixos on the Orin AGX with CUDA 8.7 support. Provision a cloud GPU instance. Get Crazyflow + lsy_drone_racing running with PPO training on the cloud. Implement a basic MLP policy (3×64, following MonoRace) that can navigate a 4-gate track in simulation. Target: sub-hour training to convergence on a simple track.

**Phase 2 (May – June): Competition integration.** When the DCL simulator drops in May, immediately port your pipeline. Study the Python API, characterize the drone dynamics model, and build domain randomization around it. Implement GateSeg-style segmentation (MobileNetV3-UNet, 384×384) trained on synthetic gate images with heavy domain randomization. Deploy via TensorRT FP16 on the Jetson for testing. Submit to Round 1 virtual qualifier — prioritize **reliability over speed**.

**Phase 3 (June – August): Performance push.** Implement the UZH teacher-student pipeline: privileged PPO teacher → DAgger distillation to vision-based student → RL fine-tuning. Add MonoRace-style adaptive cropping and multi-gate PnP for improved state estimation. Experiment with SkyDreamer's Informed DreamerV3 approach (JAX, ~12M parameters) as a higher-ceiling alternative. Apply Environment as Policy for track generalization. Submit to Round 2 with visually robust policies.

**Phase 4 (September): Physical qualifier.** In the two-week SoCal training window, capture the track with 3DGS for photorealistic sim fine-tuning. Use the 80-image Grounding DINO → YOLO distillation pipeline from TII's "On Your Own" for rapid visual adaptation. Implement IMU saturation handling following MonoRace's model-predicted acceleration fallback. Target the reliability end of the Pareto front — finishing consistently beats occasional fast crashes.

**Phase 5 (October – November): Finals optimization.** Tune the speed-reliability tradeoff with preference-based RL if hand-crafted rewards plateau. Push toward direct motor control at 500 Hz if the API permits, eliminating inner-loop controller latency. Maximum domain randomization. Multiple model variants at different aggression levels. Race the most reliable variant until confident, then switch to the fastest variant that has >80% completion rate.

---

## Conclusion

The AI Grand Prix's monocular-vision-plus-IMU constraint and Python-based format make this fundamentally a **software perception and RL problem**. MonoRace's modular architecture (segmentation → PnP → EKF → MLP control) is the proven winning approach; SkyDreamer's end-to-end Informed DreamerV3 is the higher-ceiling but less-tested alternative. A solo developer's key advantages are iteration speed and the ability to run unconventional experiments — preference-based reward learning, 3DGS track reconstruction, and DINOv2 knowledge distillation are all feasible differentiators that established labs may overlook. The critical constraint is that the Jetson AGX Orin 64GB is an inference device, not a training platform — all heavy RL computation should happen on cloud GPUs, with the Jetson running TensorRT-optimized perception (sub-5ms) and a tiny MLP controller. The competition's strongest signal: **reliability wins qualifying rounds**. AlphaPilot was won by the team that crashed in event one, iterated aggressively, then finished consistently while others DNF'd. Build for robustness first, then push speed.