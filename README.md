# COLREGS-Safe RL Navigation

> **PPO-based autonomous ship navigation with Z3 SMT runtime safety verification**

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-green)](https://gymnasium.farama.org)
[![SB3](https://img.shields.io/badge/StableBaselines3-PPO-orange)](https://stable-baselines3.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Overview

This repository implements a **COLREGS-compliant reinforcement learning system** for autonomous ship navigation using:

- **PPO** (Proximal Policy Optimization) with continuous rudder control
- **MMG ship dynamics** (Yasukawa & Yoshimura, 2015) — KCS container ship
- **Z3 SMT solver** for runtime safety verification
- **Qt-QML HMI** for embedded deployment

Extends and improves upon **Rohit Deraj et al. (2023)** — NTNU/IIT Madras.

---

## Key Results (Phase 1 — Waypoint Navigation)

| Method | Algorithm | Action Space | Success Rate |
|--------|-----------|--------------|-------------|
| Rohit et al. (2023) | DQN | Discrete {-35°, 0°, +35°} | ~90% |
| **Ours (PPO v4)** | **PPO** | **Continuous [-35°, +35°]** | **92% (100 episodes)** |

> PPO with continuous rudder control is comparable to the Rohit et al. DQN baseline (92/100 vs ~90%; the difference is within sampling error).  
> Evaluated over 100 episodes with random waypoints (8L–28L distance), open water, no intruder.

---

## Phase 2 evaluation (December 2026)

Re-run of the Phase 2 agent (one intruder, random encounters) on 500 seeded episodes, with the verifier on and off and with stale intruder data fed to the verifier. Harness and raw results are on branch [`fix/mmg-rudder-inflow`](../../tree/fix/mmg-rudder-inflow) in `misc/`.

| Condition (training-time MMG) | Waypoint success | Collisions (95% CI) | Verifier overrides |
|---|---|---|---|
| Verifier off | 64.6% | 3 / 500 (0.2–1.7%) | – |
| Verifier on | 62.2% | 7 / 500 (0.7–2.9%) | 632 of 1193 checks |
| Verifier on, intruder data 3 steps old | 62.4% | 5 / 500 | 634 |
| Verifier on, intruder data 10 steps old | 63.6% | 4 / 500 | 679 |

What this shows:

- The verifier did not reduce collisions or near-misses (<2L: 25 with it, 26 without). It checks which way the ship turns once the intruder is within 5L, not whether the turn keeps the ships apart.
- 426 of 500 episodes never brought the intruder within 5L; all collisions came from the 74 that did.
- The PPO policy was trained before a fix to the MMG rudder inflow (missing `u` factor, Yasukawa & Yoshimura 2015). On the corrected model, success drops to 11–13% while the verifier's override rate barely changes (53% → 57%).
- Mean Z3 check time is about 1 ms (p99 1.4 ms) on a Ryzen laptop. The earlier "2.02 ms, 0% miss rate" figures came from a smaller run, and "miss rate" only meant that no action violating the encoded rules got through; they are superseded by the table above.

Known issue: the encoded crossing and overtaking rules do not match COLREGs geometry (an intruder at −45° is classed SAFE, and an intruder astern makes own ship act as the overtaking vessel). A fix is planned.

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│              RL Agent (PPO)                     │
│   State: [dc, chi_e, dwp, r]                   │
│   Action: delta_c ∈ [-35°, +35°] continuous    │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│         Z3 SMT Safety Verifier                 │
│   COLREGS formal specification                 │
│   Runtime override if violation detected       │
│   Overhead: ~1 ms per check (see Phase 2 eval) │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│       MMG Ship Dynamics Simulator               │
│   3-DOF nonlinear (surge, sway, yaw)           │
│   KCS container ship (L=233m, 24 knots)        │
│   Radau implicit solver (stiff ODE)            │
└─────────────────────────────────────────────────┘
```

---

## Repository Structure

```
colregs-safe-rl-navigation/
├── agents/
│   ├── train_ppo.py           # PPO training script (v4)
│   └── train_ppo_colregs.py   # Phase 2 COLREGS training
├── environment/
│   ├── ship_env.py            # Gymnasium environment (v4)
│   ├── ship_env_colregs.py    # COLREGS environment (Phase 2)
│   └── intruder_vessel.py     # Intruder vessel model
├── ship_dynamics/
│   ├── mmg_model.py           # MMG 3-DOF dynamics
│   ├── ship_state.py          # Ship state dataclass
│   └── constants.py           # KCS ship parameters (Tables 3-6)
├── safety/
│   └── safety_verifier.py     # Z3 SMT COLREGS verifier
├── hmi/
│   ├── main.py                # Qt-QML backend (Python)
│   └── main.qml               # QML dashboard frontend
├── videos/
│   └── working_demo_mute.mp4  # Live HMI demo
├── tests/
│   └── test_mmg.py            # MMG model unit tests
├── results/
│   └── figures/               # Training curves, evaluation plots
└── requirements.txt
```

---

## MDP Formulation

| Component | Description |
|-----------|-------------|
| **State** | `[dc, chi_e, dwp, r]` — cross-track error, course angle error, distance to waypoint, yaw rate |
| **Action** | `delta_c ∈ [-35°, +35°]` — continuous rudder angle |
| **Reward** | `r1 + r2 + r3 + proximity_bonus + 100*(goal reached)` |
| **Episode** | Ship navigates origin → random waypoint (8L–28L) |
| **Success** | `dwp < 0.5L` (within 116.5m of waypoint) |

### Reward Function (v4)

```python
r1 = 2*exp(-dc²/12.5) - 1          # cross-track error   [-1, +1]
r2 = 1.3*exp(-10|chi_e|) - 0.3     # course angle error  [-0.3, +1]
r3 = -(dwp / max_dist)              # distance penalty    [-1, 0]
proximity = 3*(1-dwp) if dwp < 1.0L # proximity bonus     [0, +3]
+100 on goal reached
```

> **Key insight**: Normalizing `r3` from `-dwp/4` (range [-7,0]) to `-(dwp/28)` (range [-1,0])  
> was the critical fix that improved success rate from 10% → 92%.

---

## Z3 SMT Safety Verifier

```
COLREGS Rules Formalized:
    Rule 8  — Action to avoid collision
    Rule 13 — Overtaking situation
    Rule 14 — Head-on situation → starboard turn enforced
    Rule 15 — Crossing situation → give-way enforced
    Rule 16 — Give-way vessel action

Performance (Dec 2026 re-evaluation, 500 episodes):
    Overhead : ~1 ms mean, 1.4 ms p99 per check
    Collisions: not reduced vs verifier off (see Phase 2 evaluation)
    Override : forced turn on HEAD_ON/CROSSING; see known issue above
```

---

## 🎥 Live Demo

> Real-time COLREGS Ship Navigation HMI — PPO agent + Z3 SMT Safety Verified

[![Watch Demo](https://img.shields.io/badge/▶%20Watch%20Demo-GitHub-blue?style=for-the-badge)](https://github.com/Ashutosh0624/colregs-safe-rl-navigation/issues/2)

**Demo shows:**
- Real-time ship navigation on 2D map with trail
- COLREGS situation detection (HEAD_ON, CROSSING, OVERTAKING)
- Z3 SMT safety verifier with live overrides
- Ship trail, intruder vessel, waypoint tracking
- Compass rose, zoom controls
- Recorded before the December 2026 re-evaluation

---

## Training Configuration (v4)

```python
algorithm       = PPO (Stable-Baselines3)
policy          = MlpPolicy [64, 64]
learning_rate   = 3e-4
n_steps         = 2048
batch_size      = 128
n_epochs        = 10
gamma           = 0.95
gae_lambda      = 0.95
clip_range      = 0.2
ent_coef        = 0.01
n_envs          = 4             # parallel environments
total_timesteps = 3_000_000
device          = cpu           # MlpPolicy faster on CPU
```

---

## Installation

```bash
git clone https://github.com/Ashutosh0624/colregs-safe-rl-navigation.git
cd colregs-safe-rl-navigation

conda create -n marine-rl python=3.12
conda activate marine-rl

pip install -r requirements.txt
```

---

## Usage

### Train PPO Agent

```bash
conda activate marine-rl
python agents/train_ppo.py
```

Monitor with TensorBoard:

```bash
tensorboard --logdir results/tensorboard/
# Open http://localhost:6006
```

### Evaluate Trained Model

```python
from stable_baselines3 import PPO
from environment.ship_env import ShipEnv

model = PPO.load('results/models/ship_ppo_v3_final')
env   = ShipEnv()

obs, _ = env.reset(seed=42)
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"dwp={info['dwp']:.2f}L")
        break
```

### Launch HMI Dashboard

```bash
conda activate marine-rl
python hmi/main.py
```

---

## Training History

| Version | Steps | n_envs | lr | Reward Fix | Success Rate |
|---------|-------|--------|----|------------|-------------|
| v1 | 1M | 1 | 3e-4 | r3 = -dwp/4 | 20% (1/5) |
| v2 | 2M | 1 | 3e-4 | r3 = -dwp/4 | 20% (1/5) |
| v3 | 3M | 4 | 1e-4 | r3 = -dwp/4 + proximity | 10% (1/10) |
| **v4** | **3M** | **4** | **3e-4** | **r3 normalized + relaxed termination** | **92% (92/100)** |

---

## Roadmap

- [x] **Phase 1**: Waypoint navigation — PPO agent (92% success rate)
- [x] **Phase 2**: COLREGS environment — collision avoidance rules
- [x] **Phase 3**: Z3 SMT runtime safety verifier integration
- [x] **Phase 4**: Qt-QML embedded HMI — live demo
- [ ] **Phase 5**: MMG model calibration (turning diameter fix)
- [ ] **Phase 6**: Multi-vessel scenarios

---

## References

1. Rohit Deraj, R.S. Sanjeev Kumar, Md Shadab Alam, Abhilash Somayajula. *"Deep Reinforcement Learning Based Controller for Ship Navigation."* 2023. NTNU/IIT Madras.

2. Yasukawa, H., Yoshimura, Y. (2015). *"Introduction of MMG standard method for ship maneuvering predictions."* Journal of Marine Science and Technology, 20, 37-52.

3. Schulman, J., et al. (2017). *"Proximal Policy Optimization Algorithms."* arXiv:1707.06347.

4. Fossen, T.I. (1999). *"Guidance and control of ocean vehicles."* University of Trondheim.

---

## Author

**Ashutosh Kumar Tiwari**  
Engineer II — Safran Engineering Services, Bangalore  
MSc Advanced Electrical & Electronics Engineering — University of Leicester  

*Research: Safety-Verified Embedded AI for Autonomous Systems*

---

## License

MIT License — see [LICENSE](LICENSE) for details.
