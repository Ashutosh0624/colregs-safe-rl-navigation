"""
PPO Training Script — Ship Navigation

Trains a PPO agent to navigate KCS ship to waypoints
using the ShipEnv Gymnasium environment.

Algorithm: PPO (Proximal Policy Optimization)
Library:   Stable-Baselines3
Policy:    MlpPolicy (Multi-layer Perceptron)

Changes v3 (26th July 2026):
    - learning_rate   : 3e-4 (fine-tuning stability)
    - batch_size      : 64    → 128   (4 parallel envs)
    - total_timesteps : 2M    → 3M    (more training)
    - n_envs          : 1     → 4     (parallel environments)
    - evaluate()      : 5 ep  → 10 ep (reliable success rate)
    - checkpoint      : ship_ppo_v3_* prefix
    - Removed duplicate make_vec_env import
    - Removed make_env() — replaced by make_vec_env

Reference:
    Rohit Deraj et al. (2023) — Table 7 (hyperparameters adapted)
    PPO replaces DQN for continuous action space

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback

from environment.ship_env import ShipEnv


# ── Directories ───────────────────────────────────────────────
LOG_DIR         = 'results/logs/'
MODEL_DIR       = 'results/models/'
TENSORBOARD_DIR = 'results/tensorboard/'

os.makedirs(LOG_DIR,         exist_ok=True)
os.makedirs(MODEL_DIR,       exist_ok=True)
os.makedirs(TENSORBOARD_DIR, exist_ok=True)


def train():
    """
    Train PPO agent on ship navigation task.

    Hyperparameters adapted from Rohit et al. Table 7.
    Key differences from v1/v2:
        - PPO with continuous actions vs Rohit's discrete DQN
        - 4 parallel environments for faster data collection
        - Reduced learning rate for stable fine-tuning
        - 3M total steps >> Rohit's 1.12M
    """

    print("=" * 50)
    print("Ship Navigation PPO Training — v3")
    print("=" * 50)

    # ── Vectorized Environment (4 parallel) ──────────────────
    # 4 parallel envs → 4x more diverse experience per update
    # Effective total interactions = 3M × 4 = 12M env steps
    env = make_vec_env(
        ShipEnv,
        n_envs      = 4,
        monitor_dir = LOG_DIR,
        seed        = 42
    )

    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    print(f"Parallel envs:     4")

    # ── PPO Agent ─────────────────────────────────────────────
    # Hyperparameters — adapted from Rohit Table 7
    model = PPO(
        policy          = 'MlpPolicy',
        env             = env,
        device          = 'cpu',          # MlpPolicy CPU faster than GPU
        learning_rate   = 3e-4,           # 3e-4 → 1e-4: stable fine-tuning
        n_steps         = 2048,           # steps per update per env
        batch_size      = 128,            # 64 → 128: suits 4 parallel envs
        n_epochs        = 10,             # epochs per update — Table 7
        gamma           = 0.95,           # discount factor — Table 7
        gae_lambda      = 0.95,           # GAE lambda
        clip_range      = 0.2,            # PPO clip parameter
        ent_coef        = 0.01,           # entropy bonus — exploration
        verbose         = 1,
        tensorboard_log = TENSORBOARD_DIR,
        seed            = 42,
        policy_kwargs   = dict(
            net_arch = [64, 64]           # hidden layers — Table 7
        )
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"Training for 3,000,000 steps...\n")

    # ── Callbacks ─────────────────────────────────────────────
    # Checkpoint every 10,000 steps
    checkpoint_cb = CheckpointCallback(
        save_freq   = 10_000,
        save_path   = MODEL_DIR,
        name_prefix = 'ship_ppo_v3'
    )

    # ── Train ─────────────────────────────────────────────────
    model.learn(
        total_timesteps = 3_000_000,
        callback        = checkpoint_cb,
        progress_bar    = True
    )

    # ── Save Final Model ──────────────────────────────────────
    model.save(f'{MODEL_DIR}ship_ppo_v3_final')
    print(f"\nModel saved: {MODEL_DIR}ship_ppo_v3_final")

    return model


def evaluate(model, n_episodes=10):
    """
    Evaluate trained agent on ship navigation.

    10 episodes (vs 5 in v1/v2) for reliable success rate.

    Args:
        model      : Trained PPO model
        n_episodes : Number of evaluation episodes (default: 10)
    """
    print("\n" + "=" * 50)
    print("Evaluation — v3")
    print("=" * 50)

    env = ShipEnv()
    successes = 0

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep * 100)
        total_reward = 0
        steps        = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps        += 1

            if terminated or truncated:
                success = info['dwp'] < 0.5
                if success:
                    successes += 1
                print(f"  Episode {ep+1:2d}: "
                      f"steps={steps:3d} "
                      f"reward={total_reward:7.1f} "
                      f"dwp={info['dwp']:.2f}L "
                      f"{'✅ GOAL' if success else '❌ FAIL'}")
                break

    print(f"\n  Success rate: {successes}/{n_episodes} "
          f"({100*successes/n_episodes:.0f}%)")
    env.close()


if __name__ == '__main__':
    # Train
    model = train()

    # Evaluate
    evaluate(model, n_episodes=10)