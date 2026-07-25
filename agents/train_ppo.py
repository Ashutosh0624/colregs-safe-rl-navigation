"""
PPO Training Script — Ship Navigation

Trains a PPO agent to navigate KCS ship to waypoints
using the ShipEnv Gymnasium environment.

Algorithm: PPO (Proximal Policy Optimization)
Library:   Stable-Baselines3
Policy:    MlpPolicy (Multi-layer Perceptron)

Reference:
    Rohit Deraj et al. (2023) — Table 7 (hyperparameters adapted)
    PPO replaces DQN for continuous action space

Author: Ashutosh Kumar Tiwari
Date:   25th July 2026
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback
)
from stable_baselines3.common.monitor import Monitor

from environment.ship_env import ShipEnv


# ── Directories ───────────────────────────────────────────────
LOG_DIR        = 'results/logs/'
MODEL_DIR      = 'results/models/'
TENSORBOARD_DIR = 'results/tensorboard/'

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TENSORBOARD_DIR, exist_ok=True)


def make_env():
    """Create monitored environment."""
    env = ShipEnv()
    env = Monitor(env, LOG_DIR)
    return env


def train():
    """
    Train PPO agent on ship navigation task.

    Hyperparameters adapted from Rohit et al. Table 7.
    Key difference: PPO with continuous actions
    vs Rohit's DQN with discrete actions.
    """

    print("=" * 50)
    print("Ship Navigation PPO Training")
    print("=" * 50)

    # ── Environment ───────────────────────────────────────────
    env = make_env()
    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")

    # ── PPO Agent ─────────────────────────────────────────────
    # Hyperparameters — adapted from Rohit Table 7
    model = PPO(
        policy          = 'MlpPolicy',
        env             = env,
        device          = 'cpu',
        learning_rate   = 3e-4,       # standard PPO lr
        n_steps         = 2048,       # steps per update
        batch_size      = 64,         # minibatch size
        n_epochs        = 10,         # epochs per update
        gamma           = 0.95,       # discount — Table 7
        gae_lambda      = 0.95,       # GAE lambda
        clip_range      = 0.2,        # PPO clip parameter
        ent_coef        = 0.01,       # entropy bonus
        verbose         = 1,
        tensorboard_log = TENSORBOARD_DIR,
        seed            = 42,
        policy_kwargs   = dict(
            net_arch = [64, 64]       # hidden layers — Table 7
        )
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"Training for 100,000 steps...\n")

    # ── Callbacks ─────────────────────────────────────────────
    # Save checkpoint every 10000 steps
    checkpoint_cb = CheckpointCallback(
        save_freq   = 10_000,
        save_path   = MODEL_DIR,
        name_prefix = 'ship_ppo'
    )

    # ── Train ─────────────────────────────────────────────────
    model.learn(
        total_timesteps = 100_000,    # start small — test karo
        callback        = checkpoint_cb,
        progress_bar    = True
    )

    # ── Save final model ──────────────────────────────────────
    model.save(f'{MODEL_DIR}ship_ppo_final')
    print(f"\nModel saved: {MODEL_DIR}ship_ppo_final")

    return model


def evaluate(model, n_episodes=5):
    """
    Evaluate trained agent on ship navigation.

    Args:
        model      : Trained PPO model
        n_episodes : Number of evaluation episodes
    """
    print("\n" + "=" * 50)
    print("Evaluation")
    print("=" * 50)

    env = ShipEnv()

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep * 100)
        goal = env.get_goal()
        total_reward = 0
        steps = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            if terminated or truncated:
                success = info['dwp'] < 0.5
                print(f"  Episode {ep+1}: "
                      f"steps={steps:3d} "
                      f"reward={total_reward:7.1f} "
                      f"dwp={info['dwp']:.2f}L "
                      f"{'✅ GOAL' if success else '❌ FAIL'}")
                break

    env.close()


if __name__ == '__main__':
    # Train
    model = train()

    # Evaluate
    evaluate(model, n_episodes=5)