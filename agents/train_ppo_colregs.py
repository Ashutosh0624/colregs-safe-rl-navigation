"""
PPO Training Script — Phase 2 COLREGS Navigation

Trains PPO agent on COLREGSEnv:
    - Waypoint navigation (Phase 1 foundation)
    - Single intruder vessel collision avoidance
    - COLREGS Rules 13, 14, 15, 16 compliance

Training Strategy — Curriculum Learning:
    Stage 1: intruder_enabled=False  (waypoint only, 500K steps)
    Stage 2: encounter_type='random' (mixed scenarios, 2.5M steps)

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

from environment.ship_env_colregs import COLREGSEnv


# ── Directories ───────────────────────────────────────────────
LOG_DIR         = 'results/logs/'
MODEL_DIR       = 'results/models/'
TENSORBOARD_DIR = 'results/tensorboard/'

os.makedirs(LOG_DIR,         exist_ok=True)
os.makedirs(MODEL_DIR,       exist_ok=True)
os.makedirs(TENSORBOARD_DIR, exist_ok=True)


def make_colregs_env(encounter_type='random', intruder_enabled=True):
    """Factory function for COLREGSEnv."""
    def _init():
        return COLREGSEnv(
            encounter_type   = encounter_type,
            intruder_enabled = intruder_enabled
        )
    return _init


def train_stage1(total_timesteps=500_000):
    """
    Stage 1 — Waypoint only (no intruder).

    Warm-start the agent on waypoint navigation
    before introducing intruder vessel.
    Uses pre-trained Phase 1 weights if available.
    """
    print("=" * 50)
    print("Phase 2 Training — Stage 1 (Waypoint Only)")
    print("=" * 50)

    # 4 parallel envs, no intruder
    env = make_vec_env(
        make_colregs_env(intruder_enabled=False),
        n_envs      = 4,
        monitor_dir = LOG_DIR,
        seed        = 42
    )

    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    print(f"Intruder:          Disabled")

    # Try loading Phase 1 weights
    phase1_model = f'{MODEL_DIR}ship_ppo_v3_final.zip'
    if os.path.exists(phase1_model):
        print(f"\nLoading Phase 1 weights: {phase1_model}")
        # Note: obs space changed (4→8), so we init fresh
        # but use same hyperparameters
        print("Note: Obs space changed 4→8, initializing fresh weights")

    model = PPO(
        policy          = 'MlpPolicy',
        env             = env,
        device          = 'cpu',
        learning_rate   = 3e-4,
        n_steps         = 2048,
        batch_size      = 128,
        n_epochs        = 10,
        gamma           = 0.95,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.01,
        verbose         = 1,
        tensorboard_log = TENSORBOARD_DIR,
        seed            = 42,
        policy_kwargs   = dict(net_arch=[64, 64])
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"Training Stage 1: {total_timesteps:,} steps...\n")

    checkpoint_cb = CheckpointCallback(
        save_freq   = 50_000,
        save_path   = MODEL_DIR,
        name_prefix = 'colregs_ppo_stage1'
    )

    model.learn(
        total_timesteps = total_timesteps,
        callback        = checkpoint_cb,
        progress_bar    = True
    )

    model.save(f'{MODEL_DIR}colregs_ppo_stage1_final')
    print(f"\nStage 1 saved: {MODEL_DIR}colregs_ppo_stage1_final")
    return model


def train_stage2(stage1_model=None, total_timesteps=2_500_000):
    """
    Stage 2 — Full COLREGS training with intruder.

    Continues from Stage 1 weights.
    Random encounter types for generalization.
    """
    print("\n" + "=" * 50)
    print("Phase 2 Training — Stage 2 (COLREGS + Intruder)")
    print("=" * 50)

    # 4 parallel envs, random encounters
    env = make_vec_env(
        make_colregs_env(encounter_type='random', intruder_enabled=True),
        n_envs      = 4,
        monitor_dir = LOG_DIR,
        seed        = 42
    )

    print(f"Observation space: {env.observation_space}")
    print(f"Intruder:          Enabled (random encounters)")

    if stage1_model is not None:
        print("Continuing from Stage 1 weights...")
        model = stage1_model
        model.set_env(env)
    else:
        # Check for saved Stage 1
        stage1_path = f'{MODEL_DIR}colregs_ppo_stage1_final.zip'
        if os.path.exists(stage1_path):
            print(f"Loading Stage 1: {stage1_path}")
            model = PPO.load(stage1_path, env=env)
        else:
            print("No Stage 1 found — training from scratch")
            model = PPO(
                policy          = 'MlpPolicy',
                env             = env,
                device          = 'cpu',
                learning_rate   = 1e-4,   # lower lr for fine-tuning
                n_steps         = 2048,
                batch_size      = 128,
                n_epochs        = 10,
                gamma           = 0.95,
                gae_lambda      = 0.95,
                clip_range      = 0.2,
                ent_coef        = 0.01,
                verbose         = 1,
                tensorboard_log = TENSORBOARD_DIR,
                seed            = 42,
                policy_kwargs   = dict(net_arch=[64, 64])
            )

    print(f"Training Stage 2: {total_timesteps:,} steps...\n")

    checkpoint_cb = CheckpointCallback(
        save_freq   = 50_000,
        save_path   = MODEL_DIR,
        name_prefix = 'colregs_ppo_stage2'
    )

    model.learn(
        total_timesteps = total_timesteps,
        callback        = checkpoint_cb,
        progress_bar    = True,
        reset_num_timesteps = False   # continue from stage 1
    )

    model.save(f'{MODEL_DIR}colregs_ppo_stage2_final')
    print(f"\nStage 2 saved: {MODEL_DIR}colregs_ppo_stage2_final")
    return model


def evaluate(model, n_episodes=20, encounter_type='random'):
    """
    Evaluate COLREGS agent.

    Reports:
        - Waypoint success rate
        - Collision rate
        - COLREGS compliance rate
    """
    print("\n" + "=" * 50)
    print(f"Evaluation — Phase 2 ({encounter_type} encounters)")
    print("=" * 50)

    env       = COLREGSEnv(encounter_type=encounter_type)
    successes = 0
    collisions = 0
    total_compliances  = 0
    total_violations   = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep * 13)
        total_reward = 0
        steps        = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps        += 1

            if terminated or truncated:
                success   = info['dwp'] < 0.5
                collision = info['colregs_situation'] == 'COLLISION'

                if success:   successes  += 1
                if collision: collisions += 1

                total_compliances += info['colregs_compliances']
                total_violations  += info['colregs_violations']

                status = '✅ GOAL' if success else ('💥 COLLISION' if collision else '❌ FAIL')
                print(f"  Ep {ep+1:2d}: steps={steps:3d} "
                      f"reward={total_reward:7.1f} "
                      f"dwp={info['dwp']:.2f}L "
                      f"comply={info['colregs_compliances']:2d} "
                      f"violate={info['colregs_violations']:2d} "
                      f"{status}")
                break

    print(f"\n{'='*50}")
    print(f"Waypoint success : {successes}/{n_episodes} "
          f"({100*successes/n_episodes:.0f}%)")
    print(f"Collisions       : {collisions}/{n_episodes} "
          f"({100*collisions/n_episodes:.0f}%)")
    print(f"Total compliances: {total_compliances}")
    print(f"Total violations : {total_violations}")
    if total_compliances + total_violations > 0:
        compliance_rate = 100 * total_compliances / (
            total_compliances + total_violations)
        print(f"Compliance rate  : {compliance_rate:.1f}%")
    env.close()


if __name__ == '__main__':
    # Stage 1 — Waypoint navigation (warm-up)
    model = train_stage1(total_timesteps=500_000)

    # Evaluate Stage 1
    evaluate(model, n_episodes=10, encounter_type='random')

    # Stage 2 — Full COLREGS training
    model = train_stage2(stage1_model=model,
                         total_timesteps=2_500_000)

    # Final evaluation
    evaluate(model, n_episodes=20, encounter_type='random')
