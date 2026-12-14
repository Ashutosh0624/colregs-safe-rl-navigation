"""
@brief   Trajectory figure for the head-on override finding (seed 20001).
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Runs one close-encounter episode twice, supervisor off (C0) and v1 + CPA (C3),
with the same PPO policy on the training-time plant, and plots both ships.
Coordinates are rotated so the own ship's initial course points up and
starboard is to the right.
Run: python3 runs/fig_headon_trajectory.py [seed] -> runs/fig_headon_trajectory.pdf
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "misc"))
import eval_colregs as E
E._setup(REPO)
from stable_baselines3 import PPO
from stratified import make_episode

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20001
MODEL = os.path.join(REPO, "results/models/colregs_ppo_stage2_final.zip")


def run(spec, on):
    model = PPO.load(MODEL, device="cpu")
    env = E.make_env(on, 0, "training", spec, "stratified")
    obs, _ = env.reset(seed=SEED)
    own, intr, over = [], [], []
    for _ in range(300):
        own.append((env.state.x, env.state.y)); intr.append((env.intruder.x, env.intruder.y))
        obs, _, te, tr, info = env.step(model.predict(obs, deterministic=True)[0])
        over.append(not env.sit_log[-1][3] and on)
        if te or tr:
            own.append((env.state.x, env.state.y)); intr.append((env.intruder.x, env.intruder.y))
            break
    own, intr = np.array(own), np.array(intr)
    d = np.hypot(*(own - intr).T)
    return own, intr, np.array(over + [False]), int(np.argmin(d)), float(d.min()), info["colregs_situation"]


def rotate(p, theta):
    # earth frame x north, y east -> plot frame: up = initial course, right = starboard
    c, s = np.cos(theta), np.sin(theta)
    along = p[:, 0] * c + p[:, 1] * s
    stbd = -p[:, 0] * s + p[:, 1] * c
    return stbd, along


theta = make_episode(SEED)["own_psi"]
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.9), sharex=True, sharey=True)
for ax, (spec, on, title) in zip(axes, (("v0", False, "C0: supervisor off"), ("v1cpa", True, "C3: v1 + CPA"))):
    own, intr, over, k, dmin, end = run(spec, on)
    n = min(len(own), k + 25)
    ox, oy = rotate(own[:n], theta); ix, iy = rotate(intr[:n], theta)
    ax.plot(ox, oy, color="#1f4e79", lw=1.4, label="own ship", zorder=4)
    ax.plot(ix, iy, color="#b03a2e", lw=1.4, ls="--", label="intruder")
    if over[:n].any():
        ax.scatter(ox[over[:n]], oy[over[:n]], s=14, color="#e69f00", zorder=3, label="override step")
    ax.plot([ox[k], ix[k]], [oy[k], iy[k]], color="0.4", lw=0.8)
    ax.scatter([ox[0]], [oy[0]], s=12, color="#1f4e79", marker="^", zorder=4)
    ax.scatter([ix[0]], [iy[0]], s=12, color="#b03a2e", marker="v", zorder=4)
    sub = "collision" if end == "COLLISION" else f"passed, min. sep. {dmin:.2f} L"
    ax.set_title(f"{title}\n{sub}", fontsize=7)
    ax.set_xlim(-2.0, 3.0); ax.set_ylim(-0.5, 12.2)
    ax.set_aspect("equal"); ax.tick_params(labelsize=6); ax.grid(lw=0.3, alpha=0.5)
    ax.set_xlabel("starboard offset (L)", fontsize=6.5)
axes[0].set_ylabel("along initial course (L)", fontsize=6.5)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(HERE, "fig_headon_trajectory.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("saved", out)
