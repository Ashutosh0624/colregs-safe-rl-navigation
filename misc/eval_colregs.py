"""
Phase 2 evaluation harness for colregs-safe-rl-navigation.

Runs the same seeded encounters under several conditions and reports
confidence-bounded results, without modifying the repo:

    off        : runtime verifier disabled (PPO / controller acts alone)
    on         : verifier enabled (as in the repo)
    on_lagK    : verifier enabled, but it sees intruder data that is K steps old
                 (models AIS / sensor / link latency; 1 step = DT)

Usage:
    python eval_colregs.py --repo PATH --model results/models/colregs_ppo_stage2_final.zip
    python eval_colregs.py --repo PATH --policy los          # heuristic baseline
Options: --episodes 500 --lags 0 3 10 --workers 4 --out results.json

Author: Ashutosh Kumar Tiwari (evaluation harness)
"""
import argparse, json, math, os, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = None


def _setup(repo):
    global REPO
    REPO = os.path.abspath(repo)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


# ── statistics ────────────────────────────────────────────────
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cp_upper(k, n, alpha=0.05):
    """One-sided Clopper-Pearson upper bound (exact). k=0 -> 1-alpha**(1/n)."""
    if k >= n:
        return 1.0
    if k == 0:
        return 1 - alpha ** (1.0 / n)
    from scipy.stats import beta
    return float(beta.ppf(1 - alpha, k + 1, n - k))


# ── environment wrapper ───────────────────────────────────────
def make_env(verifier_on, lag):
    from environment.ship_env_colregs import COLREGSEnv
    from ship_dynamics.constants import DELTA_MAX

    class EvalEnv(COLREGSEnv):
        """Same dynamics/reward/termination as COLREGSEnv.step, plus a
        verifier switch, stale intruder data for the verifier, and logging."""

        def reset(self, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            self.hist = deque(maxlen=lag + 1)
            self.min_d = self.intruder.distance_to(0.0, 0.0) if self.intruder else 99.0
            self.would_block = 0      # steps where verifier flags the policy action
            self.blocked = 0          # steps where the action was actually replaced
            self.checks = 0
            self.ovh = []
            self.sit_log = deque(maxlen=20)
            self.enc = None
            self.turns = {}           # situation -> [steps with delta<-5, steps with delta>+5]
            return obs, info

        def step(self, action):
            delta_c = float(np.clip(action[0], -DELTA_MAX, DELTA_MAX))
            it = self.intruder
            self.hist.append((it.x, it.y))
            sx, sy = self.hist[0]                  # oldest = lag steps old
            # stale view of the intruder as the verifier would receive it
            from environment.intruder_vessel import IntruderVessel
            ghost = IntruderVessel(sx, sy, it.psi, it.u)
            sit = ghost.colregs_situation(self.state.x, self.state.y, self.state.psi)
            brg = ghost.relative_bearing_from(self.state.x, self.state.y, self.state.psi)
            d = ghost.distance_to(self.state.x, self.state.y)
            if self.enc is None and sit not in ("SAFE",):
                self.enc = sit                     # first non-safe classification
            safe_a, ok, ms = self.verifier.verify(delta_c=delta_c, situation=sit,
                                                  bearing=brg, d_int=d)
            if sit != "SAFE" and d <= self.verifier.SAFE_DISTANCE:
                self.checks += 1
                self.ovh.append(ms)
            if not ok:
                self.would_block += 1
                if verifier_on:
                    delta_c = safe_a
                    self.blocked += 1
            self.sit_log.append((sit, round(d, 2), round(delta_c, 1), ok))
            if sit != "SAFE":
                tc = self.turns.setdefault(sit, [0, 0])
                if delta_c < -5: tc[0] += 1
                elif delta_c > 5: tc[1] += 1

            self.state = self.model.step(self.state, delta_c)
            self.n_steps += 1
            it.step(self.dt)
            dc, chi_e, dwp = (self._cross_track_error(), self._course_angle_error(),
                              self._distance_to_goal())
            situation = self._get_colregs_situation()
            self.min_d = min(self.min_d, it.distance_to(self.state.x, self.state.y))
            reward = self._compute_reward(dc, chi_e, dwp, situation, delta_c)
            terminated, truncated = self._check_done(dwp, situation)
            if terminated and dwp < self.goal_tol:
                reward += 100.0
            info = {"dwp": dwp, "colregs_situation": situation, "chi_e": chi_e}
            return self._get_observation(), reward, terminated, truncated, info

    return EvalEnv(encounter_type="random", intruder_enabled=True)


# ── policies ──────────────────────────────────────────────────
def los_policy(env):
    """PD line-of-sight heading controller toward the waypoint, with no collision
    avoidance of its own (baseline to validate the harness; ~95% open-water
    success). Sign checked empirically: positive rudder increases psi."""
    def act(obs):
        chi_e, r = obs[1] * np.pi, obs[3] * 2.0      # de-normalise (env r_max = 2)
        return np.array([float(np.clip(-30.0 * chi_e - 60.0 * r, -35, 35))], dtype=np.float32)
    return act


def run_chunk(args):
    repo, model_path, policy, cond, lag, seeds = args
    _setup(repo)
    import torch
    torch.set_num_threads(1)
    env = make_env(cond != "off", lag)
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        act = lambda o: model.predict(o, deterministic=True)[0]
    else:
        act = los_policy(env)
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        while True:
            obs, r, te, tr, info = env.step(act(obs))
            if te or tr:
                break
        coll = info["colregs_situation"] == "COLLISION"
        rows.append(dict(
            seed=int(s), success=bool(info["dwp"] < env.goal_tol), collision=bool(coll),
            timeout=bool(tr), steps=env.n_steps, min_d=float(env.min_d),
            enc=env.enc or "NONE", would_block=env.would_block, blocked=env.blocked,
            checks=env.checks, ovh=env.ovh, turns=env.turns,
            last=list(env.sit_log)[-6:] if coll else None))
    return rows


def summarise(rows):
    n = len(rows)
    k = lambda f: sum(1 for r in rows if f(r))
    succ, coll = k(lambda r: r["success"]), k(lambda r: r["collision"])
    near = k(lambda r: r["min_d"] < 2.0)          # inside SAFETY_RADIUS
    ovh = np.array([x for r in rows for x in r["ovh"]]) if any(r["ovh"] for r in rows) else np.array([0.0])
    checks = sum(r["checks"] for r in rows)
    by_enc = {}
    for e in sorted({r["enc"] for r in rows}):
        sub = [r for r in rows if r["enc"] == e]
        by_enc[e] = dict(n=len(sub), collisions=sum(r["collision"] for r in sub),
                         success=sum(r["success"] for r in sub))
    turns = {}
    for r in rows:
        for s_, (a_, b_) in r["turns"].items():
            tt = turns.setdefault(s_, [0, 0]); tt[0] += a_; tt[1] += b_
    return dict(
        executed_turn_steps_neg_pos=turns,
        episodes=n,
        success=succ, success_rate=succ / n, success_ci95=wilson(succ, n),
        collisions=coll, collision_rate=coll / n, collision_ci95=wilson(coll, n),
        collision_upper95=cp_upper(coll, n),
        near_miss_lt2L=near, near_miss_rate=near / n,
        min_sep_median=float(np.median([r["min_d"] for r in rows])),
        verifier_checks=checks,
        would_block_steps=sum(r["would_block"] for r in rows),
        blocked_steps=sum(r["blocked"] for r in rows),
        overhead_ms_mean=float(ovh.mean()), overhead_ms_p99=float(np.percentile(ovh, 99)),
        by_first_encounter=by_enc,
        collision_cases=[dict(seed=r["seed"], enc=r["enc"], last=r["last"])
                         for r in rows if r["collision"]][:10],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--policy", default="los", choices=["los"])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--lags", type=int, nargs="*", default=[0, 3, 10])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed0", type=int, default=10_000)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    seeds = np.arange(a.seed0, a.seed0 + a.episodes)
    chunks = np.array_split(seeds, a.workers)
    conds = [("off", 0)] + [("on" if L == 0 else f"on_lag{L}", L) for L in a.lags]
    out = dict(config=vars(a), conditions={})
    for cond, lag in conds:
        t = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for part in ex.map(run_chunk, [(a.repo, a.model, a.policy, cond, lag, c.tolist())
                                                      for c in chunks]) for r in part]
        s = summarise(rows)
        out["conditions"][cond] = s
        lo, hi = s["collision_ci95"]
        print(f"{cond:9s} n={s['episodes']}  success={100*s['success_rate']:5.1f}%  "
              f"collisions={s['collisions']:3d} ({100*s['collision_rate']:.1f}%, 95% CI {100*lo:.1f}-{100*hi:.1f}%)  "
              f"near<2L={s['near_miss_lt2L']:3d}  blocked={s['blocked_steps']:5d}/{s['verifier_checks']}  "
              f"ovh={s['overhead_ms_mean']:.2f}ms (p99 {s['overhead_ms_p99']:.2f})  [{time.time()-t:.0f}s]",
              flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("saved", a.out)


if __name__ == "__main__":
    main()
