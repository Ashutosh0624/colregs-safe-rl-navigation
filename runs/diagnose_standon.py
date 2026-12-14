"""
@brief   Exploratory (not pre-registered) diagnosis of C4 overtaken collisions.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Re-runs every overtaken close-encounter episode that collided under C4
(LOS controller + v1 + CPA supervisor) and reports, per episode, the range at
which the separation check first predicted risk (DCPA < 2 L, 0 < TCPA < 30,
range < 10 L) and the range of the first override.
Run: python3 runs/diagnose_standon.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "misc"))
import eval_colregs as E
E._setup(REPO)
from stratified import make_episode
from safety.cpa_supervisor import cpa, CPASupervisor

load = lambda f, c: {e["seed"]: e for e in
                     json.load(open(os.path.join(HERE, f)))["conditions"][c]["episodes_detail"]}
c4, c0 = load("C4_stratified.json", "on"), load("C0_C1_stratified.json", "off")
seeds = [s for s in range(20000, 20300)
         if make_episode(s)["cls"] == "OVERTAKEN" and c4[s]["collision"]]

first_risk, first_override = [], []
for sd in seeds:
    env = E.make_env(True, 0, "training", "v1cpa", "stratified")
    obs, _ = env.reset(seed=sd)
    act = E.los_policy(env)
    risk_d = over_d = None
    for _ in range(300):
        it, s = env.intruder, env.state
        dc, tc = cpa(s.x, s.y, s.psi, s.u, it.x, it.y, it.psi, it.u)
        d = it.distance_to(s.x, s.y)
        obs, _, te, tr, _ = env.step(act(obs))
        sit, _, _, ok = env.sit_log[-1]
        if risk_d is None and sit != "SAFE" and dc < CPASupervisor.D_SAFE \
                and 0 < tc < CPASupervisor.T_H and d < CPASupervisor.R_ACT:
            risk_d = d
        if over_d is None and not ok:
            over_d = d
        if te or tr:
            break
    first_risk.append(risk_d); first_override.append(over_d)

print(f"C4 overtaken collisions: {len(seeds)}; also collided under C0: "
      f"{sum(c0[s]['collision'] for s in seeds)}")
print(f"range at first predicted risk (L): min {min(first_risk):.2f}, "
      f"median {np.median(first_risk):.2f}, max {max(first_risk):.2f}")
print(f"range at first override (L): min {min(first_override):.2f}, max {max(first_override):.2f}")
