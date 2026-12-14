"""
@brief   Check every result number in the paper against its source.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Each check recomputes a value from the raw results (JSON, simulation or
checkpoint), formats it as the paper writes it, and looks for that exact text
in main.tex (whitespace and ~ normalised). Prints OK/FAIL per check.
Run: python3 runs/audit_paper.py path/to/main.tex [path/to/checkpoint.zip]
"""
import json, os, re, sys, zipfile
import numpy as np
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "misc"))
TEX = re.sub(r"\s+", " ", open(sys.argv[1]).read().replace("~", " "))
CKPT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "results/models/colregs_ppo_stage2_final.zip")

J = lambda p: json.load(open(os.path.join(REPO, p)))
old, fixed = J("misc/ppo_oldmmg.json")["conditions"], J("misc/ppo_fixedmmg.json")["conditions"]
S = J("runs/summary.json")
ep = lambda f, c: {e["seed"]: e for e in J("runs/" + f)["conditions"][c]["episodes_detail"]}
results = []


def check(label, text):
    t = re.sub(r"\s+", " ", text.replace("~", " "))
    ok = t in TEX
    results.append(ok)
    print(("OK   " if ok else "FAIL ") + f"{label}: expected text '{text}'")


p1 = lambda x: f"{100 * x:.1f}"
# ── round 1 (training-time and corrected plant) ──────────────
on, off = old["on"], old["off"]
tn, tf = on["executed_turn_steps_neg_pos"], off["executed_turn_steps_neg_pos"]
check("crossing, policy alone", f"starboard in {tf['CROSSING'][1]} of {sum(tf['CROSSING'])} steps")
check("crossing, supervisor on, all port", f"all {tn['CROSSING'][0]} steps were port turns")
check("head-on off", f"{tf['HEAD_ON'][1]} starboard and {tf['HEAD_ON'][0]} port steps")
check("head-on on", f"to {tn['HEAD_ON'][0]} port and none to starboard")
assert tn["CROSSING"][1] == 0 and tn["HEAD_ON"][1] == 0
bo, bf = on["by_first_encounter"], off["by_first_encounter"]
check("crossing success", f"from {bf['CROSSING']['success']} of {bf['CROSSING']['n']} episodes to "
                          f"{bo['CROSSING']['success']} of {bo['CROSSING']['n']}")
p = fisher_exact([[bf['CROSSING']['success'], bf['CROSSING']['n'] - bf['CROSSING']['success']],
                  [bo['CROSSING']['success'], bo['CROSSING']['n'] - bo['CROSSING']['success']]])[1]
check("crossing success Fisher", f"Fisher $p = {p:.2f}$")
p = fisher_exact([[on['collisions'], 500 - on['collisions']], [off['collisions'], 500 - off['collisions']]])[1]
check("collisions on/off", f"{on['collisions']} with it and {off['collisions']} without")
check("collisions Fisher", f"(Fisher $p = {p:.2f}$)")
check("near misses", f"({on['near_miss_lt2L']} against {off['near_miss_lt2L']})")
check("override count F1", f"{on['blocked_steps']} overrides and no violation")
check("checks F2", f"in {on['blocked_steps']} of its {on['verifier_checks']} checks")
check("success drop", f"from {p1(on['success_rate'])}\\% to {p1(fixed['on']['success_rate'])}\\%")
check("success drop off", f"from {p1(off['success_rate'])}\\% to {p1(fixed['off']['success_rate'])}\\%")
r1, r2 = on["blocked_steps"] / on["verifier_checks"], fixed["on"]["blocked_steps"] / fixed["on"]["verifier_checks"]
check("override share", f"went from {100 * r1:.0f}\\% to {100 * r2:.0f}\\%")
check("checks count", f"checks from {on['verifier_checks']} to {fixed['on']['verifier_checks']}")
check("abstract override", f"override rate of {100 * r1:.0f}--{100 * r2:.0f}\\%")
check("abstract success", f"from {100 * on['success_rate']:.0f}\\% to {100 * fixed['on']['success_rate']:.0f}\\%")
none = on["by_first_encounter"]["NONE"]["n"]
check("F4 no encounter", f"In {none} of the 500 episodes")
check("F4 close", f"Only {500 - none} of the 500")
n0 = np.log(0.05) / np.log(1 - 1e-3)
check("F4 n0", f"about {int(np.ceil(n0)):,} close encounters".replace(",", "{,}"))
check("F4 episodes", f"about {round(n0 / ((500 - none) / 500), -3):,.0f} episodes".replace(",", "{,}"))

# ── Table 2 rows (round 1), Z3 column excluded ───────────────
from math import isclose
def t2(plant, cond, d):
    lo, hi = d["success_ci95"]; clo, chi = d["collision_ci95"]
    succ = f"{p1(d['success_rate'])}\\% ({p1(lo)}--{p1(hi)})"
    coll = f"{d['collisions']} ({p1(clo)}--{p1(chi)}\\%)"
    check(f"Table 2 {plant} {cond}", f"{succ} & {coll} & {d['near_miss_lt2L']} & {d['blocked_steps']} / {d['verifier_checks']}")
for plant, src in (("training", old), ("corrected", fixed)):
    for cond in ("off", "on", "on_lag3", "on_lag10"):
        t2(plant, cond, src[cond])

# ── round 2 (Table 3 numbers used in the text) ────────────────
st, un = S["stratified"], S["uniform"]
check("H1 uniform", f"{p1(un['C2']['stbd_frac'])}\\% on the uniform set")
check("H1 lower CI", f"({p1(un['C2']['stbd_ci'][0])}\\%)")
check("H1 close set 100", f"{p1(st['C2']['stbd_frac'])[:-2]}\\% on the close-encounter set")
check("C1 stbd 0", f"went from {p1(st['C1']['stbd_frac'])[:-2]}\\% under v0")
check("H2", f"from {p1(st['C0']['coll_per_close'])}\\% to {p1(st['C3']['coll_per_close'])}\\%")
check("H2 p", f"$p={st['C3']['p_coll_holm']:.3f}$")
check("H2 success", f"from {p1(st['C0']['success'] / st['C0']['n'])}\\% to {p1(st['C3']['success'] / st['C3']['n'])}\\%")
check("H3", f"collided in {p1(st['C2']['coll_per_close'])}\\% of close encounters, not significantly "
            f"fewer than the {p1(st['C0']['coll_per_close'])}\\%")
assert st["C2"]["p_coll_holm"] > 0.05
check("H3 success", f"to {p1(st['C2']['success'] / st['C2']['n'])}\\%")
colls = [un[c]["collisions"] for c in ("C0", "C1", "C2", "C3", "C4")]
check("uniform collisions range", f"with {min(colls)} to {max(colls)} collisions per condition")
assert all(un[c]["p_coll_holm"] > 0.05 for c in ("C1", "C2", "C3", "C4"))
check("C4 uniform success", f"({p1(un['C4']['success'] / un['C4']['n'])}\\% success")
check("C4 close collisions", f"collided in {p1(st['C4']['coll_per_close'])}\\% of close")
check("abstract C2", f"left collisions at {p1(st['C2']['coll_per_close'])}\\% of close encounters")
check("abstract C3", f"halved them to {p1(st['C3']['coll_per_close'])}\\%")

# ── exploratory (Section 6.1) ─────────────────────────────────
from stratified import make_episode
c0, c3, c4 = ep("C0_C1_stratified.json", "off"), ep("C3_stratified.json", "on"), ep("C4_stratified.json", "on")
cls = {s: make_episode(s) for s in range(20000, 20300)}
ho = [s for s in cls if cls[s]["cls"] == "HEAD_ON"]
check("head-on 18 to 27", f"from {sum(c0[s]['collision'] for s in ho)} to {sum(c3[s]['collision'] for s in ho)}")
assert not any(c0[s]["collision"] and c3[s]["collision"] for s in ho)


def bow(s):
    e = cls[s]; b = np.arctan2(e["intruder"][1], e["intruder"][0]) - e["own_psi"]
    return np.arctan2(np.sin(b), np.cos(b)) > 0


for side, name in ((True, "Starboard bow"), (False, "Port bow")):
    S_ = [s for s in ho if bow(s) == side]
    a, b = sum(c0[s]["collision"] for s in S_), sum(c3[s]["collision"] for s in S_)
    check(f"bow table {name}", f"{name} & {len(S_)} & {a} & {b}")
ov = [s for s in cls if cls[s]["cls"] == "OVERTAKEN"]
check("overtaken C4", f"{sum(c4[s]['collision'] for s in ov)} of the 100 overtaken episodes")
check("overtaken C0/C3", f"against {sum(c0[s]['collision'] for s in ov)} under C0 and "
                         f"{sum(c3[s]['collision'] for s in ov)} under C3")

# ── checkpoint and plant facts ────────────────────────────────
d = json.loads(zipfile.ZipFile(CKPT).read("data"))
check("training steps", f"({d['num_timesteps'] / 1e6:.2f} million in total")
check("seed", f"seed {d['seed']}")
import ship_dynamics.mmg_model as mm
from ship_dynamics.ship_state import ShipState
from ship_dynamics.constants import DT, TR, DELTA_DOT_MAX
from environment.intruder_vessel import IntruderVessel


def sim(fix, rud, n):
    m, s = mm.MMGModel(rudder_inflow_fix=fix), ShipState(u=1.0, v=0.0, r=0.0, x=0.0, y=0.0, psi=0.0, delta=0.0)
    for _ in range(n): s = m.step(s, rud)
    return s


# F1 frame check uses the corrected plant (as in the paper's text)
s = sim(True, 20, 60); check("F1 +20 psi", f"$\\psi = +{s.psi:.2f}$"); check("F1 +20 y", f"$y = +{s.y:.2f}$")
s = sim(True, -20, 60); check("F1 -20 psi", f"$\\psi = {s.psi:.2f}$"); check("F1 -20 y", f"$y = {s.y:.2f}$")


def diam(fix):
    m, s = mm.MMGModel(rudder_inflow_fix=fix), ShipState(); X, Y = [], []
    for _ in range(600):
        s = m.step(s, 35.0); X.append(s.x); Y.append(s.y)
    return max(np.ptp(X[-200:]), np.ptp(Y[-200:]))


check("diameter training", f"{diam(False):.2f}~$L$ on the training-time model")
check("diameter corrected", f"{diam(True):.2f}~$L$ with the inflow factor")
check("rudder constants", f"time constant of {TR:.1f}")
U = 0.26 * np.sqrt(9.80665 * 230.0)
check("rudder rate", f"about ${DELTA_DOT_MAX / (230.0 / U):.1f}^\\circ$/s")
m, s = mm.MMGModel(rudder_inflow_fix=False), ShipState(u=1.0, v=0.0, r=0.0, x=0.0, y=0.0, psi=0.0, delta=0.0)
it, dmin = IntruderVessel(5.0, 0.0, np.pi, u=0.8), 99
for _ in range(300):
    s = m.step(s, 35.0); it.step(DT); dmin = min(dmin, it.distance_to(s.x, s.y))
check("5 L head-on full rudder", f"only {dmin:.2f}~$L$ at the closest point")

# ── Z3 timings (laptop runs; only where those files exist) ────
lap = [os.path.join(REPO, "runs", f) for f in ("round1_training_laptop.json", "round1_corrected_laptop.json")]
if all(os.path.exists(f) for f in lap):
    tr_, co_ = (json.load(open(f))["conditions"] for f in lap)
    names = ("off", "on", "on_lag3", "on_lag10")
    means, p99s = [], []
    for plant, src in (("Training-time", tr_), ("Corrected    ", co_)):
        for c in names:
            m_, q_ = src[c]["overhead_ms_mean"], src[c]["overhead_ms_p99"]
            means.append(m_); p99s.append(q_)
            check(f"Table 2 Z3 {plant.strip()} {c}", f"{m_:.2f} / {q_:.2f}")
    check("Z3 text round 1", f"{min(means):.2f}--{max(means):.2f}")
    r2 = [J("runs/" + f)["conditions"]["on"]["overhead_ms_mean"] for f in
          ("C2_uniform.json", "C3_uniform.json", "C4_uniform.json",
           "C2_stratified.json", "C3_stratified.json", "C4_stratified.json")]
    check("Z3 text round 2", f"Z3 took {min(r2):.2f}--{max(r2):.2f}")
else:
    print("SKIP Z3 timing checks: laptop round-1 JSONs not found (run on the laptop)")

print(f"\n{sum(results)}/{len(results)} checks passed")
