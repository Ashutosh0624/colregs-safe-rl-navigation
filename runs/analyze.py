"""
@brief   Statistics for the supervisor-fix runs (docs/experiment_plan.md).
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Reads runs/*.json and writes runs/summary.md and runs/summary.json.
Tests against C0 on the same seeds: exact McNemar (success, paired),
Fisher exact (collisions per close encounter), Holm-Bonferroni across
C1-C4 within each metric and seed set.
Usage: python3 runs/analyze.py
"""
import json, math, os
from scipy.stats import binomtest, fisher_exact, beta

HERE = os.path.dirname(os.path.abspath(__file__))
CLOSE = 5.0     # close encounter: min separation < 5 L


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cp_upper(k, n, a=0.05):
    if n == 0:
        return float('nan')
    return 1 - a ** (1 / n) if k == 0 else float(beta.ppf(1 - a, k + 1, n - k))


def mcnemar(a, b):
    """a, b: dict seed -> success. Exact two-sided McNemar."""
    n01 = sum(1 for s in a if a[s] and not b[s])
    n10 = sum(1 for s in a if not a[s] and b[s])
    n = n01 + n10
    return 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue, n01, n10


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def load(path, cond):
    c = json.load(open(os.path.join(HERE, path)))["conditions"][cond]
    return c


def stbd(turns, labels=("HEAD_ON", "CROSSING")):
    neg = sum(turns.get(l, [0, 0])[0] for l in labels)
    pos = sum(turns.get(l, [0, 0])[1] for l in labels)
    return pos, neg + pos


def row(c):
    ep = c["episodes_detail"]; n = len(ep)
    close = [e for e in ep if e["min_d"] < CLOSE]
    kc = sum(e["collision"] for e in close)
    sp, sn = stbd(c["executed_turn_steps_neg_pos_v0labels"])
    return dict(
        n=n, success=c["success"], success_ci=wilson(c["success"], n),
        collisions=c["collisions"], close=len(close),
        coll_per_close=kc / len(close) if close else float('nan'),
        coll_per_close_ci=wilson(kc, len(close)), coll_per_close_up95=cp_upper(kc, len(close)),
        coll_in_close=kc,
        near=c["near_miss_lt2L"], overrides=c["blocked_steps"], checks=c["verifier_checks"],
        stbd=sp, stbd_n=sn, stbd_frac=sp / sn if sn else float('nan'),
        stbd_ci=wilson(sp, sn), ovh_mean=c["overhead_ms_mean"], ovh_p99=c["overhead_ms_p99"],
        by_enc=c["by_first_encounter"],
        _succ={e["seed"]: e["success"] for e in ep},
    )


SETS = {
    "uniform": [("C0", "C0_C1_uniform.json", "off"), ("C1", "C0_C1_uniform.json", "on"),
                ("C2", "C2_uniform.json", "on"), ("C3", "C3_uniform.json", "on"),
                ("C4", "C4_uniform.json", "on")],
    "stratified": [("C0", "C0_C1_stratified.json", "off"), ("C1", "C0_C1_stratified.json", "on"),
                   ("C2", "C2_stratified.json", "on"), ("C3", "C3_stratified.json", "on"),
                   ("C4", "C4_stratified.json", "on")],
}
NAMES = {"C0": "Supervisor off", "C1": "v0 (original)", "C2": "v1 (corrected)",
         "C3": "v1 + CPA", "C4": "LOS + v1 + CPA (no RL)"}


def main():
    out, md = {}, []
    for sname, conds in SETS.items():
        rows = {}
        for cid, f, key in conds:
            if os.path.exists(os.path.join(HERE, f)):
                rows[cid] = row(load(f, key))
        if "C0" not in rows:
            continue
        base = rows["C0"]
        others = [c for c in ("C1", "C2", "C3", "C4") if c in rows]
        p_s = [mcnemar(base["_succ"], rows[c]["_succ"])[0] for c in others]
        p_c = [fisher_exact([[rows[c]["coll_in_close"], rows[c]["close"] - rows[c]["coll_in_close"]],
                             [base["coll_in_close"], base["close"] - base["coll_in_close"]]])[1]
               for c in others]
        for c, ps, pc in zip(others, holm(p_s), holm(p_c)):
            rows[c]["p_success_holm"], rows[c]["p_coll_holm"] = ps, pc
        md += [f"\n## {sname} set (n = {base['n']}, training-time plant)\n",
               "| ID | Condition | Success (95% CI) | Close enc. | Coll./close enc. (95% CI) | Near miss <2L | Overrides/checks | Starboard in HO+CR (95% CI) | p succ. | p coll. |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for cid, r in rows.items():
            f = lambda lo_hi: f"{100*lo_hi[0]:.1f}-{100*lo_hi[1]:.1f}"
            md.append(
                f"| {cid} | {NAMES[cid]} | {100*r['success']/r['n']:.1f}% ({f(r['success_ci'])}) | {r['close']} "
                f"| {r['coll_in_close']}/{r['close']} = {100*r['coll_per_close']:.1f}% ({f(r['coll_per_close_ci'])}) "
                f"| {r['near']} | {r['overrides']}/{r['checks']} "
                f"| {r['stbd']}/{r['stbd_n']} = {100*r['stbd_frac']:.1f}% ({f(r['stbd_ci'])}) "
                f"| {r.get('p_success_holm', float('nan')):.3g} | {r.get('p_coll_holm', float('nan')):.3g} |")
        out[sname] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in rows.items()}
    md.insert(0, "# Supervisor-fix results\n\np-values: vs C0 on the same seeds, Holm-adjusted over C1-C4 "
                 "(success: exact McNemar; collisions per close encounter: Fisher exact). "
                 "Starboard fraction: executed steps with |delta| > 5 deg while the intruder is "
                 "head-on or crossing from starboard (v0 labels, same for every condition). "
                 "C4 has no RL policy, so its success is not paired in a meaningful way with C0.")
    open(os.path.join(HERE, "summary.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
