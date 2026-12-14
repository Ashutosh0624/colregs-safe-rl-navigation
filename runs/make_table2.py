"""
@brief   Generate the C0-C4 results table (LaTeX) from runs/summary.json.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Every number in the paper's Table 2 comes from here; nothing is typed by hand.
Run: python3 runs/analyze.py && python3 runs/make_table2.py > runs/table2.tex
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "summary.json")))
NAMES = {"C0": "Off", "C1": "v0", "C2": "v1",
         "C3": "v1 + CPA", "C4": "LOS + v1 + CPA"}
SETS = (("uniform", "Uniform"), ("stratified", "Close enc."))


def pct(x):
    return f"{100 * x:.1f}"


def ci(lo_hi):
    return f"({pct(lo_hi[0])}--{pct(lo_hi[1])})"


def pv(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p < 1e-3:
        m, e = f"{p:.0e}".split("e")
        return f"${m}{{\\times}}10^{{{int(e)}}}$"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


rows = []
for key, label in SETS:
    first = True
    for cid in ("C0", "C1", "C2", "C3", "C4"):
        r = S[key][cid]
        n = r["n"]
        cell_set = f"\\multirow{{5}}{{*}}{{{label}}}" if first else ""
        first = False
        rows.append(
            f"{cell_set} & {cid} & {NAMES[cid]} & "
            f"{pct(r['success'] / n)} {ci(r['success_ci'])} & "
            f"{r['coll_in_close']}/{r['close']}, {pct(r['coll_per_close'])} {ci(r['coll_per_close_ci'])} & "
            f"{pct(r['stbd_frac'])} {ci(r['stbd_ci'])} & "
            f"{r['overrides']}/{r['checks']} & "
            f"{pv(r.get('p_success_holm'))} & {pv(r.get('p_coll_holm'))} \\\\")
    rows.append("\\midrule" if key == "uniform" else "")

print(r"""\begin{table*}[t]
\centering
\caption{Second round: the same policy on the training-time ship model under
five supervisor conditions (uniform set: 500 episodes; close-encounter set:
300). C4 replaces the policy with a line-of-sight (LOS) controller. Collisions are counted per close encounter
(minimum separation $<5L$). Starboard: executed steps with $|\delta|>5^\circ$
while the intruder was head-on or crossing from starboard (original situation
labels, the same for every condition). $p$: against C0 on the same seeds,
Holm-adjusted over C1--C4 (success: exact McNemar; collisions: Fisher).
Intervals are 95\% Wilson.}
\label{tab:fix}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lllccccll@{}}
\toprule
Set & ID & Supervisor & Success \% & Collisions/close enc., \% & Starboard \% & Overrides/checks & $p$ succ. & $p$ coll. \\
\midrule""")
print("\n".join(r for r in rows if r))
print(r"""\bottomrule
\end{tabular}
\end{table*}""")
