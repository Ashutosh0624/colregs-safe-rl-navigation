"""
@brief   Exploratory (not pre-registered) diagnosis of the C3 head-on result.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Splits stratified head-on episodes by the side of the bow the intruder is
on at the start, and compares collisions under C0 (supervisor off) and C3
(v1 + CPA). Run: python3 runs/diagnose_headon.py
"""
import json, os, sys
import numpy as np
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "misc"))
from stratified import make_episode


def load(f, c):
    d = json.load(open(os.path.join(HERE, f)))["conditions"][c]["episodes_detail"]
    return {e["seed"]: e for e in d}


c0, c3 = load("C0_C1_stratified.json", "off"), load("C3_stratified.json", "on")
groups = {"starboard bow": [], "port bow": []}
for s in range(20000, 20300):
    e = make_episode(s)
    if e["cls"] != "HEAD_ON":
        continue
    b = np.arctan2(e["intruder"][1], e["intruder"][0]) - e["own_psi"]
    b = np.degrees(np.arctan2(np.sin(b), np.cos(b)))
    groups["starboard bow" if b > 0 else "port bow"].append(s)

for k, S in groups.items():
    a = sum(c0[s]["collision"] for s in S)
    b = sum(c3[s]["collision"] for s in S)
    p = fisher_exact([[b, len(S) - b], [a, len(S) - a]])[1]
    print(f"{k:14s} n={len(S):3d}  C0 collisions {a:2d}  C3 collisions {b:2d}  Fisher p={p:.2g}")
