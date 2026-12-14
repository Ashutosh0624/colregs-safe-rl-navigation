# Supervisor-fix results

p-values: vs C0 on the same seeds, Holm-adjusted over C1-C4 (success: exact McNemar; collisions per close encounter: Fisher exact). Starboard fraction: executed steps with |delta| > 5 deg while the intruder is head-on or crossing from starboard (v0 labels, same for every condition). C4 has no RL policy, so its success is not paired in a meaningful way with C0.

## uniform set (n = 500, training-time plant)

| ID | Condition | Success (95% CI) | Close enc. | Coll./close enc. (95% CI) | Near miss <2L | Overrides/checks | Starboard in HO+CR (95% CI) | p succ. | p coll. |
|---|---|---|---|---|---|---|---|---|---|
| C0 | Supervisor off | 64.6% (60.3-68.7) | 79 | 3/79 = 3.8% (1.3-10.6) | 26 | 0/1290 | 201/220 = 91.4% (86.9-94.4) | nan | nan |
| C1 | v0 (original) | 62.2% (57.9-66.3) | 79 | 7/79 = 8.9% (4.4-17.2) | 25 | 632/1193 | 0/488 = 0.0% (0.0-0.8) | 0.107 | 1 |
| C2 | v1 (corrected) | 65.4% (61.1-69.4) | 79 | 4/79 = 5.1% (2.0-12.3) | 25 | 262/911 | 444/465 = 95.5% (93.2-97.0) | 0.81 | 1 |
| C3 | v1 + CPA | 65.6% (61.3-69.6) | 78 | 3/78 = 3.8% (1.3-10.7) | 31 | 549/4310 | 400/413 = 96.9% (94.7-98.2) | 0.81 | 1 |
| C4 | LOS + v1 + CPA (no RL) | 96.2% (94.1-97.6) | 78 | 5/78 = 6.4% (2.8-14.1) | 23 | 265/4259 | 320/656 = 48.8% (45.0-52.6) | 3.2e-38 | 1 |

## stratified set (n = 300, training-time plant)

| ID | Condition | Success (95% CI) | Close enc. | Coll./close enc. (95% CI) | Near miss <2L | Overrides/checks | Starboard in HO+CR (95% CI) | p succ. | p coll. |
|---|---|---|---|---|---|---|---|---|---|
| C0 | Supervisor off | 47.3% (41.8-53.0) | 299 | 60/299 = 20.1% (15.9-25.0) | 220 | 0/5369 | 434/470 = 92.3% (89.6-94.4) | nan | nan |
| C1 | v0 (original) | 44.3% (38.8-50.0) | 299 | 63/299 = 21.1% (16.8-26.0) | 231 | 2228/5473 | 0/1221 = 0.0% (0.0-0.3) | 0.349 | 1 |
| C2 | v1 (corrected) | 62.3% (56.7-67.6) | 299 | 53/299 = 17.7% (13.8-22.5) | 219 | 1286/3555 | 1702/1702 = 100.0% (99.8-100.0) | 2.03e-07 | 1 |
| C3 | v1 + CPA | 76.0% (70.9-80.5) | 294 | 30/294 = 10.2% (7.2-14.2) | 106 | 2606/8992 | 774/774 = 100.0% (99.5-100.0) | 7.92e-14 | 0.00347 |
| C4 | LOS + v1 + CPA (no RL) | 79.3% (74.4-83.5) | 296 | 55/296 = 18.6% (14.6-23.4) | 155 | 3671/9957 | 550/811 = 67.8% (64.5-70.9) | 7.92e-14 | 1 |
