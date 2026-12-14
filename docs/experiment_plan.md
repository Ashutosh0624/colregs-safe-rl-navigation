# Experiment plan: supervisor fix (SaT-CPS 2027)

Written 14 Dec 2026, before any of the runs below. Changes after this date
are logged at the end with a reason.

## Fixed inputs

| Item | Value |
|---|---|
| Baseline code | tag `v0-diagnostic` = commit `fc8d34e` |
| Policy | `results/models/colregs_ppo_stage2_final.zip` (not tracked) |
| Policy SHA-256 | `28d8fb277ac0253818d9435ed817dd6a29480485ff4186e26639753e6dd099a3` |
| Plant | training-time MMG (`MMGModel(rudder_inflow_fix=False)`), the plant the policy was trained on |
| Policy mode | deterministic, no retraining in this round |
| Uniform seed set | 500 episodes, seeds 10000-10499, `encounter_type="random"` (same as the paper) |
| Stratified seed set | 300 episodes, 100 each of head-on, give-way crossing, overtaken, with initial geometry giving CPA in 0-2 L if neither ship manoeuvres |

Before every run, check the policy hash. A run with a different hash is not
part of this study.

## Conditions

| ID | Condition | Tests |
|---|---|---|
| C0 | Supervisor off | reference |
| C1 | Supervisor `spec='v0'` (original) | reproduces the paper |
| C2 | Supervisor `spec='v1'` (corrected direction and roles) | H1 |
| C3 | `spec='v1'` plus CPA/TCPA separation check | H2 |
| C4 | CPA rule controller, no RL | classical baseline |

C1 on the uniform set must match `misc/ppo_oldmmg.json` ("on" row) exactly.
If it does not, stop and find out why before running anything else.

## Hypotheses

- **H1.** Under C2, at least 95% of executed rudder steps in give-way
  head-on and crossing situations (|delta| > 5 deg) are starboard turns.
- **H2.** Collisions per close encounter (min separation < 5 L) are lower
  under C3 than under C0.
- **H3 (expected null).** Collisions per close encounter under C2 do not
  differ from C0, since v1 still constrains only the direction of the turn.

## Metrics

Primary: collisions per close encounter.
Secondary: waypoint success, near misses (< 2 L), override rate, starboard
fraction in give-way situations, Z3 time per check (mean, p99).

## Statistics

- Proportions: Wilson 95% intervals; zero counts: one-sided Clopper-Pearson.
- Success, C_k vs C0 on the same seeds: McNemar exact test (paired).
- Collisions: Fisher exact test.
- Several comparisons against C0: Holm-Bonferroni at family alpha = 0.05.
- Starboard fraction: report the fraction with its Wilson interval, not
  only a p-value.

## Known limitations recorded before the runs

- Rudder dynamics: `TR = 1.0` and `DELTA_DOT_MAX = 5` deg per
  non-dimensional time, against `T_rud = 0.1` and 5 deg/s
  (about 93 deg per non-dimensional time) in Deraj et al.'s code. The
  rudder takes about 140 s to reach 35 deg instead of about 11 s.
  The policy was trained with this rudder, so this round keeps it.
  Decision on reporting vs. retraining: pending.
- Supervisor activation range 5 L: a correct starboard turn started at
  5 L does not avoid a head-on collision on this plant
  (`test_direction_only_rules_do_not_guarantee_separation`).

## Change log

- 14 Dec 2026, before results: the harness now saves per-episode outcomes
  (needed for the paired McNemar test). The first C0/C1 run, which matched
  `misc/ppo_oldmmg.json` on every count, saved summaries only; it was rerun
  and matched again.
- 14 Dec 2026, before results: "close encounter" for the primary metric
  is realised minimum separation < 5 L. The paper's 74 counts episodes whose
  first classification inside 5 L was not SAFE; the two definitions give
  79 and 74 on the uniform set.
- 14 Dec 2026, before results: C3 parameters fixed at R_ACT = 10 L,
  D_SAFE = 2 L, T_H = 30, R_17B = 3 L, DELTA_MIN = 20 deg
  (safety/cpa_supervisor.py). C4 = LOS heading controller + C3 supervisor.
- 14 Dec 2026: `tests/test_mmg.py` no longer opens a plot window and now
  asserts the turning diameter, marked xfail (strict) because the plant
  gives 1.61 L (corrected) / 0.44 L (training-time) against 2.97 L.

## Exploratory analysis (after results, not pre-registered)

C3 raised head-on collisions on the stratified set from 18 to 27, with no
episode colliding under both C0 and C3. Tracing the 27 C3 collisions
(supervisor override flag, not action clipping): in all 27 the first
override was in a HEAD_ON situation with the intruder fine on the
starboard bow (+1 to +12 deg), and DCPA fell after the override. Split by
starboard vs port bow at the start (`runs/diagnose_headon.py`):

| Intruder at start | n | C0 collisions | C3 collisions | Fisher p |
|---|---|---|---|---|
| starboard bow | 45 | 6 | 25 | 4.5e-05 |
| port bow | 55 | 12 | 2 | 0.008 |

Mechanism: when the ships would pass starboard-to-starboard, the policy
keeps that passing; the supervisor's fixed +20 deg starboard override
turns own ship across the intruder's bow. The supervisor checks the
policy's action but never checks its own override against the hazard.
This split was chosen after seeing the data and is reported as such.

## Decisions (14 Dec 2026, after results)

- Plant: stay on the training-time plant for this paper. Plant issues
  (rudder inflow, rudder rate about 13x slower than Deraj et al.,
  turning diameter 0.44 L vs 2.97 L) are reported as limitations;
  fixing them and retraining is the follow-up.
- C3 parameters stay as fixed before the runs; no tuning on these results.
  R_ACT = 10 L came from one head-on manoeuvre test, not a sweep.
- Head-on override finding is reported as an exploratory finding; a
  supervisor that checks its own override (C3b) is future work.
