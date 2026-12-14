#!/usr/bin/env bash
# Runs every condition in docs/experiment_plan.md on the training-time plant.
# Usage: bash runs/run_all.sh [workers]
set -euo pipefail
W=${1:-2}
M=results/models/colregs_ppo_stage2_final.zip
EXPECT=28d8fb277ac0253818d9435ed817dd6a29480485ff4186e26639753e6dd099a3
echo "$EXPECT  $M" | sha256sum -c -
E="python3 -u misc/eval_colregs.py --repo . --plant training --lags 0 --workers $W"
U="--episodes 500 --seed0 10000 --set uniform"
S="--episodes 300 --seed0 20000 --set stratified"
# uniform set (C0/C1 already in runs/C0_C1_uniform.json)
[ -f runs/C0_C1_uniform.json ] || $E --model $M $U --spec v0 --out runs/C0_C1_uniform.json
$E --model $M $U --spec v1    --conds on --out runs/C2_uniform.json
$E --model $M $U --spec v1cpa --conds on --out runs/C3_uniform.json
$E --policy los $U --spec v1cpa --conds on --out runs/C4_uniform.json
# stratified close-encounter set
$E --model $M $S --spec v0    --out runs/C0_C1_stratified.json
$E --model $M $S --spec v1    --conds on --out runs/C2_stratified.json
$E --model $M $S --spec v1cpa --conds on --out runs/C3_stratified.json
$E --policy los $S --spec v1cpa --conds on --out runs/C4_stratified.json
