#!/usr/bin/env bash
# Reproduce the p1-002 evidence. Run from the repo / worktree root, CPU only (~5 min).
set -e
PY=${PY:-.venv/bin/python}
OUT=project/scratch/p1-002
# 0. fuel needle calibration (RAM[55] is set ONLY here, for calibration; the policy never reads RAM)
$PY $OUT/calibrate_fuel.py
# 1. evaluation: 8 episodes, seeds 0-7, cap 5000 steps, v5 defaults; random and v1 re-run with the same metrics
for pol in random scripted scripted_v2; do
  $PY -m src.p1.policies.run --game riverraid --policy $pol --episodes 8 --seed 0 --max-steps 5000 --out $OUT
done
# 2. tuning (seeds 100-105, disjoint from eval seeds 0-7); log in tuning_log*.jsonl
#    $PY $OUT/tune_random.py 120 11        # random search (slow, ~10 min)
#    $PY $OUT/deaths_table.py '<params json>' 100 4   # bridges/deaths per episode
# 3. tests
$PY -m pytest tests/data -q
