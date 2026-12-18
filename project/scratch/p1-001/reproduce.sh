#!/bin/sh
# Reproduce every number in project/specs/policy-prototypes.md (CPU, ~1 min). Run from the repo root.
PY=${PY:-.venv/bin/python}
for g in riverraid enduro atlantis; do
  "$PY" -m src.p1.policies.run --game $g --policy random --episodes 8 --max-steps 5000
  "$PY" -m src.p1.policies.run --game $g --policy random_persist --episodes 8 --max-steps 5000
done
"$PY" -m src.p1.policies.run --game riverraid --policy scripted --episodes 8 --max-steps 5000
"$PY" -m src.p1.policies.run --game riverraid --policy scripted_fuel --episodes 8 --max-steps 5000
"$PY" -m src.p1.policies.run --game riverraid --policy scripted_fast --episodes 8 --max-steps 5000
"$PY" -m src.p1.policies.run --game enduro --policy scripted --episodes 8 --max-steps 5000
"$PY" -m src.p1.policies.run --game atlantis --policy fire_rotation --episodes 8 --max-steps 5000
