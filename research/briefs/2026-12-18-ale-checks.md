# Brief: basic ALE properties of River Raid, Enduro, Atlantis
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Haiku

## Answer
All three are discrete action spaces (Riverraid 18, Enduro 9, Atlantis 4 minimal actions) with 210x160x3 RGB observations. Random play dies fast in River Raid (~690 agent steps, ~46 s at 60 Hz) and Atlantis (~1,230 steps, ~82 s), while Enduro always ends at exactly 3,328 steps (13,312 raw frames, ~222 s) with score 0, so its random-play episodes have no variance. Period-2 sprite flicker is present in raw frames for all three; a 2-frame max-pool removes most of it (cluster metric 72%→0.9% River Raid, 38%→2.7% Enduro, 70%→0% Atlantis).

## Key details
| | River Raid | Enduro | Atlantis |
|---|---|---|---|
| env id | ALE/Riverraid-v5 | ALE/Enduro-v5 | ALE/Atlantis-v5 |
| minimal actions | 18 (NOOP,FIRE,UP,RIGHT,LEFT,DOWN,diagonals,+FIRE combos) | 9 | 4 (NOOP,FIRE,RIGHTFIRE,LEFTFIRE) |
| obs shape | 210x160x3 | 210x160x3 | 210x160x3 |
| flicker, raw, sprite-cluster metric* | 71.8% of frames | 38.3% | 70.4% |
| flicker, 2-frame max-pool | 0.85% | 2.65% | 0.0% |
| random survival, 5 eps (agent steps) | mean 692, min 587, max 1006 | 3328 all 5 (game-ended) | mean 1227, min 1005, max 1587 |
| game seconds (60 Hz) | mean 46 s | 222 s | mean 82 s |
| random score | mean 1270 | 0 | mean 16,120 |
| cap 27000 hit | no | no | no |

- On-screen state (checked in saved PNGs): River Raid shows score (top of HUD bar), fuel E–F gauge and jets remaining (bottom strip). Enduro shows the odometer/cars-passed box and day number plus "cars to pass" counter in the bottom HUD. Atlantis shows only the score (bottom centre); no lives or city count seen in the sample frame.
- Enduro termination is game-internal (ALE reports terminated=True, lives=0, frame 13312); the docs say a day ends when the overtake quota (200 day 1, 300 after) is not met.
- Sticky 0.25, frameskip 4 are the v5 defaults (confirmed on ale.farama.org pages).

## Method
Script and outputs: project/scratch/ale-checks/ (ale_checks.py, flicker2.py, enduro_check.py, *.json, *.png). Flicker: frameskip=1, sticky=0, 2000 random-action raw frames (seed 0). *Metric: a pixel is "isolated" if it differs from both neighbours t-1 and t+1 while those two agree; a frame counts if ≥6 isolated pixels fall in one 4x4 window (sprite-sized). The max-pool variant applies the same metric to max(f[t-1], f[t]). Survival: v5 defaults, 5 seeds, uniform random actions, cap 27000 agent steps (never reached).

## Sources
- Riverraid v5 docs (frameskip 4, sticky 0.25, Discrete(18), reward/termination): https://ale.farama.org/environments/riverraid/
- Enduro v5 docs (frameskip 4, sticky 0.25, Discrete(9), day/overtake rule): https://ale.farama.org/environments/enduro/
- Measurements: local runs with gymnasium 1.4.0, ale-py 0.12.1 (scripts in project/scratch/ale-checks/).
- Atlantis docs not fetched; its numbers are measured only.

## Confidence
High for action counts, obs shape, survival numbers (deterministic runs, 5 seeds). Medium for flicker: the metric is my own heuristic (no sprite segmentation), so it measures sprite-like period-2 changes, not object identity. Not verified: Atlantis lives/HUD semantics beyond the sample frame; whether random-play Atlantis/River Raid variance is representative of a trained policy.
