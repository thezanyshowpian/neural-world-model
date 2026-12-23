# Noisy explorer, Yuvraj's half (about 4 h)

Drives badly on purpose, in a controlled way, so the world model sees keys and situations that good drivers never produce
(brief: `NOISY_EXPLORER_BRIEF.md`, track 3 of M1). Two kinds, both recorded with `src/data/record.py`:

| kind | what | share of time |
|---|---|---|
| pure | random keys held for 1-30 steps (35% taps of 1-3, 40% holds of 4-12, 25% holds of 13-30). Styles: **drunk** (mostly accelerate + swerves), **brake** (brake-happy, stop-and-go), **mixed** (balanced). A governor starts a speed-up if the car crawls for 30 steps, so it still meets traffic | about 65% |
| anchored | the hybrid driver (`rl/yuvraj`: expert, varied expert, or imitation/PPO network) plus short bursts of random held keys (3-15% of steps). Bursts start more often next to a car, at night/fog and right after a crash; then the skilled driver takes over again (recovery) | about 35% |

## What goes beyond the brief
1. **Steering by what is missing.** After every round `report.py` measures the data and writes `target.json`: a need per key
   (target shares 9.7% for the six non-accelerate keys, 14% for FIRE/RIGHTFIRE/LEFTFIRE, so every key lands in 8-25%), a need per
   *situation x key cell* (1215 cells, goal 40 samples each) and a need per rare situation. The policy reads it and picks keys that
   are still missing, in the situation it is in right now. The brief measures key balance and situation coverage separately;
   "every key in every situation" is the product of both, so this measures and steers the product.
2. **Exact situation measure.** `situations.py`: stage x speed x lateral position x nearest car = 135 boxes, from emulator RAM.
   The live policy and an offline replay (Enduro is deterministic) give identical numbers (checked: 0 mismatches over 4.9 h).
   `baseline_hybrid.json` holds the same numbers for my 24 h hybrid track (63 of its 311 episodes) as the novelty baseline.
   Adnan can make his own with `python -m src.data.policies.explorer.yuvraj.situations <his data folder> --out his.json` and
   pass both files to `report.py --baseline`.
3. **Taps.** Holds start at 1 step, because the demo player taps keys and the model sees only 4 past frames.
4. **Test candidates.** `report.py --level final` writes `explorer_test_candidates.json`: whole episodes (about 7%) covering every
   stage, for the mix designer's test split.

## Files
| file | what |
|---|---|
| `policy.py` | the explorer (`make()`), configured by `YE_*` environment variables |
| `situations.py` | boxes, cells, rare-situation counters, replay, baseline maker |
| `report.py` | the checks of the brief, key/cell/rare needs, novelty; `--level final` also runs the full `score.py` |
| `baseline_hybrid.json` | situation counts and rates of the hybrid track |
| `kaggle/` | notebook (`enduro_m1_explorer.ipynb`, built by `build_notebook.py`) and the runner `run_on_kaggle.py` |

Tests: `python -m pytest tests/data/explorer_yuvraj`. After changing a source file run
`python src/data/policies/explorer/yuvraj/kaggle/build_notebook.py` (a test checks the notebook is current).
Run on Kaggle: `uv run run_on_kaggle.py --nets` once (saves the networks as a private dataset), then `--test`, then `--dataset`.

## Rare situations (per hour of play), definitions in `situations.py` / `events.py`
standing still (speed < 10 for 10+ steps), at the road edge (8+ steps), being passed (reward -1), crashes (speed falls 15+ in one
step), brake held 3+ steps at speed 30+, steering held 3+ steps with no car ahead in the lane.

## Result of the first Kaggle run (4.87 h, 79 episodes: 54 pure, 25 anchored; 18 min wall time)
| target of the brief | result |
|---|---|
| every key 8-25% | pass: 8.1 / 16.9 / 8.2 / 8.1 / 9.1 / 8.2 / 8.3 / 16.3 / 16.4 % |
| all five stages, no duplicates | pass (29/15/10/31/15 %) |
| keys-matter >= 1.5 dB (3 seeds) | **not met: 0.74 +- 0.13 dB** (team minimum 0.5 is met; the two expert tracks have 1.16 and 1.23) |
| rare situations per hour above both expert tracks | standing still 681, road edge 715, steering with no car 1129 beat the hybrid track; being passed 338, crashes 92, fast braking 168 do not (hybrid: 801, 232, 255) |
| novelty | 1.5% of frames in situation boxes the expert barely visits (my own 10% threshold missed); the explorer fills 165 situation x key cells the hybrid data leaves under 10 samples |

Trial on subsets (1 seed each): anchored episodes alone 1.11 dB, pure episodes alone 1.09 dB, all together 0.74 dB (3 seeds).
Read this with care: one seed varies by about 0.1-0.3 dB, and TinyNet is a small fixed model.
