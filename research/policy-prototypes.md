# Policy prototypes: coverage and key stages (ticket p1-001)

Owner: p1-policy-coder · 2026-12-18 · Throwaway prototypes (code in `src/p1/policies/`), no game is picked here.

## Setup
- `gym.make("ALE/<Game>-v5", full_action_space=False)`: v5 defaults, frameskip 4, sticky actions 0.25. ALE 0.12.1, CPU only.
- 1 agent step = 4 raw frames; seconds = steps*4/60. **Step cap 5000 per episode**; no episode hit it (all ended by game over). **8 episodes per policy**, seeds 0-7. Wall time of the whole set: about 1 min.
- Policies: `random` (uniform each step), `random_persist` (uniform action held for a geometric number of steps, mean 4), `scripted` (below), plus River Raid variants `scripted_fuel`, `scripted_fast`.
- Coverage measures (defined in `metrics.py`): **ph16** = distinct perceptual hashes of the 16x16 grayscale block-mean downsample of the frame, quantised to 8 levels; **ah8** = distinct 64-bit average hashes of the 8x8 version (coarse scene layouts). Tables give "per-episode mean / union over the 8 episodes". Plus fraction of actions used and normalised action entropy (1.0 = uniform). ph16 is fine-grained (scrolling makes it grow with length), so compare it per game only together with episode length.
- Score = sum of ALE rewards. Enduro reward is +1 per car passed and -1 per car that overtakes you (net).

## River Raid (18 actions)
Scripted policy (pixel based): water = colour (45,50,184); jet = yellow (232,232,74). Fires nearly always (needed to destroy bridges), looks at rows 100-138 above the jet, finds water columns clear of banks/objects, steers to the centre of the nearest clear band with a 10 px dead band (the jet moves several px per agent step, small dead bands overshoot into banks), drifts toward the centre of the river in a preview window. `scripted_fuel` steers onto pink (214,92,92) fuel depots and stops firing while one is ahead. `scripted_fast` holds UP (faster, worse).

| policy | eps | steps mean (min-max) | seconds mean (min-max) | score mean (min-max) | ph16 ep/union | ah8 ep/union | actions used (entropy) | bridges per episode |
|---|---|---|---|---|---|---|---|---|
| random | 8 | 686 (515-898) | 46 (34-60) | 1405 (900-1840) | 581 / 4246 | 115 / 355 | 18/18 (1.00) | 1,0,1,0,1,1,0,1 |
| random_persist | 8 | 288 (221-333) | 19 (15-22) | 461 (320-730) | 177 / 1008 | 21 / 29 | 18/18 (0.99) | all 0 |
| **scripted** | 8 | 894 (721-1037) | 60 (48-69) | 1796 (1390-2470) | 801 / 4874 | 244 / 445 | 3/18 (0.34) | 1,1,2,2,1,1,1,1 |
| scripted_fuel | 8 | 740 (528-906) | 49 (35-60) | 1764 (1130-2350) | 608 / 3032 | 101 / 179 | 6/18 (0.50) | all 1 |
| scripted_fast | 8 | 475 (464-511) | 32 (31-34) | 1270 (1110-1470) | 380 / 1269 | 143 / 202 | 3/18 (0.32) | all 1 |

**Bridges passed: NO (not "several").** Method: an ALE reward of exactly 500 is a bridge. Other rewards seen are only 30/60/80/100 (`reward_counts` in the JSONs), so 500 is unambiguous. Validation: `project/scratch/p1-001/riverraid_bridge_validation.png` (5 frames ending at the 500 reward of scripted seed 0, step 239): the missile reaches the bridge at the top of the screen and the bridge centre section is destroyed on that frame. So 500 = bridge **destroyed**, which then opens the path; per-episode steps are in `riverraid_scripted.json` (`bridge_steps`, e.g. [239], [240,1008], [239,793]). Not validated against RAM. Result: the scripted policy destroys 1 bridge (the first one, about step 240) in every episode and a second one in 2 of 8 (steps 793 and 1008). Random play also destroys the first bridge in 4 of 8 episodes, so the first bridge is nearly free and the scripted gain is small: survival 894 vs 686 steps (about +30%); ph16 per episode 801 vs 581. Lives go 4 to 1 in ~1000 steps (first life lost at ~480 steps), i.e. it still crashes into banks and enemies after the first bridge. Fuel: the HUD gauge proxy in `fuel_gauge()` stayed constant (99) so **fuel over time is NOT measured** (needle pixel detector not valid); lives over time are in `lives_trace`. No RAM cell for fuel was found in the time available.

Frame strips: `riverraid_scripted_strip.png`, `riverraid_random_strip.png` (8 frames over episode 0).

## Enduro (9 actions)
Scripted policy (pixel based): hold FIRE (accelerate); foreground = pixels differing from the ground colour at x=8 forming a horizontal run >= 3 px (drops the thin road lines); player x from the car sprite at rows 143-154; if foreground appears in a lane window (+-11 px) at rows 100-140, steer (RIGHTFIRE/LEFTFIRE) away from the car for 8 steps, with an extra push back when x<45 or x>120.

| policy | eps | steps mean (min-max) | seconds | score mean (min-max) | ph16 ep/union | ah8 ep/union | actions used (entropy) |
|---|---|---|---|---|---|---|---|
| random | 8 | 3328 (3328-3328) | 222 | 0 (0-0) | 769 / 4637 | 143 / 577 | 9/9 (1.00) |
| random_persist | 8 | 3328 (3328-3328) | 222 | 0 (0-0) | 1071 / 6617 | 200 / 774 | 9/9 (1.00) |
| **scripted** | 8 | 3328 (3328-3328) | 222 | 15 net (1-53) | 1467 / 9261 | 275 / 1480 | 3/9 (0.37) |

**NIGHT reached: YES. FOG reached: YES.** Method: palette of two fixed pixels per frame (sky at y=20,x=30; ground at y=120,x=10), logged every step (`pal_count` / `palettes` in the JSONs), rules in `stage_label()` read off the saved frames. Evidence image: `project/scratch/p1-001/enduro_scripted_palettes_first_seen.png` (first frame of each new palette, in time order; HUD odometer visible). Sequence in one episode, first step of each stage (identical in all 8 episodes and also for both random policies, see `enduro_random.json`):

| step | sky / ground | stage |
|---|---|---|
| 0 | (24,26,167) / (0,68,0) | day |
| 768 | (45,50,184) / (236,236,236) | snow (white ground) |
| 1280-1728 | sky goes purple (51,26,163), (104,25,154), (151,25,122), red (167,26,26), orange (163,57,21), ground dark olive | dusk (sunset) |
| 1792 | (74,74,74) / (0,0,0) | **night** (black ground, only road lines and car lights) |
| 2304 | (74,74,74) / (74,74,74) | **fog** (all grey) |
| 3072 | (111,111,111) / (0,0,0), orange horizon | pre-dawn night |
| 3328 | game over | end |

Important findings for the Lead: (1) the weather/time cycle is **driven by the clock inside day 1, not by score or policy**: every episode, even random with score 0, sees day, snow, dusk, night, fog in exactly the same steps. (2) The episode ends at exactly **3328 steps (222 s)** because the 200-car day quota is missed (random 0 cars; scripted nets 1-53; the HUD shows e.g. "#187" cars left). Day 2 was never reached, so day 2+ stages (and a >222 s coherent session) are untested. (3) A policy that actually passed 200 cars net in 3328 steps is needed for a longer Enduro dataset; mine does not, my tuning (small grid of hold/threshold/window sizes over 4 seeds) topped out at about 20 net cars per 2500 steps with 50-60% of overtakes by other cars. Holding FIRE alone nets about +2.

Strips: `enduro_scripted_strip.png`, `enduro_random_strip.png`.

## Atlantis (4 actions)
Scripted: `fire_rotation`: pick one of the 3 guns (FIRE/RIGHTFIRE/LEFTFIRE) at random every 4 steps and release the button on alternate steps. Finding: holding fire continuously scores a fixed 2000 and dies at step 423 for every seed (a held button fires once), hence the alternation.

| policy | eps | steps mean (min-max) | seconds mean (min-max) | score mean (min-max) | ph16 ep/union | ah8 ep/union | actions used (entropy) |
|---|---|---|---|---|---|---|---|
| random | 8 | 1130 (719-1709) | 75 (48-114) | 14712 (6200-24500) | 340 / 1869 | 5 / 7 | 4/4 (1.00) |
| random_persist | 8 | 672 (591-769) | 45 (39-51) | 4988 (2700-6900) | 265 / 1139 | 4 / 5 | 4/4 (1.00) |
| **fire_rotation** | 8 | 1750 (1353-2471) | 117 (90-165) | 27362 (19400-40900) | 443 / 2335 | 6 / 13 | 4/4 (0.90) |

Atlantis has the lowest scene variety (ah8 union 5-13 layouts); the extra survival of fire_rotation (+55% over random) mostly adds time, not new states. Strips: `atlantis_random_strip.png`.

## Limits and notes
- Fuel/lives: lives measured (River Raid, per 50 steps), fuel not. Enduro day number and odometer were not read from RAM or HUD (only palette stages, step of game over and reward).
- Scripted policies are quick pixel heuristics tuned for ~20 min total, not optimised. The River Raid one is only marginally better than random at survival; the Enduro one fails the day-1 quota.
- The Atari `seed` only changes the policy's RNG and sticky actions; constant-action policies give identical episodes (that is why Enduro random/steps always equal 3328).
- `pip install pytest` was run in the repo `.venv` (pytest was missing); no repo file changed for that.

## Reproduce (from the repo root; `PY=.venv/bin/python`)
Everything: `PY=.venv/bin/python project/scratch/p1-001/reproduce.sh` (about 1 min). Single runs write JSON, strips and palette images to `project/scratch/p1-001/`:
```
.venv/bin/python -m src.p1.policies.run --game riverraid --policy scripted --episodes 8 --max-steps 5000
.venv/bin/python -m src.p1.policies.run --game riverraid --policy random --episodes 8 --max-steps 5000
.venv/bin/python -m src.p1.policies.run --game enduro --policy scripted --episodes 8 --max-steps 5000
.venv/bin/python -m src.p1.policies.run --game atlantis --policy fire_rotation --episodes 8 --max-steps 5000
.venv/bin/python project/scratch/p1-001/bridge_validation.py   # bridge validation frames (run from repo root)
.venv/bin/python -m pytest tests/data/test_policy_prototypes.py
```
Policies: `random`, `random_persist`, `scripted`, `scripted_fuel`, `scripted_fast` (River Raid), `fire_rotation` (Atlantis).

## River Raid retry (p1-002)
Policy `scripted_v2` = `RiverRaidV2` (src/p1/policies/riverraid_v2.py). act() uses pixels only; RAM[55] is used only for validation/metrics in run.py (and once in calibrate_fuel.py).
- **Fuel reader** `read_fuel(obs)`: yellow needle (252,252,84), rows 179-188, cols 66-105; the black E/half/F glyphs hide parts of it, so a column needs >= 2 yellow pixels. Exact map fuel = 8*left_col - 540.5 (col c covers RAM 8*(c-68)..8*(c-68)+7, verified for RAM 0..255 by setting RAM in calibrate_fuel.py). MAE vs RAM[55] over all eval steps = 2.26 (quantisation floor 2.0), bias per RAM bin within -1.3..+0.1.
- **Logic**: per-column clearance above the nose (water, own missile, gray bridge rows and, when fuel < refuel_thr, the depot pixels count as free), steering target = max clearance + closeness + river-run centre, a sideways-path check, and a reachability DP (40 steps, 4 rows/step scroll, jet 1 px/step with margin) that vetoes moves with no survivable path. Always fires except when flying over a depot while fuel is low. Facts measured: scroll 4 rows/agent step (UP up to 8, DOWN 0-2), missile 8 rows/step, sideways ~1.75 px/step, map is the same every game (seeds only change sticky actions).
- **Tuning**: random search (project/scratch/p1-002/tune_random.py, logs tuning_log_round1.jsonl and tuning_log.jsonl) on seeds 100-105, top configs re-checked on 106-113; eval seeds 0-7 never used. Caveat: the map is identical for all seeds, so tuning seeds are not independent layouts. Early manual sweeps were not logged.
- **Eval (seeds 0-7, cap 5000)**: see project/scratch/p1-002/report_tables.txt. Bridges/ep random 0.62, v1 1.25, v2 1.88 (2,2,1,2,3,1,1,3); episodes >= 900 steps: 0/8, 4/8, 6/8. All episodes end by losing all 4 lives (30 of 32 v2 deaths are enemy collisions, 2 bank, 0 fuel-out). 7 of 8 episodes lose the first life at step ~339 at the same spot after bridge 1.
- **Criteria**: mean bridges >= 3 NOT met (1.88); >= 5/8 survive 900 steps met (6/8); reader error reported. Depot refuelling works rarely (refuels/ep 0,0,0,3,2,0,0,2).
