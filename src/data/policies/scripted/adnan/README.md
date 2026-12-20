# AdnanExpert: scripted Enduro driver (iteration 3, FINAL)

A rule-based Enduro player with a human-like spread: six personalities, per-episode knob draws, slow knob drift and small
deliberate mistakes. It exists to give the world model varied, action-rich gameplay (random play is too narrow: it crashes
constantly and never overtakes). Final batch: `data/adnan/scripted_v4` (not in git).

## Run it
CLI (parallel by splitting the seed range; the personality and all knobs are a deterministic function of the seed):
```
PYTHONPATH=. .venv/bin/python -m src.data.record \
  --policy src.data.policies.scripted.adnan.policy:AdnanExpert --episodes 15 --seed 9000 --out data/adnan/scripted_v4
```
Episode i uses seed `--seed + i`. The v4 batch is 10 such processes (seeds 9000, 9015, ..., 9135), about 1 minute total.
Python:
```python
from src.data.policies.scripted.adnan.policy import AdnanExpert
pol = AdnanExpert()          # iteration=3 defaults = final
pol.reset(seed)              # picks personality + knobs from the seed
a = pol.act(obs, {**info, "ram": record.ale_ram(env)})   # int 0..8; RAM is optional for perception="pixel"
pol.describe()               # dict stored in settings.extra.policy_style of each episode
```
Replaying an old episode: `AdnanExpert(iteration=2, perception=..., night_brake=...)` reproduces `scripted_v3` exactly
(regression test `tests/data/scripted_adnan/test_iter3.py`).

## Knobs and final defaults
| flag | final default | meaning |
|---|---|---|
| `iteration` | 3 | resolves the defaults below (`ITER_DEFAULTS` in policy.py); 2 = the scripted_v3 behaviour |
| `xm` | 0 px | extra margin on threat/block tests when perceiving by RAM at dusk/night/fog (iter 2: 10) |
| `night_brake` | 1.15 | look-ahead multiplier at dusk/night/fog, and brake 2 rows earlier (iter 2: 1.3); bool or float |
| `perception` | `"auto"` | pixel blobs in day/snow, RAM car positions in the dim stages (unchanged) |
| `ot_margin` | -6 | overtake time-to-contact margin (not tuned) |
| `side_choice` | off | overtake only on the side away from the threat; fewer crashes but fewer passes, so dropped |
| `governor` | on | keeps every action share above its floor (brakes 3 %, others 6 %) by choosing among equivalent actions |

Per-episode knobs (11): skill `s`, cruise speed `C`, look-ahead `L`, lateral gap `G`, aggression `A`, lane bias `B`,
steer hold `H`, FIRE duty `D`, brake margin `M`, night factor `W`, recovery steps `R`. They are drawn uniformly inside the
personality range in `tuned_ranges.json` (written by the Optuna tuner `tune.py`; no re-tune for iteration 3), then drift slowly.

## Personalities (mix)
Racer 25 % (fast, aggressive overtakes), Cautious 20 % (slow, big gaps, long look-ahead), Weaver 15 % (lots of steering),
LaneHugger 10 % (keeps to one side of the road), Novice 10 % (low skill, many mistakes, most crashes), Wildcard 20 %
(knobs drawn over the full range). Crash bands per run: Racer 5-12, Cautious 0-6 (no lower limit since the iteration-3
decision), Novice 6-12, others 3-8.

## Final results (scripted_v4: 150 episodes, seeds 9000-9149, 9.80 h)
| metric | value |
|---|---|
| cars passed per episode, median / p10 / mean | 155 / 79.8 / 156.4 |
| reached day 2 | 6.0 % (target 25 % not met) |
| crashes per run mean / median, per hour | 5.89 / 5.0, 90 per h (gate: mean <= 6.5) |
| per-personality crash band met | 85 % of episodes (Cautious 100 %, LaneHugger 100 %, Racer 82 %, Weaver 76 %, Novice 80 %, Wildcard 81 %) |
| actions NOOP/FIRE/RIGHT/LEFT/DOWN/DOWNRIGHT/DOWNLEFT/RIGHTFIRE/LEFTFIRE, % | 12.3 / 33.2 / 6.3 / 6.3 / 3.8 / 3.7 / 3.6 / 15.4 / 15.4 |
| stage shares day/snow/dusk/night/fog, % | 29 / 15 / 10 / 31 / 15 |
| events per hour: overtakes / braking (old detector) / braking (new: brake at v >= 10 in a threat's closing window) / swerving | 2394 / 562 / 2614 / 4316 |
| action sensitivity, full recipe, 3 seeds, frozen test split of 30 episodes | PSNR 37.96+-0.27 true vs 36.73+-0.19 shuffled, drop 1.23+-0.10 dB (needs >= 0.5) |
| split | `data/adnan/scripted_v4/split_98_22_30.json` (98 train / 22 val / 30 test, whole episodes) |

Iterations: 1 (32 eps) median 133 passes, 7.5 crashes/run, drop 1.09 dB; 2 (120 eps) median 106, 5.2, 0.96 dB;
3 (150 eps) median 155, 5.9, 1.23 dB. Replay of seeds 8000-8119 with the final defaults gives 157 median / 6.33 crashes/run.

## Known limits
- Hours: 9.8 h is below the 20 h target; more data needs more seeds (9150+), not a re-tune.
- Day 2 is reached by 6 % of episodes (racer and wildcard only); the tuned ranges were fitted for the slower iteration-2 flags.
- The RAM car-x corrections (left cars +3.5 px) were validated mostly in day; dusk/night/fog positions are less checked.
- The crash detector is RAM speed-drop based (`events.ram_crashes`); it ignores the RAM reset on the last step but is a proxy.
- Passes versus crashes trade off: about 0.5 crashes per 10-15 passes along the xm/night_brake sweep.
- The Cautious band (no lower limit) rests on one setting: Cautious tends to crash fewer than 2 times per run, so a floor would penalise carefulness.
- Brake share comes from isolated 1-step taps (3.6-3.8 %, just above the 3 % floor); the "brake" events are mostly these taps.
