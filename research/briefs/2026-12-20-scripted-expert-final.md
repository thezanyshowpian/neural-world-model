# Scripted Enduro driver: final results (iteration 3)
Date: 2026-12-20

We built a rule-based Enduro driver with six playing styles (racer, cautious, weaver, lane hugger, novice, wildcard) to record varied gameplay for the world model. Random play crashes constantly and never overtakes, so it cannot teach the model what the keys do.

## Three iterations
| | iteration 1 | iteration 2 | iteration 3 (final) |
|---|---|---|---|
| episodes / hours | 32 / 2.1 | 120 / 7.4 | 150 / 9.8 |
| cars passed per episode, median | 133 | 106 | 155 |
| crashes per run, mean | 7.5 | 5.2 | 5.9 |
| reaches day 2 | 6 % | 0 % | 6 % |
| keys matter (PSNR drop when actions are shuffled) | 1.09 dB | 0.96 dB | 1.23 dB |

Iteration 2 drove too cautiously in the dark stages. Iteration 3 only changed two settings (smaller safety margin at dusk, night and fog, and a milder night-braking factor) without retuning anything else. Faster driving buys cars passed and costs crashes, roughly 0.5 crashes per 10 to 15 passes.

## Final configuration
Dim-stage margin 0 px, night braking factor 1.15, pixels for car positions by day and snow, emulator RAM at dusk, night and fog, overtake margin -6, side choice off. Acceptance: median passes at least 150, mean crashes per run at most 6.5, brakes at least 3 % of actions, no action above 35 %, keys-matter drop at least 0.5 dB on a held-out test split of 30 whole episodes. All met (155, 5.9, 3.6-3.8 %, 33 %, 1.23 dB).

## Not met
- 9.8 hours recorded, target 20 hours.
- Day 2 reached by 6 % of episodes, target 25 %.

## Where to look
- Driver code and README: `src/data/policies/scripted/adnan/` (README.md)
- Scoreboard row: `research/m1-scoreboard.md` (adnan_expert_v4)
- Full score output: `project/scratch/m1-2/score_v4.md`, replay numbers `project/scratch/m1-2/iter3-results.md`
- Data (not in git): `data/adnan/scripted_v4/`
