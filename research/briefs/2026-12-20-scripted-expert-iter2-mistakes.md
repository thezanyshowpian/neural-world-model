# Brief: why AdnanExpert iter 2 is slower than iter 1, and what drives its crashes and stalls
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Iteration 2 is slower mainly because of dim-stage (dusk/night/fog) changes: a 10 px margin on the threat and block windows (XM) and the night brake (L x1.3, TTC +2 rows). Replaying all 120 stored seeds with the current code (120/120 exact action match) gives median passes 106 by default, 138 without XM (paired +27), 138.5 without night brake (+17.5), and 171 with perception="ram" plus night_brake=False. Day/snow passes do not change. Blob pixel x does not cost passes (removing it: -1.5 median), so the "~25 passes" was the XM margin, which perception="ram" also switches off. 76% of the 620 remaining crashes happen during an overtake, and the overtake-brake knob ot_margin is a direct crash-versus-passes trade-off.

## Key details
- Target is not the cause: iter-2 targets C x W are 48-58 and not lower (racer C 58.5 -> 60.3). Only 2-19 % of steps are within 3 of target, so the car is dynamics-limited (+1 per FIRE, -4 per brake, reset to 6 on a crash), not cap-limited.
- Speed-loss budget (stored data; share of gap to 62, bookkeeping not counterfactual), iter 1 -> iter 2: post-crash lock 4.0 -> 2.8; brake at v>=10 2.2 -> 3.0; no-FIRE below target 8.2 -> 6.0; FIRE below target 13.6 -> 17.6. Mean speed 33.0 -> 31.4.
- Crash recovery (speed-steps until back at pre-crash speed): 3.6 -> 4.3 mean-speed points per episode; median recovery 68 -> 92 steps.
- Crash classes (live replay, true-car geometry, 620 crashes): side-step too slow or steering away but hit 299 (48 %); steer_into 158 (25 %); other 102; no brake 31; no car in window 30. Example s8000 step 739-741: overtake chose right (ot_dir +1) with the threat 8.9 px right, apparently because the left endpoint looked blocked by a car 28 px away (inferred; fl/fr were not logged). The side test checks endpoints only, not the path.
- Stalls: 382 steps v<15 per episode; 164 in the crash lock; the rest is post-crash re-acceleration plus about 49 NOOP steps per episode in follow/boxed at v<15. All stalls are crash-driven.
- ot_margin sweep (median passes / crashes per run): -10: 112 / 6.9; -6 (current): 106 / 5.2; -3: 100 / 3.6; 0: 84 / 1.7; +4: 65 / 1.0. No free setting.
- Per personality (median passes, default -> no XM / ram+no night brake): racer 146 -> 182 / 212; wildcard 120 -> 159 / 188; novice 90 -> 111 / 124; weaver 110 -> 136 / 194; lanehugger 78 -> 90 / 112; cautious 64 -> 75 / 82. Racer: G_eff floor CONTACT+2 = 20 and BLK = 26 for all (iter 1: G+14). Untested hypothesis for the racer drop (245 -> 139 mean with iter-1 n=7).
- Passes per 1000 frames, day / dusk / night / fog: 41 / 28 / 28 / 25 default; 43 / 39 / 43 / 44 without XM.
- Fixes (expected gain from replay): (1) XM and night_brake off or smaller: +17 to +27 passes, +0.5 crashes/run (decision for the user). (2) Choose the overtake side away from the threat and never through its dx; if it is blocked, follow or brake. Not replayed, needs a Coder change, up to 158 crashes. (3) ot_margin: keep -6 unless crashes are the constraint. (4) Pixel x: removing it gives 4.7 vs 5.2 crashes/run at equal passes, so it may add crashes (not separated).

## Sources
- Replays (exact reproduction, 120 seeds, tracer patch on current policy.py): project/scratch/iter2-mistakes/replay.py, tracer.py, ablate.py, ablation_summary.json, analysis2.py, crash_iter2.py, stage_passes.py.
- Stored budget: project/scratch/iter2-mistakes/budget.py, budget2.py, budget3.py, budget.json.
- Data: data/adnan/scripted_v3/adnan_expert/ and data/adnan/scripted_v2/adnan_expert/ (research/dataset.md).
- Code: src/data/policies/scripted/adnan/policy.py (_decide, _need_brake, ot_margin, XM), perception.py (pixel_car_x, PIX_MAXDEV).
- Context: project/scratch/m1-2/iter2-results.md, project/scratch/m1-2/probe/report.md.

## Confidence
High for the replay ablations (reproduction exact; paired on 120 seeds). Medium for crash classes (classifier heuristics) and the budget (bookkeeping). Low for the racer hypothesis and the fix gains. Not verified: the blob phantom-car mechanism (band reaches player rows, PIX_MAXDEV = 99); whether the ramp-after-brake cost (1.8 -> 7.7) is real; no PNG strips were made.
