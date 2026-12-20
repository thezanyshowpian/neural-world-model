# Brief: why AdnanExpert v2 crashes, passes too few cars, under-uses brakes
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Passes follow mean speed (r = 0.87 over 32 episodes): the car runs at 25-41 px/step while target C is 40-62, and the quota push (always on) only adds +8. Of 240 crash events (speed drop >= 15), 71 are steering into a visible in-lane car, 56 braked too late, 30 had no reaction, 25 are RAM car-x errors, and 58 had no visible car (30 at night/fog/dusk). Brake actions are rare because the only deliberate brake cycle needs v >= C-6 (true on 1-45% of steps) and the governor's +4 overspeed margin is always on.

## Key details (cause table; episode/step examples; strips in project/scratch/m1-2/mistakes/)
| cause | count | evidence (seed, step) | suggested fix |
|---|---|---|---|
| steer into visible car (overtake/lane-keep) | 71 | 7100-841, 7100-3247, 7101-524 | no steer toward |dx| < G+8 with 10 px margin |
| braked too late (closing underestimated) | 56 | 7100-432, 7102-962 | closing from observed d history, not 0.2*(v-30) |
| no reaction (no brake, no steer) | 30 | 7100-274, 7100-521 | check follow/boxed flags |
| RAM car-x error (pixel in lane, RAM >=10 px off) | 25 | 7100-683, 7102-829 | pixel car-x for in-lane decisions |
| no visible car, night/fog/dusk | 30 | 7102-2170 (dark) | brake earlier at night/fog |
| no visible car, day/snow | 28 | 7101-303 | not resolved |
Overlaps: boxed-in (both sides blocked at t-2) 53 of 240; follow mode 63; v 29-34 in 102.
- Stages: snow 63/240 crashes (26%, vs ~15% of frames), night+fog 74 (31%, vs 46%).
- Closing (in-lane cars, n=3146): median 2 rows/step at v 30-35 vs code 0.5; fit closing = 0.185*v - 4.7 (zero at v=25.6).
- Stalls (v<15 for >=20 steps): 247 runs, 90% start within 2 steps of a crash (post-crash re-acceleration).
- Brakes: DN 2.3%, DNR 3.3%, DNL 3.7% median (ranges 1.1-5.6%). Governor deficit flag on 100% of steps (adds +4 to speed-control overspeed); quota behind 100% of steps (median passes 133 vs 200).
- Per-personality (median passes / crashes): racer 203/11, wildcard 152/6, weaver 128/5, novice 101/9, cautious 67/3, lanehugger 65/7.
- Low-pass episodes (C): 7109 lanehugger (43, 30 passes, 7 crashes, mostly no-react/steer); 7100 cautious (46, 56, 8); 7115 cautious (42, 60, 2); 7101 lanehugger (46, 65, 6, mostly day-no-car); 7129 cautious (43, 67, 3); 7124 cautious (45, 70, 2).
- High-crash episodes: 7114 racer (59, 17 crashes, 7 steer, 5 dark); 7130 lanehugger (48, 15, no-react/steer); 7102 racer (62, 13, steer); 7127 racer (54, 13, dark/day); 7104 wildcard (61, 12, 10 steer); 7106 novice (55, 11, late brake/steer).

## Sources
- Recordings: data/adnan/scripted_v2/adnan_expert/ (npz, research/dataset.md); replay bit-exact vs stored actions (32/32).
- Code: src/data/policies/scripted/adnan/policy.py (_need_brake, rule 6 +4 margin, governor), perception.py (cars_from_ram bit-16 correction).
- Scripts: project/scratch/scripted-mistakes/ (replay.py, pixcrash.py, xcal.py, closing.py, boxed.py).

## Confidence
Medium. Verified: replay, crash counts, closing fit, brake shares, speed vs target, boxed/quota shares. Not verified: per-step decision trace for the 71/56/30 buckets (inferred from actions and flags); blob detection misses dark cars (night RAM error likely undercounted).
