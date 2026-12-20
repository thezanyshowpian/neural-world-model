# Brief: Atari Enduro (ALE/Enduro-v5) RAM map
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Only partly mapped. Speed (byte 22), player x (byte 46) and the seven car slots (bytes 27-33, with y from byte 59) are supported by sources plus local tests. Day number, cars-remaining, stage (beyond byte 2 cycling) and crash state are NOT found. Sources could not be reached for the AtariAge disassembly. Sources are the OCAtari extractor and local ALE runs; AtariARI has no Enduro entry.

## Key details
Indices are `ale.getRAM()` array indices (0-127), same as the Orchestrator's byte numbers. Tests: 60k random FIRE-biased steps (seed 1), plus an 8k replay with pixel checks; replay RAM matched 8000/8000 frames.

| Address | Meaning | Encoding | Evidence | Conf. |
|---|---|---|---|---|
| 22 | speed | 0-76 in data; rises ~+2 per step while FIRE held, decays otherwise | FIRE-run>=8 median 23 vs 14 without (n=37586); lagged corr with FIRE only 0.2 | med |
| 46 | player x | signed int8 (OCAtari: sign-bit branch) | corr(diff of signed byte, steer) = -0.27; screen-x formula not re-checked against pixels | med-low |
| 52 | player y offset | values 46-55; OCAtari y = 89 + b52 | range only; no pixel test | low |
| 27-33 | car slots i=0..6 | nonzero = active (24-29% of frames each); bit 16 = visible; bit 1 = alt x formula | per-slot y bands do not overlap (slot 27 y 135-150 ... slot 33 y 56-64); box contrast active > inactive for slots 28-33 (e.g. slot 28: 43.7 vs 5.2; slot 33: 9.3 vs 6.3); slot 27 inconclusive (overlaps player) | med |
| 59 | car y base | y = 150 - int(1.2(18-i)i + (b59>>3)·0.9^i) | used only for band check | low-med |
| 2 | stage/time cycle | values {0,2,14,192,208,224}; 126 changes in 60k frames | cycle order seen, NOT mapped to day/snow/dusk/night/fog | low |
| 16, 17, 121 | possible passed-car counter | +1 at 35-43% of +1 reward steps | noisy, not confirmed | low |
| n/a | day number, cars remaining, crash | not found | reward: +1 (875 steps), -1 (837 steps), could not isolate a counter or crash byte | not found |

Gotchas: the reward is ±1, so -1 events are dense in random play; a day change needs many passes and was never reached. Stella's debugger (savedis plus watch) is the practical route for the remaining bytes.

## Sources
- AtariARI RAM annotations (fetched; no Enduro key): https://raw.githubusercontent.com/mila-iqia/atari-representation-learning/master/atariari/benchmark/ram_annotations.py
- OCAtari Enduro RAM extractor (fetched): https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/enduro.py
- AtariAge RAM-bits thread (403, not read): https://forums.atariage.com/topic/289360-ram-bits-info-for-atari-2600-games/
- AtariAge Enduro port thread, cites Glurk's disassembly (not read): https://forums.atariage.com/topic/350369-enduro-ported/
- Scripts: project/scratch/scout-ram/record.py, analyze1-3.py, pixel_check.py; traj: project/scratch/scout-ram/traj_1.npz

## Confidence
Med overall. Not verified: day, cars-remaining, stage mapping, crash state, Glurk disassembly, AtariARI-style labelled trajectories. Pixel checks are contrast heuristics, not a true detector.
