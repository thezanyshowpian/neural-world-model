# M3 results: the coherence ruler and the first baseline scores (2026-12-24)

How we measure whether a world model of Enduro stays coherent for 60 s and obeys the keys, how we checked that the
measurement itself is right, and the first scores of the M2 baseline. Definitions and every threshold: [metrics.md](metrics.md).
How to run it on your own checkpoint: the README section "Scoring a model (M3)".

## 1. What "broken" means
Enduro is deterministic, so replaying the recorded keys from a test episode gives the TRUE frame and game state for every
step a model generates. A generated frame is **wrong** when its game state disagrees with the truth:
- a **state reader** (5 small CNNs, 0.5 M params each, trained on real frames with RAM labels) reads speed, player x, stage and a
  12-cell car grid, with 90 % conformal intervals per stage and an unfamiliarity score; a frame is wrong if the stage is wrong
  or 2+ readings fall outside their intervals;
- **pixel rules**, run on every frame, compare the generated frame with the true one by template matching: player sprite
  (shift > 1 px or 1 row, or missing), road edges (mean shift > 1.5 px or 2+ lines missing), stage palette;
  the HUD check is recorded but not part of the verdict.
A rollout is **broken** at the first run of **N = 15 consecutive wrong (or unknown) frames (1 s)**. Picture quality (PSNR, LPIPS)
is reported separately: a blurry frame with the right state is not broken.

## 2. The test
30 fixed start points from the frozen m1-v1 test episodes, 6 per stage (day, snow, dusk, night, fog), 60 s (900 frames)
each, recorded keys replayed. Every model gets the identical test. Episodes a model was trained on are dropped automatically
(the number of starts used is reported).

## 3. The control score ("does it obey the keys?")
What-ifs (key X vs key Y from the same past frames, model vs real game; sign agreement >= 0.8), per-key physics curves
(slope ratio vs real >= 0.5), a key detective (inverse-dynamics net; reported as a ratio to its ceiling on real frames), shuffled-
keys vs true-keys drift, measured at 0/15/30/60 s, plus game-rule checks (stays on the road, reaches both edges, crash lock,
control at night/fog) and unusual key patterns. Measured reference numbers of the real game: FIRE +0.94 speed/step, DOWN
-3.4, steering 0.9 px/step (all stages), crash lock 21-40 steps (median 28), road edges at x 70.8 / 100.5 px.

## 4. Checking the ruler: ten fake models with known answers
Each fake's expected result was written down before it was run.
| fake | time to break (N = 15, median frame; share of starts surviving 60 s) | control score |
|---|---|---|
| real game | never (100 %) | pass (perfect) |
| real game + light blur (sigma 0.6 / 1.0) | never (100 %) | pass |
| real game + noise (4 / 10 / 20 of 255) | never (100 %) | pass |
| 1-step lag | never (97 %) | pass |
| 4-step lag | 98 (3 %) | fail |
| 15-step lag | 8 (0 %) | fail |
| copy last frame | 4 (0 %) | fail |
| real game, wrong keys | 2 (0 %) | fail |
| another episode spliced in | 0 (0 %) | fail |
| untrained network | 0 (0 %) | fail |
| slow drift (6 px over 60 s) | 152 (0 %), when the error passes 1 px | (cannot see time faults) |
| 40-frame glitch (sprite erased / palette swapped / HUD scrambled) | caught at the glitch frame for sprite and palette (20/20); HUD-only glitch not caught (0/10) | (cannot see time faults) |
| 5-frame glitch | ignored (100 %) | pass |
| heavy blur (sigma 1.6) | 0 (0 %) (outside the tolerance range) | pass |
Same model run twice: bit-identical results. The pixel rules fire on 0 of 10,878 real test frames compared
with their own truth; light blur and noise make them fire on <= 0.6 % of frames, while each targeted fault (sprite erased or shifted
3 px, palette swapped, road edges shifted 3 px) is caught 99.9-100 %.
Known limits: a HUD-only fault is invisible by design; picture-distance cutoffs are provisional; the key detective reads 61 %
of keys on real frames (its ceiling), so its ratio is a relative measure.

## 5. First scores: the M2 baseline (two 10 M-parameter EDM models, 4 context frames, 3 denoising steps)
29 starts (one start and two test episodes were in this model's training data and were excluded).
| | A (hybrid data) | B (hybrid + explorer data) |
|---|---|---|
| time to break, N = 15, median | 14 frames (~0.9 s); 0/29 survive 60 s | 11 frames (~0.7 s); 0/29 survive |
| per stage (day / snow / dusk / night / fog), frames | 12 / 4 / 5 / 34 / 20 | 13 / 5 / 5 / 22 / 24 |
| LPIPS at 0 / 15 / 30 / 59 s | 0.013 / 0.26 / 0.32 / 0.36 | 0.013 / 0.24 / 0.36 / 0.33 |
| PSNR at 0 / 15 / 30 / 59 s (dB) | 31.6 / 15.3 / 15.0 / 13.8 | 30.2 / 19.3 / 14.9 / 15.6 |
| key detective ratio (first second) | 0.62 (0.97) | 0.66 (1.03) |
| speed-error obeys index (0.5 = ignores keys, 1 = follows) | 0.53 | 0.52 |
| control score | fail | fail |
Reading: both models draw a plausible road, car, sky and HUD, but the scene stops matching the real game within about a second
(traffic lost, road curves missed, the stage change to snow not followed). They respond to the keys for about a second, then
mostly ignore them; the speed response to FIRE and the crash lock are not reproduced. The numbers do not separate A from B.
Yardstick: DIAMOND keeps the game state about 4.7 s in the "Cloning Atari Worlds" paper.
