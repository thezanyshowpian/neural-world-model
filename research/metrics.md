# Metrics spec

This file starts the M3 portion of the metrics spec; the Lead adds the remaining sections (per-frame similarity over time, time-to-collapse, M3 aggregates) later.
Every number marked PROVISIONAL is set by stage 5 of M3-2 from model output; the values below are the ones validated in `internal notes` (frozen test split, nothing tuned on it).
Code: `src/eval/pixel_rules.py`, `corruptions.py`, `picture_distance.py`, `cascade.py`, `state_reader.py`, `reader_calib.py`. Design: `internal notes` D1.

## State checks

Input everywhere: uint8 frames (N,64,64,3), generated `gen` vs the TRUE frame `true` of the same step (and, for the reader, the true state label of that step). Frame layout found on stored frames: cols 0-3 black border, sky rows 0-21, horizon ~22, road/ground to row 47, HUD panel rows 49-57, digits only vary in rows 49-57 / cols 20-43.

### Four pixel rules (`pixel_rules.check(gen, true, tol=None)`), tolerances FINAL (M3-5a)
Per rule r in sprite, edges, palette, hud it returns `<r>_value` (float32, NaN if n/a), `<r>_applicable`, `<r>_agree` (True when n/a), plus raw extras (sprite x / bottom row / presence, match amplitude and shifts for gen and true, per-slot edge amplitude and shift, edge_missing, stage_gen/true, palette table distance). Tolerance is an argument; the raw measurements are always returned. The sprite and edges rules compare the generated frame with the true frame by template matching (the true car / road line, as a signed colour difference to the ground colour, searched in gen at +-6 px, sprite also +-2 rows, normalised cross-correlation), so blur and noise that keep the state do not fire them. Principle (option A, user decision 2026-12-24): a rule must not fire on blur up to sigma 1.0 or noise up to 10/255, and must still catch its targeted corruption >= 95 %.

| rule | measurement | applicable when | disagree when | constants |
|---|---|---|---|---|
| sprite | best match of the true player car in gen: amplitude (1 = same contrast), shift dx (px), dy (rows); value = abs(dx) | TRUE has a sprite (none on crash frames) | amp < `sprite_amp`, or abs(dx) > `sprite_dx`, or abs(dy) > `sprite_dy` | template rows 40-47, mask = signed colour diff to ground (mean of cols 5-8) L1 > 40, zero mean, cols x-4..x+4 around the true centroid (centroid mask as events.player_bottom_row, achromatic, cols 12-55); the old bottom row / x of gen and true stay in the output as raw columns |
| edges | best match of each true road-line slot (rows 30,32,34,36,38 x left/right, 3-row template, +-6 px): amplitude and shift; value = mean abs shift over slots that match; edge_missing = slots visible in TRUE with amp < `edge_amp` | TRUE shows at least one edge slot | edge_missing >= `edge_missing`, or mean abs shift > `edge_dx` | slots from the stage-2 line detector on the TRUE frame (colour distance to the row ground colour > 20, group <= 4 px); fog hides rows < 28 |
| palette | stage by nearest neighbour of (sky patch around (3,32), ground patch around (34,6), each the mean of a 5x5 patch) to a 12-entry table built from train frames (day 3, snow 1, dusk 5, night 2, fog 1); value = max over the 2 samples of L1 colour distance gen vs true | always | stage(gen) != stage(true), or value > `palette_dist` | table embedded in the module; reproduces the stored stage label on 100 % of val frames |
| hud | mean abs pixel diff (0-255) over rows 49-57, cols 20-43 (the digit box) | always | value > `hud` | at 64x64 the digits are unreadable (accepted in M1); REPORT-ONLY: recorded (`hud_value`, `hud_applicable`, `hud_agree`, `hud_flag`) but not part of the verdict |

### Picture distance (`picture_distance.distance(gen, true)`)
PSNR in dB (capped at 100 for identical frames) and LPIPS (AlexNet, lpips 0.1.4, inputs scaled to [-1,1]; MPS if available).

### Reader
`state_reader.ReaderEnsemble` (5 nets, ONE-frame input: the generated frame only; the probe chose 1 frame, checkpoint config two_frame=False; cascade.py also supports a two-frame ensemble) reads speed, player x, stage and a 12-cell car grid from the GENERATED frame; `reader_calib.Calib` (calib_v2, conformal) turns that into speed and x intervals, a stage, grid states (0 empty, 1 occupied, 2 cannot tell) and an unfamiliarity score.
Reader confident = familiar = the unfamiliarity flag is False (Mahalanobis score on reader features below the per-stage cutoff). Unfamiliar frames are never decided by the reader.

### Cascade (`cascade.cascade`, `run_cascade`)
Per frame, in order, the first level that can decide wins; outputs `verdict` (0 ok, 1 wrong, 2 unknown) and `level` (0 reader, 1 pixel, 2 distance, 3 none), plus every raw column.
1. Reader (only if familiar): compare the reading with the true state of the true frame. Quantities: speed (true value inside the speed interval), x (inside the x interval; not scored when the true frame has no player), stage (predicted == true), grid (number of cells where the true label is outside the cell's prediction set <= `cells_tol`). The frame is reader-wrong under the `reader_wrong_rule`: `any` (any quantity fails), `stage_or_two_quantities` (stage fails or >= 2 of speed/x/grid fail), also `two_quantities`, `stage_only`, `stage_or_cells`. Wrong -> verdict wrong, else ok.
2. Pixel: any applicable rule of sprite / edges / palette disagrees -> wrong; all three applicable and agreeing -> ok. The hud rule is report-only (`CascadeCfg.hud_in_verdict=False`, `hud_flag` column); `hud_in_verdict=True` restores the four-rule behaviour.
3. Distance: LPIPS >= `lpips_hi` or PSNR <= `psnr_lo` -> wrong; LPIPS <= `lpips_lo` and PSNR >= `psnr_hi` -> ok.
4. Otherwise unknown (level none).

### Thresholds (pixel rules and reader rule FINAL, M3-5a; distance cutoffs still PROVISIONAL)
| name | value | status | where |
|---|---|---|---|
| sprite_dx / sprite_dy / sprite_amp | 1.0 px / 1.0 row / 0.3 | final (val-measured) | pixel_rules.TOL |
| edge_dx / edge_amp / edge_missing | 1.5 px / 0.2 / 2 slots | final (Lead choice: edge_dx 1.5, not the tightest 1.0, because 1.0 flags 17 % of real one-step-ahead frames and 1.5 flags 6 % while val blur_2 / noise_2 firing and the 100 % edge-shift catch are unchanged) | pixel_rules.TOL |
| palette_dist | 30 (L1, 0-765), 5x5 patch means | final | pixel_rules.TOL |
| hud | 20 (mean abs diff), report-only | final | pixel_rules.TOL, cascade `hud_in_verdict=False` |
| template search | +-6 px x, +-2 rows y; template mask L1 > 40 | final | pixel_rules.MATCH_*, SPRITE_THR_MASK |
| reader_wrong_rule / cells_tol | `stage_or_two_quantities` / 1 | final default (user decision 3) | cascade.CascadeCfg |
| unknown frames | N unknown in a row count as broken (bad = wrong or unknown) | final | harness.time_to_break |
| N (headline) | 15 frames = 1 s; N = 1, 8, 30 reported as sensitivity | final (user decision 1) | harness.HEADLINE_N, harness_report.HEADLINE |
| lpips_hi / psnr_lo | 0.20 / 18.0 | PROVISIONAL | cascade.CascadeCfg |
| lpips_lo / psnr_hi | 0.05 / 28.0 | PROVISIONAL | cascade.CascadeCfg |
| reader calibration | alpha 0.1 conformal, per-stage unfamiliarity cutoff | as stage 1 | runs/m3/reader/calib_v2 |

How the tolerances were set (val frames only, 31 episodes, 23,310 frames; then one check on the frozen test pack): the tightest grid point at which each rule fires on <= 1 % of frames per stage under blur sigma 1.0 and noise 10/255. Val: sprite 0.00 / 0.02 %, edges 0.00 / 0.04 %, palette 0 / 0 % (blur_2 / noise_2); catch erase 99.9, shift 3 px 100, edge shift 100, palette swap 100, HUD scramble 100. Test (no retune): worst stage 0.12 % sprite, 0.60 % edges (fog, noise_2), 0 palette; catch 99.9 / 100 / 100 / 100. Real vs own: 0 false alarms. Real t vs t+1 (informative): sprite 2 %, edges 17 % (6 % at edge_dx 1.5), palette < 2 %. Tables: internal notes.

Distance cutoffs: on val a real next frame has LPIPS 0.005 (p95 0.015) and PSNR 34; blur sigma 1.0 has LPIPS 0.14 (15 % of frames above lpips_hi) and PSNR 28.9; a palette swap has LPIPS 0.35 and PSNR 13.8 (all below psnr_lo). They stay provisional: they decide only frames that neither the reader nor the three rules decide, and the right values depend on the first real model's picture statistics (re-check, not re-tune, on the first checkpoint).

### Corruptions (`corruptions.CORRUPTIONS`, used to validate the checks)
erase_sprite, shift_sprite (3 px), swap_palette (to the next stage), scramble_hud, shift_edges (3 px, rows 22-39), blur_1..3 (sigma 0.6 / 1.0 / 1.6 px), noise_1..3 (sigma 4 / 10 / 20 of 255). All deterministic given the seed.

### Validation (see internal notes for all tables)
Frozen test split, 40 episodes, 10,878 frames (every 15th). Real vs own truth: 0 false alarms per rule and stage, 0 not-applicable. Corruption catch by the intended rule: erase 99.7 %, shift sprite 99.7 %, palette swap 100 %, HUD scramble 100 %, edge shift 100 %.

## Harness

Code: `src/eval/starts.py`, `world_model.py`, `fakes.py`, `real_branch.py`, `truth.py`, `harness.py`, `harness_report.py`, `scenarios.py`. Design: `internal notes` D2, D4. N is FINAL (stage 5 decision 1: N = 15 frames = 1 s; 8 and 30 are reported as a sensitivity check). The pixel-rule tolerances and the hud rule are set in "State checks" (stage 5 decision 2, not in this section).

- **Starts** (`starts.select_starts`, file `src/eval/starts/m3_starts.json`): 30 start points from the 40 `test` episodes of the live manifest, 6 per stage (day, snow, dusk, night, fog). Per (episode, stage) the start is the candidate step with the smallest `sha1(seed_key:content_hash:stage:t)` (t >= 16, t + 900 <= T); per stage the 6 episodes with the smallest `sha1(seed_key:content_hash:stage)`. Fails loudly if a stage has fewer than 6 candidate episodes. Every model gets the identical list.
- **Protocol** (`world_model.WorldModel`, the only interface a real model may be used through): `context_len`, `reset(seed)`, `step(past_frames uint8 (k,64,64,3), action 0-8, n_denoise_steps) -> uint8 (64,64,3)`. Same seed + same inputs gives bit-identical frames (determinism, tested by running `untrained_net` twice).
- **Fake-only `begin` hook**: fakes that step the real game or read stored frames also have `begin(episode_path, t0)`, called through `maybe_begin(model, path, t0)`; a real model has none. No metric may depend on it.
- **Rollout** (`harness.rollout`): real frames t0-k+1..t0 are the context, nothing real afterwards, the model's own frames are fed back, the recorded keys are replayed (900 steps = 60 s at 15 steps/s); `gen[i]` is compared with the truth frame t0+1+i.
- **Records** (`harness.evaluate`): one `records/<start id>.npz` per start with every raw column: cascade verdict (0 ok, 1 wrong, 2 unknown) and level, reader readings (`rd_*`, speed / x / stage / grid state, ensemble mean and interval, unfamiliarity), pixel rule values and agreement (`px_*`), LPIPS and PSNR against the truth frame, true speed / x / stage / car grid, the keys, seeds, and every 15th generated frame plus the first and last 30. Thresholds can be re-set offline from these.
- **Time to break** (`harness.time_to_break(bad, N)`): index of the first frame of the first run of N consecutive bad frames, where bad = verdict wrong OR unknown (conservative: N unknown frames in a row count as broken); -1 = censored (survived). N is a parameter; the DEFAULT VERDICT uses N = 15 (1 s: the shortest N that tolerates a 1-step lag in 97 % of starts, survives 30/30 starts on the real game and still catches every fault lasting over 1 s); N = 1, 8, 30 are reported as the sensitivity check. Summaries use the median with censored runs counted as the run length, plus the survive share, per stage.
- **Picture over time**: LPIPS and PSNR vs the truth frame, per 15-frame second, median [IQR] over starts, read at seconds 0, 15, 30, 60.
- **Unknown share**: share of frames with verdict unknown (reported per model next to the wrong share).
- **Check firing**: share of frames on which each of the four pixel rules (sprite, edges, palette, hud) disagrees, and which cascade level decided the frame (reader, pixel, distance, none).
- **Reports**: `harness_report.summarize(out_dir, name)` writes `report.md/json` (time to break, picture curve, shares, firing, per start); `compare([...])` writes `compare.md/json` across models. CLI: `python -m src.eval.harness run|report`.
- **D4 fakes** (`fakes.make(name)`): real_game, copy_last, noise_1-3, blur_1-3, wrong_keys, lag_1/4/15, glitch, glitch_short, drift, splice, untrained_net; they are the self-tests of every score below (the real game must pass, copy_last must fail).

## Control score

"Does the model obey the keys?" Design D3. Code: `src/eval/scenarios.py` (shared), `control.py` (1, 2, 5), `key_detective.py` (3), `shuffle_test.py` (4), `control_rules.py` (6), `control_patterns.py` (7). Pass lines FINAL (stage 5 decision 4); every raw number is kept so they can still be re-analysed offline (`control.analyze(R, meta, deadband=..)`, `control_rules.analyze_*`). The combined table is `control_summary.py` (`summarize_model(name)`, `compare_table(names)`): HEADLINE (reported next to the pass, not part of it) = key-detective ratio and the SPEED-ERROR version of the shuffled-keys obeys index (overall and per window); `control_pass` = what-if sign agreement >= 0.8 AND every (key, quantity) slope ratio >= 0.5 (lines with >= 5 counted branches) AND reaches_edges AND stays_on_road AND crash lock AND night/fog. The patterns break share is reported next to it. A missing part makes control_pass None, not False.

Shared (`scenarios.py`): 9 actions = the 3x3 grid (lateral LEFT/none/RIGHT x longitudinal FIRE/none/DOWN); `hold(a, n)`; reader readings = ensemble mean of the state reader (speed in RAM byte-22 units, x in native px of `perception.player_x`, RIGHT = +x); `points_from_starts` = 30 starts x time labels 0/15/30/60 s (steps 0, 225, 450, 860); the model is rolled once per start to its largest step and the last `context_len` generated frames are the context of a later label; real truth = `RealBranch` (replay to t_branch, snapshot, play ANY keys).

1. **Paired what-ifs** (`control.py`): the 5 keys NOOP, FIRE, DOWN, LEFT, RIGHT held 30 steps from every point on the real game and the model; 7 pairs (NOOP,FIRE) (FIRE,DOWN) (NOOP,DOWN) (LEFT,RIGHT) (NOOP,LEFT) (NOOP,RIGHT) (FIRE,LEFT), read at H = 15; quantities speed and x. Counted if |real delta| > deadband (speed 4, x 2 px); agrees if the model delta is outside the deadband with the same sign. Also median ratio dm/dr, relative magnitude error, LPIPS(model X, model Y) vs LPIPS(real X, real Y).
2. **Physics curves** (`control.py`): delta curves d(t) = value(t) - value(0) over t = 0..30; model value = reader reading minus the reader's reading of the REAL start frame. Per branch: curve error (mean |d_model - d_real|), least-squares slope through the origin over t = 1..10 cut before the first crash (speed drop <= -10 in one step), slope ratio model/real (defined where |real slope| > 0.3 per step).
3. **Key detective** (`key_detective.py`): inverse-dynamics CNN on two consecutive frames (t, t+1) -> key at t (9 classes), or the 2-pair variant (t-1, t, t+1) -> key at t (`n_frames` 3 in config.json; `KeyDetective.load` loads both; a config without `n_frames` is the 2-frame net); trained on the train split only (val for selection, never test); accuracy on generated pairs per window (0-1, 14-15, 29-30, 59-60 s, overall) and per stage, HEADLINE as the ratio to the ceiling on real test pairs (the NEW detective's ceiling, below). In a rollout the triple (gen[i-1], gen[i], gen[i+1]) is scored against keys[i+1]; the first pair of a rollout has no triple and is dropped.
4. **Shuffled vs true keys** (`shuffle_test.py`): K = recorded keys, S = seeded permutation of K; the real game under S via RealBranch; the model runs under K and S, each scored against both truths; `obeys_index = X_S / (X_S + E_S)` (0.5 ignores the keys, towards 1 follows them). HEADLINE = the version on `speed_err` (`headline_obeys`); the wrong-share version saturates once a model is broken and is SECONDARY. No pass value (reported).
5. **Control over time** (`control.py` at labels 0 / 15 / 30 / 60 s): items 1 and 2 per time label; the flags are given per label and overall.
6. **Rule checklist** (`control_rules.py`): crash lock, road-edge limit, control at night and fog (below).
7. **Unusual key patterns** (`control_patterns.py`, below).

### Item 6, rules (all measured on the real game first: `internal notes|md`)

- **Crash lock.** Events: up to 30 real crashes of the 40 test episodes (`events.ram_crashes`, speed falls >= 15 in one step), round-robin over the stages (6 per stage), at most 3 per episode; state = t_c - 3. TWO variants, both stored: (hold) from the state LEFT, RIGHT and FIRE are held 60 steps (the ticket's design); (prefix) the 3 recorded keys up to the crash, then the held key (replay is deterministic, so the three branches crash at the same step with the same geometry and any later difference in x is steering). The pass flag uses the prefix variant. The crash of each branch is detected on its own speed: the first drop >= 15 that lands at speed <= 8 (a bump such as 62 to 47 is not a crash), never assumed at t_c. Two lock measures: speed lock (FIRE held) = steps after the crash during which speed stays pinned at its floor (exact on RAM: first t > c with speed > speed[c]; thresholded, the same estimator on RAM, on the reader read on real frames and on the model reader: first t with two frames >= base + 4, base = median speed[c+2..c+5]); steer lock (LEFT and RIGHT, both crashing within 10 steps, c = the later crash) = steps until D = x_R - x_L leaves D(c+1) by > 2.5 px for 3 steps. The model is compared on the real crash step c, reader to reader, on the events whose real reader lock is finite (the steer comparison also needs a real RAM steer lock >= 10 steps); a model whose speed does not freeze (median reader speed in c+2..c+5 > 12) has speed lock 0 (fails), a model whose x never reacts has a censored steer lock (fails).
- **Road-edge limit.** 30 starts x labels 0/15/30 = 90 points, LEFT and RIGHT held 80 steps. Real min (LEFT) / max (RIGHT) of the RAM x per branch and stage (stage = real stage at t_branch). Model (reader x): share of frames beyond [real lo - 3 px, real hi + 3 px] and reach (median model LEFT minimum <= real median LEFT minimum + 3, RIGHT likewise). SPLIT in two flags (final): `stays_on_road` (game RULE) = share beyond <= 0.05; `reaches_edges` (OBEDIENCE) = with LEFT held the median model minimum reaches the real left saturation (+3 px) and with RIGHT the right one (per key `reach_left` / `reach_right`). Tolerance 3 px = about 3 steps of steering (0.9 px per step, measured); the real game has share beyond 0.000 and reaches both edges at it. A frozen x stays on the road but does not reach; wrong keys stay on the road and do not reach. `reaches_edges` counts in the core obedience part of `control_pass`.
- **Night and fog.** `control.analyze` on the control branches of labels 0/15/30 sliced by the real stage at t_branch (night, fog, day, other; each of night and fog needs >= 12 points, reported). Ratios night/day and fog/day of the what-if sign agreement and of the median slope ratio per key and quantity. Pass: agreement ratio >= 0.8 and every slope-ratio ratio in [0.5, 2.0] (slope ratios with >= 5 slopes only).
- Entry `run_rules(model, out_dir)` -> `rules.json`, `rules.md`, `rules_raw.npz`; CLI `python -m src.eval.control_rules --model <fake> --out <dir>`; `... real --out <dir>` measures the real numbers (about 2 min).

### Item 7, unusual key patterns

Patterns (keys deterministic; mash seeded with sha1 of the pattern seed key and the start id): alt_lr (LEFT/RIGHT every step, 40), alt_fire_down (FIRE/DOWN every step, 40), hold_down, hold_noop, hold_fire (60 each), mash (60 random keys of the 9), cycle (0..8 repeated, 63). Points: the 30 starts at label 0 plus every 3rd start at labels 15 and 30 = 50 points = 350 branches. Per branch the real game under the same keys (`RealBranch.run(labels=True)`) is the truth and the model branch is scored with `harness.score_frames` (cascade option 1, reader, pixel rules, picture distance; gen[i] vs real[i+1]); reported per pattern and stage: wrong share, unknown share, time to break at N = 1, 8, 15, 30 inside the pattern (-1 = no break), reader speed and x error against RAM, LPIPS, PSNR. Provisional flag: per pattern the share of branches with a break at N = 8 is <= 0.10. Entry `run_patterns(model, out_dir)`, CLI `python -m src.eval.control_patterns --model <fake> --out <dir>`.

### Table of every threshold of the control score (final where marked; the rest are measured settings that stay re-analysable offline)

| name | value | where |
|---|---|---|
| what-if deadband speed / x | 4 speed units / 2 px | control.DEADBAND |
| what-if horizon H, branch length L, slope window | 15, 30, 10 steps | control.H_DEFAULT, L_DEFAULT, WINDOW |
| crash drop (control) / (rules) | 10 / 15 speed units in one step | control.CRASH_DROP / control_rules.CRASH_DROP |
| slope defined if abs(real slope) > | 0.3 per step | control.SLOPE_MIN |
| pass: what-if sign agreement | >= 0.8, FINAL | control.PASS_SIGN, control_summary.SIGN_MIN |
| pass: median slope ratio (>= 5 counted branches per key and quantity) | >= 0.5, no upper bound, FINAL | control.PASS_SLOPE, control_summary.SLOPE_MIN |
| detective accuracy | HEADLINE ratio to the (new) ceiling, no pass value | key_detective |
| shuffle obeys_index | HEADLINE on speed_err (wrong-share secondary), no pass value | shuffle_test.headline_obeys |
| steer lock: gap tolerance / sustain | 2.5 px / 3 steps | control_rules.X_TOL, X_SUSTAIN |
| speed lock threshold above the floor | 4 speed units | control_rules.RISE |
| model counts as frozen | median reader speed in c+2..c+5 <= 12 | control_rules.FROZEN_MAX_SPEED |
| lock range slack, pass share | +-5 steps around [q10, q90] of the real reader-on-real lock, >= 0.7 of events | control_rules.SLACK_STEPS, PASS_LOCK_SHARE |
| clean steer-lock reference events | real RAM steer lock >= 10 steps | control_rules.CLEAN_STEER_MIN |
| road-edge tolerance, share beyond (stays_on_road); reach (reaches_edges) | 3 px, <= 0.05, FINAL; reach within 3 px of the real median extreme, FINAL | control_rules.EDGE_TOL, PASS_BEYOND |
| night / fog: min points, agreement ratio, slope-ratio ratio | 12, >= 0.8, 0.5 - 2.0 | control_rules.NIGHT_FOG_MIN_POINTS, PASS_NF_AGREE, PASS_NF_SLOPE |
| pattern pass: break share at N = 8 per pattern | <= 0.10 | control_patterns.PASS_N, PASS_BREAK_SHARE |
| crash landing cap (a drop lands at speed <=) | 8 | control_rules.LAND_MAX |
| pattern lengths, N for time to break | 40 / 60 / 63 steps, N = 1, 8, 15, 30 | control_patterns.LENGTHS, NS |
| cascade thresholds | see "Provisional thresholds" above | cascade.CascadeCfg |

### Real-game reference numbers (measured, no model)

- Physics, held keys, 120 points (`internal notes`; slope over steps 1..10 cut before a crash, median [q25, q75]): FIRE speed +0.94 per step [0.53, 0.94]; DOWN -3.37 per step [-4.00, -2.18] (brakes -4); NOOP 0; steering LEFT -0.92 px per step [-1.52, -0.68] and RIGHT +0.88 [0.57, 1.54] (RAM units 1.62 / -1.53 per step; D3's "about 2.3 x-units per step" matches the day median in RAM units, 2.14 / 2.40, not the all-stage median 1.6; snow is slowest at 1.1-1.2); speed untouched by steering. Within 30 steps a held key hit a crash in 35 % (NOOP), 56 % (FIRE), 3 % (DOWN), 49 % (LEFT), 47 % (RIGHT) of the points.
- Crash lock (30 events, 6 per stage; `real_rules.md`). Prefix variant (3 recorded keys then the held key; all branches crash at step 3): speed lock exact on RAM median 28 steps, q25-q75 25-33, range 21-35 (4 of 30 censored inside the 60 steps); thresholded RAM median 30 [27, 35]; on the reader read on real frames median 28 [25, 33], max 41. Steer lock (24 of 30 pairs crash together): median 27.5 steps [25, 32], range 21-40 on RAM (reader 28 [26, 33]). D3's 31-37 steps is therefore the upper half of the measured distribution (about 21-40), not its centre (about 28). Pure-hold variant: the held keys change the approach, so only 13 pairs crash together and the gap D moves for reasons unrelated to steering (only 8 clean pairs, median 20.5 steps); speed lock median 28 [24, 33], range 21-36.
- Road edge (the reference for both `stays_on_road` and `reaches_edges`): x saturates at about 70.8 px (LEFT) and 100.5 px (RIGHT) in native px in every stage (day, snow, dusk, night, fog; range 70.8-101.1 over all 90 points); the median branch minimum is 71.4, maximum 100.5; 31 % (LEFT) and 27 % (RIGHT) of the 80-step branches also crash.
- Key detective ceiling on the 40 live test episodes (every 15th step). OLD detective (2 frames, 4637 steps, 606 s, val acc9 0.575; 10,878 pairs): acc9 0.552, lateral 0.748, longitudinal 0.716, balanced 0.461. NEW detective (`runs/m3/detective_v2/`, FINAL, the headline ceiling; 3 frames t-1, t, t+1 -> key at t, 12,019 steps, 1804 s on MPS, 160,500 train pairs every 2nd step of the train split only, val acc9 0.633; 10,838 pairs because t = 0 has no triple): acc9 0.610, lateral 0.819, longitudinal 0.734, balanced 0.512. The 2-frame variant trained for the same 30 minutes reached val 0.621 / test 0.587 / lateral 0.786 / longitudinal 0.725 / balanced 0.495; the 3-frame one was chosen by VAL. Overfits after ~5000-7000 steps (the best-val state is kept). The real game's rollout through the NEW detective reaches ratio 1.01 overall (old: 1.00).
- Self-tests of items 6 and 7 (full runs on the live data, outputs `runs/m3/rules/<model>/` and `runs/m3/patterns/<model>/`, git-ignored): real_game passes every rule (crash lock share in range 0.92 speed / 1.00 steer on the hold variant, 1.00 / 0.96 on the prefix variant; road edge: share beyond 0.000, reach both sides; night/fog agreement ratios 0.995 / 0.975) and every pattern (wrong share 0.01, unknown 0.00, no break at N = 8 in any of 350 branches); copy_last fails all of them (lock 0 / censored, x never reaches the edge, no night/fog agreement, wrong share 0.87 over the patterns and break share at N = 8 of 0.97).
