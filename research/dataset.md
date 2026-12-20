# Dataset spec: Enduro M1 episodes (version 2; version 1 files remain readable)

Decisions D1-D6 of project/proposals/2026-12-20-m1-tools.md are binding (user, 2026-12-20).

Owner: P1 (p1-data-lead). Consumers: all M1 teammates (record), P2 (loader), P4 (test split).
Code contract: `src/data/format.py` (constants, resize, writer, reader, validator). Everyone
records through `src/data/record.py` and scores with `src/data/score.py`; nobody writes .npz by hand.

## 1. Environment settings (fixed, identical for every track)
| Setting | Value |
|---|---|
| env id | `ALE/Enduro-v5` via `gymnasium.make(..., full_action_space=False)` |
| frameskip | 4 (1 agent step = 4 emulator frames = 1/15 s) |
| frame pooling | NONE. Verified on ale-py 0.12.1 / gymnasium 1.4.0: the frameskip-4 observation is the last emulator frame (no 2-frame max-pool). Setting = "ALE v5 frameskip 4, last frame" |
| repeat_action_probability | 0.0 (sticky actions OFF) |
| action space | Discrete(9), Enduro's own 9 actions (the minimal set is the 9 here; recorder asserts n==9): 0 NOOP, 1 FIRE (accelerate), 2 RIGHT, 3 LEFT, 4 DOWN (brake), 5 DOWNRIGHT, 6 DOWNLEFT, 7 RIGHTFIRE, 8 LEFTFIRE |
| native obs | 210x160x3 uint8 RGB. Policies and the stage labeller always see the NATIVE frame |
| stored obs | 64x64x3 uint8 RGB, resized from native with `PIL.Image.resize((64,64), Image.BILINEAR)` (antialiased on downscale; aspect ratio not preserved). Resolution is a recorder option `--size` but 64 is the shared standard and the only value `score.py` accepts for the scoreboard |
| reset | `env.reset(seed=seed)`; seed is recorded. No random no-ops |
| episode end | gymnasium `terminated` or `truncated` (ALE max 108000 frames, or `--max-steps`) |

## 2. Files and layout
One compressed `.npz` (`numpy.savez_compressed`) per episode:

    data/<track>/<policy>/<episode_id>.npz
    track   = adnan | yuvraj | tejas | baseline | ... (free lowercase [a-z0-9_-], passed as part of --out)
    policy  = policy name (lowercase [a-z0-9_.-], from Policy.name or the callable name)
    episode_id = <policy>-s<seed>-<NNN>   (NNN = zero-padded running index within the folder, 3+ digits)

`data/` is git-ignored (only data/README.md is tracked). Share data via Kaggle datasets.
Folders may be merged by copying; ids stay unique because they contain policy + seed + index
(two teammates using the same policy+seed in different `track` folders is fine: the track is the folder).
The scorer and loader accept any folder tree and glob `**/*.npz`.

## 3. Array contents (T = number of agent steps in the episode)
| key | shape | dtype | meaning |
|---|---|---|---|
| `frames` | (T+1, 64, 64, 3) | uint8 | frames[0] = reset frame; frames[t+1] = observation after `actions[t]` |
| `actions` | (T,) | int8 | action taken at frames[t], 0..8 as above (the action that PRODUCED frames[t+1]) |
| `rewards` | (T,) | float32 | raw ALE reward of step t (Enduro: +1 per car passed; 0 otherwise) |
| `stages` | (T+1,) | int8 | stage code of frames[t], computed on the NATIVE frame before resizing: 0 day, 1 snow, 2 dusk, 3 night, 4 fog (`STAGE_NAMES` in format.py; "dusk/dawn" from `stage_label` is mapped to dusk) |
| `terminated`, `truncated` | scalar | bool | how the episode ended |
| `episode_id` | scalar | str | see naming |
| `policy` | scalar | str | policy name |
| `seed` | scalar | int64 | env reset seed |
| `version` | scalar | int32 | dataset format version, currently 2 (v1 = same without the optional RAM arrays; both readable) |
| `ram_speed`, `ram_player_x` | (T+1,) | uint8 | OPTIONAL. ALE RAM speed byte (index 22) and player x (address found by the recorder ticket, see section 6), per frame, present only when recorded through ALE (not human play). Used for exact event detection when present |
| `settings` | scalar | str | JSON: env_id, frameskip, repeat_action_probability, size, resize ("PIL.BILINEAR"), n_actions, stage_names, max_steps, track, extra (free dict, e.g. policy params, epsilon noise) |

Notes: policy-level exploration noise (epsilon-random, held actions) is part of the policy and is
reflected only in `actions`; `extra` should note its parameters. `actions[t]` is always the
executed action. `stages` uses the stage_palette pixels (obs[20,30] sky, obs[120,10] ground) of the native frame.

## 4. Loader contract (src/data/loader.py, imported by P2)
- `EnduroWindows(paths, context=4, size=64)` is a `torch.utils.data.Dataset`. Item = dict with
  `past` (context,3,64,64) float32 in [-1,1] (oldest first); `action` int64 scalar (the action taken at the last past frame);
  `next` (3,64,64) float32 in [-1,1]; `stage` int (stage of the last past frame). A window at index t uses frames[t-context+1..t], actions[t], target frames[t+1]. Windows never cross episodes; the first
  valid t is context-1 (no padding).
- `split_episodes(paths, test_fraction=0.1, seed=0)` -> (train_paths, test_paths): deterministic
  (sorted by episode_id, hash-seeded), whole episodes only, stage-aware: every stage that occurs in the data
  occurs in the test set when possible (greedy cover, then fill randomly up to the fraction); returns a report
  dict via `split_report`.
- The held-out test split (P4) is a plain list of episode paths saved as `data/splits/<name>.json`
  (`{"train": [...], "test": [...], "seed": ..., "test_fraction": ...}`); paths relative to the folder root.

## 5. Scoreboard targets (src/data/score.py)
1 hours and frames (frames = agent steps; hours = steps/15/3600); 2 action histogram, flag each of 9 actions >=5%;
3 share of frames per stage; 4 events per hour: overtakes, crashes, braking, swerving; 5 split check; 6 action-sensitivity
(fixed small next-frame model, PSNR true vs shuffled actions, drop in dB). Event detector definitions and their
validation are in section 6 (filled in by the pipeline coder after validation).

## 6. Event detectors and validation
Code: `src/data/events.py` (`detect_events(ep)` -> `{overtakes, passed, crashes, braking, swerving}`, each `{count, idx, source}`; idx = step whose
action starts/causes the event). Revision 2 (D3): when the episode carries `ram_speed` / `ram_player_x` the crash, brake and swerve events use
them (`source: "ram"`, exact definitions in 6.0); otherwise the pixel / action detectors below (`source: "pixels"` / `"actions"`).
`detect_events_pixels` forces the RAM-free path. The scoreboard prints which source was used per event.

### 6.0 RAM detectors (used when present)
RAM addresses (found by diffing RAM against actions, rewards and the native sprite): byte 22 = speed (rises 2 per step under FIRE, falls under
DOWN, 6 = crawl, ~55-65 max); byte 46 = player lateral offset, a signed int8 that decreases as the car moves right (screen x ~ 85 - 0.5 x int8,
corr -0.8 with the native sprite x over 4 episodes). `ram_player_x` stores byte 46 as uint8; events cast it to int8 and use x = -int8.
| event | RAM definition |
|---|---|
| crash | `speed[t+1] - speed[t] <= -15` (every such fall lands on speed 6) |
| braking | speed falls (non-crash, speed > 6) for >= 3 steps, 1-step gaps closed; event = first step |
| swerving | `x` moves >= 4 units (about 2 native px) net in one direction over 4 steps (jumps > 12 units ignored); one event per run |
Crash/brake RAM detectors equal the ground truth used below by construction (precision = recall = 1.0 in the table 6.2b); the swerve RAM
detector is checked against the native-frame sprite x (independent of RAM).

### 6.1 Definitions
| event | definition |
|---|---|
| overtake | `reward > 0` (Enduro: +1 per car passed; confirmed on 8 real episodes: rewards take only the values -1, 0, +1) |
| passed (info) | `reward < 0`: a car passed the player (not counted in the scoreboard) |
| braking | a run of >= 3 consecutive steps (0.2 s) with action in {4 DOWN, 5 DOWNRIGHT, 6 DOWNLEFT}; one event per run |
| swerving | a run of >= 3 consecutive steps of the same steering direction (right = {2,5,7}, left = {3,6,8}); one event per run |
| crash | the player car sprite falls from fast to crawling: pixel cue below, no brake action in the 4 steps before, min 6 steps between events |

Crash cue: in Enduro the player sprite sits lower on screen the slower the car goes. In the stored 64x64 frame the bottom row of the sprite
(`player_bottom_row`: rows 40..48, pixels differing from the ground colour at x=5, horizontal run >= 3 px) is row <= 45 at speed above about
35, row 46 at speed 10 to 25, row 47 at the crawl speed 6. A crash is a jump from row <= 45 to row 47 within 2 frames that stays at 47 for
>= 3 frames. Crashes from speed below about 25 are not detected (sprite row cannot separate them from ordinary slowing).

### 6.2 Validation (8 real episodes, 26 624 steps, ALE v5 settings of section 1, 3328 steps each = a full Enduro race)
Episodes: random x2, random_persist4 x2, enduro_scripted x2, enduro_scripted_wander (0.02) x2. Ground truth only from the emulator, collected by
`project/scratch/p1-004/gen_episodes.py` and compared by `project/scratch/p1-004/validate.py` (results: `validation.json`, crash frame
strips in `project/scratch/p1-004/strips/`). Matching: one-to-one, +-3 steps.
| detector | ground truth | GT count | detected | true pos. | precision | recall |
|---|---|---|---|---|---|---|
| overtakes | ALE reward > 0 (it is the emulator's own count of cars passed) | 349 | 349 | 349 | 1.00 | 1.00 (trivial) |
| crashes | RAM byte 22 (speed; rises with FIRE, falls with DOWN) drops >= 15 in one step; every such drop lands on speed 6 | 119 | 70 | 66 | 0.94 | 0.55 |
| braking | RAM speed byte falls over >= 3 steps (non-crash, speed > 6, 1-step gaps closed) | 121 | 428 | 73 | 0.17 | 0.60 |
| swerving | native-frame player sprite x moves >= 2 px net in one direction over 4 steps (occluding-car glitches > 6 px/step ignored) | 2781 | 1196 | 995 | 0.83 | 0.36 |

Per policy (GT / detected / TP): crashes: scripted 58/34/32, scripted_wander 60/34/33, random 0/0/0, random_persist4 1/2/1. Braking:
random 51/173/6, random_persist4 70/255/67, scripted never brakes. Swerving: scripted 562/164/136, scripted_wander 604/218/186, random 824/326/259,
random_persist4 791/488/414.

### 6.2b Revision 2: RAM detectors and RAM-free fallback on the same 8 episodes (format v2 files with `ram_*`)
| detector | source | GT | GT count | detected | TP | precision | recall |
|---|---|---|---|---|---|---|---|
| crashes | ram | speed drop >= 15 | 119 | 119 | 119 | 1.00 | 1.00 (same rule as GT) |
| crashes | pixels (fallback) | same | 119 | 70 | 66 | 0.94 | 0.55 |
| braking | ram | speed falls >= 3 steps | 121 | 121 | 121 | 1.00 | 1.00 (same rule as GT) |
| braking | actions (fallback) | same | 121 | 428 | 73 | 0.17 | 0.60 |
| swerving | ram | native sprite x >= 2 px net / 4 steps (independent of RAM) | 2781 | 1328 | 1225 | 0.92 | 0.44 |
| swerving | actions (fallback) | same | 2781 | 1196 | 995 | 0.83 | 0.36 |
The RAM swerve detector is better than the key-held fallback on both precision and recall. Files: `project/scratch/p1-004/validation.json`.

### 6.4 Stage label (palette) vs RAM (D2)
RAM byte 2 is the position in the day cycle: it changes only at the segment boundaries (steps 767, 1279, 1535, 1791, 2303, 2815 of
the 3328-step race). Value to stage: 192 day, 14 snow, 208 day (then dusk), 224 dusk, 0 night, 2 fog (the night value 0 occurs twice).
Palette stage code (`format.stage_code`, from the native sky/ground pixels) agrees with this RAM rule on **26 080 / 26 632 frames = 97.9 %**
(8 real episodes, every episode 97.93 %; `project/scratch/p1-004/stage_vs_ram.json`, rule in `stage_ram.py`). All disagreement is one
window: the palette turns to dusk at step 1472 while RAM byte 2 only flips to 224 at step 1536 (64 frames per episode; it is a late
RAM flag, not a palette error, because the sky is visibly dusk), plus one frame at each other boundary (RAM flips one step after the
palette). Caveat: Enduro is deterministic and every episode ends at 3328 steps, so all 8 episodes walk through the same cycle; the check
covers one cycle only (a longer race / second day was not available). The palette label is accepted as correct.

### 6.3 Honest caveats
- Crash is the weakest detector: precision is high (0.94) but recall is 0.55, so crashes/h is a lower bound. Missed crashes are ones from
  speed below about 25; raising the start row to 46 recovered 6 more crashes but dropped precision to 0.37 (tested, rejected). Crashes
  were spot-checked on frame strips (a car overlapping the player sprite, then the crawl); a fast car loses speed in other ways too (RAM speed drops of 8 to 14, about
  every 15 to 25 steps for the scripted policy, with the sprite moving by one row): these are NOT counted as crashes.
- Braking recall is fine but precision is low on purpose-agnostic policies: most brake runs happen while the car already crawls at speed 6,
  where nothing can slow it. Restricted to brakes issued at speed > 6 (needs RAM, so validation only) precision is 73/249 = 0.29 over the 8
  episodes (0 of 4 scripted episodes brake); for random_persist4 it is 67/168. Treat brake/h as "brake keypress runs", not as "decelerations".
- Swerving is an action-level event (key held). GT counts every 4-step window with real lateral motion, so a short steer produces
  GT events the >= 3-step rule does not count: recall 0.36 is a result of that definition, precision (0.83) says that a detected swerve really
  moves the car. At crawl speed steering moves the car only about 0.5 px per step.
- Enduro is deterministic: `env.reset(seed=...)` does not change the game. enduro_scripted episodes with different seeds were
  identical (same reward 96, same crash steps), and every episode ends at exactly 3328 steps (stage frame counts are identical in all episodes: 961 day, 512 snow, 320 dusk, 1024 night, 512 fog). Diversity comes only from the policy. Episode count for 20 h: about 1300 episodes of 3328 steps.
- Native player x used for swerve GT can be disturbed by cars overlapping the sprite rows; those jumps are filtered, so the swerve GT is
  approximate. No hand-checked frames were needed for the others; crash strips are saved for eyeballing.


## 7. Decisions and rules added 2026-12-20
- Enduro is deterministic: `reset(seed)` changes nothing. Variety comes only from the policy, so policies MUST vary by their seed. The recorder logs the policy seed and warns on duplicate episodes (`format.content_hash`); the split and the scorer dedupe by that hash.
- Split (D6): dedupe by content hash, stratify by policy, frozen test list in `data/splits/<name>.json` (relative paths, no absolute root), at least 30 test episodes when the data has that many (smaller datasets: warning and ~10%, at least 1 per policy).
- Loader (D5): `context` (default 4), `max_context` (e.g. 16), `random_context=True` draws a length in 1..max_context per sample, left-padded to max_context, returns a mask tensor; `action_history=k` returns the last k actions.
- Action sensitivity (D4): tiny CNN, 3 seeds mean +- std, test split stratified by policy. PASS = full-recipe 3-seed mean drop >= 0.5 dB, absolute (ratio rule dropped by the user, 2026-12-20; baseline kept for reference only). Numbers are calibrated in section 8.
- FUTURE work only (not built): a small learned event detector trained on RAM-labelled frames, for RAM-less recordings (keyboard play).

## 8. Calibration of the sensitivity score
Recipe (`src/data/sensitivity.py`, fixed): ~94k-param conv net with the action as one-hot planes plus per-layer FiLM; 4 past frames in,
residual out; batch 64, Adam 2e-3; PSNR on [0,1]; 3 seeds, mean +- std; evaluation on <= 1024 fixed windows of policy-stratified held-out
episodes; true action vs a permutation of the test actions. Quick = 600 steps (<= 6 train / 3 test episodes, about 2 min on MPS), full = 3000
steps (<= 16 / 6 episodes, about 10 min on MPS). Rule (D4, final): PASS = full-recipe 3-seed mean drop >= 0.5 dB (`score.PASS_DROP_DB`); the reference baseline lives in
`src/data/baseline.json` and is read by `score.py`.

| dataset | policies (episodes) | FIRE % | recipe | PSNR true | PSNR shuffled | drop dB |
|---|---|---|---|---|---|---|
| (a) trial-style baseline | fire85 (8) + scripted_eps05 (8) | 83.2 | quick | 36.36 +- 0.28 | 36.34 +- 0.26 | **0.021 +- 0.016** |
| (a) trial-style baseline | same | 83.2 | full | 38.88 +- 0.42 | 38.70 +- 0.41 | **0.189 +- 0.015** |
| (b) action-rich | wander15 (6) + mix03 (6) + mix06 (6) | 52.7 | quick | 36.74 +- 0.04 | 36.62 +- 0.09 | 0.121 +- 0.050 |
| (b) action-rich | same | 52.7 | full | 38.80 +- 0.42 | 38.23 +- 0.42 | **0.566 +- 0.046** |
(a) fire85 = FIRE 85% of steps held 5-30 steps, the rest uniform over the other 8 actions held 1-3; scripted_eps05 = EnduroScripted with 5% uniform
random actions. (b) wander15 = EnduroScripted(wander=0.15); mix03/mix06 = EnduroScripted that hands control to random_persist4 for geometric
holds (about 30% / 60% of steps under random control, brake and swerve rich). Generator: `project/scratch/p1-004/gen_v2.py`, runner
`calibrate.py`, raw numbers `calib_quick.json` / `calib_full.json` (an earlier recipe without FiLM gave 0.00 dB on set (b) at 600 steps and
could not separate the sets; FiLM fixed that, results in `calib_quick_v0_noFiLM.json`).

Findings.
- Thresholds: full recipe PASS needs drop >= **0.50 dB** absolute (ratio rule 3x, then 2.5x, dropped on 2026-12-20); the trial-style baseline (0.189 full / 0.021 quick) is printed for reference. Quick-recipe rows use the same constant but are smoke checks.
- The recipe separates the two sets (full: 0.19 vs 0.57 dB). Set (b) passes the absolute 0.5 dB rule with 0.066 dB margin (it had just missed the dropped 3x ratio rule: 0.566 vs 0.567).
- Quick is a smoke indicator only: even the action-rich set only reaches 0.12 dB at 600 steps, so it can never reach the 0.5 dB floor. Use
  the full recipe for PASS/FAIL.
- The score is dominated by what the policies do: a pure-random test episode (speed ~6, almost no motion) gives a drop of 0.00 to 0.1 dB, which
  is why the test split is stratified by policy.
