# Neural World Model

A game that exists only inside a neural network: an action-conditioned diffusion world model
(in the style of GameNGen and DIAMOND) of an Atari game that has no world model yet. Every frame
is generated from the previous frames and the player's keypress, at interactive speed, and the
goal is to stay coherent for a full minute of play while keeping the model as small as possible.

- [DECISIONS.md](DECISIONS.md): what we have decided and why
- [research/](research/): everything we have found so far (game choice, policies, speed benchmarks, dataset, the coherence ruler and its results)
- [src/](src/) and [tests/](tests/): the code (data tools and policies, speed benchmarks, the M2 baseline model, the M3 evaluation harness in src/eval/)

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
`.venv/bin/pytest` (tests that need data/ or runs/ skip when those are missing).

Game: Atari Enduro (see research/game-choice.md). Done: M1 (the dataset) and M3 (the coherence ruler,
research/m3-results.md). The first M2 baseline models are in src/model/yuvraj/.

## Shared M1 tools
All data is recorded with `src/data/record.py` and scored with `src/data/score.py`, so the three tracks can be combined.
Format and rules: research/dataset.md (ALE/Enduro-v5, frameskip 4, no sticky actions, 64x64 RGB uint8, one .npz per episode).
Run everything from the repo root with the venv: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (plus `ale-py gymnasium pillow`).

```bash
# 1. record: built-in policies (random, random_persist4, enduro_scripted) or any "module:Class" / "module:factory"
.venv/bin/python -m src.data.record --policy random_persist4 --episodes 5 --seed 0 --max-steps 3400 --out data/<track>
.venv/bin/python -m src.data.record --policy my_pkg.my_policy:MyPolicy --episodes 20 --seed 100 --out data/<track>
.venv/bin/python -m src.data.record --play --out data/<track>          # human play with the keyboard (arrows + space)
#   a policy is any object with reset(seed) / act(obs, info) -> int in 0..8 (obs = native 210x160x3), or a plain function f(obs, info)
#   Enduro is deterministic: reset(seed) changes nothing, so your policy MUST vary with its seed (duplicates are warned about and dropped by score/split)

# 2. score a folder (targets 1-6 plus a markdown table row for research/m1-scoreboard.md)
.venv/bin/python -m src.data.score data/<track> --quick --name <track>-batch1     # ~2-3 min; drop --quick for the full 3000-step recipe (~10 min)
#   PASS for target 5 uses the FULL recipe; --quick is a smoke check only

# 3. load for training
.venv/bin/python - <<'PY'
from src.data.loader import find_episodes, split_episodes, EnduroWindows
train, test = split_episodes(find_episodes("data/<track>"))[:2]
ds = EnduroWindows(train, context=4)        # item: past (4,3,64,64), action, next (3,64,64), stage; random_context=True, max_context=16, action_history=k also available
PY

# tests
.venv/bin/python -m pytest tests/data -q
```
Add your scoreboard row to research/m1-scoreboard.md in your PR. Do not commit data (data/ is git-ignored).


## Scoring a model (M3)
The coherence ruler: 30 fixed 60 s starts from the frozen m1-v1 test episodes, recorded keys replayed, every generated frame
checked against the true game. Definitions and thresholds: research/metrics.md; results so far: research/m3-results.md.
Code: `src/eval/` (`python -m src.eval.score`). Runs on a Mac (MPS) or CPU; no GPU needed.

**1. One-time setup** (from the repo root, venv as above; the Kaggle CLI needs your token in `~/.kaggle/`):
```bash
.venv/bin/pip install -r requirements.txt kaggle
# test episodes: the m1-v1 dataset (private; ask Adnan for access). Unzip OUTSIDE the repo (the zip has its own README.md).
.venv/bin/kaggle datasets download mdadnankhalid/enduro-m1-v1 -p ~/enduro-m1 --unzip
# ruler artifacts (5 state readers + calibration + key detective, 17 MB; private, ask Adnan). Unzips to runs/m3/...
.venv/bin/kaggle datasets download mdadnankhalid/enduro-m3-ruler -p runs --unzip
export NWM_DATA_ROOT=~/enduro-m1/data NWM_RUNS_ROOT=$PWD/runs
.venv/bin/python -m src.eval.score check     # prints OK / MISSING per item; "ALL OK" when ready
```
The first run downloads torchvision's AlexNet weights for LPIPS once (needs internet).

**2. Score a model.** Your model must implement the interface in `src/eval/world_model.py`: `WorldModel.load(ckpt)`,
`.context_len`, `.step(past_frames uint8 (k,64,64,3), action 0-8, n_denoise_steps) -> uint8 (64,64,3)`, `.reset(seed)` (deterministic).
```bash
# your own model class (module path : class name : checkpoint)
.venv/bin/python -m src.eval.score run --model wm:my_pkg.my_model:WorldModel:path/to/ckpt.pt --name mymodel --n-denoise 3 \
    --exclude-trained path/to/your_train_list.json        # a JSON list of training episode paths, or a split file with a "train" list
# Yuvraj's M2 baselines (weights: Kaggle dataset bhattyuvraj22/enduro-m2-yuvraj-models)
.venv/bin/kaggle datasets download bhattyuvraj22/enduro-m2-yuvraj-models -p runs/m3/models/yuvraj_m2 --unzip
.venv/bin/python -m src.eval.score run --model yuvraj_m2:runs/m3/models/yuvraj_m2/A_hybrid_ema.pt --name A \
    --starts src/eval/starts/m3_starts_yuvraj_m2.json
# quick look first: only the 60 s rollouts (no control score), or every 6th start
.venv/bin/python -m src.eval.score run --model wm:my_pkg.my_model:WorldModel:ckpt.pt --name quick --stages harness
```
- `--exclude-trained` drops starts whose episode the model was trained on and reports how many were used. Never train on
  the m1-v1 frozen test episodes (`data/splits/m1_final.json`, split "test").
- Every stage is resumable: re-run the same command and finished stages are skipped. `--start-stride K` is for quick checks
  only; never quote a strided control result.
- **Runtime on a MacBook Air M4** (a 10M-parameter model, 3 denoising steps, ~25 ms per step): `harness` (the 60 s rollouts)
  about 11 min for 29 starts; the full control score adds about 1.1 h. The real game (no network) takes 2 min for the harness.

**3. Read the result:** `runs/m3/score/<name>/report.md` (human) and `summary.json` (machine):
| field in summary.json | meaning |
|---|---|
| `time_to_break["15"].median_censored` | HEADLINE: median frame (15 frames = 1 s) at which a rollout first has 15 wrong frames in a row; 900 = never broke in 60 s |
| `time_to_break["15"].survive_share` | share of starts that stayed coherent for the full 60 s |
| `time_to_break["15"].per_stage.<day/snow/dusk/night/fog>` | the same per stage of the start; `"1"`, `"8"`, `"30"` = other N (sensitivity) |
| `wrong_share`, `unknown_share` | share of all frames judged wrong / undecidable |
| `picture["0"/"15"/"30"/"60"].lpips/psnr` | picture quality vs the true frame at 0/15/30/60 s (reported, not part of "broken") |
| `control.control_pass` and `control.parts` | does the model obey the keys (what-if, physics slopes, stays on road, reaches edges, crash lock, night/fog) |
| `headline.detective_ratio.overall`, `headline.obeys_speed_err.overall` | key-detective ratio (1 = keys as readable as in the real game) and speed-error obeys index (0.5 = ignores keys, 1 = follows); also per time window 0-1 / 14-15 / 29-30 / 59-60 s |
Yardsticks: the real game scores 900 frames / 100 % survive / control pass; Yuvraj's M2 baselines A and B score 14 and 11 frames,
0 % survive, control fail (research/m3-results.md).
