# Neural World Model

A game that exists only inside a neural network: an action-conditioned diffusion world model
(in the style of GameNGen and DIAMOND) of an Atari game that has no world model yet. Every frame
is generated from the previous frames and the player's keypress, at interactive speed, and the
goal is to stay coherent for a full minute of play while keeping the model as small as possible.

- [DECISIONS.md](DECISIONS.md): what we have decided and why
- [research/](research/): everything we have found so far (game choice, policies, speed benchmarks)
- [src/](src/) and [tests/](tests/): the code (gameplay policies, speed benchmarks; model to come)

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
`.venv/bin/python -m pytest tests`.

Game: Atari Enduro (see research/game-choice.md). Current phase: M1, the dataset.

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
