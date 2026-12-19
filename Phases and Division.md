# Phases and Division

Team: **Adnan**, **Yuvraj**, **Tejas**. Game: **Enduro** (final).

## The project in one line
Train a small diffusion network that *is* Enduro: it imagines every frame from the last few
frames and the keypress, runs at 15 FPS or more, and stays coherent for 60 s (about 900 frames).
Research question: **how small can it be?**

## Overall phases
| Phase | What | Status |
|---|---|---|
| **M0** Choose & check | Game (Enduro), novelty check, hardware (Kaggle T4 + Mac), speed check | ✅ done |
| **M1** Dataset | Varied, action-rich Enduro gameplay + loader + test split | ▶ **now** (below) |
| **M2** Baseline model | Train a DIAMOND-style diffusion model on M1 data long enough (50k+ steps) that it plays for a few seconds and clearly responds to the keys. | next |
| **M3** Define "coherent" | Fix the metrics (time until the game state breaks, PSNR over time, action sensitivity) and build the 60 s test harness. Yardstick: DIAMOND keeps state ~4.7 s. | later |
| **M4** Size sweep | Train several model sizes × denoising steps, measure each with M3, and plot the smallest model that lasts 60 s at 15 FPS. This is the research result. | later |
| **M5** Playable demo | Keyboard player running the best small model in real time (T4 for the video, Mac as a bonus). | later |
| **M6** Video & write-up | Record the demo video and write up the findings. | later |

---

## M1: the dataset (current phase)

### Why it matters
The model can only imagine what it has seen. Our first trial models (5k steps, 40k frames of
mostly "accelerate") **ignored the keys** and fell apart within ~10 s. M1 fixes the data side:
every action, in every situation, at every time of day.

### Shared rules (everyone uses these, so all data can be combined)
- `ALE/Enduro-v5`, frameskip 4, 2-frame max-pool, **sticky actions off** (`repeat_action_probability=0`)
- 64x64 RGB stored, one compressed file per episode: frames, actions, stage label
  (day / snow / dusk / night / fog), episode id, policy name
- Record **only** through the shared recorder `src/data/record.py`, and score **only** with
  `src/data/score.py` (both provided at the start of M1, see "Shared tools")

### The set goal: M1 is done when ALL are true
| # | Target | Measured by `score.py` as |
|---|---|---|
| 1 | ≥ **20 hours** of play (~1.1M frames) | frame count |
| 2 | Each of the **9 actions ≥ 5 %** of steps | action histogram |
| 3 | **Every stage** (day, snow, dusk, night, fog) well covered | share of frames per stage |
| 4 | Real events: **overtakes, crashes, braking, swerving** | events per hour |
| 5 | **Keys matter:** a fixed small test model trained on the data loses clearly more accuracy when actions are shuffled than the trial baseline (31.7 → 31.4 dB) | action-sensitivity score |
| 6 | **Held-out test set** of whole episodes covering every stage | split check |

Target 5 is the most important one: it checks that the data actually teaches what the keys do.

### Shared tools (first, in parallel with everyone's start)
Built by Adnan's agent team: `record.py` (recorder), `score.py` (scoreboard: targets 1-6),
the dataset spec `research/dataset.md`, and the loader. Until they land, start building your
policy; record with them once merged.

---

### Division of work: same goal, different approaches, in parallel

#### Adnan and Yuvraj: RL agent / Scripted expert
##### RL Agent
Train an agent that actually drives well, then record it at several skill levels.
- **Method:** PPO (e.g. Stable-Baselines3 or CleanRL) on `ALE/Enduro-v5` with standard Atari
  wrappers (grayscale 84x84 frame stack for the *agent's* input only; recording stays at our
  shared 64x64 RGB). Train on Kaggle T4.
- Save checkpoints at different skill levels (early, mid, strong) and record from each: the
  early ones crash and swerve, the strong ones overtake and reach day 2.
- Add action noise when recording (e.g. ε-random 10-20 %, held for a few steps) so all 9
  actions appear, not only the agent's favourite.
- Goal: the only track likely to reach **day 2** and dense traffic.

##### Scripted expert
A hand-written driver built from game rules, with randomised style.
- **Method:** start from our existing `src/p1/policies/enduro.py`. Read car positions from
  pixels (or ALE RAM), keep a lane, overtake when there's a gap, brake when a car is close,
  slow down in fog and at night.
- Randomise parameters per episode (aggressiveness, braking distance, lane preference) so
  episodes differ.
- Deliberately include imperfect moves: late brakes, near misses, occasional crashes.
- Goal: long, purposeful episodes that pass many cars and cover all stages with realistic
  driving.
  
##### We can choose the best of 2 or merge methods

#### Tejas: Noisy explorer
Maximum variety of actions and situations.
- **Method:** random actions **held for random durations** (e.g. 1-30 steps), with a balanced
  action distribution plus a bias toward accelerate so the car still moves.
- Mix modes per episode: pure held-random, "drunk driver" (mostly accelerate + random swerves),
  and ε-mixing with a simple scripted policy.
- Track the action histogram while recording and re-weight under-used actions.
- Goal: the best **action coverage** (targets 2, 4, 5): every key in every situation.

#### Optional for everyone: Human play
Play Enduro yourself with the keyboard (`gymnasium.utils.play` with a key map, saving through
`record.py`). Natural driving with real intent; useful extra data and good practice for the
demo. Not required for M1.

### Mix designer (after the tracks)
Once the three tracks have data, one person (decided then) builds the **final dataset as a
blend**: chooses how much of each track to include to hit targets 1-6, makes the train/test
split, uploads it to Kaggle as a dataset, and writes the final scoreboard. This closes M1.

### How we work in rounds
1. Record a batch with your approach and run `score.py` on it.
2. Add your row to the shared scoreboard `research/m1-scoreboard.md` (via your PR).
3. Compare weekly: what raised the action-sensitivity score? Copy good ideas across tracks.

---

## Working in the GitHub repo
Repo: https://github.com/thezanyshowpian/neural-world-model (you're added as collaborators).

**One-time setup**
```bash
git clone https://github.com/thezanyshowpian/neural-world-model
cd neural-world-model
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests
```

**Rules**
- **Never push to `main`.** Every change goes through a **pull request**.
- One branch per piece of work, named `<name>/m1-<what>`, e.g. `adnan/m1-rl-agent`,
  `yuvraj/m1-scripted-expert`, `tejas/m1-noisy-explorer`.
- Your code lives in your own folder so nobody collides:
  - Adnan: `src/data/policies/rl/adnan` or `src/data/policies/scripted/adnan`
  - Yuvraj: `src/data/policies/scripted/yuvraj` or `src/data/policies/rl/yuvraj`
  - Tejas: `src/data/policies/explorer/`
  - Tests in `tests/data/<your-track>/`
- **Don't commit data** (frames, episodes, checkpoints): they're git-ignored. Share datasets
  through Kaggle datasets and link them in your PR and the scoreboard.
- Shared files (`record.py`, `score.py`, specs) change only through a PR that says so in its
  title, reviewed by the other two.

**Daily flow**
```bash
git checkout main && git pull
git checkout -b yuvraj/m1-scripted-expert      # first time only
# ...work, commit often...
git push -u origin yuvraj/m1-scripted-expert
gh pr create --base main --fill                # or open the PR on GitHub
```

**Every pull request includes**
- What it adds (track, method, settings)
- How to run it, and that `pytest` passes
- Your `score.py` output for the data it produced (targets 1-6)
- A link to the Kaggle dataset if you recorded data
- At least **one review** from a teammate before merging; the author merges after approval
