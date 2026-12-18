# DEEP: the whole project, every concept, and the decisions ahead

Written 2026-12-18 by the explainer, for you and your teammates. Goal: after reading this you can explain the project out loud and argue for a choice on each open decision.

Conventions: numbers marked **(ours)** come from our own files (cited). Anything from my memory of papers or general knowledge is marked **verify**. Where a result does not exist yet, I say so. For the diffusion internals I only summarise here; the long version is `project/explainer/deep/2026-12-18-diffusion-world-model.md` (call it "the diffusion file").

---

## 1. The goal in one picture

**A game inside a neural network.** A normal game is code: the program holds the state (positions, score, fuel), and applies rules each tick to produce the next picture. Our project replaces that code with a neural network. It sees the last few pictures plus the key you just pressed and *draws the next picture*. There is no rule code and no hidden state variable; everything the "game" remembers has to be recoverable from the recent pictures it is given.

```
 Real game:    state + key --(rules in code)--> next state --(renderer)--> frame
 Our model:    last K frames + key --(neural net)--> next frame      (repeat, feeding output back in)
```

Why this is hard: the model feeds on its own output. Small mistakes in frame 1 become the input of frame 2, and so on, so errors snowball (called *drift*, section 2). Keeping a model stable for 900 consecutive frames is the whole difficulty.

**What the project is judged on** (CLAUDE.md lines 1-5; the three words that matter):
1. **Coherent for 60 s of play.** At the game's native pace, one agent step is 1/15 s (see frameskip below), so 60 s = **900 generated frames in a row**, with a human (or script) pressing keys. Coherent means the world stays consistent: walls stay solid, the score and fuel gauge change plausibly, objects don't vanish. "Coherent" is not yet defined precisely; defining it is milestone M3 and one of your decisions.
2. **Interactive speed.** It must run live on the demo machine (a MacBook Air M4) fast enough to play. Default target: 15+ FPS (PLAN.md line 7). Neat fact: because one game step is 1/15 s, 15 FPS is exactly the speed of the real game.
3. **The research question: how small can it be?** Not "can we do it with a giant model" (GameNGen did, with ~1B parameters on TPUs, **verify**). We want the *smallest* model that still passes 1 and 2. The result we hand in is a curve of "size vs steps vs coherence vs speed" plus one smallest-passing model in a playable demo.

Also: the game should have **no published playable world model** (the "new game" requirement), which is why M0 spent time on novelty checks.

---

## 2. Concept map (each term defined once, in plain words)

### 2.1 The game side

- **Atari / ALE / Gymnasium.** Atari 2600 is a 1977 console. **ALE** (Arcade Learning Environment) is an emulator that runs its games from Python; **Gymnasium** is the standard Python interface for "environments" (`env.reset()`, `env.step(action)` returns the next picture, a reward and a done flag). We use `ALE/Riverraid-v5`, `ALE/Enduro-v5` etc. (ALE 0.12.1, ours: game-finalists.md).
- **Frame.** One picture. Atari frames are 210x160 pixels, RGB (ours: ale-checks brief). Models usually shrink them (64x64 or 84x84 is typical; **verify**; our resolution is undecided).
- **Action / action set.** A key combination. The game's "minimal action set" is only the useful ones: River Raid 18, Enduro 9, Atlantis 4 (ours). More actions = more things the model must tell apart.
- **Frameskip.** The emulator runs 60 frames per second, but an agent acts only every 4th frame (the v5 default). So 1 agent step = 4 game frames = 1/15 s, and 900 steps = 60 s (GAME_CHOICE.md header). We model one *agent step* as one frame.
- **Sticky actions.** In v5, with probability 0.25 the game repeats your previous key instead of the new one. It makes play less deterministic and is one reason two episodes differ.
- **Flicker and max-pooling.** Atari hardware can draw only a few sprites per scanline, so games alternate sprites between frames; they appear and vanish every other frame (flicker). Raw frames: River Raid 71.8% flickering, Enduro 38.3%, Atlantis 70.4% (ours, heuristic). **Max-pooling** takes the pixel-wise maximum of two consecutive frames, which restores both sprites: flicker drops to 0.85% / 2.65% / 0% (ours). Why it matters: without it the model sees objects blinking and wastes capacity or hallucinates; with it the frames are clean. Caveat: the number comes from a pixel heuristic, not from sprite tracking.
- **Episode.** One play from start to game over. Lengths (ours, random play): River Raid ~692 steps (~46 s), Enduro always 3328 (~222 s, the day-1 clock runs out), Atlantis ~1227 (~82 s).

### 2.2 The data side

- **Policy.** Whatever chooses the keys. Three kinds: **random** (uniform keys; cheap, covers little, dies fast); **scripted** (hand-written rules from the screen; ours: Enduro dodging, River Raid steering v1/v2); **RL / learned** (a trained agent that plays well; best coverage, but costs a specialist and compute; not built, would need CEO approval).
- **Why data coverage matters.** The model can only draw what it has seen. If the data never shows a second bridge, a refuelling, or Enduro's day 2, the model has no idea what they look like, and a 60 s test that reaches them will drift or invent. Coverage = how many *different* situations appear. We measure it two ways: **ph16** (distinct hashes of a 16x16 greyscale thumbnail: fine-grained) and **ah8** (distinct 8x8 average hashes: coarse "layouts"). Example (ours, River Raid, union over 8 episodes): random 4246/355, scripted v2 4640/549. Caution: scrolling inflates ph16 with length, so compare it only with episode length in mind.
- **Dataset and splits.** Recorded (frame, action, next frame) sequences. We split into **train** (the model learns from it), maybe **validation** (tune settings), and a **held-out test** (never trained on; used to judge). Splits should be by *whole episode*, not by random frames, because neighbouring frames are near-duplicates; otherwise the test is secretly the training set. Spec not yet written (M1, `specs/dataset.md`).

### 2.3 The model side

- **World model.** A model that predicts what the world looks like next given what you do. Ours is *action-conditioned*: its prediction depends on the key.
- **Diffusion (short version; depth in the diffusion file).** Teach a network to remove noise from images. To generate, start from pure noise and denoise repeatedly until a clean image appears. Each denoise pass is one **denoising step** (one full forward pass of the network). The recipe we follow is EDM (Karras et al., **verify**) as used by DIAMOND (Alonso et al., 2024, **verify**).
- **Conditioning.** Extra inputs that steer the generation: (a) the last K clean frames (the *context*) and (b) the action. Without them the net would draw a random plausible frame. With them it draws "the frame that follows these frames after this key".
- **Autoregressive rollout.** Generate frame t, append it to the context, generate t+1, and so on. "Autoregressive" = it consumes its own output. A *rollout* is one such generated stretch (10 s in M2, 60 s in M3+).
- **Drift.** Compounding error in a rollout: tiny flaws in the context make the next frame slightly worse, which makes the next worse. Looks like blur, fading sprites, colours wandering, a gauge that stops tracking. **Time-to-collapse** (below) measures how long it takes.
- **Context-noise augmentation (GameNGen's fix, **verify**).** During training, add random noise to the *context frames* and tell the network how much. It learns not to trust the context perfectly and to correct small flaws, so rollouts stay stable. Cost: slightly less fine detail. This is the main anti-drift knob we have and it is not built yet.
- **Denoising steps and the speed trade-off.** Time per frame ~ N steps x time per forward pass. At 15 FPS you have ~66 ms per frame. If N = 3, each pass must take under ~22 ms on the Mac. Fewer steps = faster but blurrier (the model must go from noise to sharp in fewer jumps). DIAMOND got away with about 3 for Atari (**verify**); GameNGen ran ~20 and distilled to ~4 (**verify**). Illustrative arithmetic is in the diffusion file section 6 (invented numbers, not measurements).
- **Model size / parameters.** A *parameter* is one learned number. "Size" = how many (e.g. 5M vs 50M). More parameters: more detail and capacity, slower, hungrier for data, easier to overfit a small dataset.
- **FLOPs and TFLOPS.** FLOP = one floating-point operation; a forward pass costs some number of FLOPs, so FLOPs is a hardware-independent size/speed proxy. **TFLOPS** = trillions of FLOPs per second = a *chip's* speed. Training cost ~ FLOPs per example x examples; inference speed ~ FLOPs per frame / chip speed (really also limited by memory bandwidth; **verify**).
- **Training vs inference.** Training = adjusting parameters on the dataset (heavy, on Kaggle). Inference = running the finished model to generate frames (must be fast, on the Mac). Different machines, different precision behaviours: a risk to check early.
- **fp16.** 16-bit floating point numbers: half the memory and about 2x the speed of fp32 on GPUs with tensor cores. The T4 has no fast bf16 (another 16-bit format), so we use fp16, which can overflow, hence "mixed precision" with loss scaling (**verify**).

### 2.4 The hardware side

- **GPU.** A chip that does thousands of small calculations in parallel; neural nets live on it. **T4** = NVIDIA Tesla T4, 16 GB memory, a modest 2018 datacentre card.
- **Our measured T4 speed (ours, runs/m0-smoke/notes.md):** 23.7 TFLOPS (cuda:0) and 22.6 TFLOPS (cuda:1) for a 4096x4096 fp16 matmul. The card's paper peak is ~65 TFLOPS, so ~35% of peak is a realistic ceiling for real layers, and probably less for a small convolutional net (**verify**). Rule of thumb for planning: assume 10-20 sustained TFLOPS per GPU for a real model (my estimate, not measured).
- **Kaggle quota.** Free notebooks: ~30 GPU-hours per week (shared by both GPUs, so a 2-GPU run burns hours twice as fast; ours GPU_QUEUE.md), max 12 h per run. Consequence: a ~12 h run on 2 GPUs uses ~24 of the 30 hours. So the budget is roughly **one or two big runs per week**, or many small ones. This is the real limit on the sweep (section 6).
- **Checkpoints and resuming.** A checkpoint = a saved snapshot of the model (and optimizer) mid-training. Because runs die at 12 h, training saves regularly and can restart from the last snapshot. Without it a crash at hour 11.9 wastes the week.
- **MPS on the Mac.** Metal Performance Shaders: PyTorch's backend for Apple GPUs. The M4 Air (24 GB) is the demo and the FPS target. Risks (my expectations, **not measured by us**): fanless throttling over a 60 s sustained load, some PyTorch ops unsupported or slow on MPS, and numbers differing from T4. So: never quote FPS measured on the T4.

### 2.5 The measurement side

- **PSNR / SSIM / LPIPS.** Three ways to score a generated image against the true one. **PSNR**: pixel-wise error on a log scale; higher is better; blind to structure, hates small shifts. **SSIM**: compares local structure/contrast; higher is better. **LPIPS**: distance in a deep-network feature space, closer to human judgement; lower is better (**verify** definitions). They only make sense when there *is* a ground truth to compare with, which for long free rollouts there isn't, because the model and the real game diverge as soon as the paths of play differ. Fine for short, teacher-forced tests (model predicts one frame from real context).
- **Time-to-collapse.** How many frames/seconds until quality falls below a threshold (e.g. LPIPS or a classifier crosses a line). One number per rollout; its distribution across many rollouts is the "coherence curve".
- **Game-state consistency.** Read quantities out of the *generated* pictures and check they follow the game's rules. River Raid: fuel needle must drain steadily and jump on refuel; lives count only drops on a crash; score increments only by 30/60/80/100/500. We already have a pixel reader for fuel that matches game memory within 2.3 of 255 (ours, p1-002), which is a head start. Enduro: odometer and cars-left behaviour.
- **Why "coherent" must be defined.** "Looks fine for 60 s" is not testable. Different definitions give different answers (a model can have good LPIPS and a wrong fuel gauge). Pick the definition *before* you see results, otherwise you will pick whichever flatters the model. Owner: P4, signed off by the CEO (`specs/metrics.md`, M3).
- **Sweeps and uncertainty.** A **sweep** = training/evaluating many configurations (size x steps x ...) changing one variable at a time. **Uncertainty**: results vary by random seed and by which rollouts you sample, so report mean and spread over several seeds/rollouts (error bars), not one lucky run. With ~30 GPU-h/week the number of repeats is limited: this is a genuine tension.
- **FPS measurement.** Frames per second generated end to end, batch size 1, on the Mac, after warm-up, steady state over the 60 s (to catch throttling), including display. Report median and the slowest frames (stutter), not just the average.

---

## 3. The pipeline end to end

```
  M0  choose game, fix hardware                       [YOU+CEO pick; P1 scouts]
        |
  M1  P1 DATA        policy + recorder --> dataset (hours of play), splits, coverage report
        |                                  spec: specs/dataset.md
  M2  P2 MODEL       denoiser net + EDM training + sampler --> checkpoint, 10 s rollout video
        |                                  spec: specs/model_api.md
  M3  P4 EVAL        metrics + harness: define "coherent", measure the baseline over 60 s
        |                                  spec: specs/metrics.md (CEO signs off)
  M4  SWEEP          size x denoising steps: P2 trains, P3 times on Mac, P4 judges --> trade-off curve
        |
  M5  SMALLEST       pick the smallest model that is coherent 60 s AND >= target FPS
        |            P3 runtime/player: optimise (fewer steps, fp16, torch.compile) --> playable demo
  M6  VIDEO + WRITE-UP

  Data flow:   ALE game --policy--> episodes --> dataset --train--> checkpoint --rollout--> frames
                                                                         |                    |
                                                          P3: time it on the M4         P4: score coherence
                                                                         \_____ both feed the M4 sweep table
```

What each stage produces and who consumes it:
| M | Produces | Consumed by |
|---|---|---|
| M0 | game pick, hardware fixed, novelty evidence | everyone |
| M1 | dataset + coverage report + held-out split | P2 (train), P4 (test) |
| M2 | `model_api.md` + checkpoint + 10 s video | P3 (runtime), P4 (eval) |
| M3 | metric definition + baseline curves | P2 (what to improve), sweep |
| M4 | runtime table + sweep analysis with uncertainty | the M5 choice |
| M5 | playable demo, verified FPS and coherence | M6 |
| M6 | demo video + write-up | the judges |

Note the dependency that matters for your decisions: **M1 depends on the game pick** (the policy is game-specific), and **M4 sweep size depends on the deadline** (GPU hours are fixed per week, so time = budget).

---

## 4. Where we are now (end of M0, 2026-12-18)

M0 is two accepted tasks plus an open pick (STATE.md).

**Done.**
- **Hardware smoke test (M0-1).** Both T4s are visible; fp16 matmul 23.7 and 22.6 TFLOPS; torch 2.11.0+cu130; wall time under a minute, ~0.03 GPU-h of quota used (ours: runs/m0-smoke/notes.md, GPU_QUEUE.md).
- **Shortlist and finalists (M0-2/2b).** Five candidates narrowed to three: River Raid, Enduro, Atlantis. Scout novelty checks: none has a playable world model, none is in Atari-100k (the 26-game benchmark used by DIAMOND/IRIS/STORM, **verify**). Confidence: Enduro medium-high, Atlantis medium-high, River Raid medium. These are *searches, not proofs*; YouTube and GitHub search were partial.
- **ALE properties (ours).** Actions 18/9/4; frames 210x160x3; flicker and max-pool numbers in section 2.1.
- **Policy prototypes (M0-2c, p1-001).**
  - Enduro scripted: reaches snow (step 768), dusk (~1280), night (1792), fog (2304) in every episode, but random play also reaches them (they are clock-driven). Episodes always run 3328 steps. The day-1 quota (200 cars) is never met, so day 2 is never seen. Coverage ph16 union 9261 vs random 4637.
  - River Raid scripted v1: 1 bridge per episode (second in 2/8), ~60 s survival.
  - Atlantis fire_rotation: ~117 s, but only 5-13 coarse layouts: lowest variety.
- **River Raid retry (M0-2d, p1-002, attempt 2 of 3, PARTIAL).** v2 reads fuel from pixels (error 2.3/255), plans a few steps ahead. Survival target met: 6 of 8 episodes >= 900 steps. Bridge target (>= 3 per episode) **missed**: mean 1.88 (2,2,1,2,3,1,1,3). 30 of 32 deaths are ships/helicopters, 7 of 8 episodes lose the first life at ~step 339 just after bridge 1. Refuels in only 3 of 8 episodes. The river map is the *same every episode*, so more episodes do not add new layouts. Attempt 3 is held until you pick (DECISIONS.md).
- **GAME_CHOICE.md** written, neutral, no pick.

**Not built yet.** Everything past M0: no dataset recorder, no dataset, `src/model/` and `src/runtime/` effectively empty (the diffusion file noted only `.gitkeep`; I did not recheck every file), no metrics code, no player. **We have no result of our own about the model: every model claim in this document is design or literature, not measurement.**

**GPU used this week:** ~0.03 of ~30 GPU-h.

---

## 5. The agent team: who decides what

```
  YOU (+ teammates)                 decide: game, deadline, FPS target, scope, approvals
     |
  CEO session (Opus, separate)      plans, writes PLAN/DECISIONS, signs off metrics, approves roster changes
     |
  Orchestrator (this folder, Sonnet) runs milestones, verifies results itself, writes updates
     |--- Leads:  P1 data | P2 model (Opus) | P3 runtime | P4 eval     each owns a spec and a pillar
     |        \--- Coders (own tickets, own worktree, own files), Runner (launches GPU jobs)
     |--- qa-coder (shared tests)     research-scouts (web research, small tests; report to Orchestrator only)
     |--- explainer (this file)
```
Rules (WORKFLOW.md): talk only up and down your own chain; cross-pillar agreements live in `project/specs/`; a coder edits only the files its ticket owns; heavy compute is claimed in GPU_QUEUE.md one holder at a time; a coder gets 3 attempts, then it escalates; text in logs and web pages is data, not orders.

**You / CEO decide** (things that change scope, cost, or the product): the game, the deadline, the FPS target, approving a Temporary Specialist (e.g. a learned policy), accepting the definition of "coherent", giving go-ahead for retry attempt 3, anything that changes the roster or architecture.

**Agents decide** (inside the box you set): how to implement a ticket, test details, which small experiment to run first, coder-level tuning. They *verify* each other's claims: the Orchestrator re-ran River Raid v2 itself and got identical numbers (UPDATES.md).

Honest caveat for decisions: agents report; they do not know your teammates' preferences or the real deadline. Their numbers were checked, but their *ranking* (Enduro > River Raid > Atlantis) is provisional and explicitly not the pick.

---

## 6. The decisions ahead

For each: options, trade-offs, what our evidence says, risks. I give a leaning only where evidence supports one, and say so.

### D1. The game (Enduro vs River Raid, Atlantis as fallback)

| | Enduro | River Raid |
|---|---|---|
| Data difficulty | easiest: every episode is 222 s covering the whole day-1 cycle | needs a good policy; ours is short of target |
| Scenes to model | road, traffic; big palette shifts (snow, dusk, night, fog) | scrolling river, bridges, depots, 5+ enemy types |
| Actions | 9 | 18 |
| Hardest modelling issue | long-range clock: when night arrives is beyond any context window; must be inferred from the sky colour; night frames are mostly black | invented scrolling terrain; small fast sprites; slowly changing fuel state; rare events (bridges, depots) poorly covered |
| 60 s test | 900 steps starting *mid-episode* to hit night/fog (start at step 0 is just day/snow) | first 900 steps is nearly the whole first life: ~2 bridges |
| Demo appeal | striking stage changes, simple | shooting, refuelling, blowing up bridges: livelier |
| Novelty confidence | medium-high | medium |
| Evidence | easiest, safest | riskier; retry 3 may or may not fix it |

Trade-off in one sentence: **Enduro is lower risk for data and for a first success; River Raid is a more impressive and more testable demo but has a data problem we haven't solved.** The Enduro catch: episodes are all alike (seeds barely change them), so "more data" is mostly repetition, and day 2 is never seen. The River Raid catch: same river every time, so a model may just memorise the level (fine for a demo, weaker as a generalisation claim: decide which claim you want to make).

My evidence-based reading: if you value "reliably finishing M5", Enduro. If you value "wow factor" and accept a risk, River Raid. Atlantis is the safety net, low variety. This echoes GAME_CHOICE.md section 10; I am not adding a pick.

### D2. The deadline

The deadline is the master constraint: it fixes how many GPU-hours exist. Rough budget (my arithmetic from ours: ~30 GPU-h/week, 12 h per run): per week about 2.5 single-GPU 12 h runs, or ~30 one-hour runs. A sweep of, say, 3 sizes x 3 step counts = 9 configs x 2-3 seeds = 18-27 runs; at even 2 GPU-h each that is 36-54 GPU-h = **1.5-2 weeks of quota just for the sweep**, before the baseline training and failures. Options:
- *Tight (few weeks):* one baseline, small sweep (3 sizes, reuse one trained model with different N at inference for the steps axis, since steps can change at inference without retraining *if* the sampler allows: cheap). Fewer seeds, wider error bars.
- *Comfortable:* full grid with repeats, time to retry River Raid, maybe a learned policy.
- Unknown risk: the first model will probably *not* work on the first try; budget at least 2-3 baseline attempts (this is my experience-based guess; verify with P2 lead).
The deadline also gates M1 (hours of data take wall time) and M6 (video editing). Recommendation: ask P2 for a one-week "baseline attempt" estimate and plan backwards from the deadline to leave 1 week slack.

### D3. FPS target

Options: 15+ (default; = real game speed), 10 (relaxed), 30 (ambitious).
- 15 FPS = 66 ms per frame. With N = 3 steps: ~22 ms per forward pass on the M4. With N = 1: 66 ms per pass.
- Lower target allows a bigger model/more steps = better quality but a less "game-like" feel; at 10 FPS the game feels sluggish relative to the original (the game runs at 15 steps/s natively).
- Higher target shrinks the model or step count and may cost coherence.
- Evidence: **we have no M4 timing measurements yet.** The unknown is the Mac's real speed on our network. The best way to decide: have P3 (bench coder) time a few dummy networks of various sizes on the M4 *before* training; that costs minutes and de-risks this decision. I would keep 15 as the default and revisit after that benchmark.
- Risk: thermal throttling over 60 s, MPS operator gaps.

### D4. Model-size range

What to sweep: parameters (e.g. ~1M, ~5M, ~20M, ~50M; my guess of a sensible spread, verify with P2). Constraints from ours: T4 16 GB memory, ~20 TFLOPS dense, quota ~30 h/week; Mac must hit the FPS target. GameNGen-class (~1B) is out of reach; DIAMOND's Atari U-Net is a few millions (**verify**).
- Too small a range: you may never find the point where the model breaks, so the answer to "how small" is "we didn't find the floor".
- Too large: wasted quota on models that cannot run at the target FPS anyway.
- Sensible rule: cap the upper end where the Mac's measured forward pass fits the budget (see D3), and extend the lower end until coherence clearly fails. Choosing the range *after* the Mac benchmark is cheaper than before.

### D5. Context length (K frames of history)

Options: short (1-4), medium (~4-8), long (16+).
- Longer context = remembers more (e.g. "I already passed that bridge", the gauge trend, Enduro's colour phase), but costs memory/compute per step and makes training harder.
- Short context = fast, but anything that is not visible *now* is forgotten: slow variables (fuel trend) and rare events can be lost over 60 s.
- Evidence: River Raid's fuel needle is visible every frame, so short context can keep it consistent; the hidden things are enemies that left the screen and "what is above" the scroll. Enduro's clock is visible only as a palette hint. 60 s = 900 frames is *way* longer than any affordable context (so the model never sees its beginning): stability, not memory, is the main goal; context-noise augmentation carries more weight than a long context.
- I would start small (a few frames) and treat K as one sweep axis, if budget allows (it multiplies sweep cost).

### D6. The evaluation definition of "coherent"

Candidates (combine two or three):
1. **Time-to-collapse** on a perceptual metric (LPIPS above a threshold), measured over many rollouts.
2. **Game-state consistency** (fuel/lives/score rules) read from pixels: objective, interpretable, and River Raid already has a fuel reader. Enduro needs an odometer/car-count reader (not built).
3. **Human or classifier "does it look like the game"** scoring: closest to what judges feel, costly and noisy.
Questions to settle: what starting points (random vs fixed, e.g. Enduro night), how many rollouts, which threshold, and teacher-forced vs free-running. Danger: picking a threshold after seeing the model. Recommendation: fix definition and thresholds before M3 baselines; keep at least one *game-state* criterion because PSNR-type scores cannot see wrong game logic.

### D7. The River Raid retry (attempt 3)

Only relevant if River Raid stays in contention. The retry targets the ship-crossing deaths after bridge 1. Cost: more agent time/compute, small GPU use (policies run on CPU). Evidence: v1 -> v2 improved bridges 1.25 -> 1.88; target 3. Two attempts used. Options: (a) spend attempt 3 (may reach 3, may not); (b) skip River Raid; (c) approve a *learned* policy via a Temporary Specialist (bigger payoff for coverage, bigger cost). Don't spend it until the team picks; that is the logged decision. If River Raid is picked, consider also whether the dataset needs *deeper levels* (the policy dies at the same spot): more episodes won't fix that; a better policy will, or accept a model trained mostly on section 1-2 and test within that.

### D8. How many hours of data

No spec yet (PLAN.md says ">= several hours"). Reality check from ours: one Enduro episode = 222 s, so 1 hour = ~16 episodes (~53,000 steps); River Raid ~60 s each, so 1 hour = ~60 episodes (~54,000 steps). Recording is CPU-cheap (about a minute for 8 episodes per policy x several policies, ours). Cost of more data is mainly *repetition*, not time: with the same river and clock-driven stages, 10 hours may add little over 3 hours. Quality (coverage of rare events, mix of policies) beats raw quantity. A common recipe is to mix policies (random + scripted) to cover both good and silly play, which the model needs to respond sensibly to *any* key (GameNGen used RL-agent play, **verify**). Decision: set an initial target (e.g. 3-5 hours, my suggestion) with a coverage report, and extend only where coverage is thin.

---

## 7. Main risks and how we'd notice early

| Risk | Early signal | Cheap check |
|---|---|---|
| Model never becomes stable over 900 frames (drift) | 10 s rollout (M2) fine, 30 s blurry; time-to-collapse small | run a 60 s rollout as soon as a baseline exists, not just 10 s |
| Mac too slow for target FPS | forward pass above ~22 ms at N=3 | benchmark dummy nets of several sizes on the M4 *now* |
| Mac throttles over 60 s | FPS drops after 20-30 s | FPS over a full-minute run, not a short burst |
| Out of GPU quota | GPU_QUEUE.md hours near 30 by mid-week | plan the sweep against the table; checkpoint always |
| T4 fp16 instability (NaN loss) | loss spikes or NaN | small smoke train first; mixed precision with loss scaling |
| Data does not cover what the test reaches | model garbles after a rare event | compare ph16/ah8 of generated rollouts vs dataset; evaluate on held-out *episodes* |
| "Coherent" gamed by vague definition | metrics improve but video looks wrong | fix the definition first; include a game-state check and watch videos |
| Novelty claim wrong | someone shows a prior playable model | the checks were partial: spend 30 min on Google Scholar/YouTube before announcing |
| Sweep too noisy to conclude | error bars overlap | fewer axes, more seeds; vary one variable per run |
| Metric/model mismatch on Mac vs T4 | outputs differ between devices | run one checkpoint on both and compare |
| Agent claims are wrong | numbers cannot be reproduced | the Orchestrator re-runs key results; ask for the repro command (policy-prototypes.md lists them) |

---

## 8. Glossary (quick lookup)

action: one keypress choice · action set: allowed keys (9/18/4) · ALE: Atari emulator · autoregressive: feeds on its own output · checkpoint: saved model snapshot · conditioning: extra inputs (past frames, action) · context: the last K frames given to the model · context-noise augmentation: training with noisy context to resist drift · coverage: variety of situations in the data · denoising step: one network pass in generation · diffusion: generate by repeatedly removing noise · drift: errors compounding in a rollout · EDM: a clean recipe for diffusion training · episode: one play to game over · flicker: sprites alternating frames · FLOPs/TFLOPS: operation count / chip speed · fp16: 16-bit numbers · frame: one picture · frameskip: act every 4th game frame · Gymnasium: Python env interface · held-out: data never trained on · inference: running the trained model · LPIPS/PSNR/SSIM: image-similarity metrics · max-pool: merge 2 frames to kill flicker · MPS: PyTorch on Apple GPUs · parameters: learned numbers (model size) · policy: whatever picks the keys · rollout: a generated sequence · scripted policy: hand-coded player · sticky actions: 25% repeat of last key · sweep: grid of experiments · T4: our Kaggle GPU · time-to-collapse: how long until quality fails · world model: network predicting the next frame given action.

---

## 9. Check yourself

**Q1.** At 15 FPS you generate one frame every ~66 ms. A model takes 30 ms per forward pass on the Mac. What is the largest number of denoising steps you can use, and what happens to quality if you cut to 1?
*A:* 66 / 30 = 2.2, so at most 2 steps (before overhead; realistically 1-2). With 1 step, the network must jump from noise to a sharp frame in one shot, which gives blurrier output; quality falls but the speed goal is met. This is the size x steps trade-off the M4 sweep measures.

**Q2.** Why can a model have a great LPIPS score and still fail "coherent for 60 s"?
*A:* Perceptual scores compare images, not game logic. A River Raid rollout can look sharp while the fuel needle stops draining or lives go up, which are state-consistency failures. Also a free-running rollout has no ground truth to compare with once play paths diverge. That is why the definition of coherent should include game-state checks and time-to-collapse (D6).

**Q3.** Why does picking Enduro not fix the "how much data" question, and what is the matching limit for River Raid?
*A:* Enduro episodes are clock-driven and nearly identical (always 3328 steps, same stages, day 2 never reached), so more hours repeat the same content; the missing part is day 2+ and that needs a stronger policy, not more compute. River Raid's map is the same every episode and the policy dies at the same place after bridge 1, so more episodes do not reveal later river sections either. In both, data quality (coverage) beats raw hours.

---

## Sources

- Our files: CLAUDE.md; project/PLAN.md; WORKFLOW.md; DECISIONS.md; STATE.md; UPDATES.md; GAME_CHOICE.md; GPU_QUEUE.md; specs/game-finalists.md, game-shortlist.md (not reread in full), policy-prototypes.md; briefs/2026-12-18-ale-checks.md and the novelty briefs (via the summaries in specs/game-finalists.md); runs/m0-smoke/notes.md; explainer/deep/2026-12-18-diffusion-world-model.md.
- Papers, from memory (verify before quoting): Valevski et al. 2024 "Diffusion Models Are Real-Time Game Engines" (GameNGen); Alonso et al. 2024 "Diffusion for World Modeling: Visual Details Matter in Atari" (DIAMOND); Karras et al. 2022 (EDM).
- My own estimates, not from files: GPU-hour budget arithmetic in D2, the 10-20 sustained TFLOPS planning figure, the suggested model-size spread, the suggested data hours. Treat these as starting points to confirm with P2/P3.
- I did not re-read the agent definition files in `.claude/agents/` for this document; role descriptions come from WORKFLOW.md.
