# DEEP: how the action-conditioned diffusion world model works

Written 2026-12-18 by the explainer. Audience: you and your teammates, who should be able to explain this out loud.

**Status warning first.** Nothing in this document is built yet. `src/model/` and `src/runtime/` contain only `.gitkeep` files (checked 2026-12-18). The project is in milestone M0 (project/PLAN.md "Current milestone"): the game is not picked, the Kaggle smoke test passed (runs/m0-smoke/notes.md), and game scouting is done. So this is an explanation of the *design we have committed to* (in the agent files and PLAN.md), plus what the two papers it comes from say. Numbers about papers come from my memory of GameNGen (Valevski et al., 2024) and DIAMOND (Alonso et al., 2024) and are marked "verify" where precise. We have **no results of our own** for the model yet.

---

## 1. What is a world model?

A world model is a program that answers: "if the world looks like THIS and I do THAT, what does the world look like next?"

A normal game engine does this with hand-written rules (physics, collision, sprites). A *neural* world model learns the same mapping from recorded play only. In our project it is a function:

    p(next_frame | last K frames, action)

(project/.claude agent file `.claude/agents/p2-model-lead.md`, line 10). Read it as: given the last K pictures and the key just pressed, give a probability distribution over the next picture. We sample one picture from it, then repeat. The result is a "game" that has no game code, only a neural network.

Why a *distribution* and not one fixed answer? Because the Atari frame is not fully determined by the last K frames (a new enemy may spawn, a bridge may appear at the top of the river). A model that outputs a single "average" frame would give blurry mush. A generative model that samples one plausible frame gives a sharp one. Diffusion is the generative method we use.

---

## 2. How diffusion generates one image

### 2.1 Intuition first

Analogy: take a photo and slowly add TV static until only static remains. That direction (clean to noise) is easy and needs no learning. Now train a network to do the reverse for one small step: "here is a slightly noisy picture, tell me what the cleaner picture is." To generate, start from pure static and apply that cleaning network repeatedly. Each pass removes a bit of noise and reveals more structure: first blobs in the right places, then edges, then sprites and the score digits.

```
pure noise --> blurry blobs --> rough shapes --> sharp frame
 sigma=big       sigma=mid        sigma=small      sigma=0
   |----- each arrow = one call of the neural network -----|
```

The number of arrows is the **number of denoising steps**, and it will matter a lot for speed (section 6).

### 2.2 The EDM recipe, at student level

DIAMOND (and our P2 spec) use the "EDM" formulation of Karras et al. 2022. P2's training coder is told to do "EDM-style diffusion training (preconditioning, noise sampling, loss)" (`.claude/agents/p2-train-coder.md`). Here is what those words mean.

- **sigma (sigma)** is the noise level: the standard deviation of Gaussian static we add. sigma near 0 means almost clean; sigma around 80 means almost pure static.
- **Noising a training frame:** take a real next frame `x`, pick a random sigma, make `x_noisy = x + sigma * noise` where `noise` is standard Gaussian.
- **Which sigma during training?** EDM samples log(sigma) from a normal distribution (DIAMOND uses mean about -0.4, std about 1.2 on the log scale; verify). That spends most of the training effort on mid-range noise, where the model has to decide the important structure.
- **The network `F` predicts something, but not the raw image.** If a network had to output a clean frame directly it would be badly scaled across noise levels. EDM wraps the network with **preconditioning**:

      D(x_noisy, sigma) = c_skip(sigma) * x_noisy + c_out(sigma) * F( c_in(sigma) * x_noisy, c_noise(sigma) )

  Plain meaning: `c_in` rescales the input so the network always sees numbers of size about 1. `c_skip` and `c_out` blend "trust the noisy input" (right when sigma is small, since the input is nearly clean) and "trust the network" (right when sigma is large). `c_noise` is a number such as `ln(sigma)/4` that tells the network how noisy the input is (the "noise-level conditioning" named in `.claude/agents/p2-arch-coder.md`).
- **Loss:** the mean squared error between `D(...)` and the true clean frame, with a weight `lambda(sigma)` chosen so every noise level contributes equally on average. One variable to remember: the weighting exists purely so training is stable.
- **Sampling:** from the sampler's point of view, we have a "noise schedule" `sigma_0 > sigma_1 > ... > sigma_N = 0`. At each step the network estimates the clean frame, and we move a little toward it: `x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * (x_i - D(x_i, sigma_i)) / sigma_i` (this is the first-order "Euler" step). DIAMOND found that plain Euler with very few steps (around 3 for Atari; verify) was better than fancier second-order solvers for world modelling. N is our speed knob.

You do not need to memorise the formulas. What you need: **noise level in, cleaner frame out, repeat N times.**

### 2.3 The network

DIAMOND-style denoiser = a **U-Net**: a convolutional encoder that shrinks the image to a small, abstract grid and a decoder that grows it back, with skip connections between matching resolutions. Good at images because it handles both local detail (sprite edges) and global layout. Our P2 spec lists the knobs we want: channels, depth, attention, so one class spans "tiny to medium" (`.claude/agents/p2-model-lead.md`, "Model size as a first-class config knob"). Atari frames are 210x160x3 (project/specs/game-finalists.md, "Obs" row), so we will likely downscale (for example to 64x64 as DIAMOND does; **our resolution is not decided yet**).

---

## 3. Conditioning: how a picture generator becomes a game engine

Plain diffusion makes random images. The trick is to feed the denoiser extra information so the image it produces is the *right next frame*:

```
 last K frames (clean)  --stack along channel axis-->
 noisy next frame -----------------------------------> [ U-Net ] --> cleaner next frame
 action (key pressed)   --embedding vector (e.g. 18 actions -> learned vector)--> injected into every block
 noise level sigma      --embedding vector-------------------->  injected into every block
```

1. **Past frames.** DIAMOND concatenates the K previous (clean) frames with the noisy next frame as extra input channels. GameNGen instead feeds up to 64 past frames through the Stable-Diffusion latent space (verify). Past frames give the model the *state*: where my plane is, how much fuel I have, what the river looks like. They also give velocity (two frames reveal motion).
2. **The action.** Mapped to a learned embedding vector and added into the blocks (the same way the noise level is). This is what turns "predict a plausible next frame" into "predict the next frame *if the player pressed this key*". The action count differs per game: River Raid has 18 minimal actions, Enduro 9, Atlantis 4 (project/specs/game-finalists.md, comparison table). More actions means a harder conditioning problem, which is one reason game choice matters for model size.
3. **The noise level**, as in 2.2.

Where does training data come from? From recorded play: sequences of (frame, action, next frame). That is pillar P1's job (policies in `src/p1/policies/`). **Important and subtle:** the data must contain the situations the model will meet when *you* play, including bad play. If a policy never loses a life, the model never learns what losing a life looks like. This is why the finalists document spends so much effort on "coverage" and "key stage reached" (project/specs/game-finalists.md, bottom rows: Enduro scripted policy reaches night and fog every episode; River Raid scripted policy passes only 1 bridge per episode on average, 2 in 2 of 8 episodes).

---

## 4. The autoregressive loop at play time

```
seed: K real frames from the dataset
loop (once per displayed frame):
    key  = read keyboard
    for i in 1..N:                       # N denoising steps
        x = denoise_step(x, context=last K frames, action=key, sigma_i)
    new_frame = x
    context = context[1:] + [new_frame]  # slide the window
    display(new_frame)
```

"Autoregressive" = each output becomes part of the next input. This matches the model API the P2 and P3 pillars have agreed to: `step(context_frames, action, n_steps) -> frame` (`.claude/agents/p2-model-lead.md`, "project/specs/model_api.md"). Note the spec file itself `project/specs/model_api.md` **does not exist yet**; the Lead is told to write it before any coder starts.

The player (pillar P3) wraps that loop: keyboard to action, call `step`, upscale, display, show FPS, reset from real seed frames, record video (`.claude/agents/p3-player-coder.md`).

The game state is stored **only in the pixels of the last K frames**. There is no hidden variable for "fuel". If the model forgets to draw the fuel bar properly, the fuel is effectively gone. That is both the beauty and the danger.

---

## 5. Drift, and the context-noise fix

### 5.1 What drift is

At training time the context frames are always **real** frames. At play time the context frames are the model's **own** earlier outputs, which contain tiny errors (a slightly wrong colour, a faint ghost sprite). The model has never seen its own mistakes, so it treats them as real, and its next frame inherits them plus new errors. Errors compound frame after frame: colours wash out, the river forgets to scroll, sprites melt. After enough frames the picture leaves the "game-like" region entirely. This is **autoregressive drift** (exposure bias in the literature). Over 60 s at, say, 15 FPS that is about 900 frames of compounding, which is why the project's goal ("stay coherent for 60 s") is hard, and why P2 is called "the hardest pillar" and runs on Opus (project/DECISIONS.md, 2nd model decision line).

### 5.2 GameNGen's fix: context-noise augmentation

Idea: **teach the model to repair its own mistakes by training on deliberately damaged contexts.**

- During training, add a random amount of Gaussian noise to the *context* frames (not only to the target frame).
- Give the network the amount of context noise it chose as an extra conditioning input (like the sigma embedding), so it can learn "this context is dirty by this much, trust it accordingly" (GameNGen: noise level sampled up to about 0.7 in 10 buckets; verify).
- At play time, add a small amount of noise to the context too. Now the model's own small mistakes look like "just more noise", something it was trained to see through, so errors are cleaned up each frame instead of accumulating.

Picture: instead of hoping the model never errs, you train it to be a proofreader of its own earlier frame.

In our repo this belongs to `p2-rollout-coder`: "context-noise augmentation (GameNGen style, at train and inference time)" (`.claude/agents/p2-rollout-coder.md`). The Lead is also told to evaluate "context length, noise-level conditioning, sampling schedule, fine-tuning on the model's own rollouts" as alternatives (`.claude/agents/p2-model-lead.md`, "Autoregressive drift"). The measuring side is P4: time-to-collapse, LPIPS/PSNR over time, game-state consistency such as score digits and lives (`.claude/agents/p4-eval-lead.md`, "project/specs/metrics.md"). **None of this is implemented or measured yet.**

Trade-off to be aware of: noise augmentation can slightly blur fine detail (a small amount of information is destroyed in the context), and the right noise level is a tuning problem we will have to find by experiment.

---

## 6. Why the number of denoising steps sets the speed

Each denoising step is one full forward pass of the U-Net. Time per displayed frame is therefore approximately:

    time_per_frame = N_steps x time_per_forward_pass + (small overhead: preprocess, display)

So FPS = 1 / that. Illustrative arithmetic (invented numbers, only to show the shape of the relationship; not measurements):

| forward pass | N=1 | N=3 | N=10 | N=20 |
|---|---|---|---|---|
| 10 ms | 100 FPS | 33 FPS | 10 FPS | 5 FPS |
| 25 ms | 40 FPS | 13 FPS | 4 FPS | 2 FPS |

For the 15+ FPS target (PLAN.md line 7, still an open decision), we have about 66 ms per frame, so with N=3 each forward pass must take under ~22 ms **on the MacBook Air M4**, not on a big GPU.

Fewer steps costs quality: with one step the model must jump from pure noise to a sharp frame in a single shot, which usually gives blurry averages; many steps let it refine. Two ways the literature gets around this:

- **DIAMOND:** Atari world models are small and the next frame is highly predictable from the last, so few steps (about 3) already work, because the context frame is almost the answer. Conditioning does most of the work.
- **GameNGen:** used about 20 DDIM steps and then **distilled** to 4 steps, giving ~20 FPS on a TPU, and still looked acceptable (about 50 FPS with a single step but with some quality loss; verify). Distillation = train a student to reproduce the many-step teacher's output in fewer steps.

P3's `p3-optim-coder` owns "sampler step reduction, precision, torch.compile, quantization, backend paths" (`.claude/agents/p3-optim-coder.md`), and P4's sweep varies size x steps, which is exactly milestone M4 in PLAN.md.

---

## 7. The size / speed / coherence trade-off on our hardware

Three quantities pull against each other:

```
 bigger model   -> better detail, more stable (maybe)        slower per forward pass
 more steps     -> sharper, fewer artifacts                  slower per frame (linear in N)
 longer context -> better memory of off-screen things        slower and harder to train
                    (e.g. which bridges passed)
```

Our research question is the corner of that space: **smallest model that stays coherent 60 s at interactive speed** (CLAUDE.md, line 4-5; P4 lead file "how small can the model be").

### 7.1 Where we train: Kaggle 2x T4

Facts from our own files (project/GPU_QUEUE.md lines 6-12; runs/m0-smoke/notes.md):
- 2 x NVIDIA T4, 16 GB each; ~30 GPU-hours per week total; 12 h max per run, so training must checkpoint and resume (the train coder's job).
- Use fp16, not bf16: T4 has no fast bf16.
- Measured in our smoke test: ~23.7 and ~22.6 TFLOPS fp16 dense matmul per GPU (realistic; the card's peak is about 65 TFLOPS).

Consequences: we can afford small models (single-digit to tens of millions of parameters), low resolution, and a modest number of training runs. GameNGen-size models (fine-tuned Stable Diffusion, ~1 billion parameters, trained on TPUs) are out of reach. DIAMOND's Atari model is closer to our scale (a few million parameters; verify).

The weekly budget also limits the **sweep**: every (size, steps, noise setting) run costs GPU-hours, and the rules say change one variable per run (`.claude/agents/p2-model-lead.md`, "Research discipline"). Real danger: running out of quota before the sweep is finished. The deadline is still open (PLAN.md line 6), so sweep size is not decided.

### 7.2 Where we demo: MacBook Air M4 (MPS)

Facts: Apple M4, 24 GB, PyTorch MPS backend, "the interactive-speed target machine" (project/GPU_QUEUE.md line 7). It is far weaker than a datacentre GPU for convolution-heavy work, has no fan (throttles under sustained load, which matters for a 60 s demo; this is my expectation and **not yet measured by us**), and MPS can lack some operators or be slower than expected. This is why P3 benchmarks "wall-clock per frame at batch size 1" on the demo hardware (`.claude/agents/p3-runtime-lead.md`) and why FPS must be measured there, never on the T4s.

Training on T4 (fp16) and running on M4 also means precision and operator behaviour differ: a model that is fast and stable on T4 can behave differently on MPS. A risk to check early, not a known problem.

### 7.3 What the trade-off looks like for each finalist game

The game affects the model's job. Pulling from project/specs/game-finalists.md:

**Enduro** (leading in the provisional ranking):
- 9 actions. Visual content is mostly a road, traffic, and colour changes (day, dusk, night, fog, snow; clock-driven, reached around steps 768, 1280, 1792, 2304).
- For the model, a slowly changing background is *easy to remember* but the long-term colour cycle is hard: during a 60 s window the model must carry "it is getting dark" forward using only the K-frame context. Drift here would look like the palette going wrong or cars flickering.
- Raw flicker is 38% of frames (2.65% after a 2-frame max-pool), so the model may be fed max-pooled frames. Note random play always lasts 3328 steps (~222 s) and the scripted policy too (the day-1 quota is never met), so there is long, uniform data but day 2 is never seen: the model will have no idea what happens after, and if a user somehow reaches it, the output is undefined.
- Smaller model is plausible because the scene is simple.

**River Raid:**
- 18 actions (more conditioning to learn), a scrolling procedurally varied river, bridges, fuel depots, several enemy types.
- Raw flicker 71.8% of frames (0.85% after max-pool): enemy sprites are drawn on alternate frames, so without max-pooling the model sees objects appear and disappear and will try to learn that.
- Data issue: the scripted policy survives about 60 s on average and passes mostly 1 bridge (project/specs/game-finalists.md), so a dataset for a "60 s coherent" test is barely long enough, and rare events (second bridge, fuel refuelling) are scarce. The model has little experience of them, so drift is likely worst exactly there. This is a data problem, not only a model problem.
- Needs a bigger model than Enduro for the same coherence, in my judgement (not yet tested).

So: Enduro looks easier to model, River Raid is richer but harder to get data for and probably harder to keep coherent. That is a prediction, not a result. Which game is chosen is a user/team decision (project/DECISIONS.md last line; the referenced `project/GAME_CHOICE.md` does not exist yet).

### 7.4 The knobs summarized

| Knob | Increases | Costs | Owner |
|---|---|---|---|
| Parameters (channels, depth, attention) | detail, stability | forward-pass time, training time, risk of overfitting small data | P2 arch coder |
| Denoising steps N | sharpness | time per frame, linear in N | P2 rollout + P3 optim |
| Context length K | long-range memory | memory + compute per step | P2 |
| Context-noise augmentation | resistance to drift | some fine detail | P2 rollout |
| Resolution | fidelity | quadratic compute | P1/P2 (undecided) |
| Training data coverage | what the model "knows" | P1 time, GPU hours | P1 |

---

## 8. What exists today versus what does not

| Piece | Status (2026-12-18) |
|---|---|
| Hardware plan and smoke test (T4x2 works) | done, runs/m0-smoke/notes.md |
| Game scouting, novelty, scripted-policy prototypes | done (project/specs/game-finalists.md) |
| Game pick | **open** (STATE.md M0-3) |
| Deadline, FPS target | **open** (PLAN.md lines 6-7) |
| Dataset recorder, dataset spec (M1) | not started |
| `model_api.md`, denoiser, EDM training, sampler (M2) | not started; `src/model/` empty |
| Context-noise augmentation (anti-drift) | not started |
| Coherence metric and harness (M3) | not started |
| FPS table, player (M4/M5) | not started; `src/runtime/` empty |

---

## 9. Alternatives we did not take (and why)

- **Fine-tune a big pretrained image model (GameNGen route).** Strong quality, but needs ~1B parameters and TPU-scale training. Our question is how *small* it can go, and we have 30 GPU-h per week.
- **Predict the next frame directly (no diffusion, e.g. plain U-Net regression).** Fast (one pass) but blurs when the future is uncertain. Diffusion handles multimodal futures.
- **Latent-space diffusion (compress frames with an autoencoder first).** GameNGen does this; cheaper per step, but adds an autoencoder that can itself cause artifacts (especially for small HUD text like score digits). DIAMOND works in pixel space on Atari. Our P2 spec says "start from the DIAMOND recipe", so pixel space first.
- **Discrete-token world models (IRIS, STORM).** Alternative family; not our plan.

---

## 10. Check yourself

1. In one sentence: why does the same model, trained only on real frames, produce garbage after a few hundred frames of its own output, and what does GameNGen's trick change in training?
   *Answer: its own outputs contain small errors it never saw in training, which compound; the trick trains with deliberately noised context frames (and tells the model the noise level) so it learns to ignore and repair small errors in context.*
2. If one forward pass of our U-Net takes 20 ms on the M4, how many denoising steps can we afford at 15 FPS, ignoring overhead?
   *Answer: 1/15 s is about 66.7 ms, divided by 20 ms is 3.3, so 3 steps (less with overhead, so possibly 2-3).*
3. Why might River Raid need a larger model or more data than Enduro for the same 60 s coherence?
   *Answer: more actions (18 vs 9), more varied scenery and enemies, flickering sprites, and our scripted policy passes only about one bridge per episode, so rare events are underrepresented in the data. (This is a prediction from the finalists doc, not a measured result.)*

---

## Sources

- Our files: CLAUDE.md; project/PLAN.md; project/WORKFLOW.md; project/STATE.md; project/DECISIONS.md; project/GPU_QUEUE.md; project/specs/game-finalists.md; runs/m0-smoke/notes.md; `.claude/agents/p2-model-lead.md`, `p2-arch-coder.md`, `p2-train-coder.md`, `p2-rollout-coder.md`, `p3-runtime-lead.md`, `p3-optim-coder.md`, `p3-player-coder.md`, `p4-eval-lead.md`.
- Papers (from memory, please verify numbers): Valevski et al., "Diffusion Models Are Real-Time Game Engines" (GameNGen), 2024; Alonso et al., "Diffusion for World Modeling: Visual Details Matter in Atari" (DIAMOND), 2024; Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (EDM), 2022.
- Unverified in this document: exact DIAMOND/GameNGen hyperparameters; all illustrative FPS numbers; claims about M4 throttling and MPS operator support.
