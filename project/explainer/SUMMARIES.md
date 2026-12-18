# Step summaries (written by the explainer, newest first)



### 2026-12-18 · M0-4 — speed benchmark of placeholder U-Nets (Mac M4 vs Kaggle T4)

**What we did.** Before training anything, we built five untrained "stand-in" denoisers (U-Nets, the image-to-image networks that diffusion models use) from 1.1M to 52.6M parameters. We timed one forward pass on a MacBook Air M4 and a Kaggle Tesla T4 GPU, with batch size 1 (one frame at a time, as in play). Then we converted time into frames per second (FPS) for 1 to 4 denoising steps per frame.

**What we found.**
- FPS = 1000 / (steps x ms per pass). This ignores sampler, display and input handling, so it is a best case.
- Reaching 15 FPS on the M4: 1 step allows even the 52M model. At 2-4 steps only the 2.5M model (s) works.
- On the T4: 1-2 steps allow the 52M model, 3 steps the 8.7M model (17.2 FPS), and 4 steps the 2.5M model.
- Below about 2.5M parameters the two machines tie (~10-12 ms). From about 9M up, the T4 is about 2x faster.
- No slowdown from heat in 60 s on the M4 (43.1 vs 42.9 ms).

**Why it matters.** Interactive speed likely means few denoising steps and a small model. The research question (how small?) is bounded from above by these numbers.

**What's next / risk.** Optimisation: torch.compile, CUDA graphs, channels_last. Caveats: the small models are flat at ~10 ms, which suggests overhead from many tiny operations, not real compute. fp16 was slower than fp32 on both machines, and nobody has investigated why. Weights are random, so quality is untested. A fanless Air might throttle in a longer demo.

**New terms.**
- Denoising step: one network pass that removes some noise from the frame.
- FLOPs: count of arithmetic operations per pass.
- Launch-bound: slow because of per-operation start-up cost, not math.
- fp16/fp32: 16-bit or 32-bit number precision.
- p90: the time that 90% of passes beat.
- MPS: Apple's GPU backend for PyTorch.

### 2026-12-18 · M0 — River Raid policy retry (p1-002) and GAME_CHOICE.md

**What we did.** We are choosing between two Atari games: Enduro (racing) and River Raid (a plane flying up a scrolling river). To judge River Raid we need a scripted "player" that makes varied, long gameplay data. The first player (v1) was weak, so p1-002 built v2. It reads the screen only (it never peeks at game memory). It also reads the fuel gauge from pixels and plans a few steps ahead to dodge ships and helicopters. Memory is used only to check the reader. The Orchestrator then wrote GAME_CHOICE.md, a side-by-side comparison. It deliberately does not pick the game.

**What we found.**
- Survival: 6 of 8 v2 episodes last at least 900 steps (about 60 s). v1 managed 4 of 8, random play 0 of 8.
- Bridges per episode: random 0.62, v1 1.25, v2 1.88. The target was 3, so this is **not met**.
- The fuel reader is off by about 2.3 units out of 255, close to the 2.0 floor set by the gauge's pixel resolution.
- 30 of 32 deaths are ship or helicopter hits, mostly at one spot after bridge 1. Only 3 of 8 episodes refuelled.
- The river map is identical every episode, so more episodes do not add new layout.

**Why it matters.** The 60 s coherence goal needs data that shows varied content. With v2, data would show the first 1-3 river sections many times, and bridges and depots would be rare. Enduro data is easy, but it never gets past day 1. Enduro scouts rated novelty medium-high, River Raid medium.

**What's next / risk.** One retry (attempt 3) is left, aimed at the ship-crossing deaths. It needs the user's go-ahead. The game decision is the user's. Novelty checks were searches, not proofs.

**New terms.**
- Scripted policy: a hand-written player, not a learned one.
- Frameskip 4: one agent step is 4 game frames, about 1/15 s, so 900 steps is about 60 s.
- Sticky actions: with 25% chance the game repeats the previous key.
- Max-pool: merging 2 frames to remove sprite flicker.
- Coverage: how many distinct screens the data contains.
