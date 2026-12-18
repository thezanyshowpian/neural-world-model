# Step summaries (written by the explainer, newest first)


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
