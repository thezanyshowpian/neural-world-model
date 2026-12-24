# Game choice: Enduro vs River Raid

For the user and teammates. Written by the team on 2026-12-18. **This file does not pick the game.**
Sources: specs/game-finalists.md, specs/policy-prototypes.md (internal task, internal task), and the briefs in
research/briefs/ (novelty-enduro, novelty-riverraid, ale-checks, riverraid-mechanics). Every number
below was measured with ALE 0.12.1 using v5 defaults (frameskip 4, sticky actions 0.25). One agent
step is 4 frames, about 1/15 s, so 900 steps is about 60 s.

## 1. Side by side
| | Enduro (`ALE/Enduro-v5`) | River Raid (`ALE/Riverraid-v5`) |
|---|---|---|
| Playable world model already exists? | None found (re-checked 2026-12-20). Prior art: a 2021 student VAE (bharad96/RL-World-Model), not playable. Cloning Atari Worlds (arXiv 2612.13841) covers 26 games, not Enduro | None found. Prior art: FAE (arXiv 2508.11836), a program-extraction model, not neural and not playable |
| In Atari-100k (DIAMOND/IRIS/STORM)? | No | No |
| Scout's novelty confidence | medium-high | medium |
| Actions (minimal set) | 9 | 18 |
| Flicker: raw → after 2-frame max-pool | 38% → 2.7% | 72% → 0.85% |
| Best scripted policy: episode length | always 3328 steps (222 s). The day-1 clock runs out | v2: mean 922 steps (521-1273), 6 of 8 episodes ≥ 60 s |
| Key content reached by the policy | day → snow (step 768) → dusk → night (1792) → fog (2304), in every episode. Random play reaches them too | bridges: v1 1.25 per episode, **v2 1.88** (2,2,1,2,3,1,1,3). Target was 3: **not met** |
| Coverage, ph16 union / ah8 union (8 episodes) | 9261 / 1480 (random: 4637 / 577) | v2 4640 / 549. v1 4874 / 445. Random 4246 / 355 |
| Fuel / state on screen | odometer, day, cars left | score, fuel gauge, lives. Fuel is read from pixels (mean error 2.3 units out of 255) |
| Where it falls short | day 2 never reached. The policy nets only 1-53 of the 200 cars needed | 30 of 32 v2 deaths are ships or helicopters, mostly at the same spot after bridge 1. Only 3 of 8 episodes refuelled |

## 2. Caveats on the evidence
- **Novelty re-check (2026-12-20).** "Cloning Atari Worlds" (Claws, arXiv 2612.13841) is a neural Transformer dynamics model with a per-pixel renderer, not diffusion. It covers the 26 Atari-100k games, and Enduro is not among them (0 mentions in the full text). It reports no inference FPS. Code is marked "soon"; the project page has a live browser demo. A wider 2025-2026 sweep found no playable Enduro world model (the nearest is a community Space Invaders diffusion demo). Briefs: briefs/2026-12-20-cloning-atari-worlds.md and briefs/2026-12-20-enduro-wm-sweep.md.
- **Claim wording to use:** "To our knowledge, no playable neural world model of Atari Enduro had been published as of December 2026. Recent multi-game Atari world models, DIAMOND (2024) and Cloning Atari Worlds (2026), cover the 26 Atari-100k games, which do not include Enduro." Do not write "first ever"; our searches were not exhaustive.
- **Worth adopting from Claws:** time-to-state-loss as a coherence metric (it reports DIAMOND and IRIS lose game state at a median of 4.7 s and 2.0 s), and noise-injection robustness tests (sigma 0.4-0.8). P4 should consider both for the 60 s eval.
- **The novelty checks were searches, not proofs.** YouTube, GitHub code search and Papers With Code were covered only partly. Both games appear in the Atari-57 tables used by Dreamer-style agents. Those are RL scores, not playable models.
- **The flicker figure comes from a pixel heuristic, not from sprite segmentation.** Max-pooling fixes most of it for both games. River Raid has more raw flicker, so it depends more on max-pooling.
- **Enduro's timeline is fixed.** Stages follow the in-game clock and do not depend on the policy, so every episode passes through the same sequence. Seeds only change sticky actions, so episodes differ little.
- **River Raid's map is identical in every episode.** Seeds do not change the river, so more episodes do not add new river layout unless the policy gets further. That makes depth past bridge 3 the main coverage limit.
- **Both policies are quick heuristics.** A stronger policy (scripted or learned) would change the data for either game. A learned policy would need a Temporary Specialist approved by the team.

## 3. Policy and data collection
- **Enduro:** data collection is already easy. Every episode lasts 222 s and covers every day-1 stage. What is missing is day 2+ and longer sessions. Reaching them needs a policy that passes 200 cars on day 1. The current best nets about 20 per 2500 steps, so this is a big jump.
- **River Raid (internal task retry, attempt 2 of 3, partial):** survival passes (6 of 8 episodes ≥ 60 s). Bridges fail (mean 1.88 against the target of 3). Fuel coverage is now measured: v2's minimum fuel is 44/255 and it spends 1.2% of the time below 25%. Refuels per episode were 0,0,0,3,2,0,0,2. With v2, a dataset would show the first 1-3 river sections many times over. One retry is left, aimed at the ship-crossing deaths after bridge 1.

## 4. What a 60 s coherence test would contain
- **Enduro:** a 900-step window of road driving with traffic. A window starting at step 0 is all day/snow. To test the hard parts (the dusk sky gradient, night with only lights visible, fog), windows must start mid-episode, for example at step 1700 for night or 2200 for fog. Things to watch: the odometer and cars-left counter staying consistent, cars not vanishing or duplicating, and the palette changing at the right time.
- **River Raid:** a 900-step window from the start is roughly the player's whole first life: about 2 bridges, some enemies and depots, and the fuel gauge falling and refilling. Things to watch: banks staying solid and scrolling smoothly, the fuel needle draining at the right rate and jumping when the plane refuels, score increments (30/60/80/100/500), bridges being destroyed, and the life counter after a crash.

## 5. Demo appeal
- **Enduro:** the stage changes look striking (snow → sunset → night → fog), and it is a racing game anyone understands. With 9 actions, mapping the keyboard is simple. Driving itself is fairly repetitive.
- **River Raid:** a well-known classic, with more gameplay per second: shooting, fuel management and bridges. With 18 actions, players need fire combined with directions, which is still easy on a keyboard. A "neural River Raid" where you refuel and blow up bridges would make a lively demo.

## 6. Modelling risks
- **Enduro:**
  - Mostly global colour/palette shifts. A diffusion model may blur or mix palettes at stage changes.
  - Night frames are mostly black, so there is little signal to learn from.
  - The perspective road needs consistent geometry, and small distant cars could vanish.
  - The long-range clock (when night arrives) is far longer than any context window. The model must infer it from the current frame (sky colour), which works only within a stage.
- **River Raid:**
  - Scrolling world: the model must invent new river consistently, and the map is the same every time, so it may memorise it, which is fine or even helpful.
  - Small, fast sprites (missile, helicopters) and heavy raw flicker.
  - Hidden state that changes slowly: fuel must follow the gauge over many frames.
  - Bridges and depots appear only a few times in the data, so rare events are poorly covered with v2.
  - 18 actions means more combinations the model must learn.

## 7. Compute on Kaggle 2x T4
Both games use the same 210x160 frames, so the cost per frame of the model is identical (a downscaled 64x64 or 84x84 input is usual). The differences are in the data:
- **Enduro:** about 3328 steps per episode, so collection is cheap. Many hours of footage are easy to record, but it is repetitive. Reaching day 2 would need more policy work, not more GPU time.
- **River Raid:** about 900 steps per episode. Several hours means a few thousand episodes, cheap on CPU. Coverage is capped by how far the policy gets, not by compute.
- Neither game should change the training budget (about 30 GPU-h/week, 12 h per run) in a significant way. More actions (18 vs 9) add only a few parameters to the model's action embedding.

## 8. Atlantis (fallback only)
Atlantis has 4 actions, a fixed screen and the longest-lived policy (about 117 s), and appears novel. But it shows very little variety (5-13 coarse layouts over 8 episodes). It suits a risk-free backup if both main options fail, not a headline demo.

## 9. Open questions
- Will River Raid attempt 3 (the ship-crossing fix) reach 3+ bridges? It is not run yet and needs the user's go-ahead.
- Is a day-2 Enduro policy worth the effort, or are 60 s windows inside day 1 enough?
- Should evaluation windows be fixed to particular stages (Enduro night/fog) or to random start points?
- Is a deeper novelty check (Papers With Code, Google Scholar, YouTube) wanted before going public?
- Is the river map being the same every episode acceptable, or a selling point ("it learned the level")?

## 10. If your team values X, choose Y
- **The lowest data and policy risk, available now:** Enduro.
- **The most visually dramatic scene changes, and a coherence test on palette and lighting:** Enduro.
- **The higher novelty confidence among the scout verdicts:** Enduro (medium-high vs medium).
- **Fewer actions and a simpler player:** Enduro (9 vs 18).
- **Richer, game-like interaction (shooting, fuel, destruction) and a more "alive" demo:** River Raid.
- **Testing hidden-state tracking (the fuel gauge) and a scrolling world:** River Raid.
- **Willingness to spend one more policy attempt for better coverage:** River Raid.
- **A safety net if everything else fails:** Atlantis.
