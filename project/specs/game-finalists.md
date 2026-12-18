# Game finalists: River Raid vs Enduro vs Atlantis (M0)

Owner: Orchestrator · 2026-12-18 · Status: policy columns PENDING (ticket p1-001, next Orchestrator session).
The user and CEO pick the game; this document does not.

Sources: briefs/2026-12-18-novelty-{riverraid,enduro,atlantis}.md, briefs/2026-12-18-ale-checks.md,
sample frames + scripts in project/scratch/ale-checks/. ALE 0.12.1, v5 defaults (frameskip 4, sticky 0.25).

## Comparison
| | River Raid (`ALE/Riverraid-v5`) | Enduro (`ALE/Enduro-v5`) | Atlantis (`ALE/Atlantis-v5`) |
|---|---|---|---|
| Playable world model exists? | No. Only FAE (arXiv 2508.11836): a program-based, non-neural model, not playable | No. Only a 2021 student VAE project (github.com/bharad96/RL-World-Model), not playable | No |
| In Atari-100k (DIAMOND/IRIS/STORM)? | No | No | No |
| Appears in Atari-57-style tables (Dreamer etc.) | yes (per-game numbers not verified) | yes (DreamerV2 table; Optimistic WM arXiv 2602.10044 curves) | yes (DreamerV3, numbers not verified) |
| Novelty verdict (Scout) | weak prior art, medium confidence | novel as playable, med-high | novel, medium-high |
| Minimal actions | 18 | 9 | 4 |
| Obs | 210x160x3 | 210x160x3 | 210x160x3 |
| Raw flicker (heuristic) | 71.8% of frames | 38.3% | 70.4% |
| After 2-frame max-pool | 0.85% | 2.65% | 0% |
| Random survival, 5 seeds (agent steps, ~s) | mean 692 (587-1006), ~46 s | always 3328 (~222 s), score 0 | mean 1227 (1005-1587), ~82 s |
| Random score | ~1270 | 0 | ~16,120 |
| On-screen state | score, fuel gauge, lives | odometer, day, cars-left | score only (installations = implicit lives) |
| Content variety | scrolling procedurally varied river, bridges, fuel depots, several enemy types | road, traffic, day/night/fog/snow colour cycles | fixed screen, city, 3 guns, attacking ships |
| Scripted policy: survival / coverage | PENDING (p1-001) | PENDING | PENDING (random baseline above) |
| Key stage reached | bridges passed: PENDING | night/fog reached: PENDING | n/a |

Orchestrator verification: re-ran action counts and 2 random episodes per game (Riverraid 662/466,
Enduro 3328/3328, Atlantis 1267/1693 steps, consistent with the brief); inspected the River Raid and
Atlantis sample frames (HUD as stated); checked the Atari-100k game list (none of the three in it).

## Evidence-based ranking (provisional, before policy data)
1. **Enduro**: strongest novelty and a clear coherence test, because the day/night/fog colour
   stages are a global state the model must keep over 60 s. It has a mid-size action set
   (9 actions) and a rich HUD. Risk: random play never passes a car (score 0, fixed 3328-step
   episode), so the dataset depends entirely on the scripted policy reaching later stages.
   p1-001 decides this.
2. **River Raid**: richest scrolling content and best demo appeal, and the fuel gauge is a
   continuous state that makes long-horizon drift visible. Risks: 18 actions, the heaviest raw
   flicker, short random episodes (~46 s), and weak prior art from a program-based model (FAE).
3. **Atlantis**: lowest risk, with 4 actions, no flicker after max-pool, and random play scores
   and survives well. It has the least visual and state variety: a fixed screen with score only.
   That makes it the easiest "small model" win but the weakest 60 s coherence showcase.

The ranking could flip: if p1-001 shows the Enduro policy can't reach night/fog, Enduro drops
below River Raid. If River Raid's policy passes several bridges and survives 60 s or more,
River Raid moves to first.

## Caveats
Flicker is a pixel heuristic without sprite segmentation. Per-game Dreamer scores are not
verified. The novelty searches are thorough but not exhaustive: YouTube and GitHub code
search were partial.
