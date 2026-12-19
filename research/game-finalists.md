# Game finalists: River Raid vs Enduro vs Atlantis (M0)

Owner: Orchestrator · 2026-12-18 · Status: policy columns filled from p1-001 (specs/policy-prototypes.md), verified by Orchestrator.
The user and CEO pick the game; this document does not.

Sources: briefs/2026-12-18-novelty-{riverraid,enduro,atlantis}.md, briefs/2026-12-18-ale-checks.md,
sample frames + scripts in project/scratch/ale-checks/. ALE 0.12.1, v5 defaults (frameskip 4, sticky 0.25).

## Comparison
| | River Raid (`ALE/Riverraid-v5`) | Enduro (`ALE/Enduro-v5`) | Atlantis (`ALE/Atlantis-v5`) |
|---|---|---|---|
| Playable world model exists? | No. Only FAE (arXiv 2508.11836): a program-based, non-neural model, not playable | No. Only a 2021 student VAE project (github.com/bharad96/RL-World-Model), not playable | No |
| In Atari-100k (DIAMOND/IRIS/STORM)? | No | No | No |
| Appears in Atari-57-style tables (Dreamer etc.) | yes (per-game numbers not verified) | yes (DreamerV2 table; Optimistic WM arXiv 2602.10044 curves) | yes (DreamerV3, numbers not verified) |
| Novelty verdict (Scout) | weak prior art, medium confidence | novel as playable, med-high (re-checked 2026-12-20: Claws 2612.13841 excludes Enduro) | novel, medium-high |
| Minimal actions | 18 | 9 | 4 |
| Obs | 210x160x3 | 210x160x3 | 210x160x3 |
| Raw flicker (heuristic) | 71.8% of frames | 38.3% | 70.4% |
| After 2-frame max-pool | 0.85% | 2.65% | 0% |
| Random survival, 5 seeds (agent steps, ~s) | mean 692 (587-1006), ~46 s | always 3328 (~222 s), score 0 | mean 1227 (1005-1587), ~82 s |
| Random score | ~1270 | 0 | ~16,120 |
| On-screen state | score, fuel gauge, lives | odometer, day, cars-left | score only (installations = implicit lives) |
| Content variety | scrolling procedurally varied river, bridges, fuel depots, several enemy types | road, traffic, day/night/fog/snow colour cycles | fixed screen, city, 3 guns, attacking ships |
| Scripted policy: survival / coverage (8 eps, cap 5000) | 894 steps (721-1037), ~60 s, score 1796; ph16 union 4874 vs random 4246 | 3328 steps always (~222 s, day-1 clock expiry), 15 net cars (1-53); ph16 union 9261 vs random 4637 | fire_rotation 1750 steps (~117 s), score 27,362; ph16 union 2335, only 13 coarse layouts |
| Key stage reached | bridges: NO, not several. 1 per episode (~step 240), 2nd in 2/8 eps (reward==500 detection, frame-validated) | night/fog: YES, both, every episode (snow 768, dusk ~1280, night 1792, fog 2304); clock-driven, random reaches them too; day 2 never reached | n/a |

Orchestrator verification: re-ran action counts and 2 random episodes per game (Riverraid 662/466,
Enduro 3328/3328, Atlantis 1267/1693 steps, consistent with the brief); inspected the River Raid and
Atlantis sample frames (HUD as stated); checked the Atari-100k game list (none of the three in it).

## Evidence-based ranking (provisional, after p1-001 policy data)
1. **Enduro** (stays first): night and fog confirmed reached (Orchestrator viewed
   scratch/p1-001/enduro_scripted_palettes_first_seen.png and re-ran 2 episodes). The scripted
   policy doubles frame coverage over random. Risks: episodes always end at 3328 steps because the
   day-1 car quota is never met, so day 2+ is untested; night starts ~120 s in, so 60 s eval
   windows must start mid-episode to cover it. A better (day-2 capable) policy is a follow-up.
2. **River Raid** (stays second): the move-to-first condition failed. The scripted policy only
   just reaches ~60 s mean and passes 1 bridge (2 in 2/8 episodes); it beats random by ~30%.
   Dataset would need a much stronger policy for bridge/scroll variety.
3. **Atlantis** (third): cheapest and longest-lived data (fire_rotation ~117 s), but the
   lowest variety by far (5-13 coarse layouts over 8 episodes).

Orchestrator re-verification of p1-001: smoke test 5 passed on main (e880379); re-ran Enduro
scripted x2 (3328 steps, score 10-11) and River Raid scripted x3 (816-1035 steps, bridges 1/1/2),
consistent with the report.

## Caveats
Flicker is a pixel heuristic without sprite segmentation. Per-game Dreamer scores are not
verified. The novelty searches are thorough but not exhaustive: YouTube and GitHub code
search were partial.
Re-check 2026-12-20 (briefs/2026-12-20-cloning-atari-worlds.md, briefs/2026-12-20-enduro-wm-sweep.md):
Cloning Atari Worlds (arXiv 2612.13841, Transformer + renderer, not diffusion) covers the 26
Atari-100k games without Enduro. No other 2025-2026 playable Enduro world model was found.
Claim wording: "To our knowledge, no playable neural world model of Atari Enduro had been
published as of December 2026."

