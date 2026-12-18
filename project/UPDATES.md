# Project updates (read by the user and the CEO)

Every agent that finishes a task appends one entry here: Scouts after each brief, Leads after
each merged ticket or result, the Orchestrator at each milestone step. Newest first.
Format: `### YYYY-MM-DD HH:MM · <agent> · <task>` then 1-4 lines: result, key numbers, file paths.

## Log

### 2026-12-18 · orchestrator · p1-002 verified, GAME_CHOICE.md written
- River Raid retry (attempt 2/3) PARTIAL: re-ran scripted_v2 x8 myself, identical: bridges 2,2,1,2,3,1,1,3 (mean 1.88, target 3 missed); 6/8 eps >= 60 s (met); pixel fuel reader MAE 2.3 vs RAM. Deaths mostly ships after bridge 1. Tests 10 passed.
- project/GAME_CHOICE.md: neutral Enduro vs River Raid comparison for the user's team (Atlantis as fallback).

### 2026-12-18 · research-scout (Tier 3, Haiku) · River Raid mechanics for scripted policy
- Answer: fuel = RAM[55] (CPU 0xB7), player x = RAM[51], needle = yellow pixels ~rows 179-188, cols 93-100 (r=0.989 vs fuel). Env id is `ALE/Riverraid-v5` (not RiverRaid). The river-raid-disasm addresses are ZX Spectrum, not Atari. No published scripted ALE baseline found.
- Brief: project/briefs/2026-12-18-riverraid-mechanics.md · scratch: project/scratch/scout-riverraid/

### 2026-12-18 · orchestrator · p1-001 verified, finalists policy columns filled
- p1-data-lead spawned p1-policy-coder (nested spawn works); merged e880379. Report: specs/policy-prototypes.md.
- Enduro scripted: night + fog reached (YES, clock-driven, also under random); episodes always 3328 steps, day 2 never reached. River Raid scripted: ~894 steps (~60 s), 1 bridge/episode (2 in 2/8) -> NOT several. Atlantis fire_rotation: ~1750 steps, lowest variety.
- Ranking unchanged: Enduro > River Raid > Atlantis. Orchestrator re-ran smoke test (5 passed) and spot episodes; numbers match.

### 2026-12-18 · p1-data-lead · policy prototypes (ticket p1-001) DONE
Scripted/random/fire-rotation policies + coverage metrics in src/p1/policies; 8 episodes per policy; evidence in project/scratch/p1-001/. Follow-ups: day-2-capable Enduro policy, River Raid fuel reader, add pytest to deps.

### 2026-12-18 11:30 · orchestrator · M0 finalists comparison
specs/game-finalists.md: none of River Raid / Enduro / Atlantis has a playable world model, and none is in Atari-100k. Provisional ranking: Enduro > River Raid > Atlantis. Policy columns pending ticket p1-001 (Coder spawn was blocked; escalations/2026-12-18-coder-spawn-blocked.md, resolved by CEO).
### 2026-12-18 10:49 · research-scout · ALE small tests
- Scout (Haiku) measured River Raid (18 actions), Enduro (9), Atlantis (4); all 210x160x3. Random survival: Riverraid ~692 steps, Enduro always 3328 (game-ended), Atlantis ~1227.
- 2-frame max-pool cuts period-2 sprite-cluster flicker from 38-72% of raw frames to 0-3%.
- Brief: project/briefs/2026-12-18-ale-checks.md · scripts/PNGs: project/scratch/ale-checks/

### 2026-12-18 10:49 · research-scout · novelty Enduro
- Verdict: novel as a playable Enduro world model; weak prior art only. No playable/interactive Enduro model or rollout video found.
- Enduro is not in the Atari 100k 26-game set (DIAMOND/IRIS/STORM); it is in DreamerV2's Atari-55 table (1656) and in O-DreamerV3 Enduro curves (arXiv 2602.10044). Only a 2021 VAE student project (bharad96/RL-World-Model) touches Enduro.
- Brief: project/briefs/2026-12-18-novelty-enduro.md

### 2026-12-18 10:49 · research-scout · novelty Atlantis
- Answer: novel for Atlantis specifically; weak prior art. Atlantis is not in the 26 Atari-100k games (DIAMOND Table 1, Claws); no Atlantis world-model demo or video found.
- Brief: project/briefs/2026-12-18-novelty-atlantis.md

### 2026-12-18 · p1-data-lead · policy prototypes (ticket p1-001)
BLOCKED: ticket committed (project/tickets/p1/p1-001.md) but `p1-policy-coder` agent type is not available in this session (Agent tool lists only leads, qa-coder, research-scout). No measurements yet.

### 2026-12-18 · p1-data-lead · River Raid policy v2 (ticket p1-002, merged 3e2bff4)
- scripted_v2 (pixel fuel reader exact vs RAM, MAE 2.26 vs quantisation floor 2.0): bridges mean 1.88 (v1 1.25, random 0.62), 6/8 eps >= 900 steps. Bridge criterion (>= 3) MISSED; survival criterion met.
- Main failure: enemy collisions (30/32 deaths; 7/8 eps lose first life ~step 339 just after bridge 1); fuel-out never; depot refuel only 3 eps. River map is identical across seeds. Report: specs/policy-prototypes.md "River Raid retry (p1-002)"; evidence project/scratch/p1-002/.

### 2026-12-18 · p3-runtime-lead · M0-4 placeholder speed benchmark (ticket p3-001, merged)
- Harness src/runtime/bench/ (5 U-Net sizes 1.1-52.6 M params, 0.66-25 GFLOPs). Results + read-out in project/specs/runtime.md; raw in runs/m0-bench/.
- Forward-only FPS upper bounds: M4 MPS fp32 reaches 15 FPS at 1 step up to xl (52M), at 2-4 steps only up to s (2.5M). T4: xl at 1-2 steps, m at 3, s at 4. T4 ~2x faster than M4 from ~9M params; tied below. No thermal throttling in 60 s on M4.
- Caveats: small sizes launch-bound (flat ~10 ms); fp16 slower than fp32 on both (cause not investigated). GPU-h ~0.05.

### 2026-12-18 · Orchestrator · M0-4 speed benchmark verified
Placeholder U-Nets (1.1M-52.6M params), batch 1, forward only. Largest size at 15 FPS — M4 MPS: 1 step xl, 2-4 steps s (2.5M). T4: 1-2 steps xl, 3 steps m (8.7M), 4 steps s. T4/M4 ratio ~1.0 up to 2.5M params, ~2x from 9M up. No M4 throttling over 60 s. Small sizes are launch-bound; fp16 slower than fp32 on both (unexplained). Verified by re-running MPS (within 3%) and reading T4 raw CSV. Table: project/specs/runtime.md.
