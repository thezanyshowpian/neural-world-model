# Project updates (read by the user and the CEO)

Every agent that finishes a task appends one entry here: Scouts after each brief, Leads after
each merged ticket or result, the Orchestrator at each milestone step. Newest first.
Format: `### YYYY-MM-DD HH:MM · <agent> · <task>` then 1-4 lines: result, key numbers, file paths.

## Log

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
