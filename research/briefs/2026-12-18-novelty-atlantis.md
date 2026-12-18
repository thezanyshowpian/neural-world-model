# Brief: Does a playable/interactive world model of Atari Atlantis (ALE/Atlantis-v5) already exist?
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Verdict: **novel for Atlantis specifically; weak prior art overall.** I found no playable, interactive or rollout-video world model of Atlantis from DIAMOND, GameNGen-style work, Genie, IRIS, STORM, Claws, forks, HF, or YouTube. Atlantis is not one of the 26 Atari-100k games, so none of the standard world-model papers evaluate it; the generic "Atari diffusion world model" category is taken (DIAMOND, NeurIPS 2024). Absence was checked with limited search, so treat "novel" as provisional.

## Key details
- Atari-100k's 26 games (DIAMOND Table 1, also used by Claws) exclude Atlantis: Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout, ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull, KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown.
- DIAMOND playable Atari models (`python src/play.py --pretrained`) cover the 100k set; project page shows Boxing, Asterix, Breakout, RoadRunner demos; no Atlantis mention.
- Claws (Dec 2025, "Cloning Atari Worlds") is a learned neural simulator (Transformer, not diffusion) on the same 26 games; no Atlantis.
- Atlantis appears in Atari-57 / 200M-frame results (e.g. DreamerV3 table, MuZero-era tables), not Atari-100k. Per-game numbers not verified.
- SimPLe (pixel-space next-frame model) discusses Atlantis as a hard visual case (small bullets vanish); rollouts not confirmed.
- Gotcha: the 26-game list is the usual reference for "Atari-100k"; a claim of "first Atari-100k world model on Atlantis" would be misleading.

## Sources
- DIAMOND arXiv HTML, Table 1 (26 games): https://arxiv.org/html/2405.12399v2
- DIAMOND project page: https://diamond-wm.github.io
- DIAMOND repo (README, no Atlantis): https://github.com/eloialonso/diamond
- DIAMOND HF checkpoints (no Atlantis listed): https://huggingface.co/eloialonso/diamond
- Claws, Cloning Atari Worlds (26 games, no Atlantis): https://arxiv.org/html/2612.13841
- DreamerV3 (Atari-57 table incl. Atlantis, from search snippet only): https://arxiv.org/pdf/2301.04104
- SimPLe (Atlantis bullet remark, from search summary only): https://arxiv.org/pdf/1903.00374
- IRIS 26-game statement: https://arxiv.org/pdf/2209.00588v2.pdf

## Searches with no Atlantis-specific result
"Atlantis Atari world model diffusion neural game engine"; "github atlantis atari world model diffusion"; "Atlantis Atari diffusion world model youtube OR huggingface demo"; "\"Atlantis\" world model arXiv 2025/2026 Atari playable"; "Atari 100k DIAMOND per-game Atlantis" (only HyperAI leaderboard value 978200, model unnamed, likely not DIAMOND); STORM/IRIS/TWM per-game tables (not located); GameNGen, Genie, DOOM-style neural engines not searched for Atlantis specifically (none are Atari games).

## Confidence
Medium-high that no Atlantis world model is published in the searched sources; medium on the Atari-57 Atlantis rows (search snippet only). Not verified: per-game Atlantis scores for DIAMOND/STORM/IRIS/Dreamer; YouTube and GitHub forks (search index is limited); whether DIAMOND's `src/` game list includes Atlantis outside the paper's 26 games (not checked in repo code).
