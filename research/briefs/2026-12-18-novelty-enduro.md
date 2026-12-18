# Brief: Does a playable Enduro world model already exist, and how prominent is Enduro in world-model papers?
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Verdict: **novel as a playable diffusion/neural world model of Enduro; weak prior art only.** I found no playable or interactive world model of Enduro (diffusion, transformer, or hobby demo), and no Enduro rollout videos. Enduro is absent from the Atari 100k benchmark (DIAMOND, IRIS, STORM, TWM, SimPLe all use the 26-game set) but appears in the Atari-55/57 suites used by DreamerV2/V3-family papers, and in one 2021 student VAE project.

## Key details
- Atari 100k = 26 games; Enduro not among them. DIAMOND Table 1 list: Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout, ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull, KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown. [arxiv.org/html/2405.12399]
- DIAMOND pretrained Atari models (HF `eloialonso/diamond`, `atari_100k/`) cover the 26 Atari-100k games; no Enduro checkpoint found. `python src/play.py --pretrained` is the playable entry point. [github.com/eloialonso/diamond] [huggingface.co/eloialonso/diamond]
- DreamerV2 (Atari-55 suite): Enduro is in the per-game table (Table K.1), DreamerV2 = 1656, Rainbow 2200, IQN 2203. Read via a secondary summariser, so re-check the table. [ar5iv.labs.arxiv.org/html/2010.02193]
- Optimistic World Models (arXiv 2602.10044, Feb 2026) show Enduro learning curves for DreamerV3 vs O-DreamerV3 over 40M steps (Fig. 1b). Dense-reward example. [arxiv.org/html/2602.10044]
- RL-World-Model (bharad96, 2021 NTU student project): VAE on ~2,500 Enduro episodes (~11M frames); opponent cars unreliable; no playable model; code now wired to Boxing. [github.com/bharad96/RL-World-Model]
- Not verified: IRIS/STORM/TWM Enduro scores (not in 26-game sets, so none expected); Cloning Atari Worlds (arXiv 2612.13841) uses 26 games, list not confirmed.

## Sources
- DIAMOND: https://arxiv.org/html/2405.12399 ; https://github.com/eloialonso/diamond ; https://huggingface.co/eloialonso/diamond/tree/main/atari_100k
- DreamerV2: https://ar5iv.labs.arxiv.org/html/2010.02193
- Optimistic World Models: https://arxiv.org/html/2602.10044
- RL-World-Model: https://github.com/bharad96/RL-World-Model
- Claws: https://arxiv.org/abs/2612.13841
- Transformer WM scale study: https://arxiv.org/abs/2605.08578 (26 games, no Enduro shown)

## Searched, no Enduro hit
Enduro + world model / diffusion / neural engine / playable / demo (web, extended); GitHub DIAMOND forks and "enduro diffusion"; Hugging Face Enduro checkpoints; YouTube-style queries; DIAMOND HF folder listing (no Enduro); STORM/TWM/IRIS/DreamerV3 Atari-100k per-game tables (not fetched in full). Not searched: Genie/IRIS appendices in full, Papers With Code, Kaggle, Google Scholar directly.

## Confidence
Med-high for "no playable Enduro world model found" (search-only, no exhaustive crawl); high that Enduro is outside Atari 100k; med for DreamerV2 score (secondary read).
