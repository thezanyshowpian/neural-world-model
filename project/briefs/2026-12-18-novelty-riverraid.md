# Brief: Is a River Raid (ALE/Riverraid-v5) world model already taken?
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Verdict: **weak prior art**. I found no neural, diffusion, or playable learned world model of River Raid. The only learned River Raid world model is a non-neural program-extraction paper (FAE, 2025), which is an academic prior art to cite, not a taken niche. River Raid is absent from the Atari 100k 26-game set used by SimPLe, IRIS, DIAMOND and most successors, so no published DIAMOND/IRIS/STORM rollout videos for it were found.

## Key details
- **FAE (Finite Automata Extraction, arXiv 2508.11836, 2025):** learns world models as programs from gameplay video; River Raid and Pac-Man; data recorded from the Atari gym env; one training video, one test video; compared with GameGAN and Game Engine Learning. Not interactive/playable as a neural model; no code or project page given in the text. Edited-program "power-up" variant shown as screenshots. https://arxiv.org/html/2508.11836
- **Atari 100k 26-game set (no River Raid):** Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout, ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull, KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown. Verified in DIAMOND Table 1 (https://arxiv.org/html/2405.12399v2) and IRIS Table 1 (https://arxiv.org/html/2209.00588).
- **DIAMOND repo:** README uses Breakout as the example; pretrained Atari models fetched from HF `eloialonso/diamond`; no River Raid mention. https://github.com/eloialonso/diamond
- **Hobby diffusion Atari demos exist for other games:** Space Invaders (8-frame context + action) https://huggingface.co/Syed-Masrur-Ahmed/diffusion-space-invaders-demo ; Ms. Pac-Man https://huggingface.co/jgalego/ms-pacman-world-model . Neither is River Raid.
- **River Raid RL/imitation work (not world models):** https://github.com/masoudhassani/river_raid (PPO, own recreation); Diels thesis https://lirias.kuleuven.be/retrieve/76d1e35e-b9d8-480f-9cb9-3c6ca65e2ec8
- **Not found:** Dreamer (V1-3), IRIS, STORM, TWM per-game River Raid numbers (not verified; DreamerV3 Atari-57 suite likely includes it but I could not read the per-game table).

## Sources
- https://arxiv.org/html/2508.11836 (FAE River Raid section)
- https://arxiv.org/html/2405.12399v2 (DIAMOND Table 1)
- https://arxiv.org/html/2209.00588 (IRIS Table 1)
- https://github.com/eloialonso/diamond
- https://huggingface.co/Syed-Masrur-Ahmed/diffusion-space-invaders-demo
- https://huggingface.co/jgalego/ms-pacman-world-model
- https://github.com/masoudhassani/river_raid
- https://arxiv.org/pdf/2301.04104 (DreamerV3, per-game table not read)

## Confidence
Med. Searches run with no River Raid world-model hit: "River Raid Atari world model diffusion"; "Riverraid world model neural game engine github"; "river raid diffusion" YouTube/HF demo queries; "River Raid world model arXiv 2025/2026"; Atari-100k + Riverraid rollout video. Not verified: Dreamer/STORM/TWM/IRIS full-57 per-game River Raid scores; YouTube not directly searchable; GitHub code search not run; 2026 papers only lightly covered (one extended search). Arxiv 2612.13841 (Cloning Atari Worlds) covers 26 games, River Raid not seen in abstract; full list not read.
