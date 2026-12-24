# Game shortlist: Atari/ALE games with no published world model
Date: 2026-12-18 · Author: p1-data-lead (+ research-scout pass) · Status: candidates only, team picks

## Exclusions applied
- 26 Atari-100k games (all have pretrained, playable DIAMOND world models): https://github.com/eloialonso/diamond , https://arxiv.org/abs/2405.12399
- DOOM (GameNGen https://arxiv.org/abs/2408.14837; PlayGen https://arxiv.org/abs/2412.00887), CS:GO (DIAMOND csgo branch), Super Mario Bros (PlayGen, MarioVGG).
- Space Invaders: excluded as a primary pick because Oh et al. 2015 published showcased action-conditional frame predictions for it (with Seaquest, Freeway, Qbert, MsPacman): https://arxiv.org/abs/1507.08750 . Not diffusion and not interactive, but it is game-specific prior art.

## Prior-art tiers (be honest)
- Strong: a showcased/playable generative pixel world model of that specific game (DIAMOND Atari-100k, GameNGen, PlayGen, Oh et al. 2015 games). None found for the candidates below.
- Weak: the game is one of the Atari-57 used by DreamerV3 (https://arxiv.org/abs/2301.04104) and similar 57-game RL benchmarks. Those train latent world models on every game, so "no world model ever trained" is false for all candidates. What is true: no paper/demo showcases a playable diffusion/pixel world model of them. Claims in the writeup should say "first showcased interactive diffusion world model of X", not "first world model".
- STORM/TWM/IRIS/Delta-IRIS evaluate on Atari-100k (already excluded): https://arxiv.org/abs/2310.09615 , https://arxiv.org/abs/2303.07109 , https://arxiv.org/abs/2209.00588 , https://arxiv.org/abs/2406.19320 . Genie (https://arxiv.org/abs/2402.15391) uses 2D platformer videos, Oasis is Minecraft: not Atari.

## Searches run
Web searches for diffusion/world-model/playable/neural-engine + "Space Invaders", "Skiing", "Enduro", "Bowling", "Tennis", "Atlantis"; DIAMOND community forks. Results returned only DIAMOND, GameNGen, PlayGen, Oh et al. 2015, iVideoGPT, and arXiv 2502.07825 (Atari experiments on Breakout/BattleZone only). Nothing game-specific for the candidates. Absence of evidence: GitHub/YouTube hobby demos were not exhaustively searched.

## Comparison
| Game | ALE env id | Minimal actions | Visual complexity | Visible state | Demo appeal | Main risks |
|---|---|---|---|---|---|---|
| Skiing | ALE/Skiing-v5 | 3 | Low: white slope, flags, trees, skier | Timer/gates counter (no lives) | Medium: smooth scrolling, crashes into trees | Reward only at end of run (sparse, for RL data); random play mostly crashes, need scripted gate-seeking policy; timer digits must be learned |
| Bowling | ALE/Bowling-v5 | 6 | Very low: lane, ball, 10 pins | Score per frame, frame number | Medium: pin-collision physics is a nice test | Long idle stretches; pin scatter is stochastic-looking; low variety |
| Enduro | ALE/Enduro-v5 | 9 | Medium: road, cars, day/night/fog colour cycles | Odometer, cars-left counter, day | High: day/night transitions look impressive | Need decent driver to reach later days/weather; many states unseen with random play |
| Atlantis | ALE/Atlantis-v5 | 4 | Low-medium: city, 3 guns, flying ships | Score; city installations as "lives" | Medium-high: shooting + explosions | Fixed-camera; episodes can be very long; random play survives a while (good for data) |
| Tennis | ALE/Tennis-v5 | 18 | Low: court, 2 players, ball + shadow | Game/set score | Medium | Large action set; random play stalls (known agent "freeze" exploit); ball/shadow depth ambiguity |

Env ids per Gymnasium/ALE docs: https://ale.farama.org/environments/ (each game page lists the minimal action set; action counts above are from ALE minimal sets and should be re-verified with `env.unwrapped.get_action_meanings()` before committing).

## Notes for P1
- Random-policy coverage: Atlantis and Bowling are OK; Skiing and Enduro need a scripted policy; Tennis needs one too.
- Flicker: none of the five is known for heavy sprite flicker, unverified (check by recording 1k frames with frameskip 4).
- All are in DreamerV3's Atari-57 suite (weak prior art) per its appendix.

## Confidence
Medium. Strong-prior-art absence is based on limited web searches; hobbyist demos could exist. Action counts from memory of ALE minimal sets, to verify in code.
