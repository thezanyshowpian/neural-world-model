# Brief: Which ALE games lack a published (showcased) world model?
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Opus (p1-data-lead acting as scout)

## Answer
Five candidates with no showcased game-specific world model found: Skiing, Bowling, Enduro, Atlantis, Tennis. All are in the Atari-57 suite, so Dreamer-style RL papers have trained latent world models on them (weak prior art); none has a published playable or showcased pixel/diffusion model. Space Invaders was dropped because Oh et al. 2015 showcased action-conditional predictions for it.

## Key details
- Minimal actions: Skiing 3, Atlantis 4, Bowling 6, Enduro 9, Tennis 18 (verify via get_action_meanings).
- Skiing/Enduro/Tennis need a scripted policy for state coverage; Atlantis/Bowling tolerate random play.
- Excluded: Atari-100k 26 (DIAMOND), DOOM, CS:GO, Super Mario Bros (PlayGen), Space Invaders.
- Wording for claims: "first showcased interactive diffusion world model of X", not "first world model".
- Full table: project/specs/game-shortlist.md

## Sources
- https://github.com/eloialonso/diamond , https://arxiv.org/abs/2405.12399
- https://arxiv.org/abs/2408.14837 (GameNGen), https://arxiv.org/abs/2412.00887 (PlayGen)
- https://arxiv.org/abs/1507.08750 (Oh et al. 2015)
- https://arxiv.org/abs/2301.04104 (DreamerV3, Atari-57)
- https://ale.farama.org/environments/

## Confidence
Medium; not verified: hobbyist GitHub/YouTube demos, exact action counts, flicker.
