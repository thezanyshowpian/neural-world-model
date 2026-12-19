# Brief: Is there any 2025-2026 playable/interactive neural world model that covers Enduro?
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
No. I found no 2025-2026 playable or interactive neural world model that covers Enduro, and no Enduro rollout video or checkpoint. The closest playable diffusion demo is a community Space Invaders model on Hugging Face, and the nearest Atari-scale work (DIAMOND, Cloning Atari Worlds) does not list Enduro.

## Key details
- Community HF demo `Syed-Masrur-Ahmed/diffusion-space-invaders-demo`: playable diffusion world model (EDM U-Net, 34.5M params, 84x84 RGB, last 8 frames + keypress). Space Invaders only, "only knows the default game mode"; release date not stated. https://huggingface.co/Syed-Masrur-Ahmed/diffusion-space-invaders-demo
- DIAMOND (NeurIPS 2024): playable Atari 100k world models; Enduro is not in the 26-game set. https://github.com/eloialonso/diamond
- Savov et al., "Exploration-Driven Generative Interactive Environments" (CVPR 2025), RetroAct dataset of 975 "virtual environments"; no game list found; Enduro unverified; no playable demo found. https://insait-institute.github.io/GenieRedux
- Generalist transformer WM for Atari (arXiv 2605.08578): 26 Atari games, game list not on abstract page, Enduro not shown; no playable demo. https://arxiv.org/abs/2605.08578
- Cloning Atari Worlds (arXiv 2612.13841, excluded): abstract says "26 Atari games", names none, no Enduro mention; no citations of other Atari WMs listed on the page. https://arxiv.org/abs/2612.13841
- Optimistic World Models (arXiv 2602.10044): Enduro used as a DreamerV3 RL benchmark, not a playable WM. https://arxiv.org/html/2602.10044
- Our own repo (thezanyshowpian/neural-world-model) surfaced in search as a project "aiming at Enduro"; this is internal, not prior art.

## Sources
Listed inline above. Other hits (no Enduro WM): DreamerV2 https://arxiv.org/pdf/2010.02193 ; DART https://arxiv.org/pdf/2406.01361 ; GenieRedux repo https://github.com/insait-institute/GenieRedux ; Genie 2 https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/

## Queries run (21)
1. Enduro world model Atari neural playable (extended) 2. Enduro diffusion world model Atari 3. Atari diffusion world model playable interactive 2026 (extended) 4. DIAMOND diffusion world model follow-up Atari games 2026 arXiv 5. Atari-57 generative world model all games action-conditioned video prediction 6. neural game engine Atari generated frames interactive demo 7. github Atari world model diffusion Enduro checkpoint 8. huggingface Atari world model Enduro 9. Enduro Atari neural network dream video youtube world model 10. Atari world model 2025 arXiv transformer generates gameplay many games playable (extended) 11. Genie interactive world model Atari games generated playable 12. paperswithcode Atari world model Enduro benchmark video prediction 13. world model Atari 2600 games Enduro River Raid candidate action-conditioned 14. Atari neural simulator emulator replacement diffusion transformer 2026 interactive playable demo (extended) 15. "Enduro" "world model" arXiv 2026 driving Atari racing generative (extended) 16. Exploration-Driven Generative Interactive Environments Savov CVPR 2025 games Doom Atari. Fetches: arXiv 2605.08578, arXiv 2612.13841, HF Space Invaders demo, GenieRedux page, CVPR PDF (403, not retrieved).

## Confidence
Med. Search-only, no crawl of GitHub/HF/YouTube listings. Not verified: full game list of RetroAct (Savov) and 2605.08578; Savov CVPR PDF blocked (403); YouTube not directly searched; Papers With Code not reachable via search; StateSpaceDiffuser (a DIAMOND follow-up named in arXiv 2606.00133) not found on its own.
