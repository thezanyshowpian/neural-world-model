# Brief: What is "Cloning Atari Worlds" (arXiv 2612.13841), and is it a playable Enduro world model?
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Not a diffusion model and not an Enduro model. "Cloning Atari Worlds: Learning Games in the Weights" (Claws; Xia, Naderi, Lu, Chen, UC Davis) is a neural Transformer dynamics model plus a per-pixel renderer, trained on 26 Atari games. Enduro is not in the paper: a full-HTML text search returned 0 hits for "Enduro". It does not constitute an Enduro world model, and the paper gives no FPS or real-time numbers. Code is "soon" per the project page, and no weights are linked.

## Key details
- Dynamics: 8-layer Transformer, d=512, ~34M params (38.4M Battle Zone); renderer ~8.6–10.7M params; Freeway renderer is DiT-style 42.5M (§3, Appendix B). "Diffusion" appears only in related work, not in the model.
- Anti-drift: "Digital Regeneration" (§3.2) re-commits each predicted byte to argmax of 256 values and feeds only that integer back; no earlier frames are used.
- Games: 26 Atari-100k games (Table 1). Enduro absent from Tables 1, 2, 4 and all appendices (Appendices A–M read in full).
- Metrics: state exactness (step and whole episode), pixel-exact, whole-episode exact under external agents (93.4%, 17,290 episodes; Table 1). Coherence-over-time: §4.2 and Appendix F compare to DIAMOND/IRIS, which lose game state at median 4.7 s and 2.0 s on 48 episodes; Claws keeps state in 47 of 48.
- Noise-injection robustness (Appendix I, 24 models, σ ∈ {0.4, 0.6, 0.8}); flip-proxy vs hard-feedback survival Pearson r = 0.96.
- Compute: only training time quoted, "single RTX 5090" (§4.4, Table 11). No inference FPS.
- Demo: project page https://sailab.ai/cloning-atari-worlds/ (200 OK) with "Play Live" button and "Paper Code · soon". The paper's own link https://sailab.ai/claws redirects to the same site. No GitHub repo or HF weights found (github.com/sailab-ai 200 but no Claws repo confirmed; huggingface.co/papers/2612.13841 404).

## Sources
- Paper HTML: https://arxiv.org/html/2612.13841 (full text checked via curl, 99k chars)
- Abstract: https://arxiv.org/abs/2612.13841
- Project page: https://sailab.ai/cloning-atari-worlds/ (and https://sailab.ai/claws)
- Local copies: /private/tmp/claude-501/s/885396050809/scratchpad/claws/paper.txt, sailab.html

## Confidence
High on architecture, game list, Enduro absence (full-text check), and the "code soon" status. Med on FPS/real-time: not reported, so not verifiable from the paper. Not verified: whether the live browser demo runs Enduro (the page lists Seaquest, Boxing and others only in the excerpts I saw); whether a code repo appears later.
