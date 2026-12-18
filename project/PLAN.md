# Master plan (owned by the CEO)

## Open decisions (to settle with the user before M0 closes)
- [ ] Game: shortlist from P1 + Scout, final pick by the user
- [x] Hardware: train on Kaggle 2x T4, demo on MacBook Air M4 24 GB (see GPU_QUEUE.md)
- [ ] Deadline (sets milestone dates and sweep size)
- [ ] Interactive speed target: 15 FPS (= native game speed at frameskip 4). Demo is a recorded video and possibly remote access; each may use whichever hardware looks best (T4 or M4). Target hardware to be fixed after the M0 speed benchmark (Mac M4 vs Kaggle T4).

## Milestones
| # | Milestone | Main owner | Acceptance criteria | Target date |
|---|---|---|---|---|
| M0 | Game chosen and confirmed new; hardware fixed | P1 + CEO | Novelty check brief; decisions logged | TBD |
| M1 | Dataset recorded + dataset spec | P1 | specs/dataset.md; >= several hours of play; coverage report; held-out test split | TBD |
| M2 | Baseline model rolls out 10 s on the new game | P2 | specs/model_api.md; checkpoint; 10 s rollout video | TBD |
| M3 | Coherence metric defined; baseline measured over 60 s | P4 | specs/metrics.md signed off; harness; baseline curves | TBD |
| M4 | Size x denoising-steps sweep done; trade-off curve plotted | P2 + P3 + P4 | runtime table; sweep analysis with uncertainty | TBD |
| M5 | Smallest model coherent for 60 s runs at >= target FPS in the player | P2 + P3 | playable demo; FPS and coherence verified | TBD |
| M6 | Demo video + write-up | temp-demo | video, slides/write-up | TBD |

## Current milestone
M0 is ACTIVE. Tasks:
1. Kaggle smoke test (P2 via p2-experiment-runner): push a tiny private kernel on 2x T4 that
   prints torch/CUDA versions, both GPUs, and a short fp16 matmul benchmark per GPU; pull the
   output; record it in GPU_QUEUE.md. Accept: both T4s visible, output saved under runs/m0-smoke/.
2. Game shortlist (P1, with Scout briefs): 3-5 candidate games available in Gymnasium/ALE that
   have NO published world model; for each: novelty evidence with links, action set size,
   visual complexity, visible state (score/lives), why it would make a good demo, risks.
   Write project/specs/game-shortlist.md. The user picks the game with the CEO; do not pick.
M0 closes when the game is picked and both tasks are accepted.
