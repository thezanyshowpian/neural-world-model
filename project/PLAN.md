# Master plan (owned by the CEO)

## Open decisions (to settle with the user before M0 closes)
- [ ] Game: shortlist from P1 + Scout, final pick by the user
- [ ] Hardware for training and for the demo (sets model sizes, P3 approach, GPU_QUEUE rules)
- [ ] Deadline (sets milestone dates and sweep size)
- [ ] Interactive speed target (default: 15+ FPS on the demo machine)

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
M0, not started (waiting for the open decisions above).
