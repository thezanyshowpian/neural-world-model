# Task board (owned by the Orchestrator)

Current milestone: M0

| ID | Task | Owner | Status | Attempt | Blocker / notes | Updated |
|---|---|---|---|---|---|---|
| M0-1 | Kaggle 2x T4 smoke test | Orchestrator (P2 role) | done | 1 | both T4s visible, fp16 ~23 TFLOPS each; runs/m0-smoke/notes.md | 2026-12-18 |
| M0-2 | Game shortlist (5 candidates) | P1 + Scout | review | 1 | specs/game-shortlist.md; awaiting user/CEO pick; action counts and flicker to verify in code (ale-py not installed yet) | 2026-12-18 |
| M0-2b | Finalists deep check (River Raid, Enduro, Atlantis): 3 novelty briefs, ALE small tests, policy prototypes | Scouts + p1-data-lead | review | 1 | novelty + ALE checks done and verified; specs/game-finalists.md written; policy prototypes p1-001 done and verified (merged e880379; specs/policy-prototypes.md); ranking unchanged Enduro > River Raid > Atlantis | 2026-12-18 |
| M0-2c | p1-001 policy prototypes | p1-data-lead | done | 1 | Enduro night/fog YES; River Raid several bridges NO | 2026-12-18 |
| M0-2d | p1-002 River Raid policy retry (fuel reader, depots, channel centring) | p1-data-lead | partial | 2 | merged 3e2bff4; verified by re-run: bridges 1.88/ep (target 3 NOT met), 6/8 eps >= 60 s (met), fuel reader MAE 2.3; attempt 3 awaits user go-ahead | 2026-12-18 |
| M0-2e | GAME_CHOICE.md (Enduro vs River Raid) for the user and teammates | Orchestrator | done | 1 | project/GAME_CHOICE.md; neutral, no pick | 2026-12-18 |
| M0-4 | Speed benchmark: placeholder U-Nets ~1-50M params, Mac M4 (MPS/CPU) + Kaggle T4, FPS table in specs/runtime.md | p3-runtime-lead | done | 1 | verified: tests 8 pass, Orchestrator MPS re-run within 3%, T4 CSV matches table; 0.05 GPU-h; numbers launch-bound, fp16 slower (optim ticket suggested) | 2026-12-18 |
| M0-5 | Speed tuning: .venv + pinned requirements, fp16 slowdown cause/fix, compile/CUDA graphs/MPS tweaks, full-step sampler timing (s, m), before/after in specs/runtime.md | p3-runtime-lead | in-progress | 1 | user OK via CEO; <=0.3 GPU-h | 2026-12-18 |
| M0-3 | Game pick | user + CEO | todo | - | M0 closes after this | 2026-12-18 |

Note: the custom agent types were not loaded in this session (started outside the folder), so the Orchestrator ran M0-1 itself and used a general-purpose agent in the P1/Scout role for M0-2.

Status values: todo · in-progress · review · done · blocked · escalated
