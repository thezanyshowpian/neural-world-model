# Task board (owned by the Orchestrator)

Current milestone: M0

| ID | Task | Owner | Status | Attempt | Blocker / notes | Updated |
|---|---|---|---|---|---|---|
| M0-1 | Kaggle 2x T4 smoke test | Orchestrator (P2 role) | done | 1 | both T4s visible, fp16 ~23 TFLOPS each; runs/m0-smoke/notes.md | 2026-12-18 |
| M0-2 | Game shortlist (5 candidates) | P1 + Scout | review | 1 | specs/game-shortlist.md; awaiting user/CEO pick; action counts and flicker to verify in code (ale-py not installed yet) | 2026-12-18 |
| M0-2b | Finalists deep check (River Raid, Enduro, Atlantis): 3 novelty briefs, ALE small tests, policy prototypes | Scouts + p1-data-lead | review | 1 | novelty + ALE checks done and verified; specs/game-finalists.md written; policy prototypes (ticket p1-001) PENDING for next Orchestrator session after coder-spawn fix | 2026-12-18 |
| M0-3 | Game pick | user + CEO | todo | - | M0 closes after this | 2026-12-18 |

Note: the custom agent types were not loaded in this session (started outside the folder), so the Orchestrator ran M0-1 itself and used a general-purpose agent in the P1/Scout role for M0-2.

Status values: todo · in-progress · review · done · blocked · escalated
