# Workflow rules (single source of truth)

## 1. Roster
| Tier | Agent | Model / effort | Spawned by | May spawn |
|---|---|---|---|---|
| 0 | CEO: the user's planning session (outside this folder) | Opus 5.5, low/medium | the user | Orchestrator session; defines Temporary Specialists |
| 1 | `orchestrator`: main agent of any session opened in this folder | Sonnet 5.5, high | CEO / user | Leads, `qa-coder`, `research-scout`, approved temps |
| 2a | `p1-data-lead`, `p2-model-lead` (Opus), `p3-runtime-lead`, `p4-eval-lead` | Sonnet 5.5, medium | Orchestrator | their own pillar's team only |
| 2b | P1: `p1-env-coder`, `p1-policy-coder`, `p1-pipeline-coder` | Sonnet, medium | p1-data-lead | nothing |
| 2b | P2: `p2-arch-coder`, `p2-train-coder`, `p2-rollout-coder`, `p2-experiment-runner` (Haiku) | | p2-model-lead | nothing |
| 2b | P3: `p3-optim-coder`, `p3-player-coder`, `p3-bench-coder` | Sonnet, medium | p3-runtime-lead | nothing |
| 2b | P4: `p4-metrics-coder`, `p4-harness-coder`, `p4-analyst` | Sonnet, medium | p4-eval-lead | nothing |
| 2 | `qa-coder` (shared) | Sonnet, medium | Orchestrator | nothing |
| - | `explainer` (the user's teacher; read-only except project/explainer/) | Sonnet, medium | Orchestrator after each step; CEO on the user's request | nothing |
| 3 | `research-scout` (web research + small local tests) | Haiku, medium | Orchestrator | nothing |
| 2 | Temporary Specialists `temp-*` | Sonnet, medium (default) | Orchestrator, after CEO approval | nothing |

What the platform enforces (.claude/settings.json and agent `tools`): nesting depth 2 below the Orchestrator (Coders cannot spawn); at most 6 subagents at
once; Coders, QA, Runner, Analyst and Scouts have no Agent tool. What only these rules enforce:
the Orchestrator spawning only Leads / qa-coder / Scouts / approved temps (an `Agent(...)`
allowlist on the main agent hides every other type from nested agents too, so Leads could not
spawn Coders; see escalations/2026-12-18-coder-spawn-blocked.md), a Lead spawning only its own pillar's agents, file ownership, and who talks to whom.

## 2. Communication
| Path | Rule |
|---|---|
| CEO -> Orchestrator | PLAN.md, DECISIONS.md, roster changes |
| Orchestrator -> Lead | Tasks (format §4) with research excerpts pasted in |
| Lead -> Coder | Tickets only (project/tickets/<pillar>/) |
| Coder / Runner / Analyst -> Lead | Return format §4 |
| Lead -> Orchestrator | Return format §4; requests for research, cross-pillar changes |
| Scout -> Orchestrator | Brief in project/briefs/ (never to Leads or Coders) |
| Lead <-> Lead, Coder <-> Coder | Never directly. Shared interfaces change via the Orchestrator and project/specs/ |
| Orchestrator -> CEO | Escalations (project/escalations/) and milestone reports |

## 2b. Updates file and test sizes
- project/UPDATES.md is the one place the user and CEO follow progress. Scouts, Leads and the
  Orchestrator append an entry after each finished task (format inside the file). Coders
  report to their Lead; the Lead writes the entry.
- Small tests (CPU, ~5 min, throwaway, under project/scratch/) may be run by Research Scouts.
  Bigger tests (policies, multi-file code, long or GPU runs) are Coder work, assigned through
  the pillar Lead.

## 2c. Explainer
After each finished step (a pillar task accepted or a milestone step), the Orchestrator
dispatches `explainer` with the step name; it appends a plain-language summary to
project/explainer/SUMMARIES.md. Digests (automatic, never wait to be asked): after every significant job, dispatch
`explainer` with DIGEST and the list of jobs since the last digest. A job is significant when
it is: a milestone step accepted, a result that bears on an open decision (game, hardware,
FPS target, model sizes, metrics), an escalation resolved, or a training / eval / sweep run
finished. Otherwise digest after every 3 finished tasks. The CEO session does the same for
work it handles itself. Index: project/explainer/digests/README.md.
When the user writes DEEP about a topic, the CEO session runs
the explainer in DEEP mode (project/explainer/deep/).

## 3. Concurrency caps
Global: 6 agents working at once (platform-enforced). P1: 2 Coders. P2: 3 Coders + Runner.
P3: 3 Coders. P4: 2 Coders + Analyst. In practice 1-2 pillars are active at a time.

## 4. Formats
Task (Orchestrator -> Lead): Goal · Inputs (files, research excerpts with links) ·
Deliverable (exact paths) · Acceptance criteria (measurable) · Budget (time / compute) ·
Attempt N of 3.

Ticket (Lead -> Coder): see project/templates/ticket.md. Must list OWNED FILES.

Return (anyone -> their manager): Status (done / partial / blocked) · Artifacts (paths,
branches, commits) · Key numbers · Problems and risks · Suggested next step.

## 5. Git
- `main` is the integration branch. Leads commit specs and tickets on main BEFORE Coders
  start (Coder worktrees branch from main).
- Each Coder and the QA coder work in their own worktree, on branch `<pillar>/<ticket-id>`
  (QA: `qa/<ticket-id>`), and commit there.
- The Lead reviews and merges with `git merge --no-ff`, one merge at a time; on a conflict,
  the Coder rebases onto main and the Lead merges again. Then delete the branch and remove the
  worktree.
- No two in-flight tickets own the same file, which is what keeps parallel work conflict-free.
- The Orchestrator tags each closed milestone `m<N>`.
- Large artifacts (data, checkpoints, run logs, videos) are git-ignored; small notes/READMEs
  are tracked.

## 6. Retries and escalation
Coder ticket: up to 2 retries (3 attempts), managed by the Lead, each with a revised ticket.
Then the Lead reports BLOCKED to the Orchestrator.
Pillar task: up to 2 more attempts by the Orchestrator (re-scope, new research brief,
different plan). Then escalate to the CEO, also when a milestone stalls for 2 cycles or a
roster / architecture / scope change or a Temporary Specialist is needed.
Escalation file: project/escalations/<date>-<topic>.md from project/templates/escalation.md.

## 7. Heavy compute
Training runs, sweeps and long benchmarks are claimed in project/GPU_QUEUE.md (one holder at a
time unless the hardware section there says otherwise) and released when finished. Only
p2-experiment-runner, p4-analyst and (for benchmarks) p3-bench-coder launch them.

## 8. Milestone gate
Every acceptance criterion verified by the Orchestrator itself, qa-coder green on main,
STATE.md updated, decisions logged, tag `m<N>`, short report to the CEO.

## 9. Temporary Specialists
The CEO writes `.claude/agents/temp-<name>.md` from project/templates/temp-specialist.md and
logs the approval in DECISIONS.md. The
Orchestrator spawns it (agent definitions load at session start, so restart the Orchestrator
session after adding one). When its deliverable is accepted, the CEO removes the file.
