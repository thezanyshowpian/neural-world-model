# Escalation: Leads cannot spawn their Coders
Date: 2026-12-18 · Milestone: M0 · Raised by: Orchestrator

## Problem
p1-data-lead tried to spawn `p1-policy-coder` for the finalist policy prototypes (ticket
project/tickets/p1/p1-001.md, committed d7f2af3) and got "Agent type 'p1-policy-coder' not
found". No Coder can run, so no "bigger test" (WORKFLOW §2b) is possible in any pillar.

## What was tried
1. Dispatched p1-data-lead with the task (attempt 1). Lead committed the ticket, spawn failed,
   Lead correctly reported BLOCKED instead of coding itself. No Coder attempt consumed.

## Evidence
- `.claude/agents/p1-policy-coder.md` exists and is well-formed.
- `.claude/settings.json` sets `"agent": "orchestrator"`; `.claude/agents/orchestrator.md` has
  `tools: Agent(p1-data-lead, p2-model-lead, p3-runtime-lead, p4-eval-lead, qa-coder, research-scout), ...`.
- The session's available agent types list exactly those six, i.e. the Orchestrator's
  allowlist appears to cap the agent types for the whole session, including nested spawns.

## Suspected cause
The `Agent(...)` allowlist in orchestrator.md filters the session-wide agent registry, so
Coders are invisible to Leads. (Not a missing file; restarting alone likely won't fix it.)

## Proposed fix
Option A (preferred): CEO adds all Coder types to the orchestrator.md `Agent(...)` allowlist
(WORKFLOW rules, not the platform, then stop the Orchestrator from spawning Coders directly),
and restarts this session; verify with one nested spawn.
Option B (unblock M0 now): authorise a one-off exception letting a research-scout run the
throwaway policy prototypes in project/scratch/ per ticket p1-001, results reviewed by p1-data-lead.

## Decision needed from the CEO
Roster/config change (A) and/or a one-off workflow exception (B). Meanwhile the novelty
briefs and ALE small tests continue; game-finalists.md will mark the policy columns as pending.

## CEO resolution (2026-12-18)
Option A, simplified: allowlist removed (`tools: Agent, ...`), scope rule moved into the
Orchestrator prompt and WORKFLOW §1. Takes effect in a new Orchestrator session. Option B not needed.
