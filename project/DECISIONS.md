# Decision log (append-only)

Format: date · decision · why · who

- 2026-12-18 · Team hierarchy: CEO -> Orchestrator (own session) -> 4 pillar Leads -> Coders, plus a shared QA coder and Haiku Research Scouts · parallel work inside each pillar while keeping ownership clear · user + CEO
- 2026-12-18 · Native nested subagents (Leads spawn their own Coders), depth 2 below the Orchestrator, at most 6 at once · verified working on Claude Code 2.1.177 · user + CEO
- 2026-12-18 · P2 Lead runs on Opus; other Leads and Coders on Sonnet; Runner and Scouts on Haiku · drift and architecture are the riskiest reasoning · CEO
- 2026-12-18 · Coders work in git worktrees; Leads merge to main; tickets declare owned files · conflict-free parallel coding · CEO
