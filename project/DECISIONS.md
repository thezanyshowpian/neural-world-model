# Decision log (append-only)

Format: date · decision · why · who

- 2026-12-18 · Team hierarchy: CEO -> Orchestrator (own session) -> 4 pillar Leads -> Coders, plus a shared QA coder and Haiku Research Scouts · parallel work inside each pillar while keeping ownership clear · user + CEO
- 2026-12-18 · Native nested subagents (Leads spawn their own Coders), depth 2 below the Orchestrator, at most 6 at once · verified working on Claude Code 2.1.177 · user + CEO
- 2026-12-18 · P2 Lead runs on Opus; other Leads and Coders on Sonnet; Runner and Scouts on Haiku · drift and architecture are the riskiest reasoning · CEO
- 2026-12-18 · Coders work in git worktrees; Leads merge to main; tickets declare owned files · conflict-free parallel coding · CEO
- 2026-12-18 · Hardware: train/eval on Kaggle 2x T4 (fp16, ~30 GPU-h/week, 12 h per run), demo on MacBook Air M4 24 GB via MPS · the user's available compute; the Mac is the real-time target · user + CEO
- 2026-12-18 · Deadline left open for now · user
- 2026-12-18 · Orchestrator gets the plain Agent tool (allowlist removed): the main agent's Agent(...) allowlist hid Coder types from nested Leads; Orchestrator's spawn scope is now prompt-enforced · escalation 2026-12-18-coder-spawn-blocked (option A) · CEO
- 2026-12-18 · Added `explainer` agent (Sonnet, medium): plain-language step summaries for the user; deeper explanations on the keyword DEEP · user request · user + CEO
- 2026-12-18 · Game: Enduro and River Raid both kept open; River Raid gets a second policy attempt; decision via project/GAME_CHOICE.md with the user's teammates · user
- 2026-12-18 · River Raid policy attempt 3 held until the team picks a game (current v2: 1.88 bridges/run, 6/8 runs >= 60 s) · avoid spending effort on a game that may not be chosen · user
- 2026-12-18 · Demo format: recorded video at most, maybe remote access; they may run on different hardware, whichever looks better. Visual quality matters most · user
- 2026-12-18 · Run placeholder-network speed benchmarks on both Mac M4 (MPS) and Kaggle T4 before fixing the FPS target hardware and model-size range · user + CEO
- 2026-12-18 · Run speed tuning (M0-5) before fixing target hardware · fp16 anomaly and launch-bound numbers make M0-4 provisional · user (via CEO)
- 2026-12-18 · Explainer writes automatic DIGEST notes (project/explainer/digests/) after significant jobs or every 3 tasks, without being asked · user request · user + CEO
