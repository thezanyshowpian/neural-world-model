# Decisions

Project decisions so far (date · decision · why · who).

- 2026-12-18 · Hardware: train/eval on Kaggle 2x T4 (fp16, ~30 GPU-h/week, 12 h per run), demo on MacBook Air M4 24 GB via MPS · the user's available compute; the Mac is the real-time target · team
- 2026-12-18 · Deadline left open for now · team
- 2026-12-18 · Game: Enduro and River Raid both kept open; River Raid gets a second policy attempt; decision via research/game-choice.md with the user's teammates · team
- 2026-12-18 · River Raid policy attempt 3 held until the team picks a game (current v2: 1.88 bridges/run, 6/8 runs >= 60 s) · avoid spending effort on a game that may not be chosen · team
- 2026-12-18 · Demo format: recorded video at most, maybe remote access; they may run on different hardware, whichever looks better. Visual quality matters most · team
- 2026-12-18 · Run placeholder-network speed benchmarks on both Mac M4 (MPS) and Kaggle T4 before fixing the FPS target hardware and model-size range · team
- 2026-12-18 · Run speed tuning (M0-5) before fixing target hardware · fp16 anomaly and launch-bound numbers make M0-4 provisional · team
- 2026-12-18 · Accept M0-5 Kaggle overrun (0.56 vs 0.3 GPU-h; one-time compile cost) · small share of weekly quota · team
- 2026-12-18 · Demo video recorded on T4 (more speed margin for extra denoising steps / sharper frames); real-time on Mac M4 shown as a bonus. Speed no longer limits model size (all placeholder sizes to 52M reach 15 FPS at 1-4 steps on both machines) · M0-5 results · team
- 2026-12-20 · Game: Enduro (final). River Raid dropped; its policy attempt 3 cancelled · team decision; Enduro has easier data, more variety, higher novelty confidence · team
- 2026-12-20 · Shared setup: use this repo's setup (src/, requirements.txt, our env settings) for now · team
- 2026-12-20 · No deadline constraint; unreadable odometer/cars-left digits at low resolution are accepted (not a target) · team
- 2026-12-20 · M1 tools design (proposal 2026-12-20-m1-tools): 64x64 RGB npz/episode; palette stage labels (RAM-verified once); events: overtake=reward, crash=pixel cue (lower bound), brake/swerve effect-based, optional RAM speed/player_x arrays (format v2) used when present; sensitivity = tiny CNN, pass = drop >= 3x baseline and >= 0.5 dB, 3 seeds, policy-stratified test; loader random_context + mask + action_history; split dedupes by hash, stratified by policy, >=30 test eps; spec corrected to no max-pool; pygame added · team via CEO · team
- 2026-12-20 · Action-sensitivity pass rule = 0.5 dB absolute (full-recipe 3-seed mean drop), ratio dropped (3x, then 2.5x, superseded); baseline 0.189 dB kept for reference only; calibration set (b) 0.566 dB passes · team
