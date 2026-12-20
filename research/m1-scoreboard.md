# M1 scoreboard

One row per recorded batch (`score.py ... --name`). Targets: hours >= 20; every action >= 5%; every stage >= 5% of frames; events present;
split ok (>= 30 test episodes when available, every stage in test); action-sensitivity full-recipe 3-seed mean drop >= 0.5 dB (absolute)
(trial-style baseline 0.189 dB full recipe, reference only, see dataset.md section 8; the old trial 31.7 -> 31.4 dB used a different model). Quick-recipe rows are smoke checks.

| name | hours | frames | min action % | stage shares (day/snow/dusk/night/fog) | overtakes/h | crashes/h | brake/h | swerve/h | split ok | PSNR true | PSNR shuffled | drop dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-random (quick; 4 random + 4 random_persist4 episodes, full races, ram events) | 0.49 | 26624 | 10.3 | 29/15/10/31/15 | 26 | 6 | 471 | 2805 | yes | 37.79+-0.74 | 37.78+-0.72 | 0.02+-0.01 |
| adnan_expert_v4 (iteration 3 final, seeds 9000-9149, full recipe 3 seeds) | 9.80 | 529152 | 3.6 | 29/15/10/31/15 | 2394 | 90 | 562 | 4316 | yes | 37.96+-0.27 | 36.73+-0.19 | 1.23+-0.10 |
