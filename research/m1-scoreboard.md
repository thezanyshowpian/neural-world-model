# M1 scoreboard

One row per recorded batch (`score.py ... --name`). Targets: hours >= 20; every action >= 5%; every stage >= 5% of frames; events present;
split ok (>= 30 test episodes when available, every stage in test); action-sensitivity full-recipe 3-seed mean drop >= 0.5 dB (absolute)
(trial-style baseline 0.189 dB full recipe, reference only, see dataset.md section 8; the old trial 31.7 -> 31.4 dB used a different model). Quick-recipe rows are smoke checks.

| name | hours | frames | min action % | stage shares (day/snow/dusk/night/fog) | overtakes/h | crashes/h | brake/h | swerve/h | split ok | PSNR true | PSNR shuffled | drop dB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-random (quick; 4 random + 4 random_persist4 episodes, full races, ram events) | 0.49 | 26624 | 10.3 | 29/15/10/31/15 | 26 | 6 | 471 | 2805 | yes | 37.79+-0.74 | 37.78+-0.72 | 0.02+-0.01 |
| adnan_expert_v4 (iteration 3 final, seeds 9000-9149, full recipe 3 seeds) | 9.80 | 529152 | 3.6 | 29/15/10/31/15 | 2394 | 90 | 562 | 4316 | yes | 37.96+-0.27 | 36.73+-0.19 | 1.23+-0.10 |
| yuvraj_hybrid (Kaggle run 2026-12-21; expert + imitation/PPO network + exploration windows; full recipe 3 seeds; [dataset](https://www.kaggle.com/datasets/bhattyuvraj22/enduro-m1-yuvraj)) | 24.34 | 1314560 | 3.3 | 29/15/10/31/15 | 3297 | 222 | 420 | 5242 | yes | 37.50+-0.45 | 36.34+-0.34 | 1.16+-0.11 |
| yuvraj_explorer (Kaggle run 2026-12-21; 54 pure + 25 expert-anchored episodes; full recipe 3 seeds; [dataset](https://www.kaggle.com/datasets/bhattyuvraj22/enduro-m1-explorer-yuvraj)) | 4.87 | 262912 | 8.1 | 29/15/10/31/15 | 638 | 92 | 651 | 3665 | yes | 38.50+-0.45 | 37.76+-0.32 | 0.74+-0.13 |
