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
| m1_final (m1-v1; v4 + hybrid + both explorer halves, v3 excluded; full recipe 3 seeds) | 43.08 | 2326272 | 4.5 | 29/15/10/31/15 | 2547 | 163 | 489 | 4676 | yes | 38.51+-0.63 | 37.60+-0.49 | 0.91+-0.15 |

m1_final notes: the dataset is the manifest `data/splits/m1_final.json` (m1-v1; 606 episodes; canonical frozen split: train 535, val 29, test 40 = 11 v4 + 27 hybrid + 1 explorer per half, explorer_val 2; v3's 120 episodes unused). The row's split and drop columns use score.py's own split (6 test episodes). Keys-matter on the frozen 40-episode test set (`src/data/mix/compare.py`, k=24, 3 seeds): experts only (D) 1.215 +- 0.141 dB, final blend (B) 1.200 +- 0.079 dB, experts + Adnan's explorer 1.306 +- 0.073 dB. Explorer gain -0.015 dB, inside the seed noise: recorded as a measured null ("no measurable effect at this test size", user decision 2026-12-23). Both explorer halves stay in the blend for coverage.
