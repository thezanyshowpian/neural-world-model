# Runtime spec: speed benchmark (P3)

## M0 placeholder-network benchmark (2026-12-18)
Random-weight DIAMOND-style U-Net denoisers (input: noisy frame 3ch + 4 context frames 12ch at 64x64, action + noise-level adaptive GroupNorm, attention at lowest resolutions). No training. Code: `src/runtime/bench/` (README there). Batch 1, 200 forwards (T4: 300) after warm-up, synchronised timing, median / p90. FLOPs = 2 x MACs (hooks over Conv2d/Linear + attention matmuls).
**FPS here = 1000 / (steps x median forward ms). It excludes the sampler, pre/post-processing, display, so it is an UPPER bound on player FPS.**
Machines: MacBook Air M4 24 GB (torch 2.10.0, MPS; CPU for xs), Kaggle Tesla T4 (torch 2.11.0+cu130, single GPU). Raw JSON/CSV: `runs/m0-bench/` (git-ignored; summary copy in `runs/m0-bench/summary/`).

### Sizes
| size | params (M) | GFLOPs / forward |
|---|---|---|
| xs | 1.12 | 0.66 |
| s | 2.50 | 1.46 |
| m | 8.67 | 4.20 |
| l | 24.05 | 13.42 |
| xl | 52.64 | 25.01 |

### Per-forward latency, ms (median / p90) and FPS at 1 / 2 / 3 / 4 denoising steps
| size | machine | dtype | median | p90 | FPS 1 | FPS 2 | FPS 3 | FPS 4 |
|---|---|---|---|---|---|---|---|---|
| xs | M4 MPS | fp32 | 10.2 | 10.6 | 98.2 | 49.1 | 32.7 | 24.5 |
| xs | M4 MPS | fp16 | 49.9 | 52.7 | 20.0 | 10.0 | 6.7 | 5.0 |
| xs | M4 CPU | fp32 | 7.1 | 7.5 | 141.1 | 70.5 | 47.0 | 35.3 |
| xs | T4 | fp32 | 11.1 | 11.8 | 90.3 | 45.1 | 30.1 | 22.6 |
| xs | T4 | fp16 | 12.5 | 13.0 | 80.1 | 40.1 | 26.7 | 20.0 |
| s | M4 MPS | fp32 | 11.4 | 11.9 | 87.4 | 43.7 | 29.1 | 21.9 |
| s | M4 MPS | fp16 | 51.7 | 54.1 | 19.4 | 9.7 | 6.5 | 4.8 |
| s | T4 | fp32 | 10.9 | 11.5 | 91.9 | 45.9 | 30.6 | 23.0 |
| s | T4 | fp16 | 12.7 | 13.5 | 79.1 | 39.5 | 26.4 | 19.8 |
| m | M4 MPS | fp32 | 42.8 | 44.1 | 23.4 | 11.7 | 7.8 | 5.8 |
| m | M4 MPS | fp16 | 63.7 | 75.9 | 15.7 | 7.8 | 5.2 | 3.9 |
| m | T4 | fp32 | 19.3 | 20.4 | 51.7 | 25.8 | 17.2 | 12.9 |
| m | T4 | fp16 | 22.2 | 23.2 | 45.0 | 22.5 | 15.0 | 11.3 |
| l | M4 MPS | fp32 | 50.2 | 60.9 | 19.9 | 10.0 | 6.6 | 5.0 |
| l | M4 MPS | fp16 | 82.5 | 96.4 | 12.1 | 6.1 | 4.0 | 3.0 |
| l | T4 | fp32 | 26.4 | 28.1 | 37.9 | 18.9 | 12.6 | 9.5 |
| l | T4 | fp16 | 28.9 | 30.2 | 34.6 | 17.3 | 11.5 | 8.7 |
| xl | M4 MPS | fp32 | 52.1 | 61.2 | 19.2 | 9.6 | 6.4 | 4.8 |
| xl | M4 MPS | fp16 | 102.2 | 112.1 | 9.8 | 4.9 | 3.3 | 2.4 |
| xl | T4 | fp32 | 27.3 | 28.6 | 36.6 | 18.3 | 12.2 | 9.2 |
| xl | T4 | fp16 | 29.7 | 31.1 | 33.7 | 16.8 | 11.2 | 8.4 |

### Read-out: largest size reaching >= 15 FPS (forward-only upper bound), best dtype
| steps | M4 MPS | T4 |
|---|---|---|
| 1 | xl (52 M, fp32) | xl (52 M) |
| 2 | s (2.5 M, fp32); m is 11.7 FPS | xl (52 M) |
| 3 | s (2.5 M) | m (8.7 M, fp32; 17.2 FPS) |
| 4 | s (2.5 M); xs/s only | s (2.5 M); m reaches 12.9 |

T4 / M4 speed ratio (M4 fp32 median / T4 fp32 median; >1 means T4 faster): xs 0.92, s 1.05, m 2.21, l 1.90, xl 1.91. So the machines tie up to ~2.5 M params, and the T4 is ~2x faster from ~9 M up.

### Thermal (60 s continuous, size m, MPS fp32; T4 30 s)
M4 median first 10 s 43.1 ms vs last 10 s 42.9 ms (ratio 0.99); no throttling seen in 60 s (a MacBook Air is fanless, so a longer demo could still throttle; recheck at M5). T4: 18.9 vs 18.9 ms.

### Caveats (read before trusting)
- xs and s are flat at ~10-12 ms on every device and the M4 CPU beats MPS on xs: these sizes are dominated by per-op launch overhead (many tiny kernels), not compute. Even xl on T4 (25 GFLOPs in 27 ms = ~1 TFLOPS) is far below T4 capability, so everything here is likely partly launch-bound.
- fp16 is SLOWER than fp32 on both machines (MPS 2-5x slower, T4 ~10% slower). On T4 this again points at launch / cast overhead rather than compute; on MPS fp16 GroupNorm/SDPA paths are the suspect. Not investigated. fp16 numbers here are NOT evidence that fp16 does not help with a tuned model.
- Untested levers for P3 optimisation (next ticket): CUDA graphs / torch.compile (T4), channels_last, fused GroupNorm, MPS-friendly op choices, reduced op count (fewer, wider blocks).
- Random weights, batch 1, forward only; real FPS also pays for sampler, context-frame handling, display.
- Budget: T4 kernel < 2 min wall (1 GPU), ~0.03 GPU-h logged.

### Re-run (Mac)
From repo root: `/opt/anaconda3/bin/python3 -m src.runtime.bench.run --device mps --dtypes fp32 fp16 --sizes all --iters 200 --warmup 30 --out runs/m0-bench/mac_mps.json`; CPU: `--device cpu --dtypes fp32 --sizes xs`; thermal: `--device mps --sizes m --iters 5 --warmup 5 --thermal --out runs/m0-bench/mac_thermal.json`. (The repo `.venv` has no torch; the anaconda python has torch 2.10 + MPS.)
