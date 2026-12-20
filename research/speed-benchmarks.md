# Runtime spec: speed benchmark (P3)

## M0-5 tuned benchmark (2026-12-18) -- supersedes the M0-4 Mac numbers below
Raw results: `runs/m0-tune/` (git-ignored; scripts `summarize.py`, `dump.py`, `dump_step.py` there). Same random-weight placeholder U-Nets, batch 1, 64x64, 200 timed iterations (T4 sweep 100 for tune, 200 for step), synchronised, median.

### Setup (reproducible)
`python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt` (verified on a fresh venv). Mac: torch 2.16.0 (MPS). Kaggle T4: torch preinstalled, 2.11.0+cu130 (not pinnable; the two machines therefore run different torch versions). Always run from `.venv/bin/python`. Details: `src/runtime/bench/README.md`.

### Finding 1: the M0-4 Mac numbers were a torch-version artifact (fp16 question)
Same machine, same minute, same harness (`bench.run`, s and m, 200 iters), only torch differs (`runs/m0-tune/mac_mps_torch210.json` vs `mac_mps_torch216.json`):
| size | dtype | torch 2.10 (anaconda, M0-4 env) | torch 2.16 (.venv) | speedup |
|---|---|---|---|---|
| s | fp32 | 11.34 ms | 3.37 ms | 3.4x |
| s | fp16 | 51.19 ms | 3.22 ms | 15.9x |
| m | fp32 | 43.43 ms | 5.49 ms | 7.9x |
| m | fp16 | 63.43 ms | 5.26 ms | 12.1x |
So the MPS fp16 2-5x slowdown was a torch 2.10 MPS-path problem (cause inside torch 2.10 not isolated; no CPU fallback seen on 2.16 with PYTORCH_ENABLE_MPS_FALLBACK=1). On torch 2.16 fp16 is on par with / slightly faster than fp32 on MPS (equal at s, 4% m, 11% l, 17% xl). The M0-4 MPS table below is stale; the MPS "fp16 slower" conclusion is void.
Why fp16 barely helps at small sizes on 2.16 (internal task `fp16_probe`, per-op micro-benchmarks and profiler): the net is dispatch/launch bound at batch 1. Every GroupNorm, Conv2d, SDPA, SiLU, interpolate, cat has fp16/fp32 time ratio 0.87-1.10; each conv costs ~50 us regardless of shape; sum of per-op times (3.4 ms) is about the whole forward (3.2 ms); `aten::_mps_convolution` CPU self time ~1.55 ms/forward identical in both dtypes. Forcing fp32 islands inside fp16 (GroupNorm, attention, conv) only adds time (`gn_fp32` 3.7 vs 3.3 ms on s). Autocast over fp32 is slower than .half() (cast kernels: s 4.1 vs 3.3 ms, T4 15.4 vs 10.6). channels_last is slower on MPS in every mode.
T4 (torch 2.11): fp16 eager ~10% slower than fp32 for s/m/l/xl (s 11.9 vs 10.6 ms), and cudnn_benchmark does not change it. Evidence it is launch overhead, not compute: CUDA graphs remove it (s fp16 2.24 vs fp32 3.03 ms, m 3.95 vs 6.46) so fp16 becomes 1.4-1.6x faster than fp32 once the Python/launch cost is gone. Cause of the eager fp16 deficit is therefore host-side per-op cost (extra dtype handling on a slow Kaggle CPU), not GPU arithmetic. Mechanism at op level on T4 not profiled (no interactive T4).

### Per-variant forward latency (ms, median), each variant alone vs eager of the SAME dtype
M4 MPS (torch 2.16):
| size | dtype | eager | channels_last | merged_ada | compile_default | compile_default+merged_ada | gn_fp32 | attn_manual | autocast |
|---|---|---|---|---|---|---|---|---|---|
| xs | fp32 | 3.20 | 3.45 | 3.05 | 2.49 | - | - | - | - |
| xs | fp16 | 3.20 | 3.41 | 3.19 | 2.50 | - | - | - | - |
| s | fp32 | 3.46 | 3.89 | 3.22 | 2.94 | 2.8* | - | 3.4* | 4.10 |
| s | fp16 | 3.34 | 3.60 | 3.17 | 2.79 | 2.70 | 3.71 | 3.54 | - |
| m | fp32 | 5.58 | 6.34 | 5.29 | 5.37 | 5.15 | - | 6.12 | 6.88 |
| m | fp16 | 5.46 | 5.89 | 5.07 | 4.53 | 4.42 | 6.03 | 5.98 | - |
| l | fp32 | 9.88 | 12.23 | 9.89 | 12.82 | - | - | - | - |
| l | fp16 | 8.83 | 10.23 | 8.62 | 10.30 | - | - | - | - |
| xl | fp32 | 14.47 | 18.32 | 14.36 | 19.50 | - | - | - | - |
| xl | fp16 | 12.13 | 14.74 | 12.05 | 15.51 | - | - | - | - |
(* from internal task report runs, not in the committed sweep.) Read-out: on MPS only torch.compile (xs/s/m: 8-17% gain) and merged_ada (3-7%) help; compile HURTS l and xl (+30%); channels_last, autocast, manual attention, fp32 islands all hurt. M4 CPU (torch 2.16, fp32 eager): xs 6.6 ms, s 9.0, m 20.6 (channels_last no better): CPU is now slower than MPS even for xs (M0-4 had CPU winning xs at 7.1 vs 10.2).
Compile time on MPS: 0.6-1.9 s for xs-m, ~7-8 s for l/xl.

T4 (torch 2.11, `runs/m0-tune/t4/out/`):
| size | dtype | eager | cudnn_benchmark | channels_last | merged_ada | compile_default | compile_ro | compile_ma | cudagraph |
|---|---|---|---|---|---|---|---|---|---|
| xs | fp32 | 10.84 | 10.31 | 10.59 | 8.85 | 6.04 | 2.66 | - | 2.21 |
| xs | fp16 | 11.90 | 12.06 | 11.34 | 10.33 | 6.20 | 2.53 | - | 2.33 |
| s | fp32 | 10.63 | 10.74 | 10.89 | 8.90 | 6.35 | 3.48 | 3.30 | 3.03 |
| s | fp16 | 11.90 | 12.10 | 11.61 | 10.40 | 6.61 | 1.88 | 1.99 | 2.24 |
| m | fp32 | 18.26 | 18.56 | 18.70 | 15.48 | 10.26 | 7.26 | 7.27 | 6.46 |
| m | fp16 | 21.12 | 21.04 | 19.22 | 18.02 | 11.09 | 2.75 | 2.98 | 3.95 |
| l | fp32 | 25.13 | 25.35 | 26.15 | 21.87 | 17.70 | 16.50 | - | 14.77 |
| l | fp16 | 29.85 | 29.59 | 27.65 | 25.53 | 15.13 | 4.34 | - | 6.59 |
| xl | fp32 | 27.38 | 27.39 | 30.98 | 24.52 | 25.69 | 25.21 | - | 21.29 |
| xl | fp16 | 30.39 | 29.92 | 27.22 | 25.62 | 14.74 | 5.44 | - | 8.53 |
Others on s/m: gn_fp32 (fp16) 14.7 / 27.3, attn_manual 10.6-20.5, autocast 15.4 / 26.9 (all worse than eager), cudagraph+merged_ada fp16 2.14 / 3.78 and cudagraph+channels_last fp16 2.09 / 3.43 (no gain over plain cudagraph beyond noise). Read-out: eager T4 is launch-bound (s ~ xs ~ 10.7 ms, i.e. the per-op CPU cost of Kaggle's host); cudnn_benchmark and channels_last do nothing; CUDA graphs give 3.5-5x on s/m fp32, 5-7x fp16; compile_ro (reduce-overhead = inductor + CUDA graphs) is as good or better in fp16 (m: 2.75 ms, 7.7x faster than eager fp16) and costs 12-28 s to compile (compile_ma 95-180 s, no better than compile_ro). compile_default alone only ~1.7x. At xl fp32 the GPU becomes compute-bound (21 ms cudagraph; ~1.2 TFLOPS), where fp16 gains again (5.4 ms). Note dtype=fp32 is not using tensor cores; fp16 is.

### Full-step timing (sampler included), batch 1, ms per frame (median) and FPS
One frame = action -> device, K=4 context stack, noise, Karras-EDM Euler n steps (c_in/c_skip/c_out, sigma 80..0.002, rho 7), clamp, uint8 HxWx3 readback to CPU, context roll. Random weights. Best config per machine: M4 = fp16 `compile_default+merged_ada`; T4 = fp16 `compile_ro`. Eager baselines in the same machine for reference. (`runs/m0-tune/mac_step.json`, `t4/out/t4_step.json`)
| size | machine | config | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---|---|---|---|---|
| s | M4 MPS | best | 3.86 ms / 259 | 5.27 / 190 | 7.35 / 136 | 9.53 / 105 |
| s | M4 MPS | eager fp32 | 4.05 / 247 | 6.73 / 149 | 9.35 / 107 | 12.35 / 81 |
| m | M4 MPS | best | 4.93 / 203 | 8.63 / 116 | 12.51 / 80 | 16.47 / 61 |
| m | M4 MPS | eager fp32 | 6.18 / 162 | 11.35 / 88 | 16.31 / 61 | 21.55 / 46 |
| s | T4 | best | 1.98 / 504 | 2.88 / 347 | 4.06 / 246 | 5.28 / 189 |
| s | T4 | eager fp32 | 11.40 / 88 | 23.46 / 43 | 33.57 / 30 | 44.08 / 23 |
| m | T4 | best | 2.69 / 371 | 4.81 / 208 | 6.88 / 145 | 8.99 / 111 |
| m | T4 | eager fp32 | 20.13 / 50 | 42.27 / 24 | 57.67 / 17 | 77.95 / 13 |
(Cells are ms / FPS.) Overhead outside the forward, measured with per-segment syncs: Mac host<->device ~0.42 ms (upload 0.2 + readback 0.2), sampler/pre/post math ~0.7 ms at 1 step rising ~0.25 ms per extra step; T4 host<->device ~0.11 ms, sampler/pre/post ~0.35 ms +0.1 per extra step. Total non-forward overhead is ~1.1-1.8 ms (Mac), ~0.5-0.9 ms (T4): small next to the forward at m and above, but 30-40% of the frame for s at 1-2 steps on Mac. Use `median_ms` for FPS; the per-segment `breakdown_ms` forward column is inflated by the extra syncs and is for proportions only.

### Largest placeholder size that reaches >= 15 FPS (best config, forward-only; full-step for s, m in table above)
| steps | M4 MPS | T4 |
|---|---|---|
| 1 | xl (52 M): 83 FPS | xl: 184 |
| 2 | xl: 41 | xl: 92 |
| 3 | xl: 28 | xl: 61 |
| 4 | xl: 21 (forward-only; ~19 with ~1.5 ms sampler overhead) | xl: 46 |
Every size in the family now clears 15 FPS at 1-4 steps on both machines, so the placeholder family no longer bounds the model size: the limit is set by P2's real architecture (more levels/attention, higher resolution, a larger-than-xl net), not by this sweep. M0-4 said M4 stopped at s (2 steps) and T4 at m (3 steps): that was entirely torch 2.10 (Mac) and eager launch overhead (T4). Caveat: placeholder at 64x64 with ~25 GFLOPs (xl). Compute-bound regime starts around xl on T4 fp32 only; extrapolating a bigger net is not supported by this data. Estimated ceiling on M4 MPS fp16: ~12 ms at 25 GFLOPs = ~2 TFLOPS effective; at 4 steps the 15 FPS budget (66 ms) allows ~16 ms/step, i.e. roughly 1.3x xl on this architecture.

### T4 / M4 speed ratio (M4 time / T4 time; >1 means T4 faster)
| size | eager fp32 | best config each |
|---|---|---|
| xs | 0.30 | 1.13 |
| s | 0.33 | 1.44 |
| m | 0.31 | 1.61 |
| l | 0.39 | 1.99 |
| xl | 0.53 | 2.21 |
Un-tuned, the M4 on torch 2.16 is 2-3x FASTER than the T4 (Kaggle host CPU launch cost dominates). Tuned (CUDA graphs / compile_ro vs compile+merged_ada), the T4 wins from 1.1x (xs) to 2.2x (xl). Both rows are valid; the torch version differs per machine, which is part of the "eager" gap.

### Recommendations for the player / P2
- Mac demo: torch >= 2.16, fp16 `.half()`, `torch.compile` (default mode) on models up to ~m size, plain eager fp16 for l and up; avoid channels_last/autocast. Re-check compile on the real architecture (compile hurt l/xl here).
- T4: CUDA graphs (or `compile_ro`) are mandatory for batch-1 latency; fp16 + `compile_ro` gives 4-8x over eager.
- Static-shape requirement: CUDA graphs and compile_ro need static input shapes and return a reused output buffer (valid until next call): copy before the next step.
- Any change of the model architecture (op count) shifts all of this, since the nets are launch bound: fewer, wider ops matter more than FLOPs at these sizes.

### Budget
T4 kernel `m0-tune-t4`: 2006 s wall on 1 T4 (~0.56 GPU-h), over the 0.3 GPU-h cap, because torch.compile builds took 12-180 s each (compile_ma 95-180 s x4, compile_default/ro 12-52 s x10 rows). The sweep completed; no rerun needed. Logged in GPU_QUEUE.md.

### Re-run
Mac sweep: `.venv/bin/python -m src.runtime.bench.tune --device mps --sizes all --dtypes fp32 fp16 --variants eager channels_last merged_ada compile_default --out runs/m0-tune/mac_tune_a.json`; full step: `.venv/bin/python -m src.runtime.bench.step_bench --device mps --sizes s m --dtypes fp32 fp16 --variants eager compile_default compile_default+merged_ada --steps 1 2 3 4 --out runs/m0-tune/mac_step.json`. T4: `runs/m0-tune/build_kernel.py` then `kaggle kernels push -p runs/m0-tune/kernel`.

---
# M0-4 results (2026-12-18; MPS rows STALE, torch 2.10 anaconda; T4 eager rows remain valid as the eager baseline)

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

### Re-run (Mac, M0-4 stale setup)
From repo root (old torch 2.10): `/opt/anaconda3/bin/python3 -m src.runtime.bench.run --device mps --dtypes fp32 fp16 --sizes all --iters 200 --warmup 30 --out runs/m0-bench/mac_mps.json`; CPU: `--device cpu --dtypes fp32 --sizes xs`; thermal: `--device mps --sizes m --iters 5 --warmup 5 --thermal --out runs/m0-bench/mac_thermal.json`. (The repo `.venv` has no torch; the anaconda python has torch 2.10 + MPS.)
