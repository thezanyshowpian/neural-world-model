# Placeholder-network speed benchmark (internal task)

Random-weight DIAMOND-style U-Net denoisers, batch 1, 64x64, K=4 context frames (15 input ch),
18 actions. No training. Sizes `xs s m l xl` (about 1/3/10/25/50 M params; actuals printed by the harness).

Run from the repo root (Mac, torch + MPS in anaconda):

    /opt/anaconda3/bin/python3 -m src.runtime.bench.run --device mps --dtypes fp32 fp16 \
        --sizes all --iters 200 --warmup 30 --out runs/m0-bench/mac_mps.json

Writes the JSON and a sibling `.csv`. Options: `--device {mps,cpu,cuda}`, `--sizes`, `--dtypes {fp32,fp16}`,
`--thermal` (continuous run, default 60 s on `--thermal-size m`; reports median of first 10 s vs last 10 s
and per-10 s medians), `--thermal-seconds`.

Kaggle (T4, internet off): copy `unet.py` and `run.py` into one directory, then
`!python run.py --device cuda --dtypes fp32 fp16 --out /kaggle/working/t4.json`
(run.py falls back to `from unet import ...`). Only torch + stdlib needed.

## Method
- Inputs created once on device; warm-up iterations; `torch.inference_mode`; device synchronise before and
  after every forward; `perf_counter` per iteration; median / p90 / mean / min in ms.
- fp16 = `model.half()` and half inputs (sigma included). Failures per (size, dtype) are recorded as `error`.
- FPS at n denoising steps = 1000 / (n * median_ms). It EXCLUDES sampler, pre/post-processing and
  frame-context update overhead, so it is an upper bound on real game FPS.
- FLOPs = 2 x MACs. Hooks on Conv2d / Linear count output_numel x in_per_group x kernel (or in_features);
  each attention layer adds its QK^T and AV matmuls (2 x N^2 x C MACs, N = H*W). Norms, activations,
  resizes and elementwise ops are not counted (under 2%). fvcore/thop not used.

## Architecture
conv_in(15->base); levels at 64/32/16/8 with channels base*mults; `blocks` ResBlocks per level (decoder
`blocks+1`, with skip concat); stride-2 conv down, nearest-up + conv; adaptive GroupNorm (scale/shift from
cond = MLP(random Fourier features of log(sigma)/4) + action embedding); self-attention only at the lowest
level(s) and in the middle block.

# Setup, tuning sweep and full-step timing (internal task, M0-5)

## Environment (Mac, one command)
From the repo root (Python 3.13, pip only; pins in `requirements.txt`: torch 2.16.0, numpy, pytest):

    python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt

Then use `.venv/bin/python` everywhere (tests: `.venv/bin/python -m pytest tests/runtime -q`, CPU, a few seconds).

## CLIs (all write JSON + sibling CSV via `--out`; failures are recorded per row, never abort)
Baseline forward-only (internal task):

    .venv/bin/python -m src.runtime.bench.run --device mps --dtypes fp32 fp16 --sizes all --iters 200 --warmup 30 --out runs/m0-bench/mac_mps.json

Variant sweep, size x dtype x variant (`--variants all` = every key of `variants.VARIANTS`; default `eager`):

    .venv/bin/python -m src.runtime.bench.tune --device mps --sizes s m --dtypes fp32 fp16 \
        --variants eager --iters 200 --warmup 30 --out runs/m0-tune/mac_tune.json [--full-step --steps 1 2 3 4]

Per row: `build_s` (variants.build), `first_call_s` (first forward: compile / graph capture), `compile_s` = sum,
and steady-state median/p90/mean/min after warm-up. Unsupported combos -> `skipped`, other failures -> `error`.
`--full-step` also times full frames for each built variant (below).

Full-step (per-frame) timing, batch 1, sizes s and m by default:

    .venv/bin/python -m src.runtime.bench.step_bench --device mps --sizes s m --dtypes fp32 fp16 \
        --variants eager --steps 1 2 3 4 --iters 200 --warmup 30 --out runs/m0-tune/mac_step.json

One frame = action int -> device tensor; K=4 context frames stacked to [1,12,64,64]; x ~ N(0, 80^2);
EDM/Karras Euler sampler (sigma_max 80, sigma_min 0.002, rho 7, sigma_data 0.5; precomputed schedule, c_in /
c_skip / c_out per step; the denoiser takes sigma and forms c_noise = log(sigma)/4 itself); clamp -> uint8 HxWx3
-> `.cpu().numpy()` readback (included) -> context update. `median_ms` / `fps` come from a pass with no extra syncs
(the readback is the sync); `breakdown_ms` (h2d, pre_other, forward, sampler math, post_math, readback,
host_device = h2d + readback) comes from a second pass that syncs at every segment boundary, so use it for
proportions and the first for FPS.

## Kaggle (T4, internet off)
torch is preinstalled (2.11.0+cu130 at M0): do NOT pip install; Mac (2.16.0) and T4 torch versions differ.
`runs/m0-tune/kernel/` holds `kernel-metadata.json` (private, GPU on, internet off) and `main.py`, which embeds the
flattened bench + optim sources (base64), runs `tune.py` and `step_bench.py` with `--variants all`, and writes
`/kaggle/working/out/t4_tune.{json,csv}` and `t4_step.{json,csv}`. Regenerate it (after internal task merges, so the real
`variants.py` is embedded) with `.venv/bin/python runs/m0-tune/build_kernel.py`. The sources are flat-importable:
the files try the package import first, then fall back to `from run import ...` / `from variants import ...`.
