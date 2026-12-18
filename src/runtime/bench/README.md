# Placeholder-network speed benchmark (p3-001)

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
