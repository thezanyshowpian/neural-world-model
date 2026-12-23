# M2 baseline diffusion world model (Yuvraj)

DIAMOND-style next-frame diffusion on Enduro, trained on our own data only (hybrid 24.3 h + explorer 4.9 h), with the frozen split `split_own_v1.json`
(356 train / 34 test episodes; paths start with `hybrid/` or `explorer/`).

| file | what |
|---|---|
| `diffusion.py` | `EDM`: the repo's U-Net (`src/runtime/bench/unet.py`) with EDM preconditioning, loss, Euler sampler (default 3 steps), EMA |
| `windows.py` | whole-episode data cache (one uint8 memmap) and batch gather, windows never cross episodes |
| `train.py` | one run = one GPU; AMP fp16, cosine LR, EMA, checkpoint + resume (`latest.pt`), `ema.pt` for evaluation |
| `evaluate.py` | next-frame PSNR with real vs shuffled keys; 150-step rollouts; key probe against the real game (state cloning) |
| `kaggle/` | notebook builder, notebook, runner |

**The experiment:** two models, same size, steps and settings, one per T4. `A_hybrid` sees the hybrid data only, `B_hybrid_explorer` also the explorer data.
Both are tested on the same 34 test episodes. The answer is the difference in key response, which the small test model of M1 could not give.

```bash
python src/model/yuvraj/kaggle/build_notebook.py          # rebuild the notebook after editing the sources
uv run src/model/yuvraj/kaggle/run_on_kaggle.py --test    # short run on Kaggle
uv run src/model/yuvraj/kaggle/run_on_kaggle.py --models  # real run, about 8-9 h
python -m pytest tests/model/yuvraj
```
The notebook embeds the source files, so a run does not depend on this branch being pushed. No data, frames or checkpoints are committed.
