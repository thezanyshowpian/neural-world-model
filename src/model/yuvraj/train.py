"""Train the baseline diffusion world model (one run = one GPU). Resumes from <out>/latest.pt.
  python -m src.model.yuvraj.train --cache DIR --test-cache DIR --out DIR --groups hybrid,explorer --size m --steps 60000"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj.evaluate import one_step
from src.model.yuvraj.windows import Windows


def lr_at(step, total, base, warmup=200, floor=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def save(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="", help="comma list of groups in the cache to train on (default all)")
    ap.add_argument("--size", default="m", help="xs s m l xl (src/runtime/bench/unet.py)")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--hours", type=float, default=None, help="stop (and save) after this many hours")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-version", default="own_v1", help="label written to config.json: which data and split this model was trained on")
    ap.add_argument("--ctx", type=int, default=4, help="number of past frames the model sees")
    ap.add_argument("--ctx-noise", type=float, default=0.0, help="max std of noise added to the past frames in training (0 = off)")
    ap.add_argument("--rollout-frac", type=float, default=0.0,
                    help="share of each batch whose context ends in frames the model (EMA copy) generated itself (own-rollout training; 0 = off)")
    ap.add_argument("--rollout-max", type=int, default=3, help="own-rollout depth: the model replays 1..this many steps before the target")
    ap.add_argument("--rollout-start", type=int, default=3000, help="step at which own-rollout training starts (the EMA copy needs to be usable)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (CUDA only)")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = Windows(a.cache, [g for g in a.groups.split(",") if g] or None, a.ctx)
    test = Windows(a.test_cache, context=a.ctx)
    print(f"device {device} | train windows {len(train):,} ({len(train) / 54000:.1f} h) groups {a.groups or 'all'} | "
          f"test windows {len(test):,}", flush=True)

    model = dfn.EDM(a.size, a.ctx, a.ctx_noise).to(device)
    ema = dfn.make_ema(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device == "cuda")
    step, t_used = 0, 0.0
    latest = os.path.join(a.out, "latest.pt")
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"]); step, t_used = ck["step"], ck["seconds"]
        rng = np.random.default_rng([a.seed, step])
        print(f"resumed at step {step}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {a.size}: {n_params / 1e6:.2f} M parameters | {a.ctx} past frames | context noise {a.ctx_noise}", flush=True)

    def checkpoint():
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "seconds": t_used, "size": a.size, "args": vars(a)}
        save(latest, state)
        save(os.path.join(a.out, "ema.pt"), {"ema": ema.state_dict(), "size": a.size, "step": step, "args": vars(a)})
        cfg = {"model": "yuvraj-edm-unet", "checkpoint": "ema.pt", "size": a.size, "context_len": a.ctx, "ctx_noise": a.ctx_noise,
               "rollout_frac": a.rollout_frac, "rollout_max": a.rollout_max, "rollout_start": a.rollout_start, "train_steps": step, "batch": a.batch, "lr": a.lr, "ema_decay": a.ema, "seed": a.seed, "train_groups": a.groups or "all",
               "data_version": a.data_version, "parameters": n_params, "default_denoise_steps": 3}
        json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)       # the label the team's scoring (M3) reads

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0, run_loss, last_log = time.time(), [], time.time()
    model.train()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr)
        n_roll = int(round(a.batch * a.rollout_frac)) if step >= a.rollout_start else 0
        ctx, act, tgt = train.batch(rng, a.batch - n_roll, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            if n_roll:
                depth = int(rng.integers(1, a.rollout_max + 1))
                frames, acts, tgt_r = train.batch_deep(rng, n_roll, depth, device)
                ctx_r = dfn.rollout_context(ema, frames, acts)               # last `depth` frames of the context are the model's own
                ctx, act, tgt = torch.cat([ctx, ctx_r]), torch.cat([act, acts[:, -1]]), torch.cat([tgt, tgt_r])
            loss = model.loss(tgt, ctx, act)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        dfn.ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
        run_loss.append(loss.item() if step % 10 == 0 else float("nan"))
        elapsed = t_used + time.time() - t0
        if step % 100 == 0:
            rec = {"step": step, "loss": float(np.nanmean(run_loss)), "lr": opt.param_groups[0]["lr"],
                   "hours": elapsed / 3600, "it_per_s": 100 / (time.time() - last_log)}
            run_loss, last_log = [], time.time()
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 500 == 0:
                print(rec, flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            ev = {"step": step, "eval": one_step(ema, test, 256, 3, device=device)}
            model.train()
            log.write(json.dumps(ev) + "\n"); log.flush()
            print(ev, flush=True)
        if step % a.save_every == 0:
            t_used, t0 = elapsed, time.time()
            checkpoint()
        if a.hours and elapsed > a.hours * 3600:
            print(f"time budget of {a.hours} h reached at step {step}", flush=True)
            break
    t_used += time.time() - t0
    checkpoint()
    print(f"finished at step {step}", flush=True)


if __name__ == "__main__":
    main()
