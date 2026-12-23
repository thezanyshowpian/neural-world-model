"""Does the model play, and does it answer the keys? Three tests, all against the real game:
  one_step : next-frame PSNR on held-out windows, with the real key vs a shuffled key (the model's own keys-matter score)
  rollouts : the model plays on its own from a real start with the real keys; PSNR against the real game over 1..horizon steps
             (150 = 10 s by default, 900 = 60 s), real keys vs shuffled keys (a model that ignores keys scores the same). Also how
             long each rollout stays close to the real game: the first moment its 1-second-smoothed PSNR drops below a threshold
  probe    : from real start states hold one key (NOOP, FIRE, RIGHT, LEFT, DOWN) for 15 steps in the REAL game (state cloning)
             and in the model; compare how far the car moved sideways and how its speed picture changed."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj.windows import Windows, to_tensor_frames


def psnr(a, b):
    """per-sample PSNR in dB, images in [-1,1] -> [0,1]"""
    mse = (((a - b) / 2) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return -10 * torch.log10(mse)


def load_ema(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})                    # models trained before the sweep have no ctx / ctx_noise: 4 frames, no noise
    edm = dfn.EDM(ck["size"], args.get("ctx", 4), args.get("ctx_noise", 0.0))
    edm.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    return edm.to(device).eval()


@torch.no_grad()
def one_step(edm, wins: Windows, n=256, steps=3, seed=0, device="cpu", batch=64):
    ctx, act, tgt = wins.fixed(n, seed, device)
    g = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(len(act), generator=torch.Generator().manual_seed(seed)).to(device)
    out = {"true": [], "shuffled": []}
    for i in range(0, len(act), batch):
        sl = slice(i, i + batch)
        for name, a in (("true", act[sl]), ("shuffled", act[perm][sl])):
            g.manual_seed(seed + i)
            out[name].append(psnr(dfn.sample(edm, ctx[sl], a, steps, g), tgt[sl]))
    t, s = (torch.cat(out[k]).mean().item() for k in ("true", "shuffled"))
    return {"psnr_true": t, "psnr_shuffled": s, "drop_db": t - s, "windows": len(act)}


@torch.no_grad()
def rollout(edm, ctx0, actions, steps=3, seed=0):
    """ctx0 [B,4,3,H,W], actions [B,Hn] long -> generated frames [B,Hn,3,H,W]."""
    g = torch.Generator(device=ctx0.device).manual_seed(seed)
    ctx, frames = ctx0.clone(), []
    for t in range(actions.shape[1]):
        x = dfn.sample(edm, ctx.flatten(1, 2), actions[:, t], steps, g)
        frames.append(x)
        ctx = torch.cat([ctx[:, 1:], x[:, None]], 1)
    return torch.stack(frames, 1)


MARKS = (1, 5, 15, 30, 60, 100, 150, 300, 450, 600, 900)


def smooth(x, w=15):
    """moving average over w steps (1 s) along the last axis, same length (the start is averaged over what exists)"""
    c = np.cumsum(np.pad(x, [(0, 0)] * (x.ndim - 1) + [(1, 0)]), axis=-1)
    idx = np.arange(x.shape[-1])
    lo = np.maximum(idx + 1 - w, 0)
    return (c[..., idx + 1] - c[..., lo]) / (idx + 1 - lo)


def rollouts(edm, wins: Windows, episodes=12, starts=(300, 1200, 2400), horizon=150, steps=3, seed=0, device="cpu",
             gif_path=None, thresh=22.0):
    rng = np.random.default_rng(seed)
    K = edm.ctx_frames
    eps = [e for e in wins.meta["episodes"] if e["length"] > max(starts) + horizon + 1]
    eps = [eps[i] for i in rng.choice(len(eps), min(episodes, len(eps)), replace=False)]
    ctx, acts, real = [], [], []
    for e in eps:
        for t0 in starts:
            o = e["offset"] + t0
            ctx.append(wins.frames[o - K + 1:o + 1])
            acts.append(wins.actions[o:o + horizon].astype(np.int64))
            real.append(wins.frames[o + 1:o + horizon + 1])
    ctx, real = np.stack(ctx), np.stack(real)                       # uint8, kept on the CPU
    acts = torch.from_numpy(np.stack(acts)).to(device)
    shuf = acts[torch.randperm(len(acts), generator=torch.Generator().manual_seed(seed)).to(device)]
    psnrs, first = {}, None
    for name, a in (("true", acts), ("shuffled", shuf)):
        rows = []
        for i in range(0, len(a), 16):
            gen = rollout(edm, to_tensor_frames(ctx[i:i + 16], device), a[i:i + 16], steps, seed)
            r = to_tensor_frames(real[i:i + 16], device)
            rows.append(torch.stack([psnr(gen[:, t], r[:, t]) for t in range(horizon)], 1).cpu())
            if name == "true" and i == 0:
                first = (r[0].cpu(), gen[0].cpu())
        psnrs[name] = torch.cat(rows).numpy()                       # [starts, horizon]
    mean = {k: v.mean(0) for k, v in psnrs.items()}
    marks = [h for h in MARKS if h <= horizon]
    sm = smooth(psnrs["true"])
    below = sm < thresh
    coherent = np.where(below.any(1), below.argmax(1), horizon)    # steps until the smoothed PSNR first falls under the threshold
    out = {"starts": len(acts), "horizon": horizon,
           "psnr_true_keys": {str(h): float(mean["true"][h - 1]) for h in marks},
           "psnr_shuffled_keys": {str(h): float(mean["shuffled"][h - 1]) for h in marks},
           "drop_db": {str(h): float(mean["true"][h - 1] - mean["shuffled"][h - 1]) for h in marks},
           "coherence": {"threshold_db": thresh, "median_seconds": float(np.median(coherent)) / 15,
                         "mean_seconds": float(coherent.mean()) / 15,
                         "share_above_at_seconds": {str(h // 15): float((sm[:, h - 1] >= thresh).mean()) for h in marks if h >= 150}}}
    if gif_path:
        from PIL import Image
        f = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
        r0, g0 = first
        frames = [Image.fromarray(np.concatenate([f(r0[t]), f(g0[t])], 1)).resize((256, 128), Image.NEAREST)
                  for t in range(0, min(horizon, 300), 2)]
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=66, loop=0)
    return out


# ---------------------------------------------------------------- probe: hold one key, real game vs model
PROBE_KEYS = {"NOOP": 0, "FIRE": 1, "RIGHT": 2, "LEFT": 3, "DOWN": 4}      # the five keys of the first M2 run (kept for comparison)
PROBE_KEYS_ALL = {**PROBE_KEYS, "DOWNRIGHT": 5, "DOWNLEFT": 6, "RIGHTFIRE": 7, "LEFTFIRE": 8}


def sprite(frame):
    """(centre column, bottom row) of the player car in a 64x64 uint8 frame, or (nan, nan). Same cue as src/data/events.py."""
    f = frame[40:49].astype(np.int16)
    m = np.abs(f - f[:, 5:6]).sum(-1) > 50
    m[:, :12] = False
    m[:, 56:] = False
    m = m[:, :-2] & m[:, 1:-1] & m[:, 2:]
    rows = np.nonzero(m.any(1))[0]
    if not len(rows):
        return float("nan"), float("nan")
    return float(np.nonzero(m.any(0))[0].mean() + 1), float(rows.max() + 40)


def real_branches(path, t0, horizon, keys):
    """Replay the stored episode to t0 (the game is deterministic), then run each key for `horizon` steps from that state."""
    from src.data import format as fmt
    from src.data import record
    with np.load(path) as z:
        seed, actions = int(z["seed"]), z["actions"].astype(int)
    env = record.make_env()
    try:
        env.reset(seed=seed)
        for a in actions[:t0]:
            env.step(int(a))
        ale = env.unwrapped.ale
        state = ale.cloneState()
        out = {}
        for name, k in keys.items():
            ale.restoreState(state)
            fr = []
            for _ in range(horizon):
                obs, *_ = env.step(k)
                fr.append(fmt.resize_frame(obs))
            out[name] = np.stack(fr)
        return out
    finally:
        env.close()


def probe(edm, wins: Windows, episodes=8, starts=(600, 1500, 2400), horizon=15, steps=3, seed=0, device="cpu", keys=None):
    keys = keys or PROBE_KEYS
    K = edm.ctx_frames
    rng = np.random.default_rng(seed)
    eps = [e for e in wins.meta["episodes"] if e["length"] > max(starts) + horizon + 1]
    eps = [eps[i] for i in rng.choice(len(eps), min(episodes, len(eps)), replace=False)]
    rows = {k: {"real_dx": [], "model_dx": [], "real_dy": [], "model_dy": []} for k in keys}
    for e in eps:
        for t0 in starts:
            real = real_branches(e["path"], t0, horizon, keys)
            o = e["offset"] + t0
            ctx0 = to_tensor_frames(wins.frames[o - K + 1:o + 1], device)[None]
            start = sprite(wins.frames[o])
            for name, k in keys.items():
                a = torch.full((1, horizon), k, dtype=torch.long, device=device)
                gen = rollout(edm, ctx0, a, steps, seed)[0]
                m_end = sprite(((gen[-1].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy())
                r_end = sprite(real[name][-1])
                rows[name]["real_dx"].append(r_end[0] - start[0]); rows[name]["model_dx"].append(m_end[0] - start[0])
                rows[name]["real_dy"].append(r_end[1] - start[1]); rows[name]["model_dy"].append(m_end[1] - start[1])
    out = {k: {m: float(np.nanmean(v)) for m, v in d.items()} for k, d in rows.items()}
    five = [k for k in rows if k in PROBE_KEYS]                      # the correlation always uses the first five keys, so runs compare
    rdx = np.array([x for k in five for x in rows[k]["real_dx"]]); mdx = np.array([x for k in five for x in rows[k]["model_dx"]])
    ok = ~(np.isnan(rdx) | np.isnan(mdx))
    out["steer_gap_px"] = {"real": out["RIGHT"]["real_dx"] - out["LEFT"]["real_dx"], "model": out["RIGHT"]["model_dx"] - out["LEFT"]["model_dx"]}
    out["dx_correlation"] = float(np.corrcoef(rdx[ok], mdx[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    out["branches"] = int(ok.sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3, help="Euler steps of the sampler")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--horizon", type=int, default=150, help="rollout length in steps (15 steps = 1 s; 900 = 60 s)")
    ap.add_argument("--all-keys", action="store_true", help="probe all nine keys, not only the first five")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    edm = load_ema(a.ckpt, device)
    wins = Windows(a.test_cache, context=edm.ctx_frames)
    q = a.quick
    res = {"sampler_steps": a.steps,
           "one_step": one_step(edm, wins, 64 if q else 512, a.steps, device=device),
           "rollouts": rollouts(edm, wins, 2 if q else 12, (300,) if q else (300, 1200, 2400), 30 if q else a.horizon, a.steps,
                                device=device, gif_path=os.path.join(a.out, "rollout.gif")),
           "probe": probe(edm, wins, 1 if q else 8, (600,) if q else (600, 1500, 2400), 15, a.steps, device=device,
                       keys=PROBE_KEYS_ALL if a.all_keys else PROBE_KEYS)}
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
