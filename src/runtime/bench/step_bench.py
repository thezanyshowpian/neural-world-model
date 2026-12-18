"""Full-step (per-frame) timing: host prep + EDM sampler + denoiser + readback, batch 1.

One frame = what the player does per frame:
  1. pre : action int -> device tensor, context buffer (K=4 frames) stacked to [1,12,64,64], x ~ N(0, sigma_max^2)
  2. EDM (Karras) Euler sampler, n steps: preconditioning c_in / c_skip / c_out, denoiser via Built.fn
  3. post: clamp, uint8 HxWx3, .cpu().numpy() readback (included: display-bound cost), context update
Note: the placeholder Denoiser computes c_noise = log(sigma)/4 internally, so the sampler passes sigma (as a
[1] tensor, precomputed once per schedule) to Built.fn; it is the same quantity.

Two passes per config: (a) TOTAL = honest wall-clock per frame, no extra syncs inside the frame (the readback
synchronises); (b) BREAKDOWN = same frame with a device sync at every segment boundary (slightly slower;
use it for proportions, use (a) for FPS).

  .venv/bin/python -m src.runtime.bench.step_bench --device mps --sizes s m --dtypes fp32 fp16 \
      --variants eager --iters 200 --warmup 30 --out runs/m0-tune/mac_step.json
Single-file importable next to run.py / unet.py / variants.py (Kaggle).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time

import torch

try:
    from .run import DTYPES, env_info, stats_ms, sync
except ImportError:  # flat dir (Kaggle)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import DTYPES, env_info, stats_ms, sync
try:
    from src.runtime.optim.variants import VARIANTS, VariantUnavailable, build
except ImportError:
    from variants import VARIANTS, VariantUnavailable, build

SIGMA_MAX, SIGMA_MIN, RHO, SIGMA_DATA = 80.0, 0.002, 7.0, 0.5
K = 4
RES = 64
NUM_ACTIONS = 18
STEPS = (1, 2, 3, 4)


def karras_sigmas(n, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, rho=RHO):
    """n noise levels (descending) followed by 0."""
    if n == 1:
        s = [sigma_max]
    else:
        a, b = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
        s = [(a + i / (n - 1) * (b - a)) ** rho for i in range(n)]
    return s + [0.0]


def precondition(sigma, sd=SIGMA_DATA):
    d = (sigma * sigma + sd * sd) ** 0.5
    return {"c_in": 1.0 / d, "c_skip": sd * sd / (d * d), "c_out": sigma * sd / d}


class FrameLoop:
    """Holds device state (context frames, schedule tensors) and runs one frame at a time."""

    def __init__(self, built, n_steps):
        self.fn, self.device, self.dtype = built.fn, built.device, built.dtype
        self.n = n_steps
        sig = karras_sigmas(n_steps)
        self.sig = sig
        self.pre = [precondition(s) for s in sig[:-1]]
        self.sig_t = [torch.full((1,), s, device=self.device, dtype=self.dtype) for s in sig[:-1]]
        g = torch.Generator().manual_seed(0)
        self.frames = (torch.rand(K, 3, RES, RES, generator=g) * 2 - 1).to(self.device, self.dtype)
        self.last = None

    # --- segments (each returns state; timing wrappers sync around them) ---
    def h2d(self, action):
        return torch.tensor([action], dtype=torch.long, device=self.device)

    def pre_other(self):
        ctx = self.frames.reshape(1, K * 3, RES, RES)
        x = torch.randn(1, 3, RES, RES, device=self.device, dtype=self.dtype) * SIGMA_MAX
        return ctx, x

    def step(self, x, ctx, act, i, timer=None):
        p, s = self.pre[i], self.sig[i]
        if timer is None:
            out = self.fn(p["c_in"] * x, ctx, act, self.sig_t[i])
        else:
            timer.mark("sampler")
            out = self.fn(p["c_in"] * x, ctx, act, self.sig_t[i])
            timer.mark("forward")
        den = p["c_skip"] * x + p["c_out"] * out
        d = (x - den) / s
        return x + (self.sig[i + 1] - s) * d

    def post_device(self, x):
        img = x.clamp(-1, 1)
        u8 = ((img + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous()
        self.frames = torch.cat([self.frames[1:], img.to(self.dtype)], dim=0)
        return u8

    @staticmethod
    def readback(u8):
        return u8.cpu().numpy()

    # --- full frame ---
    def frame(self, action, timer=None):
        t = timer
        act = self.h2d(action)
        if t:
            t.mark("h2d")
        ctx, x = self.pre_other()
        if t:
            t.mark("pre_other")
        for i in range(self.n):
            x = self.step(x, ctx, act, i, t)
        if t:
            t.mark("sampler")
        u8 = self.post_device(x)
        if t:
            t.mark("post_math")
        out = self.readback(u8)
        if t:
            t.mark("readback")
        self.last = x
        return out


class SegTimer:
    def __init__(self, device):
        self.device = device
        self.acc = {}
        self.t = None

    def start(self):
        sync(self.device)
        self.t = time.perf_counter()

    def mark(self, name):
        sync(self.device)
        now = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + (now - self.t) * 1000
        self.t = time.perf_counter()


def time_frames(built, n_steps, iters=200, warmup=30):
    """Returns total stats + breakdown (median over frames of per-segment ms)."""
    loop = FrameLoop(built, n_steps)
    dev = loop.device
    rng = torch.Generator().manual_seed(3)
    actions = torch.randint(0, NUM_ACTIONS, (warmup + 2 * iters,), generator=rng).tolist()
    ai = iter(actions)
    with torch.inference_mode():
        for _ in range(warmup):
            loop.frame(next(ai))
        sync(dev)
        lat = []
        for _ in range(iters):
            sync(dev)
            t0 = time.perf_counter()
            loop.frame(next(ai))  # readback .cpu() syncs; sync again for cpu-async safety
            sync(dev)
            lat.append(time.perf_counter() - t0)
        segs = []
        for _ in range(iters):
            tm = SegTimer(dev)
            tm.start()
            loop.frame(next(ai), tm)
            segs.append(tm.acc)
    r = stats_ms(lat)
    r["fps"] = 1000.0 / r["median_ms"]
    names = ["h2d", "pre_other", "forward", "sampler", "post_math", "readback"]
    bd = {k: statistics.median(s.get(k, 0.0) for s in segs) for k in names}
    bd["host_device_ms"] = bd["h2d"] + bd["readback"]
    bd["breakdown_total_ms"] = statistics.median(sum(s.get(k, 0.0) for k in names) for s in segs)
    r["breakdown_ms"] = bd
    r["n_steps"] = n_steps
    return r


def run(device, sizes, dtypes, variants, steps, iters, warmup):
    res = {"env": env_info(device), "iters": iters, "warmup": warmup, "steps": list(steps),
           "note": "batch 1, full frame: pre + EDM Euler sampler + denoiser + clamp/uint8/.cpu() readback + ctx update. "
                   "median_ms from the un-instrumented pass; breakdown_ms from a per-segment-synced pass.",
           "results": []}
    for size in sizes:
        for dn in dtypes:
            for v in variants:
                base = {"size": size, "dtype": dn, "variant": v}
                try:
                    t0 = time.perf_counter()
                    built = build(size, device, dn, v)
                    sync(device)
                    base["build_s"] = time.perf_counter() - t0
                except VariantUnavailable as e:
                    res["results"].extend({**base, "n_steps": n, "skipped": str(e)} for n in steps)
                    continue
                except Exception as e:
                    res["results"].extend({**base, "n_steps": n, "error": "%s: %s" % (type(e).__name__, e)} for n in steps)
                    continue
                for n in steps:
                    row = dict(base)
                    try:
                        row.update(time_frames(built, n, iters, warmup))
                    except Exception as e:
                        row["n_steps"] = n
                        row["error"] = "%s: %s" % (type(e).__name__, e)
                    res["results"].append(row)
    return res


def format_table(res):
    hdr = "%-4s %-5s %-22s %3s %9s %8s %7s | %7s %7s %7s %7s %7s" % (
        "size", "dtype", "variant", "n", "median_ms", "p90_ms", "FPS", "fwd", "sampler", "h2d+rb", "pre", "post")
    lines = [hdr, "-" * len(hdr)]
    for r in res["results"]:
        head = "%-4s %-5s %-22s %3s" % (r["size"], r["dtype"], r["variant"][:22], r.get("n_steps", "-"))
        if "error" in r or "skipped" in r:
            lines.append(head + "  " + ("ERROR " + r["error"] if "error" in r else "SKIPPED " + r["skipped"])[:80])
        else:
            b = r["breakdown_ms"]
            lines.append(head + " %9.2f %8.2f %7.1f | %7.2f %7.2f %7.2f %7.2f %7.2f" % (
                r["median_ms"], r["p90_ms"], r["fps"], b["forward"], b["sampler"], b["host_device_ms"],
                b["pre_other"], b["post_math"]))
    return "\n".join(lines)


CSV_COLS = ["size", "dtype", "variant", "n_steps", "build_s", "median_ms", "p90_ms", "mean_ms", "min_ms", "fps",
            "forward_ms", "sampler_ms", "h2d_ms", "pre_other_ms", "post_math_ms", "readback_ms", "host_device_ms",
            "skipped", "error"]


def csv_row(r):
    b = r.get("breakdown_ms", {})
    g = lambda k: b.get(k)
    return [r.get("size"), r.get("dtype"), r.get("variant"), r.get("n_steps"), r.get("build_s"), r.get("median_ms"),
            r.get("p90_ms"), r.get("mean_ms"), r.get("min_ms"), r.get("fps"), g("forward"), g("sampler"), g("h2d"),
            g("pre_other"), g("post_math"), g("readback"), g("host_device_ms"), r.get("skipped", ""), r.get("error", "")]


def write_outputs(res, out):
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    p = os.path.splitext(out)[0] + ".csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in res["results"]:
            w.writerow(csv_row(r))
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    ap.add_argument("--sizes", nargs="+", default=["s", "m"])
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "fp16"], choices=list(DTYPES))
    ap.add_argument("--variants", nargs="+", default=["eager"])
    ap.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    variants = list(VARIANTS) if a.variants == ["all"] else a.variants
    res = run(a.device, a.sizes, a.dtypes, variants, a.steps, a.iters, a.warmup)
    print("env:", json.dumps(res["env"]))
    print(format_table(res))
    if a.out:
        print("wrote", a.out, "and", write_outputs(res, a.out))
    return res


if __name__ == "__main__":
    main()
