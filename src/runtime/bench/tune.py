"""Sweep harness: size x dtype x variant, forward-only (and optionally full-step) timing.

  .venv/bin/python -m src.runtime.bench.tune --device mps --sizes s m --dtypes fp32 fp16 \
      --variants eager --iters 200 --warmup 30 --out runs/m0-tune/mac_tune.json [--full-step --steps 1 2 3 4]

Per row: params/flops, build_s (variants.build wall time), first_call_s (first forward after build: compile /
graph capture shows up here), compile_s = build_s + first_call_s, then steady-state median/p90/mean/min ms
(after warm-up, device-synced per iteration, torch.inference_mode). Unsupported combos are recorded as
`skipped`, any other failure as `error`; the sweep never aborts. `--variants all` = every key of variants.VARIANTS.
Single-file importable in a flat dir next to run.py / unet.py / step_bench.py / variants.py (Kaggle).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import torch

try:
    from .run import DTYPES, STEPS, env_info, stats_ms, sync, time_forward
    from .unet import SIZES, count_flops, count_params, make_model, make_inputs
    from . import step_bench
except ImportError:  # flat dir (Kaggle)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import DTYPES, STEPS, env_info, stats_ms, sync, time_forward
    from unet import SIZES, count_flops, count_params, make_model, make_inputs
    import step_bench
try:
    from src.runtime.optim.variants import VARIANTS, VariantUnavailable, build
except ImportError:
    from variants import VARIANTS, VariantUnavailable, build


def tune_one(size, device, dtype, variant, iters, warmup, full_step=False, steps=STEPS, step_iters=None):
    row = {"size": size, "dtype": dtype, "variant": variant}
    try:
        t0 = time.perf_counter()
        built = build(size, device, dtype, variant)
        sync(device)
        row["build_s"] = time.perf_counter() - t0
        inputs = built.make_inputs(1)
        t1 = time.perf_counter()
        with torch.inference_mode():
            built.fn(*inputs)
        sync(device)
        row["first_call_s"] = time.perf_counter() - t1
        row["compile_s"] = row["build_s"] + row["first_call_s"]
        lat = time_forward(built.fn, inputs, device, iters, warmup)
        row.update(stats_ms(lat))
        if getattr(built, "notes", None):
            row["notes"] = built.notes
        if full_step:
            row["full_step"] = {}
            for n in steps:
                try:
                    row["full_step"][str(n)] = step_bench.time_frames(built, n, step_iters or iters, warmup)
                except Exception as e:
                    row["full_step"][str(n)] = {"error": "%s: %s" % (type(e).__name__, e)}
    except VariantUnavailable as e:
        row["skipped"] = str(e)
    except Exception as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    return row


def run(device, sizes, dtypes, variants, iters, warmup, full_step=False, steps=STEPS):
    res = {"env": env_info(device), "iters": iters, "warmup": warmup, "full_step": full_step,
           "note": "batch 1 forward-only; compile_s = build + first call, reported separately from steady state",
           "results": []}
    for size in sizes:
        m = make_model(size).eval()
        params, flops = count_params(m), count_flops(m, make_inputs(1))
        for dn in dtypes:
            for v in variants:
                row = tune_one(size, device, dn, v, iters, warmup, full_step, steps)
                row.update(params=params, flops=flops)
                res["results"].append(row)
    return res


def format_table(res):
    hdr = "%-4s %-5s %-24s %9s %8s %9s %9s | %s" % (
        "size", "dtype", "variant", "median_ms", "p90_ms", "build_s", "compile_s", "full-step FPS @n=1..4")
    lines = [hdr, "-" * len(hdr)]
    for r in res["results"]:
        head = "%-4s %-5s %-24s" % (r["size"], r["dtype"], r["variant"][:24])
        if "skipped" in r:
            lines.append(head + " SKIPPED " + r["skipped"][:70])
        elif "error" in r:
            lines.append(head + " ERROR " + r["error"][:70])
        else:
            fs = r.get("full_step")
            fps = " ".join("%.1f" % v["fps"] if "fps" in v else "err" for v in fs.values()) if fs else "-"
            lines.append(head + " %9.2f %8.2f %9.2f %9.2f | %s" % (
                r["median_ms"], r["p90_ms"], r["build_s"], r["compile_s"], fps))
    return "\n".join(lines)


CSV_COLS = ["size", "dtype", "variant", "params", "flops", "build_s", "first_call_s", "compile_s", "median_ms",
            "p90_ms", "mean_ms", "min_ms", "step_fps_1", "step_fps_2", "step_fps_3", "step_fps_4",
            "skipped", "error"]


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
            fs = r.get("full_step", {})
            w.writerow([r.get(c) for c in CSV_COLS[:12]] + [fs.get(str(n), {}).get("fps") for n in (1, 2, 3, 4)]
                       + [r.get("skipped", ""), r.get("error", "")])
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    ap.add_argument("--sizes", nargs="+", default=["all"])
    ap.add_argument("--dtypes", nargs="+", default=["fp32"], choices=list(DTYPES))
    ap.add_argument("--variants", nargs="+", default=["eager"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--full-step", action="store_true", help="also time full frames (sampler+pre/post) per row")
    ap.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sizes = list(SIZES) if a.sizes == ["all"] else a.sizes
    variants = list(VARIANTS) if a.variants == ["all"] else a.variants
    res = run(a.device, sizes, a.dtypes, variants, a.iters, a.warmup, a.full_step, a.steps)
    print("env:", json.dumps(res["env"]))
    print(format_table(res))
    if a.out:
        print("wrote", a.out, "and", write_outputs(res, a.out))
    return res


if __name__ == "__main__":
    main()
