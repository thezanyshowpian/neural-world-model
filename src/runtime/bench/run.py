"""Batch-1 latency harness for the placeholder denoisers.

Run from repo root, e.g.
  /opt/anaconda3/bin/python3 -m src.runtime.bench.run --device mps --dtypes fp32 fp16 \
      --sizes all --iters 200 --warmup 30 --out runs/m0-bench/mac_mps.json
Also works as a single file next to unet.py (Kaggle): `from unet import ...` fallback.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import platform
import statistics
import sys
import time

import torch

try:
    from .unet import SIZES, count_flops, count_params, make_inputs, make_model
except ImportError:  # run as plain script / imported from a Kaggle working dir
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from unet import SIZES, count_flops, count_params, make_inputs, make_model

STEPS = (1, 2, 3, 4)
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_name(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "mps":
        return "Apple MPS (%s)" % platform.processor()
    return platform.processor() or platform.machine()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def stats_ms(lat_s):
    ms = [t * 1000 for t in lat_s]
    return {"median_ms": statistics.median(ms), "p90_ms": pct(ms, 0.9),
            "mean_ms": statistics.fmean(ms), "min_ms": min(ms), "n": len(ms)}


def time_forward(model, inputs, device, iters, warmup):
    """Per-iteration latencies in seconds: sync, perf_counter, forward, sync."""
    lat = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inputs)
        sync(device)
        for _ in range(iters):
            sync(device)
            t0 = time.perf_counter()
            model(*inputs)
            sync(device)
            lat.append(time.perf_counter() - t0)
    return lat


def prep(size, device, dtype_name):
    dtype = DTYPES[dtype_name]
    model = make_model(size).eval().to(device)
    inputs = make_inputs(1, device, dtype)
    if dtype == torch.float16:
        model = model.half()
    return model, inputs


def bench_one(size, device, dtype_name, iters, warmup):
    model, inputs = prep(size, device, dtype_name)
    lat = time_forward(model, inputs, device, iters, warmup)
    r = stats_ms(lat)
    r["fps"] = {str(n): 1000.0 / (n * r["median_ms"]) for n in STEPS}
    return r


def thermal(size, device, dtype_name, seconds=60.0, warmup=10):
    model, inputs = prep(size, device, dtype_name)
    stamps, lats = [], []
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inputs)
        sync(device)
        start = time.perf_counter()
        while True:
            sync(device)
            t0 = time.perf_counter()
            model(*inputs)
            sync(device)
            t1 = time.perf_counter()
            stamps.append(t0 - start)
            lats.append((t1 - t0) * 1000)
            if t1 - start >= seconds:
                break
    def med(lo, hi):
        v = [l for s, l in zip(stamps, lats) if lo <= s < hi]
        return statistics.median(v) if v else None
    total = stamps[-1]
    buckets = [{"t0": lo, "median_ms": med(lo, lo + 10)} for lo in range(0, int(total) + 1, 10) if med(lo, lo + 10) is not None]
    first, last = med(0, 10), med(total - 10, total + 1)
    return {"size": size, "dtype": dtype_name, "seconds": seconds, "n": len(lats),
            "median_first10s_ms": first, "median_last10s_ms": last,
            "slowdown_ratio": (last / first) if first and last else None, "per10s_median_ms": buckets}


def env_info(device):
    return {"torch": torch.__version__, "device": device, "device_name": device_name(device),
            "platform": platform.platform(), "python": platform.python_version(),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}


def run(device, sizes, dtypes, iters, warmup, do_thermal=False, thermal_size="m", thermal_seconds=60.0):
    res = {"env": env_info(device), "iters": iters, "warmup": warmup,
           "note": "batch 1; FPS = 1000/(n*median_ms) excludes sampler/pre/post overhead", "results": []}
    for size in sizes:
        m = make_model(size).eval()
        params = count_params(m)
        flops = count_flops(m, make_inputs(1))
        for dn in dtypes:
            row = {"size": size, "dtype": dn, "params": params, "flops": flops}
            try:
                row.update(bench_one(size, device, dn, iters, warmup))
            except Exception as e:  # record, do not abort
                row["error"] = "%s: %s" % (type(e).__name__, e)
            res["results"].append(row)
    if do_thermal:
        try:
            res["thermal"] = thermal(thermal_size, device, dtypes[0], thermal_seconds)
        except Exception as e:
            res["thermal"] = {"error": "%s: %s" % (type(e).__name__, e)}
    return res


def format_table(res):
    hdr = "%-4s %-5s %8s %9s %9s %8s %8s %8s | %7s %7s %7s %7s" % (
        "size", "dtype", "params_M", "GFLOPs", "median_ms", "p90_ms", "mean_ms", "min_ms", "FPS@1", "FPS@2", "FPS@3", "FPS@4")
    lines = [hdr, "-" * len(hdr)]
    for r in res["results"]:
        head = "%-4s %-5s %8.2f %9.2f" % (r["size"], r["dtype"], r["params"] / 1e6, r["flops"] / 1e9)
        if "error" in r:
            lines.append(head + "  ERROR " + r["error"][:80])
        else:
            lines.append(head + " %9.2f %8.2f %8.2f %8.2f | %7.1f %7.1f %7.1f %7.1f" % (
                r["median_ms"], r["p90_ms"], r["mean_ms"], r["min_ms"], *[r["fps"][str(n)] for n in STEPS]))
    return "\n".join(lines)


def write_outputs(res, out):
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    csv_path = os.path.splitext(out)[0] + ".csv"
    cols = ["size", "dtype", "params", "flops", "median_ms", "p90_ms", "mean_ms", "min_ms",
            "fps_1", "fps_2", "fps_3", "fps_4", "error"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in res["results"]:
            fps = r.get("fps", {})
            w.writerow([r["size"], r["dtype"], r["params"], r["flops"], r.get("median_ms"), r.get("p90_ms"),
                        r.get("mean_ms"), r.get("min_ms")] + [fps.get(str(n)) for n in STEPS] + [r.get("error", "")])
    return csv_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    ap.add_argument("--sizes", nargs="+", default=["all"])
    ap.add_argument("--dtypes", nargs="+", default=["fp32"], choices=list(DTYPES))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--thermal", action="store_true")
    ap.add_argument("--thermal-size", default="m")
    ap.add_argument("--thermal-seconds", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sizes = list(SIZES) if a.sizes == ["all"] else a.sizes
    res = run(a.device, sizes, a.dtypes, a.iters, a.warmup, a.thermal, a.thermal_size, a.thermal_seconds)
    print("env:", json.dumps(res["env"]))
    print(format_table(res))
    if "thermal" in res:
        t = res["thermal"]
        print("thermal:", json.dumps(t) if "error" in t else
              "size=%s first10s=%.2f ms last10s=%.2f ms ratio=%.3f per10s=%s" % (
                  t["size"], t["median_first10s_ms"], t["median_last10s_ms"], t["slowdown_ratio"],
                  [round(b["median_ms"], 2) for b in t["per10s_median_ms"]]))
    if a.out:
        print("wrote", a.out, "and", write_outputs(res, a.out))
    return res


if __name__ == "__main__":
    main()
