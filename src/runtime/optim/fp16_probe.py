"""fp16-vs-fp32 investigation for the placeholder U-Net (internal task).

  python -m src.runtime.optim.fp16_probe --device mps --sizes s m --out runs/fp16_probe.json

Experiments (all batch 1, 64x64, medians of --iters timed calls with sync):
  ops      per-op micro-benchmarks at the real shapes of the size's U-Net, fp32 vs fp16
  ablate   whole-model fp16 forward where ONE module kind (GroupNorm / SDPA / Conv2d / Linear) is run in fp32
           (input cast up, output cast back); the recovery vs plain fp16 attributes the slowdown
  modes    eager fp32, .half(), autocast(fp16) over fp32, channels_last variants
  profile  torch.profiler top ops (CPU + device activities) for fp32 and fp16
  casts    count dtype-cast kernels / fp32 islands inside forward (embed path)
Standalone: needs only torch + stdlib + unet.py (flat import fallback like run.py).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..bench import unet as U
except ImportError:
    try:
        from src.runtime.bench import unet as U
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import unet as U


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


WARMUP = 15


def bench(fn, device, iters=100, warmup=None):
    warmup = WARMUP if warmup is None else warmup
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(iters):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


# ---------------------------------------------------------------- ops
def bench_batched(fn, device, reps=50, iters=15, warmup=3):
    """Median ms per call with `reps` calls queued between one pair of syncs (removes the sync/readback floor)."""
    for _ in range(warmup * reps):
        fn()
    sync(device)
    ts = []
    for _ in range(iters):
        sync(device)
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        sync(device)
        ts.append((time.perf_counter() - t) * 1000 / reps)
    return statistics.median(ts)


def collect_shapes(model, inputs):
    """Record (kind, shapes) of every distinct GroupNorm / Conv2d / SDPA call in a forward."""
    seen = {}
    hooks = []

    def gn(m, i, o):
        k = ("groupnorm", tuple(i[0].shape), m.num_groups)
        seen[k] = seen.get(k, 0) + 1

    def cv(m, i, o):
        k = ("conv2d", tuple(i[0].shape), m.out_channels, m.kernel_size[0], m.stride[0])
        seen[k] = seen.get(k, 0) + 1

    for m in model.modules():
        if isinstance(m, nn.GroupNorm):
            hooks.append(m.register_forward_hook(gn))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(cv))
    orig = F.scaled_dot_product_attention

    def sdpa(q, k, v, *a, **kw):
        kk = ("sdpa", tuple(q.shape))
        seen[kk] = seen.get(kk, 0) + 1
        return orig(q, k, v, *a, **kw)

    F.scaled_dot_product_attention = sdpa
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        F.scaled_dot_product_attention = orig
        for h in hooks:
            h.remove()
    return seen


def op_fn(key, dtype, device):
    kind = key[0]
    g = lambda *s: torch.randn(*s, device=device, dtype=dtype)
    if kind == "groupnorm":
        x = g(*key[1])
        gnm = nn.GroupNorm(key[2], key[1][1], affine=False).to(device, dtype)
        return lambda: gnm(x)
    if kind == "conv2d":
        x = g(*key[1])
        c = nn.Conv2d(key[1][1], key[2], key[3], stride=key[4], padding=key[3] // 2).to(device, dtype)
        return lambda: c(x)
    if kind == "sdpa":
        q, k, v = g(*key[1]), g(*key[1]), g(*key[1])
        return lambda: F.scaled_dot_product_attention(q, k, v)
    raise ValueError(kind)


def extra_ops(device, dtype, ch=48, res=32):
    x = torch.randn(1, ch, res, res, device=device, dtype=dtype)
    y = torch.randn(1, ch, res, res, device=device, dtype=dtype)
    w = torch.randn(1, ch, 1, 1, device=device, dtype=dtype)
    return {
        "silu": lambda: F.silu(x),
        "interpolate_nearest_x2": lambda: F.interpolate(x, scale_factor=2.0, mode="nearest"),
        "cat_dim1": lambda: torch.cat([x, y], dim=1),
        "adaln_affine (x*(1+s)+b)": lambda: x * (1 + w) + w,
        "add": lambda: x + y,
    }


def run_ops(model, inputs, device, dtypes=(torch.float32, torch.float16), iters=60):
    shapes = collect_shapes(model, inputs)
    rows = []
    for key, count in shapes.items():
        row = {"op": str(key), "kind": key[0], "calls_per_fwd": count}
        for dt in dtypes:
            ms = bench_batched(op_fn(key, dt, device), device)
            row["fp32_ms" if dt == torch.float32 else "fp16_ms"] = ms
        rows.append(row)
    ex = {dt: extra_ops(device, dt) for dt in dtypes}
    for name in ex[torch.float32]:
        rows.append({"op": name, "kind": "elementwise", "calls_per_fwd": None,
                     "fp32_ms": bench_batched(ex[torch.float32][name], device),
                     "fp16_ms": bench_batched(ex[torch.float16][name], device)})
    for r in rows:
        r["ratio"] = r["fp16_ms"] / r["fp32_ms"]
        r["fwd_fp32_ms"] = None if r["calls_per_fwd"] is None else r["calls_per_fwd"] * r["fp32_ms"]
        r["fwd_fp16_ms"] = None if r["calls_per_fwd"] is None else r["calls_per_fwd"] * r["fp16_ms"]
    return rows


# ---------------------------------------------------------------- ablation
class Fp32Island(nn.Module):
    """Run `inner` in fp32 inside an otherwise-fp16 model."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner.float()

    def forward(self, x, *a):
        return self.inner(x.float(), *a).to(x.dtype)


def make_fp16_with_fp32(size, device, kinds):
    m = U.make_model(size).eval().to(device).half()
    if "conv" in kinds:
        for n, mod in list(m.named_modules()):
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.Conv2d):
                    setattr(mod, cn, Fp32Island(ch))
    if "groupnorm" in kinds:
        for n, mod in list(m.named_modules()):
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.GroupNorm):
                    setattr(mod, cn, Fp32Island(ch))
    if "sdpa" in kinds:
        for mod in m.modules():
            if isinstance(mod, U.SelfAttention):
                mod.forward = _sdpa_fp32_forward.__get__(mod)
    return m


def _sdpa_fp32_forward(self, x, cond):
    b, c, h, w = x.shape
    n = h * w
    q, k, v = self.qkv(self.norm(x, cond)).reshape(b, 3, self.heads, c // self.heads, n).transpose(-1, -2).unbind(1)
    o = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(x.dtype)
    o = o.transpose(-1, -2).reshape(b, c, h, w)
    return x + self.out(o)


def run_ablate(size, device, iters):
    inp32 = U.make_inputs(1, device, torch.float32)
    inp16 = U.make_inputs(1, device, torch.float16)
    out = {}
    with torch.no_grad():
        m32 = U.make_model(size).eval().to(device)
        out["fp32"] = bench(lambda: m32(*inp32), device, iters)
        m16 = U.make_model(size).eval().to(device).half()
        out["fp16"] = bench(lambda: m16(*inp16), device, iters)
        for kinds in (["groupnorm"], ["sdpa"], ["conv"], ["groupnorm", "sdpa"]):
            m = make_fp16_with_fp32(size, device, kinds)
            out["fp16 + fp32 " + "+".join(kinds)] = bench(lambda: m(*inp16), device, iters)
    return out


def run_modes(size, device, iters):
    out = {}
    inp32 = U.make_inputs(1, device, torch.float32)
    inp16 = U.make_inputs(1, device, torch.float16)
    cl = lambda ins: tuple(t.contiguous(memory_format=torch.channels_last) if t.dim() == 4 else t for t in ins)
    with torch.no_grad():
        m32 = U.make_model(size).eval().to(device)
        out["fp32 eager"] = bench(lambda: m32(*inp32), device, iters)
        m16 = U.make_model(size).eval().to(device).half()
        out["fp16 .half()"] = bench(lambda: m16(*inp16), device, iters)
        ac = lambda: torch.autocast(device, dtype=torch.float16)
        try:
            with ac():
                out["fp32 model + autocast(fp16)"] = bench(lambda: _ac_call(m32, inp32, device), device, iters)
        except Exception as e:  # noqa
            out["fp32 model + autocast(fp16)"] = "error: %s" % e
        m32c = U.make_model(size).eval().to(device).to(memory_format=torch.channels_last)
        i32c = cl(inp32)
        out["fp32 channels_last"] = bench(lambda: m32c(*i32c), device, iters)
        m16c = U.make_model(size).eval().to(device).half().to(memory_format=torch.channels_last)
        i16c = cl(inp16)
        out["fp16 channels_last"] = bench(lambda: m16c(*i16c), device, iters)
    return out


def _ac_call(m, inp, device):
    with torch.autocast(device, dtype=torch.float16):
        return m(*inp)


# ---------------------------------------------------------------- profile / casts
def run_profile(size, device, dtype, topk=12):
    from torch.profiler import ProfilerActivity, profile
    m = U.make_model(size).eval().to(device)
    if dtype == torch.float16:
        m = m.half()
    inp = U.make_inputs(1, device, dtype)
    acts = [ProfilerActivity.CPU]
    if device == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with torch.no_grad():
        for _ in range(5):
            m(*inp)
        sync(device)
        with profile(activities=acts) as prof:
            for _ in range(10):
                m(*inp)
            sync(device)
    rows = []
    for e in prof.key_averages():
        rows.append({"name": e.key, "count": e.count // 10,
                     "cpu_self_ms_per_fwd": e.self_cpu_time_total / 1000 / 10,
                     "cpu_total_ms_per_fwd": e.cpu_time_total / 1000 / 10})
    rows.sort(key=lambda r: -r["cpu_self_ms_per_fwd"])
    return rows[:topk]


def run_cpu_fallback(size, device):
    """Does any op fall back to CPU on MPS? Runs fp16 forward with PYTORCH_MPS_... warnings captured."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = U.make_model(size).eval().to(device).half()
        inp = U.make_inputs(1, device, torch.float16)
        with torch.no_grad():
            m(*inp)
        sync(device)
    return {"env_PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "warnings": sorted({str(x.message)[:200] for x in w})}


def run_casts(size, device):
    """Count dtype-conversion ops (aten::to / _to_copy) in one fp16 forward."""
    from torch.profiler import ProfilerActivity, profile
    m = U.make_model(size).eval().to(device).half()
    inp = U.make_inputs(1, device, torch.float16)
    with torch.no_grad():
        m(*inp)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            m(*inp)
            sync(device)
    c = {}
    for e in prof.key_averages():
        if e.key in ("aten::to", "aten::_to_copy", "aten::copy_", "aten::float", "aten::half"):
            c[e.key] = e.count
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--sizes", nargs="+", default=["s", "m"])
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--only", nargs="*", default=None, help="subset of: ops ablate modes profile casts fallback")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    global WARMUP
    WARMUP = a.warmup
    want = lambda k: a.only is None or k in a.only
    res = {"torch": torch.__version__, "device": a.device, "sizes": {}}
    for size in a.sizes:
        r = {}
        inp = U.make_inputs(1, a.device, torch.float32)
        if want("ops"):
            m = U.make_model(size).eval().to(a.device)
            r["ops"] = run_ops(m, inp, a.device, iters=a.iters)
        if want("ablate"):
            r["ablate"] = run_ablate(size, a.device, a.iters)
        if want("modes"):
            r["modes"] = run_modes(size, a.device, a.iters)
        if want("profile"):
            r["profile_fp32"] = run_profile(size, a.device, torch.float32)
            r["profile_fp16"] = run_profile(size, a.device, torch.float16)
        if want("casts"):
            r["casts_fp16_fwd"] = run_casts(size, a.device)
        if want("fallback"):
            r["cpu_fallback"] = run_cpu_fallback(size, a.device)
        res["sizes"][size] = r
        print(json.dumps({size: {k: v for k, v in r.items() if k in ("ablate", "modes", "casts_fp16_fwd", "cpu_fallback")}}, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
