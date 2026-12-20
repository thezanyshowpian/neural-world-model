"""Speed variants of the placeholder denoiser (internal task).

A variant is a '+'-joined string of toggles, e.g. "eager", "channels_last", "compile_ro+channels_last".
Contract (internal task imports this; do not change signatures without telling the Lead):

    build(size, device, dtype="fp32", variant="eager") -> Built

`Built.fn(x, ctx, action, sigma)` takes the SAME tensors as unet.Denoiser.forward, already on `device` and in
the right dtype/memory format (use Built.make_inputs to get them), and returns [1,3,64,64].
All warm-up / compilation / graph capture happens inside build() or on the first calls; callers do their own warm-up.
Unsupported combos raise `VariantUnavailable` (callers record it as skipped), never crash a sweep.

Toggles (applied in a fixed order, so '+' order does not matter):
  eager            plain forward (the M0-4 baseline); no-op toggle, may be combined with nothing else
  channels_last    model + inputs in NHWC memory format
  autocast         fp32 weights + torch.autocast(fp16) around the forward (dtype must be fp32; inputs stay fp32)
  tf32             torch.set_float32_matmul_precision("high") + cudnn/matmul TF32 (CUDA only; no-op on T4, which lacks TF32)
  merged_ada       all 35+ AdaGroupNorm scale/shift Linear layers fused into ONE Linear on `cond` (fewer ops)
  gn_fp32          (fp16 only) every GroupNorm runs in an fp32 island (cast up, normalise, cast back)
  attn_manual      (any) attention as explicit softmax(QK^T/sqrt(d))V instead of F.scaled_dot_product_attention
  cudnn_benchmark  torch.backends.cudnn.benchmark=True (CUDA)
  compile_default  torch.compile(model)                              (CUDA, MPS if inductor works)
  compile_ro       torch.compile(model, mode="reduce-overhead")      (CUDA)
  compile_ma       torch.compile(model, mode="max-autotune")         (CUDA; slow compile, time in notes)
  cudagraph        manual torch.cuda.CUDAGraph capture, static inputs, replay (CUDA; fn copies inputs in)
Env VARIANTS_COMPILE_TIMEOUT_S=N caps the first (compiling) call of compile_* variants (POSIX main thread).
Process-global flags (cudnn.benchmark, matmul precision) are reset on every build() so variants do not leak.
Standalone: torch + stdlib + unet.py (flat import fallback like bench/run.py).
"""
from __future__ import annotations

import contextlib
import math
import os
import signal
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from typing import Callable, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..bench import unet as _U
except ImportError:
    try:
        from src.runtime.bench import unet as _U
    except ImportError:  # flat dir on Kaggle: variants.py next to unet.py
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import unet as _U

make_inputs = _U.make_inputs
make_model = _U.make_model


class VariantUnavailable(RuntimeError):
    pass


@dataclass
class Built:
    fn: Callable
    model: torch.nn.Module
    device: str
    dtype: torch.dtype
    variant: str
    notes: Dict = field(default_factory=dict)
    channels_last: bool = False

    def make_inputs(self, batch: int = 1):
        x, ctx, act, sig = make_inputs(batch, self.device, self.dtype)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
            ctx = ctx.contiguous(memory_format=torch.channels_last)
        return x, ctx, act, sig


_ALL = ("cpu", "mps", "cuda")
# name -> one-line description (contract from the stub; harness may print/join these)
VARIANTS = {
    "eager": "plain eager forward (the M0-4 baseline)",
    "channels_last": "model + inputs in NHWC memory format",
    "autocast": "fp32 model under torch.autocast(fp16); dtype must be fp32",
    "tf32": "TF32 matmul/cudnn (Ampere+; no effect on T4)",
    "merged_ada": "fuse all AdaGroupNorm scale/shift Linears into one Linear",
    "gn_fp32": "fp16 only: GroupNorm in fp32 islands",
    "attn_manual": "manual softmax attention instead of F.scaled_dot_product_attention",
    "cudnn_benchmark": "cudnn.benchmark=True",
    "compile_default": "torch.compile default mode",
    "compile_ro": "torch.compile mode=reduce-overhead",
    "compile_ma": "torch.compile mode=max-autotune",
    "cudagraph": "manual CUDAGraph capture + replay",
}
SUPPORTED_DEVICES = {k: _ALL for k in VARIANTS}
SUPPORTED_DEVICES.update({"tf32": ("cuda",), "cudnn_benchmark": ("cuda",), "compile_default": ("cuda", "mps"),
                          "compile_ro": ("cuda",), "compile_ma": ("cuda",), "cudagraph": ("cuda",)})

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
_COMPILE = {"compile_default": None, "compile_ro": "reduce-overhead", "compile_ma": "max-autotune"}


def parse(variant: str):
    toggles = [t for t in variant.split("+") if t]
    if not toggles:
        raise VariantUnavailable("empty variant")
    for t in toggles:
        if t not in VARIANTS:
            raise VariantUnavailable("unknown variant toggle %r" % t)
    if len(set(toggles)) != len(toggles):
        raise VariantUnavailable("duplicate toggle in %r" % variant)
    if sum(t in _COMPILE for t in toggles) > 1:
        raise VariantUnavailable("at most one compile_* toggle")
    if "eager" in toggles and len(toggles) > 1:
        raise VariantUnavailable("'eager' cannot be combined")
    return set(toggles)


# ------------------------------------------------------------------ patches (instance-level, model file untouched)
class _Fp32Island(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner.float()

    def forward(self, x):
        return self.inner(x.float()).to(x.dtype)


def _patch_gn_fp32(model):
    for mod in list(model.modules()):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.GroupNorm):
                setattr(mod, name, _Fp32Island(ch))


def _attn_manual_forward(self, x, cond):
    b, c, h, w = x.shape
    n = h * w
    q, k, v = self.qkv(self.norm(x, cond)).reshape(b, 3, self.heads, c // self.heads, n).transpose(-1, -2).unbind(1)
    att = torch.softmax((q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(q.shape[-1])), dim=-1)
    o = (att @ v).transpose(-1, -2).reshape(b, c, h, w)
    return x + self.out(o)


def _patch_attn_manual(model):
    for mod in model.modules():
        if isinstance(mod, _U.SelfAttention):
            mod.forward = types.MethodType(_attn_manual_forward, mod)


def _ada_forward(self, x, cond):
    scale, shift = self._ss[:, :, None, None].chunk(2, dim=1)
    return self.norm(x) * (1 + scale) + shift


def _patch_merged_ada(model):
    adas = [m for m in model.modules() if isinstance(m, _U.AdaGroupNorm)]
    w = torch.cat([a.proj.weight.data for a in adas], 0)
    bias = torch.cat([a.proj.bias.data for a in adas], 0)
    lin = nn.Linear(w.shape[1], w.shape[0]).to(w.device, w.dtype)
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(bias)
    model.merged_ada_proj = lin
    sizes = [a.proj.out_features for a in adas]
    for a in adas:
        a.forward = types.MethodType(_ada_forward, a)
    orig_embed = model.embed

    def embed(action, sigma):
        cond = orig_embed(action, sigma)
        for a, piece in zip(adas, lin(cond).split(sizes, dim=1)):
            a._ss = piece
        return cond

    model.embed = embed


# ------------------------------------------------------------------ build
def _reset_globals(toggles, device):
    torch.backends.cudnn.benchmark = "cudnn_benchmark" in toggles
    tf = "tf32" in toggles
    torch.set_float32_matmul_precision("high" if tf else "highest")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf
        torch.backends.cudnn.allow_tf32 = tf


@contextlib.contextmanager
def _time_limit(seconds: float):
    """Raise VariantUnavailable if the block runs longer than `seconds` (0 = no cap). POSIX main thread only;
    otherwise silently uncapped. Used to cap compile time (env VARIANTS_COMPILE_TIMEOUT_S)."""
    if not seconds or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, frame):
        raise VariantUnavailable("compile exceeded %ss (VARIANTS_COMPILE_TIMEOUT_S)" % seconds)

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def build(size: str, device: str, dtype: str = "fp32", variant: str = "eager") -> Built:
    toggles = parse(variant)
    if dtype not in DTYPES:
        raise VariantUnavailable("unknown dtype %r" % dtype)
    dt = DTYPES[dtype]
    for t in toggles:
        if device not in SUPPORTED_DEVICES[t]:
            raise VariantUnavailable("%s not supported on %s" % (t, device))
    if device == "cuda" and not torch.cuda.is_available():
        raise VariantUnavailable("cuda not available")
    if device == "mps" and not torch.backends.mps.is_available():
        raise VariantUnavailable("mps not available")
    if "autocast" in toggles and dt != torch.float32:
        raise VariantUnavailable("autocast needs dtype=fp32 (fp32 weights, fp16 compute)")
    if "gn_fp32" in toggles and dt != torch.float16:
        raise VariantUnavailable("gn_fp32 only meaningful for dtype=fp16")

    _reset_globals(toggles, device)
    notes: Dict = {}
    with torch.random.fork_rng(devices=[]):  # same weights in every variant, so outputs are comparable
        torch.manual_seed(0)
        model = make_model(size).eval().to(device)
    if dt == torch.float16:
        model = model.half()
    cl = "channels_last" in toggles
    if cl:
        model = model.to(memory_format=torch.channels_last)
    if "merged_ada" in toggles:
        _patch_merged_ada(model)
    if "gn_fp32" in toggles:
        _patch_gn_fp32(model)
    if "attn_manual" in toggles:
        _patch_attn_manual(model)

    run_model = model
    if "autocast" in toggles:
        inner = model

        def run_model(*a):  # noqa: F811
            with torch.autocast(device, dtype=torch.float16):
                return inner(*a)

    ctoggle = next((t for t in toggles if t in _COMPILE), None)
    if ctoggle:
        # per-code-object recompile limit (8) would silently fall back to eager in a long sweep
        torch._dynamo.reset()
        notes["backend"] = "inductor"
        mode = _COMPILE[ctoggle]
        run_model = torch.compile(run_model, mode=mode) if mode else torch.compile(run_model)

    built = Built(fn=run_model, model=model, device=device, dtype=dt, variant=variant, notes=notes, channels_last=cl)
    ex = built.make_inputs(1)

    def guarded_first_call(fn):
        t0 = time.perf_counter()
        try:
            with _time_limit(float(os.environ.get("VARIANTS_COMPILE_TIMEOUT_S", "0"))), torch.inference_mode():
                out = fn(*ex)
            _sync(device)
        except VariantUnavailable:
            raise
        except Exception as e:  # compile/backend failure on this device: report as skipped, not crash
            raise VariantUnavailable("%s failed on %s: %s: %s" % (variant, device, type(e).__name__, str(e)[:300]))
        notes["first_call_s"] = time.perf_counter() - t0
        return out

    if ctoggle:
        guarded_first_call(built.fn)
        notes["compile_s"] = notes["first_call_s"]

    if "cudagraph" in toggles:
        built.fn = _make_cudagraph(run_model, ex, device, notes, variant)
    return built


def _make_cudagraph(fn, ex, device, notes, variant):
    static = [t.clone() for t in ex]
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                fn(*static)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g):
            out = fn(*static)
    except Exception as e:
        raise VariantUnavailable("cudagraph capture failed: %s: %s" % (type(e).__name__, str(e)[:300]))
    notes["cudagraph"] = "static inputs; fn copies inputs in, replays, returns the static output (valid until next call)"

    def graphed(x, ctx, act, sig):
        for dst, src in zip(static, (x, ctx, act, sig)):
            dst.copy_(src)
        g.replay()
        return out

    return graphed
