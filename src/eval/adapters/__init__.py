"""Model adapters behind the WorldModel Protocol (src/eval/world_model.py).

resolve("yuvraj_m2:<ckpt path>") -> WorldModel. Lazy: nothing heavy is imported until a spec is resolved.
make_model(spec) = resolve(spec): to be wired by whoever owns the CLIs (harness.resolve_model, control*.py use fakes.make):
    if spec.startswith(tuple(f"{p}:" for p in adapters.PREFIXES)): return adapters.resolve(spec)
"""
from __future__ import annotations

PREFIXES = ("yuvraj_m2",)


def resolve(name_or_path: str):
    prefix, _, rest = str(name_or_path).partition(":")
    if prefix == "yuvraj_m2" and rest:
        from src.eval.adapters.yuvraj_m2 import YuvrajM2
        return YuvrajM2.load(rest)
    raise KeyError(f"unknown model spec {name_or_path!r}; use yuvraj_m2:<ckpt path>")


make_model = resolve
