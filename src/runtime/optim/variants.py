"""Speed variants of the placeholder denoiser (interface stub; p3-002 fills it in).

A variant is a '+'-joined string of toggles, e.g. "eager", "channels_last", "compile_ro+channels_last".
Contract (do not change signatures without telling the Lead; p3-003 imports this):

    build(size, device, dtype="fp32", variant="eager") -> Built

`Built.fn(x, ctx, action, sigma)` takes the SAME tensors as unet.Denoiser.forward, already on `device` and in
the right dtype/memory format (use Built.make_inputs to get them), and returns [1,3,64,64].
All warm-up / compilation / graph capture happens inside build() or on the first calls; callers do their own warm-up.
Unsupported combos must raise `VariantUnavailable` (callers record it as skipped), never crash a sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict

import torch

from src.runtime.bench.unet import make_inputs, make_model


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

    def make_inputs(self, batch: int = 1):
        x, ctx, act, sig = make_inputs(batch, self.device, self.dtype)
        return x, ctx, act, sig


# name -> one-line description; p3-002 extends. Required (where supported): see ticket p3-002.
VARIANTS = {"eager": "plain eager forward (the M0-4 baseline)"}

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def build(size: str, device: str, dtype: str = "fp32", variant: str = "eager") -> Built:
    if variant != "eager":
        raise VariantUnavailable("variant %r not implemented yet" % variant)
    dt = DTYPES[dtype]
    model = make_model(size).eval().to(device)
    if dt == torch.float16:
        model = model.half()
    return Built(fn=model, model=model, device=device, dtype=dt, variant=variant)
