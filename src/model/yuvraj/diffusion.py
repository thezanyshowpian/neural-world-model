"""DIAMOND-style diffusion denoiser around the repo's U-Net (src/runtime/bench/unet.py), with EDM preconditioning.

The network F sees the noisy next frame (scaled), the last 4 frames (12 channels, oldest first, in [-1, 1]), the key pressed
at the last frame, and the noise level. The denoiser is D(x, sigma) = c_skip x + c_out F(c_in x, ctx, a, sigma) (Karras et al.
2022). Training samples sigma log-normal and regresses F onto its target; sampling is a few Euler steps (DIAMOND uses 3)."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.runtime.bench.unet import SIZES, make_model

SIGMA_DATA = 0.5
P_MEAN, P_STD = -0.4, 1.2
SIGMA_MAX, SIGMA_MIN, RHO = 5.0, 2e-3, 7.0


class EDM(nn.Module):
    def __init__(self, size: str = "m"):
        super().__init__()
        self.size = size
        self.net = make_model(size)

    @staticmethod
    def scalings(sigma):
        s2, d2 = sigma ** 2, SIGMA_DATA ** 2
        c_skip = d2 / (s2 + d2)
        c_out = sigma * SIGMA_DATA / (s2 + d2).sqrt()
        c_in = 1 / (s2 + d2).sqrt()
        return c_skip, c_out, c_in

    def denoise(self, x, sigma, ctx, action):
        """x [B,3,H,W] noisy next frame, sigma [B], ctx [B,12,H,W], action [B] -> estimate of the clean next frame."""
        c_skip, c_out, c_in = (c.view(-1, 1, 1, 1) for c in self.scalings(sigma))
        f = self.net((c_in * x).to(ctx.dtype), ctx, action, sigma)
        return c_skip * x + c_out * f.float()

    def loss(self, y, ctx, action):
        """Mean squared error of F against its target. Equals the EDM-weighted loss on D (weight 1 / c_out^2)."""
        b = y.shape[0]
        sigma = torch.exp(P_MEAN + P_STD * torch.randn(b, device=y.device))
        x = y + torch.randn_like(y) * sigma.view(-1, 1, 1, 1)
        c_skip, c_out, c_in = (c.view(-1, 1, 1, 1) for c in self.scalings(sigma))
        f = self.net((c_in * x).to(ctx.dtype), ctx, action, sigma)
        target = (y - c_skip * x) / c_out
        return F.mse_loss(f.float(), target)


def karras_sigmas(steps: int, device="cpu"):
    ramp = torch.linspace(0, 1, steps, device=device)
    lo, hi = SIGMA_MIN ** (1 / RHO), SIGMA_MAX ** (1 / RHO)
    return torch.cat([(hi + ramp * (lo - hi)) ** RHO, torch.zeros(1, device=device)])


@torch.no_grad()
def sample(edm: EDM, ctx, action, steps: int = 3, generator=None):
    """Next frame(s) by Euler steps from noise. ctx [B,12,H,W] in [-1,1], action [B] long -> [B,3,H,W] in [-1,1]."""
    b, _, h, w = ctx.shape
    sig = karras_sigmas(steps, ctx.device)
    x = torch.randn(b, 3, h, w, device=ctx.device, generator=generator) * sig[0]
    for i in range(steps):
        s = sig[i].expand(b)
        d = (x - edm.denoise(x, s, ctx, action)) / sig[i]
        x = x + d * (sig[i + 1] - sig[i])
    return x.clamp(-1, 1)


def ema_update(ema: nn.Module, model: nn.Module, decay: float):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)


def make_ema(model: EDM) -> EDM:
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema
