"""DIAMOND-style diffusion denoiser around the repo's U-Net (src/runtime/bench/unet.py), with EDM preconditioning.

The network F sees the noisy next frame (scaled), the last K frames (3K channels, oldest first, in [-1, 1]; K = 4 by default), the
key pressed at the last frame, and the noise level. Optional context-noise training (ctx_noise > 0): the past frames get Gaussian noise
of a random strength during training, and that strength is given to the network as one extra context plane (0 = clean, which is
what sampling uses), so the model learns to cope with its own imperfect frames. The denoiser is D(x, sigma) = c_skip x + c_out F(c_in x, ctx, a, sigma) (Karras et al.
2022). Training samples sigma log-normal and regresses F onto its target; sampling is a few Euler steps (DIAMOND uses 3)."""
from __future__ import annotations

import copy
import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.runtime.bench.unet import SIZES, Denoiser

SIGMA_DATA = 0.5
P_MEAN, P_STD = -0.4, 1.2
SIGMA_MAX, SIGMA_MIN, RHO = 5.0, 2e-3, 7.0


class EDM(nn.Module):
    def __init__(self, size: str = "m", ctx_frames: int = 4, ctx_noise: float = 0.0):
        super().__init__()
        self.size, self.ctx_frames, self.ctx_noise = size, ctx_frames, ctx_noise
        cfg = dataclasses.replace(SIZES[size], in_ch=3 + 3 * ctx_frames + (1 if ctx_noise > 0 else 0))
        self.net = Denoiser(cfg)

    def _ctx(self, ctx, level=None):
        """append the context-noise level plane (only when the model was built with ctx_noise > 0)"""
        if self.ctx_noise <= 0:
            return ctx
        if level is None:
            level = ctx.new_zeros(ctx.shape[0])
        plane = level.view(-1, 1, 1, 1).to(ctx.dtype).expand(-1, 1, ctx.shape[-2], ctx.shape[-1])
        return torch.cat([ctx, plane], 1)

    @staticmethod
    def scalings(sigma):
        s2, d2 = sigma ** 2, SIGMA_DATA ** 2
        c_skip = d2 / (s2 + d2)
        c_out = sigma * SIGMA_DATA / (s2 + d2).sqrt()
        c_in = 1 / (s2 + d2).sqrt()
        return c_skip, c_out, c_in

    def denoise(self, x, sigma, ctx, action):
        """x [B,3,H,W] noisy next frame, sigma [B], ctx [B,3K,H,W], action [B] -> estimate of the clean next frame."""
        ctx = self._ctx(ctx)
        c_skip, c_out, c_in = (c.view(-1, 1, 1, 1) for c in self.scalings(sigma))
        f = self.net((c_in * x).to(ctx.dtype), ctx, action, sigma)
        return c_skip * x + c_out * f.float()

    def loss(self, y, ctx, action):
        """Mean squared error of F against its target. Equals the EDM-weighted loss on D (weight 1 / c_out^2)."""
        b = y.shape[0]
        level = None
        if self.ctx_noise > 0:
            level = torch.rand(b, device=y.device) * (torch.rand(b, device=y.device) < 0.7)      # 30% of samples keep a clean context
            ctx = ctx + torch.randn_like(ctx) * (level * self.ctx_noise).view(-1, 1, 1, 1)
        ctx = self._ctx(ctx, level)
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
    """Next frame(s) by Euler steps from noise. ctx [B,3K,H,W] in [-1,1], action [B] long -> [B,3,H,W] in [-1,1]."""
    b, _, h, w = ctx.shape
    sig = karras_sigmas(steps, ctx.device)
    x = torch.randn(b, 3, h, w, device=ctx.device, generator=generator) * sig[0]
    for i in range(steps):
        s = sig[i].expand(b)
        d = (x - edm.denoise(x, s, ctx, action)) / sig[i]
        x = x + d * (sig[i + 1] - sig[i])
    return x.clamp(-1, 1)


@torch.no_grad()
def rollout_context(edm: EDM, frames, actions, steps: int = 3):
    """Own-rollout training context. frames (B, K+R, 3, H, W) real, oldest first; actions (B, R+1) = a[t-R .. t].
    The model (normally the EMA copy) replays the last R steps itself from the K real frames before them, with the real keys, so the
    context it hands back (B, 3K, H, W) ends in R frames the model generated, as it will see them at test time. The training target stays the
    real next frame, so the network learns to pull its own drifted frames back to the real game. R = frames.shape[1] - K."""
    k, r = edm.ctx_frames, frames.shape[1] - edm.ctx_frames
    assert actions.shape[1] == r + 1, "actions must be a[t-R .. t]"
    b, _, _, h, w = frames.shape
    ctx = frames[:, :k].reshape(b, 3 * k, h, w)
    for i in range(r):
        gen = sample(edm, ctx, actions[:, i], steps)
        ctx = torch.cat([ctx[:, 3:], gen], 1)
    return ctx


def ema_update(ema: nn.Module, model: nn.Module, decay: float):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)


def make_ema(model: EDM) -> EDM:
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema
