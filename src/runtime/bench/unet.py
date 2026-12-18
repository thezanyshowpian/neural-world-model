"""DIAMOND-style U-Net denoiser (random weights, benchmark only) + param/FLOP counting.

Single-file importable: depends only on torch + stdlib.

FLOP counting method: FLOPs = 2 x MACs. Forward hooks over nn.Conv2d and nn.Linear count
MACs from the output shape and weight shape (bias adds and norms/activations ignored);
each SelfAttention module additionally reports its two attention matmuls (QK^T and AV),
each N*N*C MACs per sample, N = H*W tokens. Everything else (GroupNorm, SiLU, resize,
elementwise) is not counted, so numbers are a slight under-estimate (<~2%).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ACTIONS = 18


@dataclass(frozen=True)
class UNetConfig:
    base: int                      # channels at the highest resolution
    mults: Tuple[int, ...]         # channel multiplier per level (64,32,16,8,...)
    blocks: int                    # ResBlocks per level (encoder; decoder uses blocks+1 with skips)
    attn_levels: Tuple[int, ...]   # level indices with self-attention (lowest resolutions)
    target_params_m: float = 0.0   # nominal target, millions
    in_ch: int = 15                # 3 noisy + 12 context (K=4 frames)
    out_ch: int = 3
    cond_mult: int = 4             # cond dim = cond_mult * base
    fourier_dim: int = 16


# Tuned so actual params are within ~25% of the nominal targets (see tests).
SIZES = {
    "xs": UNetConfig(base=16, mults=(1, 2, 3, 4), blocks=1, attn_levels=(3,), target_params_m=1.0),
    "s": UNetConfig(base=24, mults=(1, 2, 3, 4), blocks=1, attn_levels=(3,), target_params_m=3.0),
    "m": UNetConfig(base=32, mults=(1, 2, 3, 5), blocks=2, attn_levels=(2, 3), target_params_m=10.0),
    "l": UNetConfig(base=48, mults=(1, 2, 4, 4), blocks=3, attn_levels=(2, 3), target_params_m=25.0),
    "xl": UNetConfig(base=64, mults=(1, 2, 4, 5), blocks=3, attn_levels=(2, 3), target_params_m=50.0),
}


def _groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class AdaGroupNorm(nn.Module):
    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(ch), ch, affine=False)
        self.proj = nn.Linear(cond_dim, 2 * ch)

    def forward(self, x, cond):
        scale, shift = self.proj(cond)[:, :, None, None].chunk(2, dim=1)
        return self.norm(x) * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, cond_dim: int):
        super().__init__()
        self.n1 = AdaGroupNorm(cin, cond_dim)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = AdaGroupNorm(cout, cond_dim)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.c1(F.silu(self.n1(x, cond)))
        h = self.c2(F.silu(self.n2(h, cond)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch: int, cond_dim: int, head_dim: int = 32):
        super().__init__()
        self.heads = max(1, ch // head_dim)
        self.norm = AdaGroupNorm(ch, cond_dim)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.out = nn.Conv2d(ch, ch, 1)
        self.attn_macs = 0  # per-sample MACs of the two attention matmuls, set on forward

    def forward(self, x, cond):
        b, c, h, w = x.shape
        n = h * w
        self.attn_macs = 2 * n * n * c
        q, k, v = self.qkv(self.norm(x, cond)).reshape(b, 3, self.heads, c // self.heads, n).transpose(-1, -2).unbind(1)
        o = F.scaled_dot_product_attention(q, k, v)  # [b, heads, n, d]
        o = o.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.out(o)


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Denoiser(nn.Module):
    """forward(x_noisy[B,3,64,64], ctx[B,12,64,64], action[B] long, sigma[B]) -> [B,3,64,64]."""

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        cd = cfg.cond_mult * cfg.base
        self.register_buffer("fourier_w", torch.randn(cfg.fourier_dim // 2) * 2.0)  # fixed random Fourier freqs
        self.noise_mlp = nn.Sequential(nn.Linear(cfg.fourier_dim, cd), nn.SiLU(), nn.Linear(cd, cd))
        self.act_emb = nn.Embedding(NUM_ACTIONS, cd)
        self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(cd, cd))

        chs = [cfg.base * m for m in cfg.mults]
        self.conv_in = nn.Conv2d(cfg.in_ch, chs[0], 3, padding=1)

        self.down = nn.ModuleList()   # per level: ModuleList of blocks (+attn)
        self.downs = nn.ModuleList()  # downsamplers
        skip_chs = [chs[0]]
        cur = chs[0]
        for lvl, ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(cfg.blocks):
                blocks.append(ResBlock(cur, ch, cd))
                cur = ch
                if lvl in cfg.attn_levels:
                    blocks.append(SelfAttention(cur, cd))
                skip_chs.append(cur)
            self.down.append(blocks)
            if lvl < len(chs) - 1:
                self.downs.append(Down(cur))
                skip_chs.append(cur)

        self.mid = nn.ModuleList([ResBlock(cur, cur, cd), SelfAttention(cur, cd), ResBlock(cur, cur, cd)])

        self.up = nn.ModuleList()
        self.ups = nn.ModuleList()
        for lvl in reversed(range(len(chs))):
            ch = chs[lvl]
            blocks = nn.ModuleList()
            for _ in range(cfg.blocks + 1):
                blocks.append(ResBlock(cur + skip_chs.pop(), ch, cd))
                cur = ch
                if lvl in cfg.attn_levels:
                    blocks.append(SelfAttention(cur, cd))
            self.up.append(blocks)
            if lvl > 0:
                self.ups.append(Up(cur))

        self.norm_out = nn.GroupNorm(_groups(cur), cur)
        self.conv_out = nn.Conv2d(cur, cfg.out_ch, 3, padding=1)

    def embed(self, action, sigma):
        c_noise = torch.log(sigma.float()) / 4
        f = c_noise[:, None] * self.fourier_w.float()[None] * 2 * math.pi
        f = torch.cat([f.cos(), f.sin()], dim=-1).to(self.act_emb.weight.dtype)
        return self.cond_mlp(self.noise_mlp(f) + self.act_emb(action))

    @staticmethod
    def _run(blocks, x, cond):
        for b in blocks:
            x = b(x, cond)
        return x

    def forward(self, x_noisy, ctx, action, sigma):
        cond = self.embed(action, sigma)
        x = self.conv_in(torch.cat([x_noisy, ctx], dim=1))
        skips = [x]
        for lvl, blocks in enumerate(self.down):
            for b in blocks:
                x = b(x, cond)
                if isinstance(b, ResBlock) and not (lvl in self.cfg.attn_levels):
                    skips.append(x)
                elif isinstance(b, SelfAttention):
                    skips.append(x)
            if lvl < len(self.downs):
                x = self.downs[lvl](x)
                skips.append(x)
        x = self._run(self.mid, x, cond)
        for i, blocks in enumerate(self.up):
            for b in blocks:
                if isinstance(b, ResBlock):
                    x = b(torch.cat([x, skips.pop()], dim=1), cond)
                else:
                    x = b(x, cond)
            if i < len(self.ups):
                x = self.ups[i](x)
        return self.conv_out(F.silu(self.norm_out(x)))


def make_model(size: str) -> Denoiser:
    return Denoiser(SIZES[size])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_inputs(batch: int = 1, device="cpu", dtype=torch.float32, res: int = 64):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(batch, 3, res, res, generator=g)
    ctx = torch.randn(batch, 12, res, res, generator=g)
    act = torch.randint(0, NUM_ACTIONS, (batch,), generator=g)
    sigma = torch.rand(batch, generator=g) * 20 + 0.1
    return x.to(device, dtype), ctx.to(device, dtype), act.to(device), sigma.to(device, dtype)


@torch.no_grad()
def count_flops(model: nn.Module, inputs) -> int:
    """FLOPs (= 2 x MACs) of one forward on `inputs`; method in module docstring."""
    macs = [0]
    hooks = []

    def conv_hook(m, i, o):
        macs[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        macs[0] += o.numel() * m.in_features

    def attn_hook(m, i, o):
        macs[0] += i[0].shape[0] * m.attn_macs

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
        elif isinstance(m, SelfAttention):
            hooks.append(m.register_forward_hook(attn_hook))
    try:
        model(*inputs)
    finally:
        for h in hooks:
            h.remove()
    return 2 * macs[0]
