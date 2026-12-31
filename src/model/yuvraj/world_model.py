"""The interface the team's scoring (M3) uses, around the M2 models:

    wm = WorldModel.load("path/to/ema.pt")          # config.json beside the checkpoint (or <name>_config.json for <name>_ema.pt)
    wm.context_len                                  # most past frames the model uses
    frame = wm.step(past_frames, action, n_denoise_steps=3)
    # past_frames: uint8 (k, 64, 64, 3) oldest first, k <= context_len; action: int 0..8; returns uint8 (64, 64, 3)

With fewer than context_len frames the oldest frame is repeated at the front (a game start has no history); with more, the last
context_len are used. Sampling is stochastic: a WorldModel has its own random generator (seed=0 unless given), so a run is repeatable."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj.evaluate import load_ema
from src.model.yuvraj.windows import SIZE, to_tensor_frames


def find_config(ckpt: str):
    d, name = os.path.split(ckpt)
    stem = os.path.splitext(name)[0]
    for cand in (os.path.join(d, "config.json"), os.path.join(d, stem.removesuffix("_ema") + "_config.json")):
        if os.path.exists(cand):
            return cand
    return None


class WorldModel:
    def __init__(self, edm: dfn.EDM, device, config: dict, seed: int = 0):
        self.edm, self.device, self.config = edm, device, config
        self.context_len = edm.ctx_frames
        self.reset(seed)

    @classmethod
    def load(cls, path: str, device=None, seed: int = 0) -> "WorldModel":
        ckpt = os.path.join(path, "ema.pt") if os.path.isdir(path) else path
        device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        edm = load_ema(ckpt, device)                       # the checkpoint itself carries size, context and noise settings
        cfg_path = find_config(ckpt)
        config = json.load(open(cfg_path)) if cfg_path else {}
        if config and config.get("context_len", edm.ctx_frames) != edm.ctx_frames:
            raise ValueError(f"{cfg_path} says context_len {config['context_len']} but the checkpoint was trained with {edm.ctx_frames}")
        return cls(edm, device, config, seed)

    def reset(self, seed: int = 0):
        self._gen = torch.Generator(device=self.device).manual_seed(seed)

    @torch.no_grad()
    def step(self, past_frames, action: int, n_denoise_steps: int = 3) -> np.ndarray:
        f = np.asarray(past_frames)
        if f.dtype != np.uint8 or f.ndim != 4 or f.shape[1:] != (SIZE, SIZE, 3) or len(f) < 1:
            raise ValueError(f"past_frames must be uint8 (k, {SIZE}, {SIZE}, 3) with k >= 1, got {f.dtype} {f.shape}")
        if not 0 <= int(action) <= 8:
            raise ValueError(f"action must be 0..8, got {action}")
        K = self.context_len
        f = f[-K:] if len(f) >= K else np.concatenate([np.repeat(f[:1], K - len(f), 0), f])
        ctx = to_tensor_frames(f, self.device).reshape(1, -1, SIZE, SIZE)
        a = torch.tensor([int(action)], device=self.device)
        x = dfn.sample(self.edm, ctx, a, int(n_denoise_steps), self._gen)
        return ((x[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
