"""WorldModel adapter for Yuvraj's M2 baseline (src/model/yuvraj/, read-only; nothing in it is edited).

    m = YuvrajM2.load("runs/m3/models/yuvraj_m2/A_hybrid_ema.pt")        # device auto: mps > cuda > cpu
    m.reset(seed); frame = m.step(past_uint8 (k,64,64,3), action 0-8, n_denoise_steps=3)

Conventions (checked against src/model/yuvraj/windows.py and train.py): a training sample is past = frames t-3..t (oldest first,
channels concatenated -> 12 channels), action = actions[t] (the key pressed AT the last past frame), target = frame t+1.
This is exactly the harness convention (WorldModel.step: last past frame is the current one, action is the key at that frame).
Frames -> float via x/127.5 - 1 (windows.to_tensor_frames), output ((x+1)*127.5).round().clip -> uint8.
k < 4 (only at an episode start): the context is padded on the LEFT by repeating the oldest frame given.
Checkpoint loading uses weights_only=True (keys ema, size, step, args); evaluate.load_ema is NOT used (it loads unsafe).
"""
from __future__ import annotations

import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn

CONTEXT = 4


def pick_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class YuvrajM2:
    context_len = CONTEXT

    def __init__(self, edm: dfn.EDM, config: dict, device: torch.device, name: str = "yuvraj_m2"):
        self.edm = edm.to(device).eval()
        self.device = device
        self.config = config
        self.name = name
        self.gen = torch.Generator(device=device)
        self.reset(0)

    @classmethod
    def load(cls, ckpt: str, device: str = "auto", n_denoise_steps: int = 3) -> "YuvrajM2":
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        edm = dfn.EDM(ck["size"])
        edm.load_state_dict(ck["ema"])
        args = dict(ck.get("args", {}))
        groups = [g for g in str(args.get("groups", "")).split(",") if g]
        cfg = {"size": ck["size"], "step": int(ck.get("step", -1)), "args": args, "groups": groups, "ckpt": str(ckpt)}
        m = cls(edm, cfg, pick_device(device))
        m.default_steps = int(n_denoise_steps)
        return m

    default_steps = 3

    @property
    def training_groups(self) -> list:
        return list(self.config["groups"])

    def reset(self, seed: int) -> None:
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

    def _context(self, past_frames: np.ndarray) -> torch.Tensor:
        p = np.asarray(past_frames)
        if p.ndim != 4 or p.shape[1:] != (64, 64, 3) or p.dtype != np.uint8:
            raise ValueError(f"past_frames must be uint8 (k,64,64,3), got {p.dtype} {p.shape}")
        p = p[-CONTEXT:]
        if len(p) < CONTEXT:
            p = np.concatenate([np.repeat(p[:1], CONTEXT - len(p), 0), p], 0)
        t = torch.from_numpy(np.ascontiguousarray(p)).to(self.device)
        t = t.movedim(-1, 1).float() / 127.5 - 1                       # (4,3,64,64), oldest first
        return t.reshape(1, CONTEXT * 3, 64, 64)

    @torch.no_grad()
    def step(self, past_frames: np.ndarray, action: int, n_denoise_steps: int = 3) -> np.ndarray:
        if not 0 <= int(action) <= 8:
            raise ValueError(f"action must be 0-8, got {action}")
        ctx = self._context(past_frames)
        a = torch.tensor([int(action)], device=self.device, dtype=torch.long)
        x = dfn.sample(self.edm, ctx, a, int(n_denoise_steps), self.gen)
        y = ((x[0] + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return y.permute(1, 2, 0).cpu().numpy()

    def close(self) -> None:
        pass
