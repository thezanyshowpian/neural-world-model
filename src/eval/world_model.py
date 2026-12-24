"""The ONLY interface the M3 harness may use for a real model (M2 brief section 6, agreed with the model pillar).

    WorldModel.load(ckpt) -> model          (config.json sits beside the checkpoint)
    model.context_len: int                  number of past frames the model can use
    model.reset(seed: int) -> None          deterministic for a fixed seed (same seed + same inputs -> bit-identical frames)
    model.step(past_frames, action, n_denoise_steps) -> frame
        past_frames  uint8 (k,64,64,3), 1 <= k <= context_len, oldest first, the last one is the current frame
        action       int 0-8 (the 9 Enduro actions of src/data/format.py), the key pressed at the current frame
        n_denoise_steps  int, passed through untouched
        returns      uint8 (64,64,3): the NEXT frame

Fakes (src/eval/fakes.py) may ALSO have `begin(episode_path, t0)`: it tells a fake which real episode and step the
rollout starts at, so it can run the real game or read stored frames. Real models do not have it. The harness calls it
via `maybe_begin(model, path, t0)` and NO metric may depend on it.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class WorldModel(Protocol):
    context_len: int

    def reset(self, seed: int) -> None: ...

    def step(self, past_frames: np.ndarray, action: int, n_denoise_steps: int = 1) -> np.ndarray: ...


def maybe_begin(model, episode_path: str, t0: int) -> None:
    """Call the optional fake-only hook; a real model has none and nothing happens."""
    fn = getattr(model, "begin", None)
    if callable(fn):
        fn(episode_path, t0)
