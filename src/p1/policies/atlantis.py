"""Atlantis policies. Actions: 0 NOOP 1 FIRE (centre gun) 2 RIGHTFIRE 3 LEFTFIRE."""
from __future__ import annotations

import numpy as np

from .base import Policy


class AtlantisFireRotation(Policy):
    """Pick one of the three guns (FIRE / RIGHTFIRE / LEFTFIRE) at random every `hold` steps and
    release the button on alternate steps (a held button fires only once: observed, constant
    fire scored 2000 for every seed)."""
    name = "atlantis_fire_rotation"

    def __init__(self, hold: int = 4, jitter: bool = True):
        self.hold, self.jitter = hold, jitter
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.t, self.i = 0, 0

    def act(self, obs, info):
        self.t += 1
        if self.t % self.hold == 0:
            self.i = int(self.rng.integers(1, 4)) if self.jitter else (self.i + 1) % 3 + 1
        return (self.i if self.i else 1) if self.t % 2 else 0
