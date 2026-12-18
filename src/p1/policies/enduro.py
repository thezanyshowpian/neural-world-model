"""Enduro scripted policy (pixel based). Actions: 0 NOOP 1 FIRE(accelerate) 2 RIGHT 3 LEFT
4 DOWN(brake) 5 DOWNRIGHT 6 DOWNLEFT 7 RIGHTFIRE 8 LEFTFIRE.

Idea: always accelerate; look at the road strip just above the player car; if another car is
in the player's lane steer to the emptier side and hold the steer a few steps.
Background of each row = pixel at x=8 (ground); foreground = pixels that differ from it and
form a horizontal run >= 3 px (this removes the thin road lines).
"""
from __future__ import annotations

import numpy as np

from .base import Policy

Y_NEAR, Y_FAR, Y_PLAYER0, Y_PLAYER1 = 100, 140, 143, 154
HALF = 11  # half width of the player's lane window (px)


def foreground(obs: np.ndarray, y0: int, y1: int) -> np.ndarray:
    rows = obs[y0:y1].astype(np.int16)
    bg = rows[:, 8:9, :]
    m = np.abs(rows - bg).sum(-1) > 80
    m3 = m[:, :-2] & m[:, 1:-1] & m[:, 2:]
    out = np.zeros_like(m)
    out[:, 1:-1] = m3
    out[:, :12] = False
    return out


class EnduroScripted(Policy):
    name = "enduro_scripted"

    def __init__(self, wander: float = 0.0, hold: int = 8, thresh: int = 6, near: int = Y_NEAR, half: int = HALF):
        self.wander, self.hold, self.thresh, self.near, self.half = wander, hold, thresh, near, half
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.px, self.steer, self.left = 80, 0, 0

    def player_x(self, obs):
        m = foreground(obs, Y_PLAYER0, Y_PLAYER1)
        xs = np.nonzero(m.any(0))[0]
        if len(xs):
            self.px = int(np.median(xs))
        return self.px

    def act(self, obs, info):
        px = self.player_x(obs)
        if self.left > 0:
            self.left -= 1
            return 7 if self.steer > 0 else 8
        h = self.half
        m = foreground(obs, self.near, Y_FAR)
        lane = m[:, max(px - h, 0):px + h + 1]
        if lane.sum() >= self.thresh:
            cx = np.nonzero(lane.any(0))[0].mean() + max(px - h, 0)
            self.steer = 1 if cx <= px else -1
            if px < 45:
                self.steer = 1
            elif px > 120:
                self.steer = -1
            self.left = self.hold
            return 7 if self.steer > 0 else 8
        if px < 40:
            return 7
        if px > 125:
            return 8
        if self.wander and self.rng.random() < self.wander:
            self.steer = int(self.rng.choice([-1, 1]))
            self.left = int(self.rng.integers(2, 8))
        return 1


def stage_palette(obs: np.ndarray) -> tuple:
    """(sky colour, ground colour) sampled at fixed pixels: used to detect day/night/fog/snow stages."""
    return tuple(int(v) for v in obs[20, 30]), tuple(int(v) for v in obs[120, 10])


def stage_label(pal: tuple) -> str:
    """Rule-based weather/time label from (sky, ground) colours (rules read off saved frames,
    see project/specs/policy-prototypes.md): white ground = snow, black ground = night,
    grey sky and grey ground = fog, red/purple/orange sky = dusk/dawn, else day."""
    sky, g = pal
    if min(g) >= 200:
        return "snow"
    if g == (0, 0, 0):
        return "night"
    if abs(g[0] - g[1]) < 12 and abs(g[1] - g[2]) < 12 and g[0] > 40 and abs(sky[0] - sky[2]) < 12:
        return "fog"
    if sky[0] > sky[2] or (sky[0] > 40 and sky[2] < 175 and sky[1] < 60 and sky[0] > sky[1] + 10):
        return "dusk/dawn"
    return "day"
