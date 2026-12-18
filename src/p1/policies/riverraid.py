"""River Raid scripted policy (pixel based).

Actions: 0 NOOP 1 FIRE 2 UP 3 RIGHT 4 LEFT 5 DOWN 6 UPRIGHT 7 UPLEFT 8 DOWNRIGHT 9 DOWNLEFT
10 UPFIRE 11 RIGHTFIRE 12 LEFTFIRE 13 DOWNFIRE 14 UPRIGHTFIRE 15 UPLEFTFIRE ...
Water = (45,50,184). Jet = yellow (232,232,74) in the bottom of the playfield (y<162).
Idea: fly up and fire constantly (shooting is needed to destroy bridges); in the near lookahead
window find water columns free of non-water pixels, steer to the free band nearest to the jet
(centre of the band); steer toward fuel depots (pink 214,92,92) and stop firing while one is
right ahead, so it is flown over (refuel) and not shot.
"""
from __future__ import annotations

import numpy as np

from .base import Policy

WATER = np.array([45, 50, 184])
JET = np.array([232, 232, 74])
DEPOT = np.array([214, 92, 92])
Y_PLAY = 162
NEAR0, NEAR1 = 100, 138      # rows that must be clear for the jet to pass
PREV0, PREV1 = 55, 100       # preview rows used to stay centred in the river
UPFIRE, UPRIGHTFIRE, UPLEFTFIRE = 10, 14, 15
UP, UPRIGHT, UPLEFT = 2, 6, 7


def _eq(a, c):
    return (a == c).all(-1)


class RiverRaidScripted(Policy):
    name = "riverraid_scripted"

    def __init__(self, fast: bool = False, chase_fuel: bool = False, margin: int = 3, dead: int = 10):
        self.fast, self.chase_fuel, self.margin, self.dead = fast, chase_fuel, margin, dead
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.jx = 80

    def jet_x(self, obs):
        m = _eq(obs[132:Y_PLAY, :], JET)
        xs = np.nonzero(m.any(0))[0]
        if len(xs):
            self.jx = int(xs.mean())
        return self.jx

    @staticmethod
    def bands(free: np.ndarray, min_w: int = 9):
        out, start = [], None
        for x, f in enumerate(list(free) + [False]):
            if f and start is None:
                start = x
            elif not f and start is not None:
                if x - start >= min_w:
                    out.append((start, x - 1))
                start = None
        return out

    def act(self, obs, info):
        jx = self.jet_x(obs)
        play = obs[:Y_PLAY]
        water = _eq(play, WATER)
        depot = _eq(play, DEPOT)
        near_depot = depot[60:NEAR1].any(0)
        chasing = self.chase_fuel and near_depot.any()
        ok = water | depot if chasing else water
        # bridge ahead (a row that is nearly all non-water) -> go straight, keep firing
        full_row = (~water[40:NEAR1]).mean(1) > 0.85
        if full_row.any():
            return UPFIRE if self.fast else 1
        free = ok[NEAR0:NEAR1].all(0)
        # shrink free columns by margin so the jet body (about 8 px wide) fits
        k = self.margin
        if k:
            fr = free.copy()
            for s in range(1, k + 1):
                fr[s:] &= free[:-s]
                fr[:-s] &= free[s:]
            free = fr
        bands = self.bands(free)
        if not bands:
            tgt = jx
        else:
            best = min(bands, key=lambda b: 0 if b[0] <= jx <= b[1] else min(abs(jx - b[0]), abs(jx - b[1])))
            tgt = (best[0] + best[1]) // 2 if not (best[0] <= jx <= best[1]) else jx
            # inside the band: drift to the centre of the preview water so we do not hug a bank
            pw = water[PREV0:PREV1].any(0)
            if pw.any() and best[0] <= jx <= best[1]:
                px = np.nonzero(pw)[0]
                c = (px.min() + px.max()) // 2
                tgt = int(np.clip(c, best[0] + 4, best[1] - 4)) if best[1] - best[0] > 8 else jx
        if chasing:
            tgt = int(np.nonzero(near_depot)[0].mean())
        dx = tgt - jx
        fire = not (chasing and abs(dx) < 14)
        d = 0 if abs(dx) <= self.dead else (1 if dx > 0 else -1)
        if self.fast:
            a = {0: (UPFIRE, UP), 1: (UPRIGHTFIRE, UPRIGHT), -1: (UPLEFTFIRE, UPLEFT)}[d]
        else:
            a = {0: (1, 0), 1: (11, 3), -1: (12, 4)}[d]
        return a[0] if fire else a[1]


def fuel_gauge(obs: np.ndarray) -> int:
    """x position of the non-grey pixels in the needle row of the HUD gauge (proxy for fuel)."""
    row = obs[176:179, 66:100].astype(np.int16)
    m = np.abs(row - np.array([142, 142, 142])).sum(-1) > 30
    xs = np.nonzero(m.all(0))[0]
    return int(xs.max() + 66) if len(xs) else -1
