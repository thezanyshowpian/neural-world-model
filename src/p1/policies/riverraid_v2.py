"""River Raid scripted policy v2 (ticket p1-002). act() uses pixels only.

Pieces
- read_fuel(obs): fuel (0..255, same units as RAM[55]) from the yellow HUD needle (252,252,84),
  rows 179-188, 2 px wide, linear map fuel = 7.97*left_col - 537.75 (fit on 4 episodes, seeds 200-203).
- clearance: for every column the number of rows above the jet nose that are water (the jet's own
  missile and, when wanted, the fuel depot count as free). A column window as wide as the jet
  is "clear" for the min clearance of its columns. The policy picks the target x that maximises
  clearance, close to the jet and close to the middle of the river ahead, and steers to it.
- bridges: a gray road row (170,170,170)/(111,111,111) spanning the screen is shot at, not dodged.
- fuel: below `refuel_thr` the nearest depot ahead is steered to and not shot.
"""
from __future__ import annotations

import numpy as np

from .base import Policy

WATER = (45, 50, 184)
JET = (232, 232, 74)
NEEDLE = (252, 252, 84)
DEPOT = (214, 92, 92)
ROAD = ((170, 170, 170), (111, 111, 111))
Y_PLAY = 162
FUEL_A, FUEL_B = 7.97066, -537.75037
# fire / non-fire action for (-1, 0, +1) steering and speed mode
ACT = {  # (fire, nofire)
    (0, 0): (1, 0), (0, 1): (11, 3), (0, -1): (12, 4),
    (1, 0): (10, 2), (1, 1): (14, 6), (1, -1): (15, 7),
    (-1, 0): (13, 5), (-1, 1): (16, 8), (-1, -1): (17, 9),
}


def _eq(a, c):
    return (a == np.array(c, dtype=a.dtype)).all(-1)


def read_fuel(obs: np.ndarray, last: float = 255.0) -> float:
    m = _eq(obs[179:189, 66:106], NEEDLE)
    cols = np.nonzero(m.sum(0) >= 8)[0]
    if not len(cols):
        return last
    xm = int(cols.max())
    left = xm - 1 if (xm - 1) in cols else xm
    return float(np.clip(FUEL_A * (left + 66) + FUEL_B, 0, 255))


class RiverRaidV2(Policy):
    name = "riverraid_v2"

    def __init__(self, hw: int = 5, dead: int = 3, lam: float = 1.0, centre_w: float = 0.5,
                 look: int = 80, refuel_thr: float = 170.0, depot_w: float = 3.0, speed: int = 0,
                 enemy_w: float = 0.0, enemy_range: int = 90, enemy_dx: int = 40,
                 slow_d: int = 0, fast_d: int = 10**6, hw_near: int = 10, near_rows: int = 30):
        self.hw, self.dead, self.lam, self.centre_w = hw, dead, lam, centre_w
        self.look, self.refuel_thr, self.depot_w, self.speed = look, refuel_thr, depot_w, speed
        self.enemy_w, self.enemy_range, self.enemy_dx = enemy_w, enemy_range, enemy_dx
        self.slow_d, self.fast_d = slow_d, fast_d
        self.hw_near, self.near_rows = hw_near, near_rows
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.jx, self.jtop, self.fuel = 80, 140, 255.0
        self.fuel_trace = []

    def locate_jet(self, obs):
        m = _eq(obs[100:Y_PLAY], JET)
        ys, xs = np.nonzero(m)
        if len(ys):
            ymax = ys.max()
            sel = ys >= ymax - 7                      # body only, not the missile
            self.jx = float(xs[sel].mean())
            self.jtop = int(ys[sel].min()) + 100
        return self.jx, self.jtop

    def act(self, obs, info):
        self.fuel = read_fuel(obs, self.fuel)
        jx, jtop = self.locate_jet(obs)
        jxi = int(round(jx))
        play = obs[:Y_PLAY]
        water = _eq(play, WATER) | _eq(play, JET)
        pink = _eq(play, DEPOT)
        road = _eq(play, ROAD[0]) | _eq(play, ROAD[1])
        bridge_rows = road.sum(1) >= 100
        # fill the depot box (pink + white letters) so it is one free/occupied region
        depot = np.zeros_like(water)
        dcols = None
        if pink.any():
            ys, xs = np.nonzero(pink)
            depot[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
            dcols = (ys.min(), ys.max(), xs.min(), xs.max())
        # enemies: non-water pixels inside the river whose colour differs from both banks of that row
        lc = play[:, 9:10].astype(np.int16)
        rc = play[:, 150:151].astype(np.int16)
        pl = play.astype(np.int16)
        enemy = (~water & (np.abs(pl - lc).sum(-1) > 20) & (np.abs(pl - rc).sum(-1) > 20)
                 & ~pink & ~road & (pl.sum(-1) > 40))
        enemy[:, :8] = False
        enemy[:, 152:] = False
        enemy &= ~_eq(play, (214, 214, 214))
        # bank-coloured? remove pixels belonging to banks via river extent per row
        wr = water.any(1)
        lw = np.where(wr, water.argmax(1), 160)
        rw = np.where(wr, 159 - water[:, ::-1].argmax(1), -1)
        xi = np.arange(160)[None, :]
        enemy &= (xi >= lw[:, None]) & (xi <= rw[:, None])
        want_fuel = self.fuel < self.refuel_thr
        free = water | (enemy if self.enemy_w > 0 else False) | bridge_rows[:, None] | (depot if want_fuel else False)
        lo = max(jtop - self.look, 0)
        reg = free[lo:jtop - 1][::-1]                 # row 0 = just above the nose
        blocked = ~reg
        first = np.where(blocked.any(0), blocked.argmax(0), reg.shape[0])
        body_blocked = (~free[jtop - 2:min(jtop + 10, Y_PLAY)]).any(0)   # beside / under the nose
        first = np.where(body_blocked, 0, first)
        hw = self.hw
        pad = np.pad(first, hw, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * hw + 1).min(1)
        hn = self.hw_near
        padn = np.pad(first, hn, mode="edge")
        winn = np.lib.stride_tricks.sliding_window_view(padn, 2 * hn + 1).min(1)
        win = np.where(winn < self.near_rows, np.minimum(win, winn), win)
        xs_ = np.arange(160)
        wp = water[max(jtop - 50, 0):jtop - 1].any(0)
        c = float(np.nonzero(wp)[0].mean()) if wp.any() else jx
        cost = -np.minimum(win, self.look) + self.lam * 0.3 * np.abs(xs_ - jx) + self.centre_w * np.abs(xs_ - c)
        if want_fuel and dcols is not None and dcols[1] < jtop:
            dxm = (dcols[2] + dcols[3]) / 2
            cost = cost + self.depot_w * np.abs(xs_ - dxm)
        self.enemy_seen = False
        e_lo, e_hi = max(jtop - self.enemy_range, 0), jtop - 6
        ey, ex = np.nonzero(enemy[e_lo:e_hi])
        if len(ey):
            near = np.abs(ex - jx) < self.enemy_dx
            if near.any():
                k = ey[near].argmax()                      # nearest (lowest on screen)
                cost = cost + self.enemy_w * np.abs(xs_ - float(ex[near][ey[near] == ey[near][k]].mean()))
                self.enemy_seen = True
        tgt = int(np.argmin(cost))
        dx = tgt - jx
        d = 0 if abs(dx) <= self.dead else (1 if dx > 0 else -1)
        fire = True
        if want_fuel and dcols is not None and dcols[1] < jtop and dcols[2] - 4 <= jx <= dcols[3] + 4:
            fire = False
        spd = self.speed
        if win[min(max(jxi, 0), 159)] < self.slow_d:
            spd = -1
        elif win[min(max(jxi, 0), 159)] >= self.fast_d:
            spd = 1
        return ACT[(spd, d)][0 if fire else 1]
