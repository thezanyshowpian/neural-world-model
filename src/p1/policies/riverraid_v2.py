"""River Raid scripted policy v2 (ticket p1-002). act() uses pixels only.

Pieces
- read_fuel(obs): fuel (0..255, same units as RAM[55]) from the yellow HUD needle (252,252,84),
  rows 179-188, 2 px wide, linear map fuel = 8*left_col - 540.5 (exact, project/scratch/p1-002/calibrate_fuel.py).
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
FUEL_A, FUEL_B = 8.0, -540.5      # exact: col c covers RAM 8*(c-68) .. 8*(c-68)+7 (calibrate_fuel.py)
# fire / non-fire action for (-1, 0, +1) steering and speed mode
ACT = {  # (fire, nofire)
    (0, 0): (1, 0), (0, 1): (11, 3), (0, -1): (12, 4),
    (1, 0): (10, 2), (1, 1): (14, 6), (1, -1): (15, 7),
    (-1, 0): (13, 5), (-1, 1): (16, 8), (-1, -1): (17, 9),
}


def _eq(a, c):
    return (a == np.array(c, dtype=a.dtype)).all(-1)


def needle_col(obs: np.ndarray):
    """Left column of the 2-px yellow needle in the HUD gauge (rows 179-188), or None.
    The black glyphs E, 1/2, F are drawn over the needle, so a column only needs >= 2 yellow pixels."""
    m = _eq(obs[179:189, 66:106], NEEDLE)
    cols = np.nonzero(m.sum(0) >= 2)[0]
    if not len(cols):
        return None
    xm = int(cols.max())
    return (xm - 1 if (xm - 1) in cols else xm) + 66


def read_fuel(obs: np.ndarray, last: float = 255.0) -> float:
    """Fuel 0..255 (RAM[55] units) from the needle: fuel = FUEL_A*col + FUEL_B (resolution 8 units/col)."""
    c = needle_col(obs)
    if c is None:
        return last
    return float(np.clip(FUEL_A * c + FUEL_B, 0, 255))


def depot_boxes(pink: np.ndarray, gap: int = 3, min_px: int = 6):
    """Bounding boxes (y0, y1, x0, x1) of connected pink-pixel groups (gap tolerance `gap`)."""
    ys, xs = np.nonzero(pink)
    pts = list(zip(ys.tolist(), xs.tolist()))
    seen, boxes = set(), []
    pset = set(pts)
    for p in pts:
        if p in seen:
            continue
        stack, comp = [p], []
        seen.add(p)
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy in range(-gap, gap + 1):
                for dx in range(-gap, gap + 1):
                    q = (y + dy, x + dx)
                    if q in pset and q not in seen:
                        seen.add(q)
                        stack.append(q)
        if len(comp) >= min_px:
            cy, cx = zip(*comp)
            boxes.append((min(cy), max(cy), min(cx), max(cx)))
    return boxes


class RiverRaidV2(Policy):
    name = "riverraid_v2"

    def __init__(self, hw: int = 5, dead: int = 3, lam: float = 1.0, centre_w: float = 0.5,
                 look: int = 80, refuel_thr: float = 170.0, depot_w: float = 3.0, speed: int = 0,
                 slow_d: int = 0, fast_d: int = 10**6, hw_near: int = 10, near_rows: int = 30,
                 path_min: int = 30, depot_slow: int = 0):
        self.hw, self.dead, self.lam, self.centre_w = hw, dead, lam, centre_w
        self.look, self.refuel_thr, self.depot_w, self.speed = look, refuel_thr, depot_w, speed
        self.slow_d, self.fast_d = slow_d, fast_d
        self.hw_near, self.near_rows, self.path_min = hw_near, near_rows, path_min
        self.depot_slow = depot_slow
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
            boxes = [b for b in depot_boxes(pink) if b[1] < jtop]          # depots ahead of the nose
            for b in boxes:
                depot[b[0]:b[1] + 1, b[2] - 2:b[3] + 3] = True              # + white letters / margin
            if boxes:
                dcols = max(boxes, key=lambda b: b[1])                       # nearest to the jet
        want_fuel = self.fuel < self.refuel_thr
        free = water | bridge_rows[:, None] | (depot if want_fuel else False)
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
        wp = water[max(jtop - 50, 0):jtop - 1].all(0) | free[max(jtop - 50, 0):jtop - 1].all(0)
        cen = xs_.astype(float)
        x = 0
        while x < 160:                                   # centre of the free run containing each column
            if wp[x]:
                x1 = x
                while x1 + 1 < 160 and wp[x1 + 1]:
                    x1 += 1
                cen[x:x1 + 1] = (x + x1) / 2
                x = x1 + 1
            else:
                x += 1
        c = float(cen[min(max(jxi, 0), 159)])
        cost = -np.minimum(win, self.look) + self.lam * 0.3 * np.abs(xs_ - jx) + self.centre_w * np.abs(xs_ - cen)
        if want_fuel and dcols is not None and dcols[1] < jtop:
            dxm = (dcols[2] + dcols[3]) / 2
            cost = cost + self.depot_w * np.abs(xs_ - dxm)
        # the straight sideways path to a candidate must be free right now (ships cross the river)
        j0 = min(max(jxi, 0), 159)
        bad = np.zeros(160, bool)
        for sgn in (1, -1):
            seg_min = 10**6
            for x in range(j0 + sgn * (hw + 1), -1 if sgn < 0 else 160, sgn):
                seg_min = min(seg_min, first[x])
                if seg_min < self.path_min:
                    bad[x] = True
        cost = np.where(bad, cost + 1e3, cost)
        tgt = int(np.argmin(cost))
        dx = tgt - jx
        d = 0 if abs(dx) <= self.dead else (1 if dx > 0 else -1)
        fire = True
        if want_fuel and dcols is not None and dcols[1] < jtop and dcols[2] - 4 <= jx <= dcols[3] + 4:
            fire = False
        self.dbg = (tgt, int(win[min(max(jxi, 0), 159)]), bool(want_fuel), None if dcols is None else tuple(int(v) for v in dcols), round(c, 1))
        spd = self.speed
        if (self.depot_slow and want_fuel and dcols is not None and dcols[1] < jtop
                and jtop - dcols[1] < self.depot_slow and abs((dcols[2] + dcols[3]) / 2 - jx) > 5):
            spd = -1                                     # slow the scroll to have time to get over the depot
        if win[min(max(jxi, 0), 159)] < self.slow_d:
            spd = -1
        elif win[min(max(jxi, 0), 159)] >= self.fast_d:
            spd = 1
        return ACT[(spd, d)][0 if fire else 1]


def death_cause(frames: list, fuel_ram) -> dict:
    """Classify a life loss (metrics only). frames = recent obs (oldest first), fuel_ram = RAM[55] trace.

    The scroll freezes when the jet explodes: take the last frame before the freeze, look at the box
    around the jet. bank = a pixel colour equal to the bank colour of that row; otherwise enemy/depot
    (non-water, non-bank sprite). fuel = RAM[55] was <= 2 before the loss.
    """
    if len(fuel_ram) > 12 and min(fuel_ram[-60:]) <= 2:
        return dict(cause="fuel", fuel=int(min(fuel_ram[-60:])))
    same = [bool((frames[i][:100] == frames[i - 1][:100]).all()) for i in range(1, len(frames))]
    k = len(frames) - 1
    while k > 0 and not same[k - 1]:                  # latest freeze (jet exploding), searching back
        k -= 1
    while k > 1 and same[k - 2]:                      # back to its first frame
        k -= 1
    f = frames[max(k - 1, 0)]
    m = _eq(f[100:Y_PLAY], JET)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return dict(cause="unknown")
    y0, x0 = 100 + int(ys.max()) - 8, int(xs.mean())
    box = f[y0 - 4:y0 + 12, max(x0 - 7, 8):x0 + 8]
    bank = False
    for dy in range(box.shape[0]):
        row = y0 - 4 + dy
        for c in (f[row, 9], f[row, 150]):
            if (_eq(box[dy], tuple(int(v) for v in c)) & (box[dy].sum(-1) > 40)).any():
                bank = True
    return dict(cause="bank" if bank else "enemy", x=x0)
