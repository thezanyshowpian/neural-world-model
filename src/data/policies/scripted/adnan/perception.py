"""Perception for AdnanExpert: RAM self-state + RAM car slots (+ optional pixel refinement of car x) + palette stage.
Formulas validated by the Lead (see project/tickets/p1/p1-006.md): px = 85.09 - 0.571*int8(r[46]);
car slot i = byte r[27+i], ACTIVE iff nonzero and bit 16; OCAtari y/x formulas; PLAYER_Y = 143."""
from __future__ import annotations

import numpy as np

PLAYER_Y = 143
ROAD_CENTRE_X = 85.09      # px where int8(r[46]) == 0
SLOT0 = 27
N_SLOTS = 7
_YBASE = [1.2 * ((18 - i) * i) for i in range(N_SLOTS)]
_DECAY = [0.9 ** i for i in range(N_SLOTS)]

_STAGE_CACHE: dict = {}


def stage_of(obs) -> str:
    """Stage label from two pixels (sky at [20,30], ground at [120,10]); cached by palette."""
    from src.p1.policies.enduro import stage_label
    pal = (tuple(int(v) for v in obs[20, 30]), tuple(int(v) for v in obs[120, 10]))
    lab = _STAGE_CACHE.get(pal)
    if lab is None:
        lab = _STAGE_CACHE[pal] = stage_label(pal)
    return lab


def drift_of(r) -> int:
    d = int(r[46])
    return d - 256 if d >= 128 else d


def player_x(r) -> float:
    return ROAD_CENTRE_X - 0.571 * drift_of(r)


def cars_from_ram(r):
    """Active cars as a list of (slot, y, x_left_edge). x_centre = x_left + 4."""
    out = []
    drift = drift_of(r)
    b59 = int(r[59]) >> 3
    for i in range(N_SLOTS):
        s = int(r[SLOT0 + i])
        if s != 0:  # NOT the ticket's `and s & 16`: bit-16-clear cars are real (see correction below)
            y = 150 - int(_YBASE[i] + b59 * _DECAY[i])
            if s & 1:
                x = int((2192 + 7 * y) / 30) + drift
            else:
                x = int((6498 - 23 * y) / 60 + drift)
            if not (s & 16):
                # FINDING (p1-006): cars whose byte has bit 16 CLEAR (134/135/166/167/198/230/231, ~35% of car-steps)
                # are real cars but the OCAtari x is off by a constant: measured (single-blob frames, 3 seeds) median
                # +19.5..+26.5 px for even bytes, -16.5..-21.5 px for odd bytes (p10/p90 within ~+-4 px).
                x += 22 if not (s & 1) else -19
            out.append((i, y, x))
    return out


def pixel_car_x(obs, y: int, x_ram_centre: float) -> float:
    """Car centre x from the frame: pixels differing from the row's ground colour (x=8), not near-white,
    horizontal runs >= 3 px, in the y band of the slot; nearest blob centre to the RAM x (RAM x if none)."""
    y0, y1 = max(51, y - 2), min(155, y + 12)
    if y1 <= y0:
        return x_ram_centre
    rows = obs[y0:y1].astype(np.int16)
    bg = rows[:, 8:9, :]
    m = (np.abs(rows - bg).sum(-1) > 60) & (rows.min(-1) <= 170)
    m[:, :8] = False
    cols = m.any(0).astype(np.int8)
    d = np.diff(np.concatenate([[0], cols, [0]]))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    ok = (en - st + 1) >= 3
    if not ok.any():
        return x_ram_centre
    c = 0.5 * (st[ok] + en[ok])
    return float(c[np.argmin(np.abs(c - x_ram_centre))])  # vectorised, identical result to the iter-1 loop (p1-008 probe)


ROAD_ROW = 144
DEFAULT_EDGES = (46.0, 129.0)


def road_edges(obs, prev=DEFAULT_EDGES):
    """(left, right) road line x at the player row, from one frame row (pixels differing from the ground colour
    at x=8; HUD columns < 10 ignored). Falls back to `prev` if the result is implausible (width not 60..110)."""
    row = obs[ROAD_ROW].astype(np.int16)
    m = np.abs(row - row[8]).sum(-1) > 40
    m[:10] = False
    xs = np.flatnonzero(m)
    if len(xs) < 2:
        return prev
    l, r = float(xs[0]), float(xs[-1])
    if not (60 <= r - l <= 110):
        return prev
    return l, r
