"""Deterministic corruption generators for 64x64 uint8 frames (M3 stage 2, ticket p4-m3-2a).

Every function takes frames (N,64,64,3) uint8 (or one (64,64,3) frame) and returns a NEW uint8 array of the same shape;
all randomness comes from `seed` (np.random.default_rng(seed)), so the same input + seed gives the same output.
CORRUPTIONS maps name -> fn(frames, seed=0) -> frames; the intended-rule table is INTENDED_RULE.

  erase_sprite            player car replaced by the local ground colour               -> rule "sprite"
  shift_sprite(dx=3)      player car moved dx px right (negative: left)                -> "sprite"
  swap_palette(to_stage)  sky / ground recoloured with the palette of another stage     -> "palette"
  scramble_hud            pixels of the HUD digit box randomly permuted                 -> "hud"
  shift_edges(dx=3)       road lines (rows 22..39, outside the sprite rows) moved dx px -> "edges"
  blur(level)             separable Gaussian, sigma = BLUR_SIGMA[level-1] = (0.6, 1.0, 1.6) px      (report only)
  noise(level)            additive Gaussian, sigma = NOISE_SIGMA[level-1] = (4, 10, 20) of 255       (report only)
"""
from __future__ import annotations

from functools import partial

import numpy as np

from src.eval import pixel_rules as pr

BLUR_SIGMA = (0.6, 1.0, 1.6)
NOISE_SIGMA = (4.0, 10.0, 20.0)
SPRITE_H = 7          # rows above (and including) the sprite bottom row that are cut out (sprite is ~5-6 rows tall)
SPRITE_HALF_W = 4     # columns each side of the centroid that are cut out (sprite is ~5-6 px wide)
EDGE_SHIFT_ROWS = (22, 40)   # rows [22, 40) are shifted by shift_edges (sprite rows start at 40)
STAGE_COLORS = {s: (tuple(int(v) for v in pr.PALETTE_TABLE[pr.PALETTE_TABLE[:, 6] == s][0, :3]),
                    tuple(int(v) for v in pr.PALETTE_TABLE[pr.PALETTE_TABLE[:, 6] == s][0, 3:6])) for s in range(5)}


def _prep(frames):
    a = np.asarray(frames)
    single = a.ndim == 3
    if single:
        a = a[None]
    if a.dtype != np.uint8 or a.shape[1:] != (64, 64, 3):
        raise ValueError(f"expected uint8 (N,64,64,3) frames, got {a.dtype} {a.shape}")
    return a.copy(), single


def _out(a, single):
    return a[0] if single else a


def _sprite_boxes(a):
    m = pr.sprite_measure(a)
    return m["present"], np.rint(np.nan_to_num(m["x"], nan=0)).astype(int), m["bottom"]


def erase_sprite(frames, seed: int = 0):
    a, single = _prep(frames)
    pres, x, b = _sprite_boxes(a)
    for i in np.nonzero(pres)[0]:
        r0, r1 = max(b[i] - SPRITE_H + 1, 0), b[i] + 1
        c0, c1 = max(x[i] - SPRITE_HALF_W, 0), min(x[i] + SPRITE_HALF_W + 1, 64)
        a[i, r0:r1, c0:c1] = a[i, r0:r1, pr.SPRITE_BG_COL:pr.SPRITE_BG_COL + 1]   # local ground colour of each row
    return _out(a, single)


def shift_sprite(frames, dx: int = 3, seed: int = 0):
    a, single = _prep(frames)
    pres, x, b = _sprite_boxes(a)
    for i in np.nonzero(pres)[0]:
        r0, r1 = max(b[i] - SPRITE_H + 1, 0), b[i] + 1
        c0, c1 = max(x[i] - SPRITE_HALF_W, 0), min(x[i] + SPRITE_HALF_W + 1, 64)
        patch = a[i, r0:r1, c0:c1].copy()
        a[i, r0:r1, c0:c1] = a[i, r0:r1, pr.SPRITE_BG_COL:pr.SPRITE_BG_COL + 1]
        n0, n1 = c0 + dx, c1 + dx
        k0, k1 = max(n0, 0), min(n1, 64)
        a[i, r0:r1, k0:k1] = patch[:, k0 - n0:patch.shape[1] - (n1 - k1)]
    return _out(a, single)


def swap_palette(frames, to_stage: int | None = None, seed: int = 0):
    """Recolour sky (pixels near the frame's own sky colour) and ground (pixels near its ground colour) with the
    PALETTE_TABLE colours of to_stage (default None: each frame goes to the next stage, (s+1) % 5). Frames already in
    to_stage are unchanged. Lines, cars, sprite and HUD keep their colours."""
    a, single = _prep(frames)
    pg = pr.palette_measure(a)
    s = pg["samples"]
    for i in range(len(a)):
        tgt = (int(pg["stage"][i]) + 1) % 5 if to_stage is None else int(to_stage)
        sky_new, gnd_new = (np.array(c, np.uint8) for c in STAGE_COLORS[tgt])
        sky_old, gnd_old = s[i, :3], s[i, 3:6]
        f = a[i].astype(np.int16)
        sky = np.zeros((64, 64), bool)
        sky[:22] = np.abs(f[:22] - sky_old).sum(-1) <= 12          # sky is rows 0..21
        gnd = np.zeros((64, 64), bool)
        gnd[22:48, 4:] = np.abs(f[22:48, 4:] - gnd_old).sum(-1) <= 12  # keep the black left border (cols 0-3)
        a[i][sky] = sky_new
        a[i][gnd] = gnd_new
    return _out(a, single)


def scramble_hud(frames, seed: int = 0):
    a, single = _prep(frames)
    rng = np.random.default_rng(seed)
    r0, r1, c0, c1 = pr.HUD_BOX
    n = (r1 - r0) * (c1 - c0)
    for i in range(len(a)):
        box = a[i, r0:r1, c0:c1].reshape(n, 3)
        a[i, r0:r1, c0:c1] = box[rng.permutation(n)].reshape(r1 - r0, c1 - c0, 3)
    return _out(a, single)


def shift_edges(frames, dx: int = 3, seed: int = 0):
    """Shift rows [22,40) sideways by dx px (cols 6..61 only, black border and HUD untouched); the road lines (and any car
    in those rows) move with it, ground and sky are uniform so they do not change."""
    a, single = _prep(frames)
    r0, r1 = EDGE_SHIFT_ROWS
    c0, c1 = pr.EDGE_COLS
    seg = a[:, r0:r1, c0:c1].copy()
    a[:, r0:r1, c0:c1] = np.roll(seg, dx, axis=2)
    if dx > 0:
        a[:, r0:r1, c0:c0 + dx] = seg[:, :, :1]
    elif dx < 0:
        a[:, r0:r1, c1 + dx:c1] = seg[:, :, -1:]
    return _out(a, single)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(int(np.ceil(3 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def blur(frames, level: int = 1, seed: int = 0):
    a, single = _prep(frames)
    k = _gauss_kernel(BLUR_SIGMA[level - 1])
    r = len(k) // 2
    f = a.astype(np.float32)
    for ax in (1, 2):
        pad = [(0, 0)] * 4
        pad[ax] = (r, r)
        p = np.pad(f, pad, mode="edge")
        f = sum(w * np.take(p, np.arange(j, j + 64), axis=ax) for j, w in enumerate(k))
    return _out(np.clip(np.rint(f), 0, 255).astype(np.uint8), single)


def noise(frames, level: int = 1, seed: int = 0):
    a, single = _prep(frames)
    rng = np.random.default_rng(seed)
    n = rng.normal(0.0, NOISE_SIGMA[level - 1], a.shape)
    return _out(np.clip(np.rint(a + n), 0, 255).astype(np.uint8), single)


CORRUPTIONS = {
    "erase_sprite": erase_sprite,
    "shift_sprite": partial(shift_sprite, dx=3),
    "swap_palette": partial(swap_palette, to_stage=None),
    "scramble_hud": scramble_hud,
    "shift_edges": partial(shift_edges, dx=3),
    **{f"blur_{l}": partial(blur, level=l) for l in (1, 2, 3)},
    **{f"noise_{l}": partial(noise, level=l) for l in (1, 2, 3)},
}
INTENDED_RULE = {"erase_sprite": "sprite", "shift_sprite": "sprite", "swap_palette": "palette", "scramble_hud": "hud",
                 "shift_edges": "edges"}
