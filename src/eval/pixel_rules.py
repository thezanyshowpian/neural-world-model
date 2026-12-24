"""Fixed pixel rules on 64x64 uint8 frames (M3 stage 2, ticket p4-m3-2a). No model, no data dependency at runtime.

check(gen, true, tol=None) -> dict of numpy arrays. For each rule r in RULES = ("sprite", "edges", "palette", "hud"):
  <r>_value (N,) float32 measurement (NaN if n/a), <r>_applicable (N,) bool, <r>_agree (N,) bool (True when n/a),
plus raw extras (sprite_present_gen/true, sprite_x_gen/true, sprite_bottom_row_gen/true, sprite_amp, sprite_dx, sprite_dy (template match),
edge_dx_per_row (N,5), edge_missing, stage_gen/stage_true, palette_dist, ...). TOL is final (M3-5a); the tolerance is an argument and `check` always returns the raw measurements.

Frame layout (found on stored train frames): columns 0-3 are a black border; sky rows 0..~21; horizon ~22; road/ground
22..47; the player sprite lives in rows 40..48 (src/data/events.py SPRITE_ROWS); HUD panel rows 49..57 (digits vary only in
rows 49-57, cols 22-41).
"""
from __future__ import annotations

import warnings

import numpy as np

from src.data.events import SPRITE_ROWS

RULES = ("sprite", "edges", "palette", "hud")

TOL = dict(
    # FINAL (M3-5a, option A: chosen on val frames; rules in research/metrics.md): none of the rules fires on blur sigma <= 1.0
    # or noise sigma <= 10/255 (<= 1 % of frames per rule and stage), each targeted corruption is caught >= 98 %.
    sprite_dx=1.0,        # px, |best-match shift in x| of the true sprite template in gen
    sprite_dy=1.0,        # rows, |best-match shift in y|
    sprite_amp=0.3,       # sprite missing when the matched amplitude (1 = same contrast as true) is below this
    edge_dx=1.5,          # px, mean |shift| of the road-line slots that match
    edge_amp=0.2,         # a road-line slot is missing when its matched amplitude is below this
    edge_missing=2,       # disagree when >= this many of the (up to 10) visible slots are missing in gen
    palette_dist=30.0,    # max over the 2 sample patches of L1 colour distance gen vs true (0-765)
    hud=20.0,             # mean abs pixel diff (0-255) over the HUD digit box; REPORT-ONLY in the cascade
)

# ---- sprite -------------------------------------------------------------------------------------------------------
SPRITE_THR = 50        # as src/data/events.py player_bottom_row
SPRITE_CHROMA = 28     # player car is achromatic (max-min channel <= 40); opponents are coloured -> not mistaken for the player
SPRITE_NEAR = 6        # bottom row is searched within +-6 px of the sprite centroid
SPRITE_COLS = (12, 56)  # sprite search columns [12, 56)
SPRITE_BG_COL = 5      # ground colour left of the road
SPRITE_THR_MASK = 40   # template mask: |signed colour diff| L1 above this (matching only)
SPRITE_BG_W = 4        # smoothed detector: ground colour = mean of cols 5..8

# ---- edges --------------------------------------------------------------------------------------------------------
EDGE_ROWS = (30, 32, 34, 36, 38)   # between horizon (22) and the sprite rows (40+); visible in all 5 stages (fog hides rows < 28)
EDGE_COLS = (6, 62)                # [6, 62): skips the black left border; ground colour is read at col EDGE_BG_COL
EDGE_BG_COL = 5
EDGE_BG_W = 4                      # ground colour = mean of cols 5..8
EDGE_THR = 20                      # L1 colour distance to the row ground colour. Weakest real line peaks: 30 (snow), 21 (fog row 30); 20 keeps 99.9 % of fog slots, 15 makes sigma-4 noise fire 70 %
EDGE_GROUP = 4                     # max px width of the group whose centroid is the edge position

# ---- palette ------------------------------------------------------------------------------------------------------
PALETTE_PTS = ((3, 32), (34, 6))   # sky sample, ground sample (row, col): centres of the sample patches
PALETTE_PATCH = 2                  # patch half size: mean over rows r-2..r+2, cols c-2..c+2 (noise-robust; flat on real frames)
# (sky rgb, ground rgb) -> stage code (src/data/format.py STAGE_NAMES), all distinct combos seen on 32 random train episodes
# (8 per track, 4 tracks, every stage): 12 entries, no conflicts. Dusk has 5 sky shades (the sky cycles).
PALETTE_TABLE = np.array([
    [24, 26, 167, 0, 68, 0, 0], [24, 26, 167, 20, 60, 0, 0], [45, 50, 184, 0, 68, 0, 0],
    [45, 50, 184, 236, 236, 236, 1],
    [51, 26, 163, 20, 60, 0, 2], [104, 25, 154, 48, 56, 0, 2], [151, 25, 122, 48, 56, 0, 2],
    [163, 57, 21, 48, 56, 0, 2], [167, 26, 26, 48, 56, 0, 2],
    [74, 74, 74, 0, 0, 0, 3], [111, 111, 111, 0, 0, 0, 3],
    [74, 74, 74, 74, 74, 74, 4]], np.int16)

# ---- hud ----------------------------------------------------------------------------------------------------------
HUD_BOX = (49, 58, 20, 44)         # rows [49,58), cols [20,44): the only pixels of the HUD that vary in time (score/time digits)


def _f(x):
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[None]
    return x


def _smooth(frames: np.ndarray, k: int) -> np.ndarray:
    """k x k box filter (float32, edge padded) on (N,H,W,3); k <= 1 returns the frames as float32."""
    f = frames.astype(np.float32)
    if k <= 1:
        return f
    r = k // 2
    for ax in (1, 2):
        pad = [(0, 0)] * 4
        pad[ax] = (r, r)
        p = np.pad(f, pad, mode="edge")
        f = sum(np.take(p, np.arange(j, j + frames.shape[ax]), axis=ax) for j in range(k)) / k
    return f


def sprite_measure(frames: np.ndarray, smooth: int = 1, thr: float = SPRITE_THR) -> dict:
    """Presence, column centroid, bottom row and vertical centroid y of the player car (events.player_bottom_row mask).
    smooth=1, thr=50 reproduces the stage-2 detector (used by corruptions.py); check() uses SPRITE_SMOOTH / SPRITE_THR_CHECK."""
    r0, r1 = SPRITE_ROWS
    F = _smooth(_f(frames), smooth)
    f = F[:, r0:r1]
    bg = f[:, :, SPRITE_BG_COL:SPRITE_BG_COL + (SPRITE_BG_W if smooth > 1 else 1)].mean(2, keepdims=True)
    dmap = np.abs(f - bg).sum(-1)
    m = (dmap > thr) & ((f.max(-1) - f.min(-1)) <= SPRITE_CHROMA)  # grey/white car only
    m[:, :, :SPRITE_COLS[0]] = False
    m[:, :, SPRITE_COLS[1]:] = False
    m3 = np.zeros_like(m)
    m3[:, :, 1:-1] = m[:, :, :-2] & m[:, :, 1:-1] & m[:, :, 2:]       # centre pixel of a horizontal run >= 3
    m3v = np.zeros_like(m3)
    m3v[:, 1:] = m3[:, 1:] & m3[:, :-1]       # also >= 2 rows tall: drops 1-row slivers of opponent cars fading under the HUD edge
    m3 = m3v
    run = m3.copy()
    run[:, :, :-1] |= m3[:, :, 1:]
    run[:, :, 1:] |= m3[:, :, :-1]                                       # dilate by 1 -> the whole run
    anyr = m3.any(2)
    present = anyr.any(1)
    n = len(f)
    h = r1 - r0
    bottom = np.where(present, h - 1 - np.argmax(anyr[:, ::-1], 1) + r0, -1)
    rel = np.clip(bottom - r0, 0, h - 1)
    # centroid over the bottom 4 rows of the sprite (limits contamination by cars passing above the player)
    rows = np.arange(h)[None, :]
    sel = run & (rows[:, :, None] <= rel[:, None, None]) & (rows[:, :, None] > (rel - 4)[:, None, None])
    cols = np.arange(f.shape[2])[None, None, :]
    cnt = sel.sum((1, 2))
    x = np.where(cnt > 0, (sel * cols).sum((1, 2)) / np.maximum(cnt, 1), np.nan)
    # bottom row: the events.player_bottom_row mask (no chroma / 2-row filter, so the dim last sprite row counts) restricted to
    # +-SPRITE_NEAR columns around the filtered sprite centroid, so a passing opponent car cannot move it
    mu = dmap > thr
    mu[:, :, :SPRITE_COLS[0]] = False
    mu[:, :, SPRITE_COLS[1]:] = False
    mu3 = np.zeros_like(mu)
    mu3[:, :, 1:-1] = mu[:, :, :-2] & mu[:, :, 1:-1] & mu[:, :, 2:]
    near = np.abs(cols - np.nan_to_num(x, nan=-99)[:, None, None]) <= SPRITE_NEAR
    anyu = (mu3 & near).any(2)
    bu = np.where(anyu.any(1), h - 1 - np.argmax(anyu[:, ::-1], 1) + r0, -1)
    bottom = np.where(present & (bu >= 0), bu, bottom)
    # vertical centroid (intensity weighted, sub-pixel, rows 40..47 only: the HUD panel starts at row 48-49 and bleeds into it
    # under blur): moves with the sprite's speed-dependent height, unchanged by blur and averaged over noise
    w = np.where(m & near, dmap, 0.0)[:, :h - 1]
    wsum = w.sum((1, 2))
    y = np.where(wsum > 0, (w * (np.arange(h - 1)[None, :, None] + r0)).sum((1, 2)) / np.maximum(wsum, 1e-9), np.nan)
    return dict(present=present, x=x.astype(np.float32), bottom=bottom.astype(np.int64), y=y.astype(np.float32))


def _edge_x(frames: np.ndarray, thr: float = EDGE_THR):
    """Left/right outermost road-line x at EDGE_ROWS: (N, R, 2) float32 (NaN if no line). Line = group of pixels (<= 4 wide)
    whose L1 colour distance to the row's ground colour exceeds thr; position = diff-weighted centroid (sub-pixel).
    Left = first group from the left, right = first group from the right; a single group (road apex) counts as left only."""
    f = _f(frames)[:, list(EDGE_ROWS)].astype(np.int16)           # N,R,64,3
    c0, c1 = EDGE_COLS
    bg = f[:, :, EDGE_BG_COL:EDGE_BG_COL + EDGE_BG_W].mean(2, keepdims=True)   # mean of a few ground pixels: noise-robust
    d = np.abs(f - bg).sum(-1)[:, :, c0:c1]                       # N,R,W
    M = d > thr
    N, R, W = d.shape
    out = np.full((N, R, 2), np.nan, np.float32)
    for side in (0, 1):
        dd, MM = (d, M) if side == 0 else (d[:, :, ::-1], M[:, :, ::-1])
        has = MM.any(2)
        i0 = np.argmax(MM, 2)
        num = np.zeros((N, R)); den = np.zeros((N, R)); alive = np.ones((N, R), bool)
        for k in range(EDGE_GROUP):
            idx = np.clip(i0 + k, 0, W - 1)
            v = np.take_along_axis(dd, idx[:, :, None], 2)[:, :, 0]
            mk = np.take_along_axis(MM, idx[:, :, None], 2)[:, :, 0]
            alive &= mk & (i0 + k < W)
            w = np.where(alive, v, 0)
            pos = idx if side == 0 else (W - 1 - idx)
            num += w * pos; den += w
        x = np.where(has & (den > 0), num / np.maximum(den, 1) + c0, np.nan)
        out[:, :, side] = x
    # single group (left and right grouping hit the same pixels): keep it as left only
    same = np.abs(out[:, :, 0] - out[:, :, 1]) < 1.0
    out[:, :, 1][same] = np.nan
    return out


def edges_measure(gen: np.ndarray, true: np.ndarray, thr: float = EDGE_THR) -> dict:
    eg, et = _edge_x(gen, thr), _edge_x(true, thr)                # N,R,2
    both = ~np.isnan(eg) & ~np.isnan(et)
    ad = np.where(both, np.abs(eg - et), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_row = np.nanmean(ad, 2)                               # N,R (mean over the 2 sides)
        mean = np.nanmean(ad.reshape(len(ad), -1), 1)
    vis_true = ~np.isnan(et)
    missing = (vis_true & np.isnan(eg)).sum((1, 2))
    return dict(dx=mean.astype(np.float32), per_row=per_row.astype(np.float32), missing=missing.astype(np.int64),
                n_true=vis_true.sum((1, 2)), x_gen=eg, x_true=et)


def palette_measure(frames: np.ndarray, patch: int = PALETTE_PATCH) -> dict:
    """Stage by nearest neighbour of (sky, ground) sample colours to PALETTE_TABLE; plus the raw samples and NN distance.
    A sample = mean colour of a (2*patch+1)^2 patch around the point (patch=0: the single pixel of stage 2)."""
    f = _f(frames).astype(np.float32)
    h = patch
    s = np.concatenate([f[:, max(r - h, 0):r + h + 1, max(c - h, 0):c + h + 1].mean((1, 2)) for r, c in PALETTE_PTS], 1)
    s = np.rint(s).astype(np.int16)                                                 # N,6
    d = np.abs(s[:, None, :] - PALETTE_TABLE[None, :, :6]).sum(-1)                  # N,K
    k = d.argmin(1)
    return dict(stage=PALETTE_TABLE[k, 6].astype(np.int64), table_dist=d.min(1).astype(np.float32), samples=s)


def hud_measure(gen: np.ndarray, true: np.ndarray) -> np.ndarray:
    r0, r1, c0, c1 = HUD_BOX
    a = _f(gen)[:, r0:r1, c0:c1].astype(np.int16)
    b = _f(true)[:, r0:r1, c0:c1].astype(np.int16)
    return np.abs(a - b).mean((1, 2, 3)).astype(np.float32)


# ---- template matching (stage 5: robust to blur and noise) ---------------------------------------------------------------
MATCH_SX = 6          # x shifts searched: -6..6 px
MATCH_SY = 2          # y shifts searched (sprite): -2..2 rows
SPRITE_TW = 4         # template half width (cols x-4..x+4) and rows 40..47
EDGE_TW = 4           # edge template half width; rows r-1..r+1 around each edge row


def _subpix(c, k):
    """Parabolic vertex offset of c[..., k-1], c[..., k], c[..., k+1] (c: (N, K) with the argmax at k (N,)); clipped to +-0.5."""
    n = np.arange(len(c))
    km, kp = np.clip(k - 1, 0, c.shape[1] - 1), np.clip(k + 1, 0, c.shape[1] - 1)
    a, b, d = c[n, km], c[n, k], c[n, kp]
    den = a - 2 * b + d
    off = np.where(den < -1e-9, 0.5 * (a - d) / np.where(den < -1e-9, den, -1.0), 0.0)
    return np.clip(off, -0.5, 0.5)


def _vec(frames, rows, bgw=4):
    """Signed colour difference to the row's ground colour (mean of cols 5..5+bgw), float32 (N, len(rows), 64, 3)."""
    f = _f(frames)[:, rows].astype(np.float32)
    return f - f[:, :, SPRITE_BG_COL:SPRITE_BG_COL + bgw].mean(2, keepdims=True)


def _windows(v, cx, half, pad):
    """(N, R, 2*(half+pad)+1, 3) column windows of v centred at integer cx (N,) or (N, R); edge replicated."""
    N, R = v.shape[:2]
    cx = np.broadcast_to(np.asarray(cx).reshape(N, -1), (N, R))
    off = np.arange(-(half + pad), half + pad + 1)
    idx = np.clip(cx[:, :, None] + off[None, None, :], 0, 63)
    return np.take_along_axis(v, idx[:, :, :, None], 2)


def _ncc(g, T, tt, axes):
    """(normalised correlation, amplitude) of window g with the zero-mean template T over axes (+ the colour axis).
    NCC picks the shift (a brighter object nearby cannot win by energy), amplitude = <g,T>/<T,T> says how much of the contrast is there."""
    ax = tuple(axes) + (max(axes) + 1,)
    n = np.prod([g.shape[a] for a in axes])
    dot = (g * T).sum(ax)
    gg = (g * g).sum(ax) - (g.sum(tuple(axes)) ** 2).sum(-1) / n
    ncc = dot / np.sqrt(np.maximum(gg, 1e-6) * np.maximum(tt, 1e-6))
    return ncc, dot / np.maximum(tt, 1e-6)


def sprite_match(gen, true):
    """Match the true sprite (mask of sprite_measure(true), signed colour difference to ground, zero mean) in a window of gen.
    Returns dict: present_true, amp (matched amplitude, 1 = same contrast as true, 0 = nothing), dx, dy (signed best shift,
    sub-pixel), x_true. Rows 40..47 only (the HUD panel starts at row 48)."""
    gen, true = _f(gen), _f(true)
    N = len(gen)
    r0, r1 = SPRITE_ROWS
    rows = list(range(r0, r1 - 1))
    R = len(rows)
    st = sprite_measure(true)
    pres = st["present"]
    cx = np.rint(np.nan_to_num(st["x"], nan=32.0)).astype(int)
    vt = _vec(true, [r - 0 for r in range(r0 - MATCH_SY, r1 - 1 + MATCH_SY)])
    vg = _vec(gen, list(range(r0 - MATCH_SY, r1 - 1 + MATCH_SY)))
    Wt = _windows(vt, cx, SPRITE_TW, 0)[:, MATCH_SY:MATCH_SY + R]                       # N,R,2*TW+1,3
    Wg = _windows(vg, cx, SPRITE_TW, MATCH_SX)                                        # N,R+2SY,2*(TW+SX)+1,3
    # mask: pixels of the true sprite run (dilated by 1 col, rows of the sprite only): drop everything else from the template
    d = np.abs(Wt).sum(-1)
    mk = d > SPRITE_THR_MASK
    mk = mk | np.pad(mk, ((0, 0), (0, 0), (1, 0)))[:, :, :-1] | np.pad(mk, ((0, 0), (0, 0), (0, 1)))[:, :, 1:]
    T = Wt * mk[..., None]
    T = T - T.mean((1, 2), keepdims=True)
    tt = (T * T).sum((1, 2, 3))
    W = 2 * SPRITE_TW + 1
    sxs, sys_ = np.arange(-MATCH_SX, MATCH_SX + 1), np.arange(-MATCH_SY, MATCH_SY + 1)
    c = np.zeros((N, len(sys_), len(sxs)), np.float32)     # NCC (picks the shift)
    a_ = np.zeros_like(c)                                   # amplitude <g,T>/<T,T> at each shift
    for i, sy in enumerate(sys_):
        for j, sx in enumerate(sxs):
            g = Wg[:, MATCH_SY + sy:MATCH_SY + sy + R, MATCH_SX + sx:MATCH_SX + sx + W]
            c[:, i, j], a_[:, i, j] = _ncc(g, T, tt, (1, 2))
    pen = (np.abs(sxs)[None, :] + 2 * np.abs(sys_)[:, None]) * 1e-3          # ties go to the smallest shift
    c = c - pen[None]
    flat = c.reshape(N, -1)
    k = flat.argmax(1)
    iy, ix = k // len(sxs), k % len(sxs)
    n = np.arange(N)
    ox = _subpix(c[n, iy, :], ix)
    oy = _subpix(c[n, :, ix], iy)
    amp = np.where(tt > 1e-6, a_.reshape(N, -1)[n, k], np.nan)
    pres = pres & (tt > 1e-6)          # a sprite with no template pixels (very dim) is not scored
    return dict(present_true=pres, amp=amp.astype(np.float32), dx=(sxs[ix] + ox).astype(np.float32),
                dy=(sys_[iy] + oy).astype(np.float32), x_true=st["x"])


def edge_match(gen, true):
    """Match each true road-line slot (rows 30..38 x left/right, 3-row template, zero mean) in gen over +-6 px. Returns
    amp (N,R,2), dx (N,R,2) (NaN where the line is not visible in true), vis (N,R,2)."""
    gen, true = _f(gen), _f(true)
    N = len(gen)
    xt = _edge_x(true)                                                    # N,R,2
    vis = ~np.isnan(xt)
    cx = np.rint(np.nan_to_num(xt, nan=32.0)).astype(int)
    rows3 = sorted({r + k for r in EDGE_ROWS for k in (-1, 0, 1)})
    vt, vg = _vec(true, rows3), _vec(gen, rows3)
    ri = [rows3.index(r) for r in EDGE_ROWS]
    R = len(EDGE_ROWS)
    sxs = np.arange(-MATCH_SX, MATCH_SX + 1)
    W = 2 * EDGE_TW + 1
    amp = np.full((N, R, 2), np.nan, np.float32)
    dxo = np.full((N, R, 2), np.nan, np.float32)
    for side in (0, 1):
        # per slot windows of the 3 rows around the slot row: (N, R, 3, win, 3)
        Tt = np.stack([_windows(vt[:, [i - 1, i, i + 1]], cx[:, r, side][:, None].repeat(3, 1), EDGE_TW, 0) for r, i in enumerate(ri)], 1)
        Gg = np.stack([_windows(vg[:, [i - 1, i, i + 1]], cx[:, r, side][:, None].repeat(3, 1), EDGE_TW, MATCH_SX) for r, i in enumerate(ri)], 1)
        T = Tt - Tt.mean((2, 3), keepdims=True)
        tt = (T * T).sum((2, 3, 4))
        cc = [_ncc(Gg[:, :, :, MATCH_SX + sx:MATCH_SX + sx + W], T, tt, (2, 3)) for sx in sxs]
        c = np.stack([q[0] for q in cc], 2)                                    # N,R,S  NCC
        am = np.stack([q[1] for q in cc], 2)                                   # amplitude
        c = c - (np.abs(sxs) * 1e-3)[None, None, :]                            # ties go to the smallest shift
        k = c.argmax(2)
        c2 = c.reshape(N * R, -1)
        off = _subpix(c2, k.reshape(-1)).reshape(N, R)
        best = np.take_along_axis(am, k[:, :, None], 2)[:, :, 0]
        amp[:, :, side] = np.where(vis[:, :, side] & (tt > 1e-6), best, np.nan)
        dxo[:, :, side] = np.where(vis[:, :, side], sxs[k] + off, np.nan)
    return dict(amp=amp, dx=dxo, vis=vis, x_true=xt)


def check(gen: np.ndarray, true: np.ndarray, tol: dict | None = None) -> dict:
    t = dict(TOL)
    if tol:
        t.update(tol)
    gen, true = _f(gen), _f(true)
    if gen.shape != true.shape or gen.shape[1:] != (64, 64, 3):
        raise ValueError(f"expected matching (N,64,64,3) frames, got {gen.shape} and {true.shape}")
    N = len(gen)
    out: dict = {}
    nan = np.full(N, np.nan, np.float32)
    # sprite: template match of the true sprite in gen (raw: amplitude and best shift)
    sm = sprite_match(gen, true)
    app = sm["present_true"]
    sg, st = sprite_measure(gen), sprite_measure(true)
    amp, mdx, mdy = sm["amp"], sm["dx"], sm["dy"]
    gone = ~(np.nan_to_num(amp, nan=0.0) >= t["sprite_amp"])
    bad = app & (gone | (np.abs(mdx) > t["sprite_dx"]) | (np.abs(mdy) > t["sprite_dy"]))
    val = np.where(app, np.abs(mdx), np.nan).astype(np.float32)   # value = |dx| px of the best match
    out.update(sprite_value=val, sprite_applicable=app, sprite_agree=~bad,
               sprite_present_gen=sg["present"], sprite_present_true=st["present"], sprite_x_gen=sg["x"],
               sprite_x_true=st["x"], sprite_bottom_row_gen=sg["bottom"], sprite_bottom_row_true=st["bottom"],
               sprite_amp=np.where(app, amp, np.nan), sprite_dx=np.where(app, mdx, np.nan), sprite_dy=np.where(app, mdy, np.nan))
    # edges: per slot template match of the true road line in gen
    em = edge_match(gen, true)
    eapp = em["vis"].any((1, 2))
    miss = (em["vis"] & ~(np.nan_to_num(em["amp"], nan=0.0) >= t["edge_amp"]))
    ok = em["vis"] & ~miss
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        edx = np.nanmean(np.where(ok, np.abs(em["dx"]), np.nan).reshape(N, -1), 1)
        per_row = np.nanmean(np.where(ok, np.abs(em["dx"]), np.nan), 2)
    n_miss = miss.sum((1, 2)).astype(np.int64)
    ebad = eapp & ((n_miss >= t["edge_missing"]) | (np.nan_to_num(edx, nan=0.0) > t["edge_dx"]))
    out.update(edges_value=np.where(eapp, edx, np.nan).astype(np.float32), edges_applicable=eapp, edges_agree=~ebad,
               edge_dx_per_row=per_row.astype(np.float32), edge_missing=n_miss, edge_x_true=em["x_true"],
               edge_amp=em["amp"], edge_shift=em["dx"])
    # palette
    pg, pt = palette_measure(gen), palette_measure(true)
    dist = np.abs(pg["samples"] - pt["samples"]).reshape(N, 2, 3).sum(-1).max(1).astype(np.float32)
    pbad = (pg["stage"] != pt["stage"]) | (dist > t["palette_dist"])
    out.update(palette_value=dist, palette_applicable=np.ones(N, bool), palette_agree=~pbad,
               stage_gen=pg["stage"], stage_true=pt["stage"], palette_table_dist_gen=pg["table_dist"],
               palette_table_dist_true=pt["table_dist"])
    # hud
    h = hud_measure(gen, true)
    out.update(hud_value=h, hud_applicable=np.ones(N, bool), hud_agree=~(h > t["hud"]))
    return out
