"""Exact per-frame labels for the M3 state reader, made by replaying a stored episode.
Design: internal notes (D1) and 2026-12-23-m3-stage1-reader.md (Choice 0 = RAM + pixels,
Choice 1 = 12-cell grid); labels and thresholds are restated in research/metrics.md.

labels_for_episode(path, every=1, max_steps=None) -> dict with
    t          int32  (n,)      frame indices labelled (0, every, 2*every, ...); with every == 1 and max_steps None n == T+1
    speed      uint8  (n,)      RAM byte 22
    player_x   float32 (n,)     native px, perception.player_x(ram)
    stage      uint8  (n,)      stored `stages`
    car_grid   bool   (n, 12)   cell = band*3 + third; bands 0-20/20-40/40-80/80-120 native px ahead; thirds left/centre/right
    cars       list  (n,) of list of dict   per RAM slot debug: slot, byte, ram_y, ram_x, d, confirmed, blob (x0,x1,y0,y1) or None,
                                            cx, third, band, vis64 (visible at 64x64), reason (if rejected), edge_src
CLI: python -m src.eval.state_labels --splits val test --every 1 --out data/m3_labels

Car rule (pixel-first; RAM only says which slots exist and roughly how far ahead):
  car pixels = saturated (max-min channel >= SAT_MIN) AND different from the row's ground colour (pixel at x=8) by > GROUND_DIFF,
  rows 52..153, x >= 8, player sprite box removed. Connected components (after a small dilation that merges night lights) are
  candidates; candidates are assigned one-to-one to RAM slots by blob top row against a fitted RAM-y -> blob-top relation (ROW_KNOTS);
  RAM x is only a weak tie-break (it is off by up to ~26 px). Unassigned slot -> rejected (no_blob / ambiguous / out_of_range).
Data root: env NWM_DATA_ROOT (default <repo>/data); manifest paths are relative to it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BAND_EDGES = (0, 20, 40, 80, 120)   # native px ahead of PLAYER_Y (143)
N_CELLS = 12
PLAYER_Y = 143
ROW_LO, ROW_HI = 52, 153             # rows searched for cars (sky/mountains above, HUD below)
SAT_MIN = 24
GROUND_DIFF = 40
SPRITE_ROWS = (134, 152)
SPRITE_HALF = 10
# Fitted relation  blob TOP row = RAM y + top_offset(RAM y)  (median over single-car/single-blob frames, 7 val episodes, all
# stages; top row is far more stable than the centre because near cars are 8-12 rows tall; measured on val episodes, see research/metrics.md).
# RAM y is only approximate (cars_from_ram uses one shared byte for all slots): spread of the top offset is ~+-3 rows.
ROW_KNOTS_Y = (58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98, 102, 106, 110, 114, 118, 122, 126, 130, 134, 138, 142, 146)
ROW_KNOTS_OFF = (6.0, 4.5, 3.5, 2.5, 2.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -3.0, -1.0, 0.0, 1.0, -1.0, 0.0, 2.0, 4.0, 1.0, 1.0,
                 3.0, 6.0)
ROW_TOL = 4.5
ROW_TOL_NEAR = 6.0                   # RAM y >= 124 (near cars are 8-12 rows tall and RAM y is noisier there)
X_TIEBREAK = 0.05                    # cost (in rows) per px of |blob x - RAM x| (RAM x is weak)
VIS64_THR = 30                       # summed |RGB| difference to the local background at 64x64
EDGE_INTERP = 4                      # rows searched above/below for a missing road-edge pixel


def band_of(d: float) -> int | None:
    for i in range(4):
        if BAND_EDGES[i] < d <= BAND_EDGES[i + 1]:
            return i
    return None


def data_root() -> str:
    return os.environ.get("NWM_DATA_ROOT", os.path.join(ROOT, "data"))


def resolve(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(data_root(), path)


# ---------------------------------------------------------------- pixel finder

def car_mask(obs: np.ndarray, px: float | None = None) -> np.ndarray:
    """Boolean (210,160) mask of car pixels in a NATIVE frame (saturated, not the row ground colour, no sprite/HUD/sky)."""
    f = obs.astype(np.int16)
    sat = (f.max(-1) - f.min(-1)) >= SAT_MIN
    m = sat & (np.abs(f - f[:, 8:9, :]).sum(-1) > GROUND_DIFF)
    m[:ROW_LO] = False
    m[ROW_HI + 1:] = False
    m[:, :8] = False
    if px is not None and not np.isnan(px):
        c0, c1 = max(int(round(px)) - SPRITE_HALF, 0), int(round(px)) + SPRITE_HALF + 1
        m[SPRITE_ROWS[0]:SPRITE_ROWS[1] + 1, c0:c1] = False
    return m


def find_blobs(obs: np.ndarray, px: float | None = None, merge_x: int = 2, mask: np.ndarray | None = None) -> list:
    """Candidates: dicts x0,x1,y0,y1 (inclusive, native px), cx, cy (centres), n (pixels). `merge_x` = horizontal dilation
    half-width used only to join pieces of one car (night tail-light pairs)."""
    from scipy import ndimage as ndi
    m = car_mask(obs, px) if mask is None else mask
    if not m.any():
        return []
    lab, n = ndi.label(ndi.binary_dilation(m, structure=np.ones((3, 2 * merge_x + 1), bool)))
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        ys, xs = np.nonzero(m[sl] & (lab[sl] == k))
        if not len(ys):
            continue
        y0, y1 = int(ys.min() + sl[0].start), int(ys.max() + sl[0].start)
        x0, x1 = int(xs.min() + sl[1].start), int(xs.max() + sl[1].start)
        out.append(dict(x0=x0, x1=x1, y0=y0, y1=y1, cx=0.5 * (x0 + x1), cy=0.5 * (y0 + y1), n=int(len(ys))))
    return out


def row_offset(y) -> float:
    """Expected (blob top row) - (RAM y)."""
    return float(np.interp(y, ROW_KNOTS_Y, ROW_KNOTS_OFF))


def row_tol(y) -> float:
    return ROW_TOL_NEAR if y >= 124 else ROW_TOL


# ---------------------------------------------------------------- road edges

def road_edges(obs: np.ndarray, px: float | None = None):
    """Per-row (left, right) x of the neutral-grey road edge lines for rows 0..209: float arrays with NaN where missing.
    Edge pixel = neutral (max-min <= 6), different from the row ground colour (x=8) by >= 24, x in 8..152, sprite removed."""
    f = obs.astype(np.int16)
    neutral = (f.max(-1) - f.min(-1)) <= 6
    m = neutral & (np.abs(f - f[:, 8:9, :]).sum(-1) >= 24)
    m[:ROW_LO] = False
    m[ROW_HI + 1:] = False
    m[:, :9] = False
    m[:, 153:] = False
    if px is not None and not np.isnan(px):
        c0, c1 = max(int(round(px)) - SPRITE_HALF - 2, 0), int(round(px)) + SPRITE_HALF + 3
        m[SPRITE_ROWS[0]:SPRITE_ROWS[1] + 1, c0:c1] = False
    has = m.any(1)
    left = np.where(has, m.argmax(1), np.nan).astype(np.float64)
    right = np.where(has, 159 - m[:, ::-1].argmax(1), np.nan).astype(np.float64)
    bad = has & (right - left < 8)             # a single stray pixel is not an edge pair
    left[bad] = np.nan
    right[bad] = np.nan
    return left, right


def edges_at(left, right, row: int):
    """(left, right, source) at `row`; source 'row' | 'interp' | None. Interpolates from nearby rows when missing."""
    row = int(row)
    if not (np.isnan(left[row]) or np.isnan(right[row])):
        return float(left[row]), float(right[row]), "row"
    for k in range(1, EDGE_INTERP + 1):
        a, b = row - k, row + k
        ok = [i for i in (a, b) if 0 <= i < len(left) and not (np.isnan(left[i]) or np.isnan(right[i]))]
        if len(ok) == 2:
            return float(0.5 * (left[a] + left[b])), float(0.5 * (right[a] + right[b])), "interp"
        if len(ok) == 1:
            return float(left[ok[0]]), float(right[ok[0]]), "interp"
    return None, None, None


def third_of(cx: float, left, right, row: int, px: float):
    """0/1/2 = left/centre/right third of the ROAD at `row`; falls back to player-relative (cx - px) if the edges are unreadable."""
    l, r, src = edges_at(left, right, row)
    if l is None:
        rel = cx - px
        return (0 if rel < -14 else 2 if rel > 14 else 1), "player_fallback"
    u = (cx - l) / max(r - l, 1.0)
    return (0 if u < 1 / 3 else 2 if u >= 2 / 3 else 1), src


# ---------------------------------------------------------------- 64x64 visibility

def vis64(f64: np.ndarray, blob: dict) -> bool:
    """A pixel of the stored 64x64 frame inside the blob box differs from the local (same-row) ground by > VIS64_THR."""
    c0, c1 = int(np.floor(blob["x0"] * 64 / 160)), int(np.ceil((blob["x1"] + 1) * 64 / 160)) - 1
    r0, r1 = int(np.floor(blob["y0"] * 64 / 210)), int(np.ceil((blob["y1"] + 1) * 64 / 210)) - 1
    c0, c1, r0, r1 = max(c0, 0), min(c1, 63), max(r0, 0), min(r1, 63)
    box = f64[r0:r1 + 1, c0:c1 + 1].astype(np.int16)
    bg = np.median(f64[r0:r1 + 1, 3:6].astype(np.int16), axis=1)[:, None, :]
    return bool((np.abs(box - bg).sum(-1) > VIS64_THR).any())


# ---------------------------------------------------------------- one frame

def label_frame(obs: np.ndarray, ram: np.ndarray, stage: int, f64: np.ndarray | None = None):
    """-> (grid bool (12,), cars list of dict, blobs list). RAM slots from perception.cars_from_ram."""
    from src.data.policies.scripted.adnan import perception as per
    px = per.player_x(ram)
    slots = per.cars_from_ram(ram)
    blobs = find_blobs(obs, px, merge_x=4 if stage in (3, 4) else 2)
    left, right = road_edges(obs, px)
    cars = []
    cand = []            # indices into cars of slots eligible for assignment
    for slot, y, x_left in slots:
        d = PLAYER_Y - y
        c = dict(slot=int(slot), byte=int(ram[per.SLOT0 + slot]), ram_y=int(y), ram_x=float(x_left + 4.0), d=int(d),
                 confirmed=False, blob=None, cx=None, third=None, band=band_of(d), vis64=None, reason=None, edge_src=None)
        if not (0 < d <= BAND_EDGES[-1]):
            c["reason"] = "out_of_range"
        else:
            cand.append(len(cars))
        cars.append(c)
    grid = np.zeros(N_CELLS, bool)
    if cand and blobs:
        from scipy.optimize import linear_sum_assignment
        BIG = 1e6
        cost = np.full((len(cand), len(blobs)), BIG)
        near = np.zeros((len(cand), len(blobs)), bool)
        for i, ci in enumerate(cand):
            c = cars[ci]
            for j, b in enumerate(blobs):
                dr = abs(b["y0"] - (c["ram_y"] + row_offset(c["ram_y"])))
                if dr <= row_tol(c["ram_y"]):
                    near[i, j] = True
                    cost[i, j] = dr + X_TIEBREAK * abs(b["cx"] - c["ram_x"])
        ri, cj = linear_sum_assignment(cost)
        got = {int(i): int(j) for i, j in zip(ri, cj) if cost[i, j] < BIG}
    else:
        near, got = np.zeros((len(cand), max(len(blobs), 1)), bool), {}
    for i, ci in enumerate(cand):
        c = cars[ci]
        if i not in got:
            c["reason"] = "ambiguous" if near[i].any() else "no_blob"
            continue
        b = blobs[got[i]]
        row = int(round(b["cy"]))
        third, src = third_of(b["cx"], left, right, row, px)
        c.update(confirmed=True, blob=(b["x0"], b["x1"], b["y0"], b["y1"]), cx=float(b["cx"]), third=int(third),
                 edge_src=src)
        if f64 is not None:
            c["vis64"] = vis64(f64, b)
        if c["band"] is not None:
            grid[c["band"] * 3 + third] = True
    return grid, cars, blobs


# ---------------------------------------------------------------- replay

def replay_iter(ep: dict, max_steps: int | None = None):
    """Yield (t, native_obs, ram) before each step, t = 0..T (or max_steps). Asserts replay == stored RAM speed/player_x and
    resize_frame(obs) == stored frame at EVERY t (labelling may skip frames, the check never does)."""
    from src.data import format as fmt, record
    T = len(ep["actions"]) if max_steps is None else min(int(max_steps), len(ep["actions"]))
    env = record.make_env()
    try:
        obs, _ = env.reset(seed=int(ep["seed"]))
        for t in range(T + 1):
            ram = record.ale_ram(env)
            if "ram_speed" in ep:
                assert int(ram[22]) == int(ep["ram_speed"][t]), f"replay speed mismatch at t={t}"
                assert int(ram[46]) == int(ep["ram_player_x"][t]), f"replay player_x mismatch at t={t}"
            assert np.array_equal(fmt.resize_frame(obs), ep["frames"][t]), f"replay frame mismatch at t={t}"
            yield t, obs, ram
            if t < T:
                obs, _, term, trunc, _ = env.step(int(ep["actions"][t]))
    finally:
        env.close()


def labels_for_episode(path: str, every: int = 1, max_steps: int | None = None) -> dict:
    from src.data import format as fmt
    from src.data.policies.scripted.adnan import perception as per
    ep = fmt.read_episode(resolve(path))
    ts, speed, pxs, stg, grids, cars = [], [], [], [], [], []
    for t, obs, ram in replay_iter(ep, max_steps):
        if t % every:
            continue
        grid, cs, _ = label_frame(obs, ram, int(ep["stages"][t]), ep["frames"][t])
        ts.append(t)
        speed.append(int(ram[22]))
        pxs.append(per.player_x(ram))
        stg.append(int(ep["stages"][t]))
        grids.append(grid)
        cars.append(cs)
    return dict(t=np.asarray(ts, np.int32), speed=np.asarray(speed, np.uint8), player_x=np.asarray(pxs, np.float32),
                stage=np.asarray(stg, np.uint8), car_grid=np.asarray(grids, bool).reshape(len(ts), N_CELLS), cars=cars)


def save_labels(lab: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    arrs = {k: v for k, v in lab.items() if k != "cars"}
    arrs["cars"] = np.str_(json.dumps(lab["cars"]))
    np.savez_compressed(out_path, **arrs)


def _one(args):
    rel, track, every, out = args
    name = f"{track}__{os.path.basename(rel)}"
    try:
        save_labels(labels_for_episode(rel, every), os.path.join(out, name))
        return name, None
    except Exception as e:                      # one bad episode must not kill the run
        return name, repr(e)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", default="data/m3_labels")
    ap.add_argument("--manifest", default=os.path.join("data", "splits", "m1_final.json"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    man = a.manifest if os.path.exists(a.manifest) else os.path.join(data_root(), "splits", "m1_final.json")
    eps = [e for e in json.load(open(man))["episodes"] if e["split"] in a.splits]
    jobs = [(e["path"], e["track"], a.every, a.out) for e in eps]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            res = p.map(_one, jobs)
    else:
        res = [_one(j) for j in jobs]
    bad = [r for r in res if r[1]]
    print(f"wrote {len(res) - len(bad)}/{len(res)} files to {a.out}")
    for n, e in bad:
        print("FAILED", n, e, file=sys.stderr)


if __name__ == "__main__":
    main()
