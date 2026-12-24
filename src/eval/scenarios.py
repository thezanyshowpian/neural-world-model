"""Shared infrastructure of the M3 control scenarios (ticket p4-m3-3c; design proposals/2026-12-23-m3-harness.md D3). PROVISIONAL.

Used by src/eval/control.py now and by the rules / patterns scenarios (3e) later. API:

  LATERAL[a], LONG[a], action_of(lat, lon), hold(a, n)      the 9 actions are exactly the 3x3 grid
        lateral  -1 LEFT, 0 none, +1 RIGHT          longitudinal  +1 FIRE, 0 none, -1 DOWN
  reader_readings(frames, prev=None) -> dict(speed, x, stage, grid_state, unfam, familiar)
        ensemble-mean calibrated readings of the state reader (runs/m3/reader/ckpt + calib_v2, cached singleton).
        speed = RAM byte 22 units, x = native px of perception.player_x (same scales as RealBranch.speed / .player_x).
  points_from_starts(starts_json, steps=(0, 225, 450, 860), min_after=40) -> list of point dicts
  model_context(model, start, step, keys=None, n_denoise=1, seed=0) -> uint8 (<=context_len,64,64,3) past frames
  run_branch(model, point, keys, past, n_denoise=1, labels=False, seed=0, readings_fn=None) -> dict
  close_all()    close the cached RealBranch (one emulator is open at a time) and clear the caches

Choices (all PROVISIONAL, stated in the report):
  * Time labels: steps 0 / 225 / 450 / 860 at 15 steps/s = 0 / 15 / 30 / ~57 s, labelled "0", "15", "30", "60".
    The last one is clipped to step = min(step, T - t0 - min_after) so that a scenario of min_after (40) steps still fits
    inside the stored episode (never fires on m3_starts.json: T - t0 >= 917). `step_nominal` keeps the requested step.
  * The model is rolled ONCE per start to the largest step (harness.rollout with the recorded keys, seed `seed`); the
    context for each label is the last context_len generated frames. A real model carries no state beyond past frames.
  * Call order in run_branch: model.reset(seed) first, then maybe_begin(model, path, t_branch), then step with the same keys
    as the real branch, feeding back its own frames (the fakes support either order; begin restarts the rollout).
"""
from __future__ import annotations

import collections
import json
import os

import numpy as np

# ---------------------------------------------------------------- action grid (src/data/format.py ACTION_NAMES)
NOOP, FIRE, RIGHT, LEFT, DOWN, DOWNRIGHT, DOWNLEFT, RIGHTFIRE, LEFTFIRE = range(9)
LATERAL = np.array([0, 0, 1, -1, 0, 1, -1, 1, -1], np.int8)      # -1 left, 0 none, +1 right
LONG = np.array([0, 1, 0, 0, -1, -1, -1, 1, 1], np.int8)         # +1 fire, 0 none, -1 down
_GRID = {(int(LATERAL[a]), int(LONG[a])): a for a in range(9)}
assert len(_GRID) == 9, "the 9 actions must be exactly the 3x3 grid"

STEPS = (0, 225, 450, 860)
STEP_LABEL = {0: "0", 225: "15", 450: "30", 860: "60"}


def action_of(lat: int, lon: int) -> int:
    return _GRID[(int(lat), int(lon))]


def hold(a: int, n: int) -> np.ndarray:
    """The key `a` held for n steps, int64 (n,)."""
    if not 0 <= int(a) < 9:
        raise ValueError(f"action {a} not in 0..8")
    return np.full(int(n), int(a), np.int64)


# ---------------------------------------------------------------- reader readings
_READER: dict = {}


def _reader():
    if "r" not in _READER:
        from src.eval import harness as H
        _READER["r"] = H.load_reader()
    return _READER["r"]


def reader_readings(frames: np.ndarray, prev: np.ndarray | None = None, batch: int = 512) -> dict:
    """Ensemble-mean calibrated readings on uint8 frames (N,64,64,3): speed (N,) float, x (N,) float native px, stage (N,) int,
    grid_state (N,12) int8 (0 empty, 1 occupied, 2 unsure), unfam (N,) Mahalanobis score, familiar (N,) bool.
    Two-frame ensembles need `prev` (N,64,64,3); if not given prev = frames shifted by one (first frame its own prev)."""
    ens, calib = _reader()
    frames = np.asarray(frames, np.uint8)
    if frames.ndim != 4 or frames.shape[1:] != (64, 64, 3):
        raise ValueError(f"frames must be (N,64,64,3) uint8, got {frames.shape}")
    if ens.two_frame:
        if prev is None:
            prev = np.concatenate([frames[:1], frames[:-1]])
        raw = ens.raw_predict(frames, np.asarray(prev, np.uint8), batch)
    else:
        raw = ens.raw_predict(frames, None, batch)
    r = calib.apply(raw)
    return dict(speed=np.asarray(r["speed_mean"], np.float64), x=np.asarray(r["x_mean"], np.float64),
                stage=np.asarray(r["stage_pred"], np.int64), grid_state=np.asarray(r["grid_state"], np.int8),
                unfam=np.asarray(r["unfam"], np.float64), familiar=~np.asarray(r["unfam_flag"], bool))


# ---------------------------------------------------------------- points
def points_from_starts(starts_json, steps=STEPS, min_after: int = 40) -> list:
    """Each start x each step -> dict(start_id, stage_of_start, path, t0, T, t_branch, step, step_nominal, label_s, start).
    `starts_json` is a path or an already loaded dict / list of starts. Order: start-major, steps ascending."""
    if isinstance(starts_json, (str, os.PathLike)):
        starts = json.load(open(starts_json))["starts"]
    elif isinstance(starts_json, dict):
        starts = starts_json["starts"]
    else:
        starts = list(starts_json)
    pts = []
    for st in starts:
        for s in steps:
            room = int(st["T"]) - int(st["t0"]) - int(min_after)
            if room < 0:
                raise ValueError(f"start {st['id']}: episode too short for a {min_after}-step scenario")
            step = min(int(s), room)
            label = STEP_LABEL.get(int(s), str(int(round(int(s) / 15))))
            pts.append(dict(start_id=st["id"], stage_of_start=int(st["stage"]), path=st["path"], t0=int(st["t0"]), T=int(st["T"]),
                            t_branch=int(st["t0"]) + step, step=step, step_nominal=int(s), label_s=label, start=st))
    return pts


# ---------------------------------------------------------------- episodes (light: frames + actions only, small LRU)
_EP: collections.OrderedDict = collections.OrderedDict()


def _episode(path: str) -> dict:
    if path in _EP:
        _EP.move_to_end(path)
        return _EP[path]
    from src.data import format as fmt
    from src.eval import state_labels as sl
    ep = fmt.read_episode(sl.resolve(path))
    _EP[path] = dict(frames=np.asarray(ep["frames"], np.uint8), actions=np.asarray(ep["actions"], np.int64))
    while len(_EP) > 2:
        _EP.popitem(last=False)
    return _EP[path]


# ---------------------------------------------------------------- context
_CTX: dict = {}


def model_context(model, start: dict, step: int, keys=None, n_denoise: int = 1, seed: int = 0) -> np.ndarray:
    """The past frames a branch at t0+step starts from. step 0: the real frames up to t0 (context_len of them).
    step > 0: the model rolled from the real context at t0 with the recorded keys (or `keys`) for `step` steps, its own last
    context_len generated frames. One rollout per (model, start, seed, n_denoise, keys) up to the largest step asked so far."""
    from src.eval import harness
    ep = _episode(start["path"])
    t0, step = int(start["t0"]), int(step)
    k = max(1, min(int(model.context_len), t0 + 1))
    real = ep["frames"][t0 - k + 1:t0 + 1]
    if step == 0:
        return real.copy()
    kk = ep["actions"][t0:t0 + step] if keys is None else np.asarray(keys, np.int64)[:step]
    if len(kk) < step:
        raise ValueError(f"need {step} keys from t0={t0}, have {len(kk)}")
    ck = (id(model), start["id"], int(seed), int(n_denoise), None if keys is None else kk.tobytes())
    hit = _CTX.get(ck)
    if hit is None or len(hit) < step:
        n = step
        if keys is None:                                  # roll once to the largest step this start is ever asked for
            n = max(step, int(_CTX.get(("max", id(model), start["id"]), 0)))
        full_keys = ep["actions"][t0:t0 + n] if keys is None else kk
        gen = harness.rollout(model, start, len(full_keys), int(seed), int(n_denoise), full_keys,
                              truth=dict(frames=ep["frames"], actions=ep["actions"]))["gen"]
        _CTX[ck] = hit = gen
    seq = np.concatenate([real, hit[:step]])
    return seq[-int(model.context_len):].copy()


def prime_context(model, start: dict, steps, n_denoise: int = 1, seed: int = 0) -> None:
    """Roll once to max(steps) so later model_context calls for smaller steps reuse it (one rollout per start)."""
    m = max(int(s) for s in steps)
    if m > 0:
        _CTX[("max", id(model), start["id"])] = m
        model_context(model, start, m, None, n_denoise, seed)


# ---------------------------------------------------------------- real branches (one emulator open at a time)
_RB: dict = {}
_REAL: collections.OrderedDict = collections.OrderedDict()
_REAL_MAX = 24


def _branch(path: str, t: int):
    from src.eval.real_branch import RealBranch
    cur = _RB.get("rb")
    if cur is not None and cur.episode_path == path and cur.t0 == int(t):
        return cur
    if cur is not None:
        cur.close()
        _RB.clear()
    _RB["rb"] = RealBranch(path, int(t))
    return _RB["rb"]


def real_run(path: str, t_branch: int, keys, labels: bool = False) -> dict:
    """RealBranch.run at t_branch (cached per (episode, t_branch, keys, labels))."""
    keys = np.asarray(keys, np.int64).reshape(-1)
    ck = (path, int(t_branch), keys.tobytes(), bool(labels))
    if ck in _REAL:
        _REAL.move_to_end(ck)
        return _REAL[ck]
    res = _branch(path, t_branch).run(keys, labels=labels)
    _REAL[ck] = res
    while len(_REAL) > _REAL_MAX:
        _REAL.popitem(last=False)
    return res


def close_all() -> None:
    cur = _RB.get("rb")
    if cur is not None:
        cur.close()
    _RB.clear()
    _REAL.clear()
    _CTX.clear()
    _EP.clear()


def _slice_rd(rd: dict, sl) -> dict:
    return {k: v[sl] for k, v in rd.items()}


def run_branch(model, point: dict, keys, past, n_denoise: int = 1, labels: bool = False, seed: int = 0, readings_fn=None) -> dict:
    """One scenario: the same `keys` on the real game and on the model from t_branch.
    -> dict(gen (L,64,64,3) model frames after each key, real (RealBranch.run dict: frames (L+1) incl. start, ram, speed,
    player_x, stage[, car_grid], n_valid), rd_gen (readings of gen), rd_real (readings of the L+1 real frames, index 0 = the real
    start frame), rd_start (readings of the real start frame), keys). `readings_fn(frames)->dict` replaces reader_readings
    (tests / oracles). The model sees only past frames and keys."""
    from src.eval.harness import _check_frame
    from src.eval.world_model import maybe_begin
    rd = readings_fn or reader_readings
    keys = np.asarray(keys, np.int64).reshape(-1)
    real = real_run(point["path"], point["t_branch"], keys, labels)
    model.reset(int(seed))
    maybe_begin(model, point["path"], int(point["t_branch"]))
    hist = [np.asarray(f, np.uint8) for f in past]
    cl = int(model.context_len)
    gen = np.zeros((len(keys), 64, 64, 3), np.uint8)
    for i, k in enumerate(keys):
        f = _check_frame(model.step(np.stack(hist[-cl:]), int(k), n_denoise), i)
        gen[i] = f
        hist.append(f.copy())
        if len(hist) > cl:
            hist.pop(0)
    rd_real = rd(real["frames"])
    rd_gen = rd(gen) if len(gen) else {}
    return dict(gen=gen, real=real, rd_gen=rd_gen, rd_real=rd_real, rd_start=_slice_rd(rd_real, slice(0, 1)), keys=keys)
