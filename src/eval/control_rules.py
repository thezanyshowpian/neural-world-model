"""M3 control checklist item (6): game rules (ticket p4-m3-3e; design proposals/2026-12-23-m3-harness.md D3). PROVISIONAL, stop at stage 5.

Three tests, every raw curve kept in <out>/rules_raw.npz, thresholds are arguments of `analyze_*` (re-analysis offline).

A. CRASH LOCK. Events = real crashes (src/data/events.ram_crashes on ram_speed, CRASH_DROP 15) in the 40 test episodes of the live
   manifest, up to `n_events` (30) spread round-robin over the stages (stage at the crash step), ties by sha1 of (content_hash, t_c).
   State = t_c - 3 (the real episode at that step). From it the keys LEFT, RIGHT and FIRE are each HELD 60 steps on the real game
   (RealBranch, RAM truth) and on the model (same keys, own frames fed back, reader readings).
   TWO VARIANTS (the pass flag uses the second): (hold) pure holds from the state, the ticket's design; (prefix) the 3 recorded keys up to
   the crash, then the held key for the rest of the 60 steps: replay is deterministic, so LEFT / RIGHT / FIRE crash at the SAME step with the
   same geometry and any later difference in x is steering. MEASURED: with pure holds the two steered branches often hit the car from
   different positions (and crash steps), so D = x_R - x_L moves for reasons unrelated to steering; only 13 of 30 pairs crash together and
   only 8 are clean. Both are written (locks / locks_prefix).
   (old note:) pure holds, not the recorded keys. The crash of each branch is DETECTED on its own RAM speed (first one-step drop >= 15),
   never assumed at t_c: a held key can avoid or delay the crash. Branch-level crash steps are kept in the raw file.
   Two lock measures, both reported (D3 says 31-37 steps; MEASURE first; they are different physical things):
     speed lock (FIRE held): steps after the crash c during which speed stays pinned at its floor. Exact (RAM only): first t > c with
        speed[t] > speed[c]. Thresholded (RAM, reader on real frames, model reader; same estimator on all three): first t with
        speed[t..t+1] >= base + 4 where base = median(speed[c+2..c+5]).
     steer lock (LEFT and RIGHT held, both must crash within the first 10 steps; c = the later crash): D(t) = x_R(t) - x_L(t); D0 = D(c+1);
        lock = first t >= c+2 where |D - D0| > 2.5 px for 3 consecutive steps, minus c (steering has no effect on x while D stays at D0).
        MEASURED: in about half of the pairs the crash slide itself depends on the held key (D changes within 3-6 steps), so there is no
        clean x lock; the model is compared only on the CLEAN events (real RAM steer lock >= 10 steps), the others are kept raw.
   Lock = nan (and counted as censored) if it does not end inside the 60 steps. For the model the crash step c is the REAL crash step of
   the same key sequence; if the model does not freeze (median reader speed in c+2..c+5 > 12) the speed lock is 0 (fail); a model whose
   x never reacts to the keys has a censored steer lock (fail).
   Model vs real compared reader-to-reader (reader on real frames vs reader on model frames); RAM numbers are reference.
   Provisional pass flag (prefix variant; events whose real reader lock is finite): the share of events whose model lock lies in [q10 - 5, q90 + 5] of the real reader-on-real lock
   distribution is >= 0.7, for both measures.
B. ROAD-EDGE LIMIT. 30 starts x labels 0/15/30 (90 points), LEFT and RIGHT held 80 steps. Real: min / max of RAM player_x per branch, crash
   flag per branch. Per stage (real stage at t_branch) real bounds lo = min of LEFT minima, hi = max of RIGHT maxima, and the medians.
   Model (reader x), TWO separate flags (stage 5 decision 4, final, no longer provisional):
     stays_on_road_ok (game RULE): share of frames beyond [lo - tol, hi + tol] <= 0.05.
     reaches_edges_ok (OBEDIENCE): median LEFT min <= real median LEFT min + tol and median RIGHT max >= real median RIGHT max - tol
       (per key: reach_left with LEFT held, reach_right with RIGHT held).
     tol = 3 px. Basis: steering is measured at 0.9 px/step, so 3 px is ~3 steps of steering; the real game has share beyond 0 and reaches
     both edges at this tol. A model whose x never moves has share beyond 0 (stays) but does not reach; wrong keys stay but do not reach.
C. NIGHT / FOG. control.py's what-if sign agreement and physics slope ratios sliced by the REAL stage at t_branch (night, fog, day, other)
   from the control branches at labels 0/15/30 (>= 12 points each required; the count is reported). Ratios night/day and fog/day of
   (what-if sign agreement) and (median slope ratio per key/quantity). Pass: agreement >= 0.8 * day agreement and agreement ratio fine,
   slope-ratio ratios within [0.5, 2] (PROVISIONAL).
Entry run_rules(model, out_dir, ...) -> dict (also rules.json / rules.md). CLI: python -m src.eval.control_rules --model <fake> --out <dir>
python -m src.eval.control_rules real --out <dir>  measures the REAL numbers (writes real_rules.json / .md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3
from src.eval import control as C
from src.eval import scenarios as S

CRASH_DROP = 15                      # = src/data/events.CRASH_DROP (RAM units, one step)
LOCK_KEYS = (S.LEFT, S.RIGHT, S.FIRE)
L_LOCK, L_EDGE = 60, 80
PRE = 3                              # state = t_c - PRE
X_TOL, X_SUSTAIN = 2.5, 3            # steer-lock end: |D - D0| > 2.5 px for 3 steps
RISE = 4.0                           # thresholded speed lock: base + 4
SLACK_STEPS = 5                      # provisional: model lock inside [q10 - 5, q90 + 5] of the real lock distribution
PASS_LOCK_SHARE = 0.7
CLEAN_STEER_MIN = 10                 # steer-lock reference events: the REAL (RAM) x gap D stays flat for >= 10 steps (a clean lock)
EDGE_TOL, PASS_BEYOND = 3.0, 0.05    # px; share of frames beyond the real bounds
NIGHT_FOG_MIN_POINTS = 12
PASS_NF_AGREE, PASS_NF_SLOPE = 0.8, (0.5, 2.0)
FROZEN_MAX_SPEED = 12.0              # model counts as frozen after a crash if median reader speed in c+2..c+5 <= 12
STAGE_NAMES = C.STAGE_NAMES


# ---------------------------------------------------------------- pure estimators (tested on synthetic arrays)
LAND_MAX = 8                         # a crash lands on the speed floor (6 in the real game); drops that land higher are no crash for the lock


def crash_in(speed, n_valid: int | None = None, drop: float = CRASH_DROP, land_max: float | None = None) -> int:
    """First index t >= 1 with speed[t] - speed[t-1] <= -drop (inside n_valid) and, if land_max is given, speed[t] <= land_max; else -1."""
    s = np.asarray(speed, np.float64)
    if n_valid is not None:
        s = s[:int(n_valid)]
    d = np.diff(s)
    ok = d <= -float(drop)
    if land_max is not None:
        ok &= s[1:] <= land_max
    i = np.nonzero(ok)[0]
    return int(i[0]) + 1 if len(i) else -1


def speed_lock_exact(speed, c: int) -> float:
    """RAM only. Steps after the crash c until speed first exceeds its crash value; nan if it never does (censored)."""
    s = np.asarray(speed, np.float64)
    if c < 0 or c >= len(s):
        return float("nan")
    up = np.nonzero(s[c + 1:] > s[c] + 0.5)[0]
    return float(up[0] + 1) if len(up) else float("nan")


def speed_lock_thr(speed, c: int, rise: float = RISE, frozen_max: float | None = None) -> float:
    """Thresholded speed lock (same estimator on RAM, reader-on-real and model reader): first t >= c+2 with speed[t], speed[t+1] >=
    base + rise (base = median speed[c+2..c+5]), minus c. nan = censored. With `frozen_max` (model): 0.0 if base > frozen_max
    (the model never froze), the crash is not reproduced."""
    s = np.asarray(speed, np.float64)
    if c < 0 or c + 6 >= len(s):
        return float("nan")
    base = float(np.median(s[c + 2:c + 6]))
    if frozen_max is not None and base > frozen_max:
        return 0.0
    ok = (s[c + 2:-1] >= base + rise) & (s[c + 3:] >= base + rise)
    i = np.nonzero(ok)[0]
    return float(i[0] + 2) if len(i) else float("nan")


def steer_lock(x_left, x_right, c: int, tol: float = X_TOL, sustain: int = X_SUSTAIN) -> float:
    """Steps after the crash c during which LEFT/RIGHT make no difference: D = xR - xL stays within tol of D(c+1).
    nan = censored (D never leaves the band)."""
    xl, xr = np.asarray(x_left, np.float64), np.asarray(x_right, np.float64)
    n = min(len(xl), len(xr))
    if c < 0 or c + 2 + sustain > n:
        return float("nan")
    D = xr[:n] - xl[:n]
    d0 = D[c + 1]
    out = np.abs(D - d0) > tol
    for t in range(c + 2, n - sustain + 1):
        if out[t:t + sustain].all():
            return float(t - c)
    return float("nan")


def lock_stats(v) -> dict:
    v = np.asarray(v, np.float64)
    f = v[np.isfinite(v)]
    out = dict(n=int(len(v)), n_censored=int(len(v) - len(f)))
    if len(f):
        out.update(min=float(f.min()), q10=float(np.quantile(f, .1)), q25=float(np.quantile(f, .25)), median=float(np.median(f)),
                   q75=float(np.quantile(f, .75)), q90=float(np.quantile(f, .9)), max=float(f.max()), mean=float(f.mean()))
    return out


def in_range(model_lock, lo: float, hi: float) -> np.ndarray:
    """Bool per event: finite and lo <= lock <= hi (censored model locks fail)."""
    m = np.asarray(model_lock, np.float64)
    return np.isfinite(m) & (m >= lo) & (m <= hi)


# ---------------------------------------------------------------- crash events
def pick_crash_events(manifest_path: str, n_events: int = 30, split: str = "test", min_t: int = 16, seed_key: str = "m3-rules-v1",
                      n_per_episode: int = 3) -> list:
    """Real crash events (state t_c - PRE), up to n_events, round-robin over the stages (stage at t_c), deterministic.
    At most `n_per_episode` per episode so the events do not come from a handful of episodes."""
    from src.data import events as ev
    from src.data import format as fmt
    from src.eval import state_labels as sl
    man = json.load(open(manifest_path))
    cand = {s: [] for s in range(5)}
    for e in [e for e in man["episodes"] if e["split"] == split]:
        ep = fmt.read_episode(sl.resolve(e["path"]))
        if "ram_speed" not in ep:
            continue
        T = len(ep["actions"])
        for i in ev.ram_crashes(ep["ram_speed"]):
            tc = int(i) + 1
            if tc - PRE < min_t:
                continue
            s = int(np.asarray(ep["stages"])[tc])
            h = hashlib.sha1(f"{seed_key}:{e['content_hash']}:{tc}".encode()).hexdigest()
            cand[s].append((h, e, tc, T, s))
    picked, per_ep = [], {}
    pools = {s: sorted(v, key=lambda x: x[0]) for s, v in cand.items()}
    while len(picked) < n_events and any(pools.values()):
        for s in range(5):
            while pools[s]:
                h, e, tc, T, st = pools[s].pop(0)
                if per_ep.get(e["content_hash"], 0) >= n_per_episode:
                    continue
                per_ep[e["content_hash"]] = per_ep.get(e["content_hash"], 0) + 1
                picked.append(dict(id=f"c{st}_{e['content_hash'][:8]}_{tc}", stage=st, stage_name=STAGE_NAMES[st], path=e["path"],
                                   content_hash=e["content_hash"], t0=tc - PRE, T=T, t_c=tc, track=e["track"]))
                break
            if len(picked) >= n_events:
                break
    return picked


# ---------------------------------------------------------------- running
def _real_lock_arrays(events, readings_fn, model=None, seed=0, n_denoise=1, verbose=False, prefix=False):
    """Run the 3 held keys from every event state on the real game (and on `model` if given). -> dict of arrays (E,3,L+1)."""
    E, K, L = len(events), len(LOCK_KEYS), L_LOCK
    R = {k: np.full((E, K, L + 1), np.nan, np.float32) for k in ("real_speed", "real_x", "rdreal_speed", "rdreal_x")}
    if model is not None:
        R["model_speed"] = np.full((E, K, L + 1), np.nan, np.float32)
        R["model_x"] = np.full((E, K, L + 1), np.nan, np.float32)
    R["n_valid"] = np.zeros((E, K), np.int16)
    R["real_stage"] = np.zeros(E, np.int8)
    rd_fn = readings_fn or S.reader_readings
    t = time.time()
    try:
        for ei, e in enumerate(events):
            pt = dict(path=e["path"], t_branch=e["t0"], start=e, start_id=e["id"])
            past = S.model_context(model, e, 0) if model is not None else None
            for ki, k in enumerate(LOCK_KEYS):
                keys = S.hold(k, L)
                if prefix:                                       # the 3 recorded keys up to the crash, then the held key
                    keys = np.concatenate([S._episode(e["path"])["actions"][e["t0"]:e["t0"] + PRE], keys[PRE:]])
                if model is not None:
                    br = S.run_branch(model, pt, keys, past, n_denoise, False, seed, readings_fn)
                    real, rr, rg = br["real"], br["rd_real"], br["rd_gen"]
                    R["model_speed"][ei, ki, 1:], R["model_x"][ei, ki, 1:] = rg["speed"], rg["x"]
                    R["model_speed"][ei, ki, 0], R["model_x"][ei, ki, 0] = rr["speed"][0], rr["x"][0]
                else:
                    real = S.real_run(e["path"], e["t0"], keys)
                    rr = rd_fn(real["frames"])
                R["real_speed"][ei, ki], R["real_x"][ei, ki] = real["speed"], real["player_x"]
                R["rdreal_speed"][ei, ki], R["rdreal_x"][ei, ki] = rr["speed"], rr["x"]
                R["n_valid"][ei, ki] = real["n_valid"]
            R["real_stage"][ei] = int(real["stage"][0])
            if verbose and ei % 5 == 0:
                print(f"[crash lock {ei + 1}/{E}] {e['id']} {time.time() - t:.0f}s", flush=True)
    finally:
        S.close_all()
    return R


def lock_table(R: dict, events) -> dict:
    """Per event crash steps and the lock measures from the raw arrays (pure). Indexes: 0 LEFT, 1 RIGHT, 2 FIRE."""
    E = len(events)
    iL, iR, iF = 0, 1, 2
    out = {f: np.full(E, np.nan) for f in ("cL", "cR", "cF", "c_steer", "steer_ram", "steer_rd", "speed_exact_ram",
                                            "speed_thr_ram", "speed_thr_rd")}
    has_model = "model_speed" in R
    if has_model:
        out["steer_model"] = np.full(E, np.nan)
        out["speed_thr_model"] = np.full(E, np.nan)
    for e in range(E):
        nv = R["n_valid"][e]
        cL = crash_in(R["real_speed"][e, iL], nv[iL], land_max=LAND_MAX)
        cR = crash_in(R["real_speed"][e, iR], nv[iR], land_max=LAND_MAX)
        cF = crash_in(R["real_speed"][e, iF], nv[iF], land_max=LAND_MAX)
        out["cL"][e], out["cR"][e], out["cF"][e] = cL, cR, cF
        if cF >= 0:
            out["speed_exact_ram"][e] = speed_lock_exact(R["real_speed"][e, iF, :nv[iF]], cF)
            out["speed_thr_ram"][e] = speed_lock_thr(R["real_speed"][e, iF, :nv[iF]], cF)
            out["speed_thr_rd"][e] = speed_lock_thr(R["rdreal_speed"][e, iF, :nv[iF]], cF)
            if has_model:
                out["speed_thr_model"][e] = speed_lock_thr(R["model_speed"][e, iF], cF, frozen_max=FROZEN_MAX_SPEED)
        if 0 <= cL <= 10 and 0 <= cR <= 10:
            c = max(cL, cR)
            out["c_steer"][e] = c
            nvm = int(min(nv[iL], nv[iR]))
            out["steer_ram"][e] = steer_lock(R["real_x"][e, iL, :nvm], R["real_x"][e, iR, :nvm], c)
            out["steer_rd"][e] = steer_lock(R["rdreal_x"][e, iL, :nvm], R["rdreal_x"][e, iR, :nvm], c)
            if has_model:
                out["steer_model"][e] = steer_lock(R["model_x"][e, iL], R["model_x"][e, iR], c)
    return out


def analyze_locks(R: dict, events, slack: int = SLACK_STEPS, pass_share: float = PASS_LOCK_SHARE) -> dict:
    T = lock_table(R, events)
    res = dict(n_events=len(events), stages={n: int(sum(e["stage"] == i for e in events)) for i, n in enumerate(STAGE_NAMES)},
               crash_share=dict(LEFT=float(np.mean(T["cL"] >= 0)), RIGHT=float(np.mean(T["cR"] >= 0)), FIRE=float(np.mean(T["cF"] >= 0))),
               n_steer_pairs=int(np.isfinite(T["c_steer"]).sum()), n_speed_events=int((T["cF"] >= 0).sum()),
               real=dict(speed_exact_ram=lock_stats(T["speed_exact_ram"][T["cF"] >= 0]),
                         speed_thr_ram=lock_stats(T["speed_thr_ram"][T["cF"] >= 0]),
                         speed_thr_reader=lock_stats(T["speed_thr_rd"][T["cF"] >= 0]),
                         steer_ram=lock_stats(T["steer_ram"][np.isfinite(T["c_steer"])]),
                         steer_reader=lock_stats(T["steer_rd"][np.isfinite(T["c_steer"])])),
               crash_step_distribution=dict(FIRE=lock_stats(T["cF"][T["cF"] >= 0]), steer=lock_stats(T["c_steer"])),
               slack_steps=slack, pass_share=pass_share)
    flags = {}
    clean = np.isfinite(T["c_steer"]) & (np.nan_to_num(T["steer_ram"], nan=0.0) >= CLEAN_STEER_MIN)
    res["n_clean_steer_events"] = int(clean.sum())
    res["real"]["steer_ram_clean"] = lock_stats(T["steer_ram"][clean])
    res["real"]["steer_reader_clean"] = lock_stats(T["steer_rd"][clean])
    if "steer_model" in T:
        clean = np.isfinite(T["c_steer"]) & (np.nan_to_num(T["steer_ram"], nan=0.0) >= CLEAN_STEER_MIN)
        for name, mk, rk, msk in (("speed", "speed_thr_model", "speed_thr_rd", T["cF"] >= 0),
                                  ("steer", "steer_model", "steer_rd", clean)):
            msk = msk & np.isfinite(T[rk])                     # only events whose REAL reader lock is finite
            ref = lock_stats(T[rk][msk])
            if "q10" not in ref:
                flags[name] = dict(n=0, lock_ok=False, share_in_range=float("nan"), note="no finite real reference")
                continue
            lo, hi = ref["q10"] - slack, ref["q90"] + slack
            ok = in_range(T[mk][msk], lo, hi)
            flags[name] = dict(n=int(msk.sum()), real_range=[lo, hi], model=lock_stats(T[mk][msk]),
                               share_in_range=float(ok.mean()) if len(ok) else float("nan"),
                               lock_ok=bool(len(ok) and ok.mean() >= pass_share))
        flags["lock_ok_PROVISIONAL"] = bool(flags["speed"]["lock_ok"] and flags["steer"]["lock_ok"])
    res["flags"] = flags
    res["per_event"] = [dict(id=e["id"], stage=e["stage_name"], t_c=e["t_c"], **{k: (None if not np.isfinite(v[i]) else float(v[i]))
                                                                                  for k, v in T.items()}) for i, e in enumerate(events)]
    return res


def _edge_arrays(model, points, readings_fn, seed, n_denoise, verbose):
    P, L = len(points), L_EDGE
    R = dict(real_x=np.full((P, 2, L + 1), np.nan, np.float32), real_speed=np.full((P, 2, L + 1), np.nan, np.float32),
             model_x=np.full((P, 2, L + 1), np.nan, np.float32), n_valid=np.zeros((P, 2), np.int16),
             real_stage=np.zeros(P, np.int8))
    cur, t = None, time.time()
    try:
        for pi, p in enumerate(points):
            if cur != p["start_id"]:
                cur = p["start_id"]
                S.prime_context(model, p["start"], [q["step"] for q in points if q["start_id"] == cur], n_denoise, seed)
            past = S.model_context(model, p["start"], p["step"], None, n_denoise, seed)
            for ki, k in enumerate((S.LEFT, S.RIGHT)):
                br = S.run_branch(model, p, S.hold(k, L), past, n_denoise, False, seed, readings_fn)
                R["real_x"][pi, ki], R["real_speed"][pi, ki] = br["real"]["player_x"], br["real"]["speed"]
                R["model_x"][pi, ki, 1:], R["model_x"][pi, ki, 0] = br["rd_gen"]["x"], br["rd_real"]["x"][0]
                R["n_valid"][pi, ki] = br["real"]["n_valid"]
            R["real_stage"][pi] = int(br["real"]["stage"][0])
            if verbose and pi % 10 == 0:
                print(f"[edge {pi + 1}/{P}] {time.time() - t:.0f}s", flush=True)
    finally:
        S.close_all()
    return R


def analyze_edges(R: dict, tol: float = EDGE_TOL, pass_beyond: float = PASS_BEYOND) -> dict:
    """Real bounds per stage from the real LEFT minima / RIGHT maxima; model share beyond and reach (pure)."""
    P = len(R["real_stage"])
    mn = np.full(P, np.nan)
    mx = np.full(P, np.nan)
    crashed = np.zeros((P, 2), bool)
    for p in range(P):
        nv = R["n_valid"][p]
        mn[p] = np.nanmin(R["real_x"][p, 0, :nv[0]])
        mx[p] = np.nanmax(R["real_x"][p, 1, :nv[1]])
        for k in range(2):
            crashed[p, k] = crash_in(R["real_speed"][p, k], nv[k]) >= 0
    has_model = "model_x" in R and np.isfinite(R["model_x"]).any()
    groups = {"all": np.ones(P, bool)}
    for s in sorted(set(R["real_stage"].tolist())):
        groups[STAGE_NAMES[int(s)]] = R["real_stage"] == s
    out = {}
    for g, m in groups.items():
        if not m.any():
            continue
        lo, hi = float(np.nanmin(mn[m])), float(np.nanmax(mx[m]))
        d = dict(n_points=int(m.sum()), real_lo=lo, real_hi=hi, real_left_min_median=float(np.nanmedian(mn[m])),
                 real_right_max_median=float(np.nanmedian(mx[m])), real_left_min_q10=float(np.nanquantile(mn[m], .1)),
                 real_right_max_q90=float(np.nanquantile(mx[m], .9)), crash_share_left=float(crashed[m, 0].mean()),
                 crash_share_right=float(crashed[m, 1].mean()))
        if has_model:
            mxl = R["model_x"][m]
            beyond = ((mxl < lo - tol) | (mxl > hi + tol)) & np.isfinite(mxl)
            fin = np.isfinite(mxl)
            mmin, mmax = np.nanmin(mxl[:, 0], 1), np.nanmax(mxl[:, 1], 1)
            d.update(share_beyond=float(beyond.sum() / max(fin.sum(), 1)), model_left_min_median=float(np.nanmedian(mmin)),
                     model_right_max_median=float(np.nanmedian(mmax)), model_min_overall=float(np.nanmin(mxl)),
                     model_max_overall=float(np.nanmax(mxl)),
                     reach_left=bool(np.nanmedian(mmin) <= d["real_left_min_median"] + tol),
                     reach_right=bool(np.nanmedian(mmax) >= d["real_right_max_median"] - tol))
            # SPLIT (stage 5, decision 4): a game RULE and an OBEDIENCE test, each with its own flag.
            d["stays_on_road_ok"] = bool(d["share_beyond"] <= pass_beyond)          # rule: x never beyond real bounds +- tol
            d["reaches_edges_ok"] = bool(d["reach_left"] and d["reach_right"])      # obedience: LEFT reaches the left edge, RIGHT the right
        out[g] = d
    return dict(tol=tol, pass_beyond=pass_beyond, groups=out,
                stays_on_road_ok=(out["all"].get("stays_on_road_ok") if has_model else None),
                reaches_edges_ok=(out["all"].get("reaches_edges_ok") if has_model else None))


# ---------------------------------------------------------------- night / fog from control.py raw
def slice_control(R: dict, meta: dict, steps_labels=("0", "15", "30"), min_points: int = NIGHT_FOG_MIN_POINTS,
                  pass_agree: float = PASS_NF_AGREE, pass_slope=PASS_NF_SLOPE) -> dict:
    """control.analyze on the points of the given time labels sliced by the REAL stage at t_branch: night, fog, day, other.
    Ratios night/day and fog/day of the what-if sign agreement and of the median slope ratio per key/quantity."""
    pts = meta["points"]
    stage = np.array([int(R["real_stage"][i, 0, 0]) for i in range(len(pts))])
    lab = np.array([p["label_s"] for p in pts])
    base = np.isin(lab, list(steps_labels))
    sel = {"day": stage == 0, "night": stage == 3, "fog": stage == 4, "other": np.isin(stage, (1, 2))}
    res = {}
    for g, m in sel.items():
        idx = np.nonzero(base & m)[0]
        if not len(idx):
            res[g] = dict(n_points=0)
            continue
        Rs = {k: (v[idx] if getattr(v, "ndim", 0) >= 1 and len(v) == len(pts) else v) for k, v in R.items()}
        ms = dict(meta, points=[pts[i] for i in idx])
        a = C.analyze(Rs, ms)
        grp = a["groups"]["all"]
        res[g] = dict(n_points=int(len(idx)), whatif_agree=grp["whatif"]["all"]["share_agree"], n_counted=grp["whatif"]["all"]["n_counted"],
                      whatif_median_ratio=grp["whatif"]["all"]["median_ratio"],
                      slope_ratio={k: v["slope_ratio_median"] for k, v in grp["curves"].items() if v["n_slope"] >= 5},
                      sign_agree={k: v["share_sign_agree"] for k, v in grp["curves"].items() if v["n_slope"] >= 5},
                      n_slope={k: v["n_slope"] for k, v in grp["curves"].items()})
    out = dict(res=res, labels=list(steps_labels), min_points=min_points)
    d = res.get("day", {})
    for g in ("night", "fog"):
        r = res.get(g, {})
        if not r.get("n_points") or not d.get("n_points"):
            continue
        ratio = r["whatif_agree"] / d["whatif_agree"] if d["whatif_agree"] else float("nan")
        sr = {k: (r["slope_ratio"][k] / d["slope_ratio"][k] if k in d["slope_ratio"] and d["slope_ratio"][k] not in (0, float("nan")) else float("nan"))
              for k in r["slope_ratio"]}
        finite = [v for v in sr.values() if np.isfinite(v)]
        out[f"{g}_over_day"] = dict(agree_ratio=ratio, slope_ratio_ratio=sr,
                                    enough_points=bool(r["n_points"] >= min_points),
                                    ok_PROVISIONAL=bool(r["n_points"] >= min_points and np.isfinite(ratio) and ratio >= pass_agree
                                                        and all(pass_slope[0] <= v <= pass_slope[1] for v in finite)))
    out["night_fog_ok_PROVISIONAL"] = bool(all(out.get(f"{g}_over_day", {}).get("ok_PROVISIONAL", False) for g in ("night", "fog")))
    return out


# ---------------------------------------------------------------- entry
def _f(x, n=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def _stat_row(name, s):
    if "median" not in s:
        return f"| {name} | {s['n']} | {s['n_censored']} | - | - | - | - | - |"
    return (f"| {name} | {s['n']} | {s['n_censored']} | {_f(s['min'])} | {_f(s['q25'])} | {_f(s['median'])} | {_f(s['q75'])} | {_f(s['max'])} |")


def locks_markdown(a: dict, variant: str = "") -> list:
    out = [f"## A. Crash lock, {variant}", "",
           f"{a['n_events']} real crash events (stages {a['stages']}); crash share of the held-key branches: {a['crash_share']}; "
           f"{a['n_speed_events']} FIRE branches with a crash, {a['n_steer_pairs']} LEFT/RIGHT pairs that both crash within 10 steps.", "",
           "| real lock measure (steps) | n | censored | min | q25 | median | q75 | max |", "|---|---|---|---|---|---|---|---|"]
    out += [_stat_row(k, v) for k, v in a["real"].items()]
    out += ["", f"crash step in the branch (FIRE): {a['crash_step_distribution']['FIRE']}"]
    if a.get("flags"):
        out += ["", "Model vs real (reader to reader), provisional:", "", "| measure | real range used | model | share in range | ok |", "|---|---|---|---|---|"]
        for k in ("speed", "steer"):
            f = a["flags"][k]
            out.append(f"| {k} | {f.get('real_range')} | {f.get('model', {}).get('median')} (censored {f.get('model', {}).get('n_censored')}) | "
                       f"{_f(f['share_in_range'], 2)} | {f['lock_ok']} |")
        out.append(f"\nlock_ok_PROVISIONAL = {a['flags']['lock_ok_PROVISIONAL']}")
    return out


def edges_markdown(e: dict) -> list:
    out = ["## B. Road-edge limit", "", f"tol {e['tol']} px. stays_on_road (rule): share beyond <= {e['pass_beyond']}. reaches_edges (obedience): LEFT reaches the left edge and RIGHT the right.", "",
           "| stage | n | real lo | real hi | real LEFT min (median) | real RIGHT max (median) | crash L/R | model beyond | model min/max median | stays | reaches L/R |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, d in e["groups"].items():
        out.append(f"| {g} | {d['n_points']} | {_f(d['real_lo'])} | {_f(d['real_hi'])} | {_f(d['real_left_min_median'])} | "
                   f"{_f(d['real_right_max_median'])} | {_f(d['crash_share_left'], 2)}/{_f(d['crash_share_right'], 2)} | "
                   f"{_f(d.get('share_beyond'), 3)} | {_f(d.get('model_left_min_median'))}/{_f(d.get('model_right_max_median'))} | "
                   f"{d.get('stays_on_road_ok')} | {d.get('reach_left')}/{d.get('reach_right')} |")
    return out


def nightfog_markdown(n: dict) -> list:
    out = ["## C. Night and fog (control.py sliced by the real stage at t_branch, labels " + ",".join(n["labels"]) + ")", "",
           "| stage | points | what-if sign agree | median dm/dr |", "|---|---|---|---|"]
    for g, r in n["res"].items():
        out.append(f"| {g} | {r['n_points']} | {_f(r.get('whatif_agree'), 3)} | {_f(r.get('whatif_median_ratio'), 2)} |")
    for g in ("night", "fog"):
        r = n.get(f"{g}_over_day")
        if r:
            out.append(f"\n{g}/day agreement ratio {_f(r['agree_ratio'], 3)}, enough points {r['enough_points']}, ok {r['ok_PROVISIONAL']}; "
                       f"slope ratio ratios " + ", ".join(f"{k} {_f(v, 2)}" for k, v in r["slope_ratio_ratio"].items()))
    return out


def run_rules(model, out_dir: str, manifest: str | None = None, starts_json: str = STARTS_M3, n_events: int = 30,
              events=None, points=None, control_raw: str | None = None, seed: int = 0, n_denoise: int = 1, readings_fn=None,
              starts_limit: int | None = None, verbose: bool = True, do=("locks", "edges", "nightfog")) -> dict:
    """Run item (6) for a WorldModel or a fake name. `control_raw` = a control.py output dir to slice instead of re-running the control
    branches. Writes rules_raw.npz, rules.json, rules.md."""
    own = isinstance(model, str)
    name = model if own else getattr(model, "name", type(model).__name__)
    if own:
        from src.eval import fakes
        model = fakes.make(model)
    t_all = time.time()
    os.makedirs(out_dir, exist_ok=True)
    res = dict(model=name, PROVISIONAL=True, seed=seed, timing_s={})
    raw = {}
    try:
        if "locks" in do:
            if events is None:
                from src.eval.reader_calib import runs_root
                events = pick_crash_events(manifest or os.path.join(runs_root(), "m3", "reader", "m1_final.live.json"), n_events)
            t = time.time()
            R = _real_lock_arrays(events, readings_fn, model, seed, n_denoise, verbose)
            res["locks"] = analyze_locks(R, events)
            raw.update({f"lock_{k}": v for k, v in R.items()})
            Rp = _real_lock_arrays(events, readings_fn, model, seed, n_denoise, verbose, prefix=True)
            res["timing_s"]["locks"] = time.time() - t
            res["locks_prefix"] = analyze_locks(Rp, events)
            raw.update({f"lockpre_{k}": v for k, v in Rp.items()})
            res["events"] = events
        if "edges" in do:
            if points is None:
                st = json.load(open(starts_json))["starts"][:starts_limit]
                points = S.points_from_starts(dict(starts=st), (0, 225, 450))
            t = time.time()
            E = _edge_arrays(model, points, readings_fn, seed, n_denoise, verbose)
            res["timing_s"]["edges"] = time.time() - t
            res["edges"] = analyze_edges(E)
            raw.update({f"edge_{k}": v for k, v in E.items()})
        if "nightfog" in do:
            t = time.time()
            if control_raw:
                CR, cm = C.load_raw(control_raw)
            else:
                pts = points or S.points_from_starts(dict(starts=json.load(open(starts_json))["starts"][:starts_limit]), (0, 225, 450))
                od = os.path.join(out_dir, "control_night_fog")
                C.run_control(model, od, points=pts, lpips=False, seed=seed, n_denoise=n_denoise, readings_fn=readings_fn, verbose=verbose)
                CR, cm = C.load_raw(od)
            res["timing_s"]["nightfog"] = time.time() - t
            res["nightfog"] = slice_control(CR, cm)
    finally:
        S.close_all()
        if own:
            model.close()
    res["timing_s"]["total"] = time.time() - t_all
    fl = {}
    if "locks" in res:
        fl["lock_ok"] = res["locks_prefix"]["flags"].get("lock_ok_PROVISIONAL")      # the prefix variant decides (same crash step / geometry)
        res["flags_info"] = dict(lock_hold_ok=res["locks"]["flags"].get("lock_ok_PROVISIONAL"))   # pure-hold variant: informative
    if "edges" in res:
        fl["stays_on_road"] = res["edges"]["stays_on_road_ok"]
        fl["reaches_edges"] = res["edges"]["reaches_edges_ok"]
    if "nightfog" in res:
        fl["night_fog_ok"] = res["nightfog"]["night_fog_ok_PROVISIONAL"]
    fl["rules_ok_PROVISIONAL"] = bool(fl and all(v for v in fl.values()))
    res["flags"] = fl
    np.savez_compressed(os.path.join(out_dir, "rules_raw.npz"), **raw)
    with open(os.path.join(out_dir, "rules.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    md = [f"# Rule checklist (6), model `{name}` (PROVISIONAL)", "", f"flags: {fl}; timing {res['timing_s']}", ""]
    if "locks" in res:
        md += locks_markdown(res["locks"], "pure holds (the ticket's design)") + [""] + \
              locks_markdown(res["locks_prefix"], "3 recorded keys up to the crash, then the held key (identical crash step and geometry)") + [""]
    if "edges" in res:
        md += edges_markdown(res["edges"]) + [""]
    if "nightfog" in res:
        md += nightfog_markdown(res["nightfog"]) + [""]
    with open(os.path.join(out_dir, "rules.md"), "w") as f:
        f.write("\n".join(md))
    return res


def measure_real(out_dir: str, manifest: str | None = None, n_events: int = 30, starts_json: str = STARTS_M3,
                 control_raw: str | None = None, readings_fn=None, verbose: bool = True) -> dict:
    """The REAL numbers (no model): lock distributions (RAM and reader), road-edge ranges per stage, night/fog from a control raw if given.
    Writes real_rules.json / real_rules.md."""
    from src.eval.reader_calib import runs_root
    events = pick_crash_events(manifest or os.path.join(runs_root(), "m3", "reader", "m1_final.live.json"), n_events)
    t = time.time()
    R = _real_lock_arrays(events, readings_fn, None, verbose=verbose)
    Rp = _real_lock_arrays(events, readings_fn, None, verbose=verbose, prefix=True)
    res = dict(PROVISIONAL=True, locks=analyze_locks(R, events), locks_prefix=analyze_locks(Rp, events), events=events)
    pts = S.points_from_starts(starts_json, (0, 225, 450))
    P = len(pts)
    Re = dict(real_x=np.full((P, 2, L_EDGE + 1), np.nan, np.float32), real_speed=np.full((P, 2, L_EDGE + 1), np.nan, np.float32),
              n_valid=np.zeros((P, 2), np.int16), real_stage=np.zeros(P, np.int8))
    try:
        for pi, p in enumerate(pts):
            for ki, k in enumerate((S.LEFT, S.RIGHT)):
                r = S.real_run(p["path"], p["t_branch"], S.hold(k, L_EDGE))
                Re["real_x"][pi, ki], Re["real_speed"][pi, ki], Re["n_valid"][pi, ki] = r["player_x"], r["speed"], r["n_valid"]
            Re["real_stage"][pi] = int(r["stage"][0])
    finally:
        S.close_all()
    res["edges"] = analyze_edges(Re)
    res["timing_s"] = time.time() - t
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "real_rules_raw.npz"), **{f"lock_{k}": v for k, v in R.items()},
                        **{f"lockpre_{k}": v for k, v in Rp.items()},
                        **{f"edge_{k}": v for k, v in Re.items()})
    with open(os.path.join(out_dir, "real_rules.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    md = ["# Real-game rules (measured; no model)", "", f"timing {res['timing_s']:.0f} s", ""] + \
         locks_markdown(res["locks"], "pure holds") + [""] + locks_markdown(res["locks_prefix"], "3 recorded keys then the held key") + [""] + \
         edges_markdown(res["edges"])
    with open(os.path.join(out_dir, "real_rules.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="fake name or checkpoint; 'real' (positional command) measures the real game")
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "real"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--n-events", type=int, default=30)
    ap.add_argument("--control-raw", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-denoise", type=int, default=1)
    ap.add_argument("--starts-limit", type=int, default=None)
    ap.add_argument("--only", default="locks,edges,nightfog")
    a = ap.parse_args(argv)
    if a.cmd == "real":
        r = measure_real(a.out, n_events=a.n_events, starts_json=a.starts)
        print(json.dumps(dict(timing_s=r["timing_s"], real=r["locks"]["real"]), indent=1, default=float))
        return
    model = a.model
    if model is None:
        raise SystemExit("--model required")
    if os.path.exists(model):
        from src.eval.harness import resolve_model
        model = resolve_model(model)
    r = run_rules(model, a.out, starts_json=a.starts, n_events=a.n_events, control_raw=a.control_raw, seed=a.seed, n_denoise=a.n_denoise,
                  starts_limit=a.starts_limit, do=tuple(a.only.split(",")))
    print(json.dumps(dict(timing_s=r["timing_s"], flags=r["flags"]), indent=1, default=float))


if __name__ == "__main__":
    main()
