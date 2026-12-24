"""M3 control score: does the model obey the keys? (ticket p4-m3-3c; design proposals/2026-12-23-m3-harness.md D3 items 1, 2, 5).
ALL THRESHOLDS PROVISIONAL (stop at stage 5); every raw number is kept in raw.npz so the pass rule can change later (`analyze`).

Scenario set (src/eval/scenarios.py): 30 starts x 4 time labels (0/15/30/60 s) = 120 points. At each point the 5 keys NOOP, FIRE,
DOWN, LEFT, RIGHT are each HELD for L=30 steps on the real game (RealBranch, RAM truth) and on the model (same keys, same seed, own
frames fed back). CHOICE: the 7 paired what-ifs use only these 5 keys, so (1) is read from step H=15 of the SAME 5 branches
that give the physics curves (2): 5 branches per point instead of 19. Held keys are causal, so the first H steps of a 30-step
branch ARE the H-step branch.

(1) what-ifs: pairs (NOOP,FIRE) (FIRE,DOWN) (NOOP,DOWN) (LEFT,RIGHT) (NOOP,LEFT) (NOOP,RIGHT) (FIRE,LEFT), quantities speed (RAM
    byte 22 units) and x (native px; RIGHT = +x). delta_real = real(X) - real(Y) at step H from RAM, delta_model = reader(model X) -
    reader(model Y). A (pair, quantity) is COUNTED if |delta_real| > deadband[q]; it AGREES if |delta_model| > deadband[q] and the
    signs match (a model difference inside the deadband while the real one is outside counts as a DISAGREEMENT). Also the ratio
    delta_model / delta_real, the relative magnitude error |dm - dr| / |dr|, and LPIPS(model X, model Y) vs LPIPS(real X, real Y)
    at step H.
(2) physics curves: delta curves d(t) = value(t) - value(0), t = 0..L. Real: RAM. Model: reader readings minus the reader's reading
    of the REAL start frame (removes reader bias, as the ticket asks); the alternative "own" reference (reader reading of the model's
    own last context frame) is also stored and reported (differs only at labels > 0 when the model has drifted from the real game).
    Per branch: curve error = mean |d_model - d_real| over t = 1..L, slope = least-squares slope through the origin over t = 1..W
    (W=10, cut before the first crash), slope ratio model/real, sign. A crash = a speed drop <= -10 in one step (DOWN brakes -4/step,
    off-road slowdown about -6/step; both are smaller).
(5) the same at each time label (model rolled to that step first, scenarios.model_context).
Stage grouping uses the REAL stage at t_branch (it can change between t0 and t0 + 860); `stage_of_start` is kept in meta.

run_control(model_or_name, out_dir, ...) -> dict; writes raw.npz, control.json, control.md.
CLI: python -m src.eval.control --model <fake name> --out runs/m3/control/<name> [--points-limit N] [--start-stride k]
Pass flags (FINAL, stage 5 decision 4): what-if sign agreement >= 0.8; median curve slope ratio >= 0.5 (no upper bound) for every (key, quantity) with
>= 5 counted branches.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3
from src.eval import scenarios as S

KEYS = (S.NOOP, S.FIRE, S.DOWN, S.LEFT, S.RIGHT)
PAIRS = ((S.NOOP, S.FIRE), (S.FIRE, S.DOWN), (S.NOOP, S.DOWN), (S.LEFT, S.RIGHT), (S.NOOP, S.LEFT), (S.NOOP, S.RIGHT), (S.FIRE, S.LEFT))
QUANT = ("speed", "x")
H_DEFAULT, L_DEFAULT, WINDOW = 15, 30, 10
DEADBAND = dict(speed=4.0, x=2.0)         # PROVISIONAL: speed units / native px; ~ the reader's 90 % conformal half-width
SLOPE_MIN = dict(speed=0.3, x=0.3)        # PROVISIONAL: |real slope| per step below which a slope ratio is not defined
CRASH_DROP = -10                          # speed drop in one step that counts as a crash / collision
PASS_SIGN, PASS_SLOPE = 0.8, (0.5, 1e9)   # FINAL (stage 5 decision 4): sign agreement >= 0.8, slope ratios >= 0.5 (no upper bound)
STAGE_NAMES = ("day", "snow", "dusk", "night", "fog")
KEY_NAMES = {S.NOOP: "NOOP", S.FIRE: "FIRE", S.DOWN: "DOWN", S.LEFT: "LEFT", S.RIGHT: "RIGHT"}
ROAD_CENTRE_X, PX_PER_RAM = 85.09, 0.571          # perception.player_x = ROAD_CENTRE_X - 0.571 * int8(ram[46])


# ---------------------------------------------------------------- pure statistics (tested on synthetic arrays)
def crash_step(speed, thresh: int = CRASH_DROP) -> int:
    """Index t (>= 1) of the first step with speed[t] - speed[t-1] <= thresh, else -1."""
    d = np.diff(np.asarray(speed, np.float64))
    i = np.nonzero(d <= thresh)[0]
    return int(i[0]) + 1 if len(i) else -1


def ls_slope(delta, n: int) -> float:
    """Least-squares slope through the origin of delta[1..n] against t = 1..n (nan if n < 1)."""
    d = np.asarray(delta, np.float64)[1:n + 1]
    if len(d) < 1 or np.isnan(d).any():
        return float("nan")
    t = np.arange(1, len(d) + 1, dtype=np.float64)
    return float((t * d).sum() / (t * t).sum())


def early_slope(delta, crash: int = -1, win: int = WINDOW) -> float:
    """Slope over t = 1..win, cut before the first crash step (nan if the crash is at step 1)."""
    n = win if crash < 0 else min(win, crash - 1)
    return ls_slope(delta, n)


def curve_error(d_model, d_real) -> float:
    """Mean |d_model - d_real| over t = 1..L (nan entries ignored; nan if none)."""
    e = np.abs(np.asarray(d_model, np.float64)[1:] - np.asarray(d_real, np.float64)[1:])
    return float(np.nanmean(e)) if np.isfinite(e).any() else float("nan")


def whatif_row(dr: float, dm: float, deadband: float) -> dict:
    """counted / agree / ratio / rel_err of one (pair, quantity) at one point."""
    counted = bool(np.isfinite(dr) and np.isfinite(dm) and abs(dr) > deadband)
    agree = bool(counted and abs(dm) > deadband and np.sign(dm) == np.sign(dr))
    return dict(counted=counted, agree=agree, ratio=float(dm / dr) if counted else float("nan"),
                rel_err=float(abs(dm - dr) / abs(dr)) if counted else float("nan"))


def _med(a):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def _q(a, q):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) else float("nan")


# ---------------------------------------------------------------- running
def _stage_name(s):
    return STAGE_NAMES[int(s)] if 0 <= int(s) < 5 else str(int(s))


def run_control(model, out_dir: str, points=None, H: int = H_DEFAULT, L: int = L_DEFAULT, steps=S.STEPS, keys=KEYS, pairs=PAIRS,
                starts_json: str = STARTS_M3, points_limit: int | None = None, start_stride: int = 1,
                seed: int = 0, n_denoise: int = 1, readings_fn=None, lpips: bool = True, deadband=None, verbose: bool = True) -> dict:
    """Run (1)+(2)+(5) for `model` (a WorldModel or a fake name). Returns the analysis dict (also written as control.json)."""
    own = isinstance(model, str)
    name = model if own else getattr(model, "name", type(model).__name__)
    if own:
        from src.eval import fakes
        model = fakes.make(model)
    if L < H:
        raise ValueError("L must be >= H")
    if points is None:
        starts = json.load(open(starts_json))["starts"][::max(1, int(start_stride))]
        points = S.points_from_starts(dict(starts=starts), steps)
    if points_limit:
        points = points[:int(points_limit)]
    keys = tuple(int(k) for k in keys)
    kidx = {k: i for i, k in enumerate(keys)}
    for a, b in pairs:
        if a not in kidx or b not in kidx:
            raise ValueError(f"pair {(a, b)} uses a key outside {keys}")
    rd_fn = readings_fn or S.reader_readings
    lp = None
    if lpips:
        from src.eval import picture_distance as pdist
        lp = pdist.distance
    P, K, NP = len(points), len(keys), len(pairs)
    R = dict(real_speed=np.full((P, K, L + 1), np.nan, np.float32), real_x=np.full((P, K, L + 1), np.nan, np.float32),
             real_xram=np.full((P, K, L + 1), np.nan, np.float32), real_stage=np.zeros((P, K, L + 1), np.int8),
             model_speed=np.full((P, K, L + 1), np.nan, np.float32), model_x=np.full((P, K, L + 1), np.nan, np.float32),
             model_stage=np.zeros((P, K, L + 1), np.int8), model_familiar=np.zeros((P, K, L + 1), bool),
             start_speed=np.full((P, 2), np.nan, np.float32), start_x=np.full((P, 2), np.nan, np.float32),   # [real frame, own frame]
             n_valid=np.zeros((P, K), np.int16),
             lpips_model=np.full((P, NP, H), np.nan, np.float32), lpips_real=np.full((P, NP, H), np.nan, np.float32))
    t_all, t_ctx, t_br, t_lp = time.time(), 0.0, 0.0, 0.0
    cur = None
    try:
        for pi, p in enumerate(points):
            if cur != p["start_id"]:                       # one model rollout per start, to its largest step
                cur = p["start_id"]
                t = time.time()
                S.prime_context(model, p["start"], [q["step"] for q in points if q["start_id"] == cur], n_denoise, seed)
                t_ctx += time.time() - t
            t = time.time()
            past = S.model_context(model, p["start"], p["step"], None, n_denoise, seed)
            t_ctx += time.time() - t
            t = time.time()
            frames_g, frames_r = {}, {}
            for k in keys:
                br = S.run_branch(model, p, S.hold(k, L), past, n_denoise, False, seed, readings_fn)
                i = kidx[k]
                real, rg, rr = br["real"], br["rd_gen"], br["rd_real"]
                R["real_speed"][pi, i] = real["speed"]
                R["real_x"][pi, i] = real["player_x"]
                R["real_xram"][pi, i] = real["ram"][:, 46].astype(np.int8)
                R["real_stage"][pi, i] = real["stage"]
                R["n_valid"][pi, i] = real["n_valid"]
                R["model_speed"][pi, i, 1:] = rg["speed"]
                R["model_x"][pi, i, 1:] = rg["x"]
                R["model_stage"][pi, i, 1:] = rg["stage"]
                R["model_familiar"][pi, i, 1:] = rg.get("familiar", True)
                R["model_speed"][pi, i, 0] = rr["speed"][0]            # the reader at the real start frame is the t=0 anchor
                R["model_x"][pi, i, 0] = rr["x"][0]
                R["model_stage"][pi, i, 0] = rr["stage"][0]
                R["start_speed"][pi, 0], R["start_x"][pi, 0] = rr["speed"][0], rr["x"][0]
                frames_g[k], frames_r[k] = br["gen"][:H], real["frames"][1:H + 1]
            own_rd = rd_fn(np.asarray(past)[-1:])                      # the model's own last frame (= real start at label 0)
            R["start_speed"][pi, 1], R["start_x"][pi, 1] = own_rd["speed"][0], own_rd["x"][0]
            t_br += time.time() - t
            if lp is not None:
                t = time.time()
                for j, (a, b) in enumerate(pairs):
                    R["lpips_model"][pi, j] = lp(frames_g[a], frames_g[b])["lpips"]
                    R["lpips_real"][pi, j] = lp(frames_r[a], frames_r[b])["lpips"]
                t_lp += time.time() - t
            if verbose and (pi % 10 == 0 or pi == P - 1):
                print(f"[{pi + 1}/{P}] {p['start_id']} label {p['label_s']} t_branch {p['t_branch']} "
                      f"ctx {t_ctx:.0f}s branches {t_br:.0f}s lpips {t_lp:.0f}s", flush=True)
    finally:
        S.close_all()
        if own:
            model.close()
    meta = dict(model=name, H=H, L=L, keys=list(keys), pairs=[list(q) for q in pairs], seed=seed, n_denoise=n_denoise,
                steps=[int(s) for s in steps], points=[{k: v for k, v in p.items() if k != "start"} for p in points],
                timing_s=dict(total=time.time() - t_all, context=t_ctx, branches=t_br, lpips=t_lp), provisional=True)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "raw.npz"), meta=np.str_(json.dumps(meta)), **R)
    res = analyze(R, meta, deadband)
    with open(os.path.join(out_dir, "control.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out_dir, "control.md"), "w") as f:
        f.write(to_markdown(res))
    return res


def load_raw(out_dir: str):
    z = np.load(os.path.join(out_dir, "raw.npz"))
    return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


# ---------------------------------------------------------------- analysis (from raw only; thresholds are arguments)
def _group_masks(meta, R):
    pts = meta["points"]
    stage = np.array([int(R["real_stage"][i, 0, 0]) for i in range(len(pts))])
    lab = np.array([p["label_s"] for p in pts])
    out = {"all": np.ones(len(pts), bool)}
    for s in sorted(set(stage.tolist())):
        out[f"stage:{_stage_name(s)}"] = stage == s
    labs = sorted(set(lab.tolist()), key=int)
    for l in labs:
        out[f"label:{l}"] = lab == l
        for s in sorted(set(stage.tolist())):
            out[f"label:{l}|stage:{_stage_name(s)}"] = (lab == l) & (stage == s)
    return out, labs, stage


def analyze(R: dict, meta: dict, deadband=None, slope_min=None, win: int = WINDOW, pass_sign: float = PASS_SIGN,
            pass_slope=PASS_SLOPE) -> dict:
    db = dict(DEADBAND, **(deadband or {}))
    smin = dict(SLOPE_MIN, **(slope_min or {}))
    H, L = meta["H"], meta["L"]
    keys, pairs = meta["keys"], [tuple(p) for p in meta["pairs"]]
    kidx = {k: i for i, k in enumerate(keys)}
    P = len(meta["points"])
    realq = dict(speed=R["real_speed"], x=R["real_x"])
    modq = dict(speed=R["model_speed"], x=R["model_x"])
    # ---- (1) what-ifs: rows[p][pair][q]
    wi = {q: {f: np.full((P, len(pairs)), np.nan) for f in ("dr", "dm", "ratio", "rel_err")} for q in QUANT}
    wi_c = {q: np.zeros((P, len(pairs)), bool) for q in QUANT}
    wi_a = {q: np.zeros((P, len(pairs)), bool) for q in QUANT}
    for p in range(P):
        for j, (a, b) in enumerate(pairs):
            ia, ib = kidx[a], kidx[b]
            if min(R["n_valid"][p, ia], R["n_valid"][p, ib]) <= H:
                continue                                           # the real game ended before step H
            for q in QUANT:
                dr = float(realq[q][p, ia, H] - realq[q][p, ib, H])
                dm = float(modq[q][p, ia, H] - modq[q][p, ib, H])
                row = whatif_row(dr, dm, db[q])
                wi[q]["dr"][p, j], wi[q]["dm"][p, j] = dr, dm
                wi[q]["ratio"][p, j], wi[q]["rel_err"][p, j] = row["ratio"], row["rel_err"]
                wi_c[q][p, j], wi_a[q][p, j] = row["counted"], row["agree"]
    lp_m, lp_r = R["lpips_model"][:, :, H - 1], R["lpips_real"][:, :, H - 1]
    # ---- (2) curves per point/key/quantity
    shape = (P, len(keys))
    cv = {q: {f: np.full(shape, np.nan) for f in ("slope_r", "slope_m", "slope_m_own", "err", "err_own", "end_r", "end_m")} for q in QUANT}
    crash = np.full(shape, -1)
    dcur = {}                                                      # delta curves (P,K,L+1) for aggregation
    for q in QUANT:
        d_r = realq[q] - realq[q][:, :, :1]
        d_m = modq[q] - R["start_" + q][:, 0][:, None, None]
        d_o = modq[q] - R["start_" + q][:, 1][:, None, None]
        for p in range(P):
            for i in range(len(keys)):
                nv = int(R["n_valid"][p, i])
                if nv < L + 1:
                    d_r[p, i, nv:] = d_m[p, i, nv:] = d_o[p, i, nv:] = np.nan
        dcur[q] = (d_r, d_m, d_o)
    for p in range(P):
        for i in range(len(keys)):
            sp = R["real_speed"][p, i, :int(R["n_valid"][p, i])]
            crash[p, i] = crash_step(sp)
    for q in QUANT:
        d_r, d_m, d_o = dcur[q]
        for p in range(P):
            for i in range(len(keys)):
                c = int(crash[p, i])
                cv[q]["slope_r"][p, i] = early_slope(d_r[p, i], c, win)
                cv[q]["slope_m"][p, i] = early_slope(d_m[p, i], c, win)
                cv[q]["slope_m_own"][p, i] = early_slope(d_o[p, i], c, win)
                cv[q]["err"][p, i] = curve_error(d_m[p, i], d_r[p, i])
                cv[q]["err_own"][p, i] = curve_error(d_o[p, i], d_r[p, i])
                cv[q]["end_r"][p, i] = np.nanmean(d_r[p, i, -5:]) if np.isfinite(d_r[p, i, -5:]).any() else np.nan
                cv[q]["end_m"][p, i] = np.nanmean(d_m[p, i, -5:]) if np.isfinite(d_m[p, i, -5:]).any() else np.nan
    masks, labs, _ = _group_masks(meta, R)

    def whatif_agg(m):
        out = {}
        for q in QUANT + ("all",):
            qs = QUANT if q == "all" else (q,)
            c = np.concatenate([wi_c[x][m].ravel() for x in qs])
            a = np.concatenate([wi_a[x][m].ravel() for x in qs])
            ratio = np.concatenate([wi[x]["ratio"][m].ravel() for x in qs])
            rel = np.concatenate([wi[x]["rel_err"][m].ravel() for x in qs])
            out[q] = dict(n_counted=int(c.sum()), share_agree=float(a.sum() / c.sum()) if c.sum() else float("nan"),
                          median_ratio=_med(ratio[c]), median_rel_err=_med(rel[c]))
        out["lpips_ratio_median"] = _med((lp_m[m] / np.maximum(lp_r[m], 1e-6)).ravel())
        out["lpips_model_median"], out["lpips_real_median"] = _med(lp_m[m]), _med(lp_r[m])
        return out

    def curves_agg(m):
        out = {}
        for q in QUANT:
            for k in keys:
                i = kidx[k]
                sr = cv[q]["slope_r"][m, i]
                ok = np.abs(sr) > smin[q]
                with np.errstate(all="ignore"):
                    ratio = (cv[q]["slope_m"][m, i] / sr)[ok]
                    ratio_own = (cv[q]["slope_m_own"][m, i] / sr)[ok]
                sgn = np.sign(cv[q]["slope_m"][m, i])[ok] == np.sign(sr[ok])
                out[f"{KEY_NAMES[k]}/{q}"] = dict(
                    n=int(m.sum()), n_slope=int(ok.sum()), curve_err_median=_med(cv[q]["err"][m, i]),
                    curve_err_mean=float(np.nanmean(cv[q]["err"][m, i])) if np.isfinite(cv[q]["err"][m, i]).any() else float("nan"),
                    curve_err_own_median=_med(cv[q]["err_own"][m, i]), slope_ratio_median=_med(ratio),
                    slope_ratio_own_median=_med(ratio_own),
                    share_ratio_in_range=float(np.mean((ratio >= pass_slope[0]) & (ratio <= pass_slope[1]))) if len(ratio) else float("nan"),
                    share_sign_agree=float(sgn.mean()) if len(sgn) else float("nan"))
        return out

    groups = {g: dict(n_points=int(m.sum()), whatif=whatif_agg(m), curves=curves_agg(m)) for g, m in masks.items() if m.any()}
    # mean +- spread delta curves per (label, stage-or-all, key, q): real and model
    curves = {}
    for g, m in masks.items():
        if not m.any():
            continue
        for q in QUANT:
            d_r, d_m, d_o = dcur[q]
            for k in keys:
                i = kidx[k]
                curves[f"{g}/{KEY_NAMES[k]}/{q}"] = dict(
                    real_mean=np.nanmean(d_r[m, i], 0).tolist(), real_std=np.nanstd(d_r[m, i], 0).tolist(),
                    model_mean=np.nanmean(d_m[m, i], 0).tolist(), model_std=np.nanstd(d_m[m, i], 0).tolist(),
                    model_own_mean=np.nanmean(d_o[m, i], 0).tolist())
    # ---- provisional flags per label and overall
    def flags(g):
        w = groups[g]["whatif"]["all"]
        sl = [(k, v["slope_ratio_median"]) for k, v in groups[g]["curves"].items() if v["n_slope"] >= 5]
        slope_ok = all(pass_slope[0] <= r <= pass_slope[1] for _, r in sl) if sl else False
        return dict(whatif_sign_ok=bool(w["share_agree"] >= pass_sign), whatif_share=w["share_agree"],
                    slope_ok=bool(slope_ok), slope_bad=[(k, r) for k, r in sl if not (pass_slope[0] <= r <= pass_slope[1])],
                    control_pass_PROVISIONAL=bool(w["share_agree"] >= pass_sign and slope_ok),
                    control_pass=bool(w["share_agree"] >= pass_sign and slope_ok))    # same value; the name without PROVISIONAL is the final one
    flg = {g: flags(g) for g in groups if g == "all" or (g.startswith("label:") and "|" not in g)}
    return dict(meta={k: v for k, v in meta.items() if k != "points"}, n_points=P, deadband=db, slope_min=smin, window=win,
                crash_drop=CRASH_DROP, pass_thresholds=dict(sign=pass_sign, slope=list(pass_slope)), PROVISIONAL=True,
                crashes=dict((KEY_NAMES[k], float(np.mean(crash[:, kidx[k]] >= 0))) for k in keys),
                groups=groups, flags=flg, curves=curves, labels=labs)


def _f(x, n=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def to_markdown(res: dict) -> str:
    m = res["meta"]
    out = [f"# Control score, model `{m['model']}` (pass lines final: sign agreement >= 0.8, slope ratios >= 0.5; deadband and slope window are measured settings)", "",
           f"{res['n_points']} points, H={m['H']} (what-if step), L={m['L']} (curve length), seed {m['seed']}; "
           f"deadband speed {res['deadband']['speed']} / x {res['deadband']['x']} px; slope window {res['window']}; "
           f"timing {m['timing_s']['total']:.0f} s (context {m['timing_s']['context']:.0f}, branches {m['timing_s']['branches']:.0f}, "
           f"lpips {m['timing_s']['lpips']:.0f}).", "",
           "Stage = real stage at t_branch. Sign agreement = share of counted (pair, quantity) whose model delta has the real sign "
           "and is outside the deadband.", "", "## Pass flags (final lines)", "",
           "| group | what-if sign agree | >= 0.8 | slope ratios >= 0.5 | control pass |", "|---|---|---|---|---|"]
    for g, f in res["flags"].items():
        out.append(f"| {g} | {_f(f['whatif_share'])} | {f['whatif_sign_ok']} | {f['slope_ok']} | {f['control_pass_PROVISIONAL']} |")
    for lab in ["all"] + [f"label:{l}" for l in res["labels"]]:
        g = res["groups"].get(lab)
        if not g:
            continue
        out += ["", f"## {lab} ({g['n_points']} points)", "", "what-ifs (all pairs and quantities pooled; per quantity below)", "",
                "| quantity | n counted | sign agree | median dm/dr | median rel err |", "|---|---|---|---|---|"]
        for q in ("all", "speed", "x"):
            w = g["whatif"][q]
            out.append(f"| {q} | {w['n_counted']} | {_f(w['share_agree'])} | {_f(w['median_ratio'])} | {_f(w['median_rel_err'])} |")
        out.append(f"\nLPIPS(model X, model Y) / LPIPS(real X, real Y) at H: median ratio {_f(g['whatif']['lpips_ratio_median'])} "
                   f"(model {_f(g['whatif']['lpips_model_median'], 3)}, real {_f(g['whatif']['lpips_real_median'], 3)})")
        out += ["", "physics curves per held key", "", "| key/quantity | n slopes | curve err (median) | curve err own-ref | slope ratio (median) | >= 0.5 | sign agree |",
                "|---|---|---|---|---|---|---|"]
        for k, v in g["curves"].items():
            out.append(f"| {k} | {v['n_slope']} | {_f(v['curve_err_median'])} | {_f(v['curve_err_own_median'])} | "
                       f"{_f(v['slope_ratio_median'])} | {_f(v['share_ratio_in_range'])} | {_f(v['share_sign_agree'])} |")
    out += ["", "## per time label x stage (what-if sign agreement, n counted)", "", "| group | sign agree | n |", "|---|---|---|"]
    for gname, g in res["groups"].items():
        if "|" in gname:
            out.append(f"| {gname} | {_f(g['whatif']['all']['share_agree'])} | {g['whatif']['all']['n_counted']} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fake name (src/eval/fakes.py) or a checkpoint path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--points-limit", type=int, default=None, help="first N points (start-major: all 4 labels of the first starts)")
    ap.add_argument("--start-stride", type=int, default=1, help="use every k-th start")
    ap.add_argument("--H", type=int, default=H_DEFAULT)
    ap.add_argument("--L", type=int, default=L_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-denoise", type=int, default=1)
    ap.add_argument("--no-lpips", action="store_true")
    a = ap.parse_args(argv)
    if os.path.exists(a.model):
        from src.eval.harness import resolve_model
        model = resolve_model(a.model)
    else:
        model = a.model
    res = run_control(model, a.out, starts_json=a.starts, points_limit=a.points_limit, start_stride=a.start_stride, H=a.H, L=a.L,
                      seed=a.seed, n_denoise=a.n_denoise, lpips=not a.no_lpips)
    print(json.dumps(dict(timing_s=res["meta"]["timing_s"], flags=res["flags"].get("all")), indent=1, default=float))


if __name__ == "__main__":
    main()
