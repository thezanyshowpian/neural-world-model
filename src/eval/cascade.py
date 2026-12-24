"""M3 stage-2 cascade (design: internal notes D1). Pixel tolerances final (M3-5a), distance cutoffs PROVISIONAL.

M3-5a: the hud rule is REPORT-ONLY by default (CascadeCfg.hud_in_verdict=False): hud_value / hud_applicable / hud_agree / hud_flag are
recorded, but hud is neither part of wrong_pixel nor required for the "all rules agree -> ok" branch (the three other rules are).

Default combine="reader_or_pixel" (option 1, PROVISIONAL): reader and pixel rules both run on every frame; WRONG if
(familiar and reader says wrong) or any applicable pixel rule disagrees; OK if no wrong signal and (familiar and reader ok,
or all required pixel rules agree: sprite, edges, palette; hud only if hud_in_verdict); else picture distance as before (wrong beyond lpips_hi/psnr_lo, ok within lpips_lo/psnr_hi);
else unknown. combine="reader_first" is the old ordered cascade: familiar reader verdict, else pixel rules, else distance.
Columns wrong_reader / wrong_pixel keep both signals per frame. Every raw column is returned so stage 5 can re-set thresholds offline.
verdict: 0 ok, 1 wrong, 2 unknown.  level: 0 reader, 1 pixel, 2 distance, 3 none.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

OK, WRONG, UNKNOWN = 0, 1, 2
L_READER, L_PIXEL, L_DIST, L_NONE = 0, 1, 2, 3
RULES = ("sprite", "edges", "palette", "hud")
COMBINES = ("reader_or_pixel", "reader_first")
READER_WRONG_RULES = ("any", "stage_or_two_quantities", "two_quantities", "stage_only", "stage_or_cells")


@dataclass
class CascadeCfg:
    combine: str = "reader_or_pixel"   # option 1 (PROVISIONAL); "reader_first" = the old ordered cascade
    reader_wrong_rule: str = "stage_or_two_quantities"
    cells_tol: int = 1           # grid cells allowed to disagree before the grid quantity counts as failed
    hud_in_verdict: bool = False  # M3-5: the hud rule is report-only (recorded, hud_flag column); True = old behaviour (4 rules)
    lpips_hi: float = 0.20       # PROVISIONAL
    psnr_lo: float = 18.0
    lpips_lo: float = 0.05
    psnr_hi: float = 28.0


def _cfg(cfg):
    if cfg is None:
        return CascadeCfg()
    return CascadeCfg(**cfg) if isinstance(cfg, dict) else cfg


def reader_agreement(reader: dict, true: dict, cells_tol: int = 0) -> dict:
    """Per-quantity agreement of the reading on GENERATED frames with the TRUE state (per-frame arrays)."""
    sp = np.asarray(true["speed"], np.float64)
    x = np.asarray(true["player_x"], np.float64)
    ts = np.asarray(true["stage"]).astype(int)
    g = np.asarray(true["grid"] if "grid" in true else true["car_grid"]).astype(bool)
    speed_ok = (sp >= reader["speed_lo"]) & (sp <= reader["speed_hi"])
    x_ok = ~np.isfinite(x) | ((x >= reader["x_lo"]) & (x <= reader["x_hi"]))   # no true x (no player): not scored
    stage_ok = np.asarray(reader["stage_pred"]).astype(int) == ts
    gs = np.asarray(reader["grid_state"])
    cell_ok = (gs == 2) | (gs == g.astype(int))              # true label inside the cell's prediction set
    n_dis = (~cell_ok).sum(1).astype(np.int32)
    return dict(speed_ok=speed_ok, x_ok=x_ok, stage_ok=stage_ok, n_cells_disagree=n_dis, grid_ok=n_dis <= cells_tol)


def reader_wrong(ag: dict, rule: str = "any") -> np.ndarray:
    """Bool (N,): the reader says the frame is wrong. Rules (PROVISIONAL):
    any: any of speed, x, stage, grid fails.  stage_or_two_quantities: stage fails, or >=2 of speed/x/grid fail.
    two_quantities: >=2 of speed/x/stage/grid fail.  stage_only.  stage_or_cells: stage fails or grid fails."""
    bad = {k: ~ag[k] for k in ("speed_ok", "x_ok", "stage_ok", "grid_ok")}
    nq = bad["speed_ok"].astype(int) + bad["x_ok"] + bad["stage_ok"] + bad["grid_ok"]
    if rule == "any":
        return nq >= 1
    if rule == "stage_or_two_quantities":
        return bad["stage_ok"] | (nq - bad["stage_ok"] >= 2)
    if rule == "two_quantities":
        return nq >= 2
    if rule == "stage_only":
        return bad["stage_ok"]
    if rule == "stage_or_cells":
        return bad["stage_ok"] | bad["grid_ok"]
    raise ValueError(f"unknown reader_wrong_rule {rule!r}; options {READER_WRONG_RULES}")


def cascade(reader: dict, true: dict, pixel: dict, dist: dict, cfg=None) -> dict:
    c = _cfg(cfg)
    n = len(np.asarray(reader["stage_pred"]))
    if c.combine not in COMBINES:
        raise ValueError(f"unknown combine {c.combine!r}; options {COMBINES}")
    ag = reader_agreement(reader, true, c.cells_tol)
    rw = reader_wrong(ag, c.reader_wrong_rule)
    familiar = ~np.asarray(reader["unfam_flag"], bool) if "unfam_flag" in reader else np.ones(n, bool)

    verdict = np.full(n, UNKNOWN, np.int8)
    level = np.full(n, L_NONE, np.int8)
    todo = np.ones(n, bool)

    def take(mask, v, lv):
        m = mask & todo
        verdict[m], level[m] = v, lv
        todo[m] = False

    app, agree, val = {}, {}, {}
    for r in RULES:
        a = pixel.get(f"{r}_applicable")
        app[r] = np.zeros(n, bool) if a is None else np.asarray(a, bool)
        g = pixel.get(f"{r}_agree")
        agree[r] = np.ones(n, bool) if g is None else np.asarray(g, bool)
        v = pixel.get(f"{r}_value")
        val[r] = np.full(n, np.nan, np.float32) if v is None else np.asarray(v)
    any_bad = np.zeros(n, bool)
    all_ok = np.ones(n, bool)
    for r in RULES:
        if r == "hud" and not c.hud_in_verdict:
            continue                      # report-only: neither wrong nor required for the all-agree -> ok branch
        any_bad |= app[r] & ~agree[r]
        all_ok &= app[r] & agree[r]
    wrong_reader = familiar & rw
    wrong_pixel = any_bad
    reader_ok = familiar & ~rw

    if c.combine == "reader_first":
        take(wrong_reader, WRONG, L_READER)
        take(reader_ok, OK, L_READER)
        take(any_bad, WRONG, L_PIXEL)
        take(all_ok, OK, L_PIXEL)
    else:
        # option 1: both signals computed on every frame; wrong if either says wrong; ok if no wrong signal and
        # the reader decided ok or all four pixel rules agree
        take(wrong_reader, WRONG, L_READER)
        take(wrong_pixel, WRONG, L_PIXEL)
        take(reader_ok, OK, L_READER)
        take(all_ok, OK, L_PIXEL)

    ps, lp = np.asarray(dist["psnr"], np.float32), np.asarray(dist["lpips"], np.float32)
    take((lp >= c.lpips_hi) | (ps <= c.psnr_lo), WRONG, L_DIST)
    take((lp <= c.lpips_lo) & (ps >= c.psnr_hi), OK, L_DIST)

    out = dict(verdict=verdict, level=level, familiar=familiar, reader_wrong=rw, hud_flag=app["hud"] & ~agree["hud"],
               wrong_reader=wrong_reader, wrong_pixel=wrong_pixel,
               unfam=np.asarray(reader.get("unfam", np.full(n, np.nan)), np.float32), psnr=ps, lpips=lp)
    out.update({k: np.asarray(v) for k, v in ag.items()})
    for r in RULES:
        out[f"{r}_value"], out[f"{r}_applicable"], out[f"{r}_agree"] = val[r], app[r], agree[r]
    for k in ("stage_pred", "speed_mean", "speed_lo", "speed_hi", "x_mean", "x_lo", "x_hi"):
        if k in reader:
            out[f"reader_{k}"] = np.asarray(reader[k])
    return out


def summary(out: dict) -> dict:
    v, lv = np.asarray(out["verdict"]), np.asarray(out["level"])
    n = max(len(v), 1)
    s = dict(n=int(len(v)), ok=float((v == OK).sum() / n), wrong=float((v == WRONG).sum() / n),
             unknown=float((v == UNKNOWN).sum() / n))
    for name, code in (("reader", L_READER), ("pixel", L_PIXEL), ("distance", L_DIST), ("none", L_NONE)):
        s[f"decided_{name}"] = float((lv == code).sum() / n)
    s["familiar"] = float(np.asarray(out["familiar"]).mean()) if len(v) else 0.0
    return s


def records(out: dict) -> list:
    keys = list(out)
    n = len(out["verdict"])
    rec = []
    for i in range(n):
        d = {}
        for k in keys:
            x = out[k][i]
            d[k] = x.item() if hasattr(x, "item") else x
        rec.append(d)
    return rec


def run_cascade(gen, true_frames, true_labels, ensemble=None, calib=None, tol=None, device=None, cfg=None, prev=None):
    """Convenience: reader on `gen` + pixel rules + distance + cascade. Returns the cascade dict."""
    from src.eval import picture_distance as pdist
    from src.eval import pixel_rules                                       # owned by ticket 2a; imported lazily
    from src.eval import reader_calib as rc
    if ensemble is None or calib is None:
        from src.eval import state_reader as sr
        root = rc.runs_root()
        import os
        ensemble = ensemble or sr.ReaderEnsemble(os.path.join(root, "m3", "reader", "ckpt"), device or "auto")
        calib = calib or rc.Calib.load(os.path.join(root, "m3", "reader", "calib_v2"))
    gen = np.asarray(gen)
    if getattr(ensemble, "two_frame", False):
        raw = ensemble.raw_predict(gen, gen if prev is None else np.asarray(prev))
    else:
        raw = ensemble.raw_predict(gen)
    reader = calib.apply(raw)
    pixel = pixel_rules.check(gen, true_frames) if tol is None else pixel_rules.check(gen, true_frames, tol)
    dist = pdist.distance(gen, np.asarray(true_frames))
    return cascade(reader, true_labels, pixel, dist, cfg)
