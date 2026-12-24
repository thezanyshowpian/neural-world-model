"""M3 control checklist item (7): unusual key patterns (ticket p4-m3-3e; design proposals/2026-12-23-m3-harness.md D3). PROVISIONAL.

Patterns (deterministic key arrays, `pattern_keys(name, start_id)`):
  alt_lr        LEFT, RIGHT, LEFT, ... every step, 40 steps
  alt_fire_down FIRE, DOWN, FIRE, ... every step, 40 steps
  hold_down     DOWN x 60        hold_noop  NOOP x 60        hold_fire  FIRE x 60
  mash          60 random keys over the 9 actions, seeded with sha1(f"{MASH_SEED_KEY}:{start id}") (same keys for every model)
  cycle         0,1,...,8 repeated, 63 steps (all 9 keys 7 times)
Points: the 30 starts at label 0 (step 0) and every 3rd start at labels 15 and 30 (steps 225, 450), 50 points, 350 branches
(`select_points`). For each point and pattern: the real branch under the same keys (RealBranch.run(labels=True): truth frames, RAM
speed / player_x, stage, car grid), the model branch (scenarios.run_branch, context = scenarios.model_context), scored with
harness.score_frames (cascade option 1 = the default combine, reader readings, pixel rules, picture distance) with the real branch as truth
(truth index 0 = the start frame, t0 = 0, so gen[i] is compared with real[i+1] and the two-frame reader gets (start frame, gen[:-1]) as prev).
Frames past the real game's n_valid are dropped. Per branch: wrong share, unknown share, time to break at N = 1, 8, 15, 30 consecutive
non-ok frames (-1 = censored: no break in the pattern), reader |speed| and |x| error against RAM, LPIPS, PSNR. Summary per pattern and stage
(stage = real stage at t_branch) and overall. Raw per-frame columns of every branch are in records/<point>__<pattern>.npz.
Entry `run_patterns(model, out_dir, ...)`, CLI: python -m src.eval.control_patterns --model <fake> --out <dir> [--points-limit k].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3
from src.eval import scenarios as S
from src.eval.harness import time_to_break

MASH_SEED_KEY = "m3-patterns-v1"
PATTERNS = ("alt_lr", "alt_fire_down", "hold_down", "hold_noop", "hold_fire", "mash", "cycle")
LENGTHS = dict(alt_lr=40, alt_fire_down=40, hold_down=60, hold_noop=60, hold_fire=60, mash=60, cycle=63)
NS = (1, 8, 15, 30)
PASS_N, PASS_BREAK_SHARE = 8, 0.10     # PROVISIONAL: a pattern passes if at most 10 % of its branches have N=8 consecutive non-ok frames
STAGE_NAMES = ("day", "snow", "dusk", "night", "fog")
COLS = ("verdict", "lpips", "psnr", "speed_err", "x_err", "wrong", "unknown")


def pattern_keys(name: str, start_id: str = "") -> np.ndarray:
    """The key array (int64) of a pattern. Deterministic in (name, start_id); mash uses sha1, never Python hash()."""
    n = LENGTHS[name]
    if name == "alt_lr":
        k = np.where(np.arange(n) % 2 == 0, S.LEFT, S.RIGHT)
    elif name == "alt_fire_down":
        k = np.where(np.arange(n) % 2 == 0, S.FIRE, S.DOWN)
    elif name == "hold_down":
        k = S.hold(S.DOWN, n)
    elif name == "hold_noop":
        k = S.hold(S.NOOP, n)
    elif name == "hold_fire":
        k = S.hold(S.FIRE, n)
    elif name == "mash":
        seed = int(hashlib.sha1(f"{MASH_SEED_KEY}:{start_id}".encode()).hexdigest()[:8], 16)
        k = np.random.default_rng(seed).integers(0, 9, n)
    elif name == "cycle":
        k = np.arange(n) % 9
    else:
        raise KeyError(f"unknown pattern {name!r}; have {PATTERNS}")
    return np.asarray(k, np.int64)


def select_points(starts_json: str = STARTS_M3, every: int = 3, steps_extra=(225, 450)) -> list:
    """30 starts at step 0 + every `every`-th start (0, 3, 6, ...) at the steps in steps_extra."""
    pts = S.points_from_starts(starts_json, (0,) + tuple(steps_extra))
    starts = json.load(open(starts_json))["starts"]
    keep = {s["id"] for s in starts[::every]}
    return [p for p in pts if p["step_nominal"] == 0 or p["start_id"] in keep]


def _truth_of(real: dict, n_keys: int) -> dict:
    return dict(frames=real["frames"], speed=real["speed"], player_x=real["player_x"], stage=real["stage"], car_grid=real["car_grid"])


def score_branch(gen, real, ensemble, calib, cfg=None) -> dict:
    """harness.score_frames of `gen` against the real branch (index 0 = start frame); frames past n_valid are dropped.
    Returns the raw columns plus verdict-derived wrong / unknown / speed_err / x_err."""
    from src.eval import harness
    n = min(len(gen), int(real["n_valid"]) - 1)
    sc = harness.score_frames(gen[:n], _truth_of(real, len(gen)), 0, ensemble, calib, cfg)
    v = np.asarray(sc["verdict"])
    sc["wrong"], sc["unknown"] = (v == 1).astype(np.int8), (v == 2).astype(np.int8)
    sc["speed_err"] = np.abs(np.asarray(sc["rd_speed_mean"], np.float64) - np.asarray(sc["true_speed"], np.float64))
    tx = np.asarray(sc["true_player_x"], np.float64)
    sc["x_err"] = np.where(np.isfinite(tx), np.abs(np.asarray(sc["rd_x_mean"], np.float64) - tx), np.nan)
    return sc


def branch_summary(sc: dict, ns=NS) -> dict:
    v = np.asarray(sc["verdict"])
    out = dict(n=int(len(v)), wrong=float(np.mean(v == 1)) if len(v) else float("nan"),
               unknown=float(np.mean(v == 2)) if len(v) else float("nan"),
               speed_err=float(np.nanmean(sc["speed_err"])) if len(v) else float("nan"),
               x_err=float(np.nanmean(sc["x_err"])) if np.isfinite(sc["x_err"]).any() else float("nan"),
               lpips=float(np.mean(sc["lpips"])) if len(v) else float("nan"), psnr=float(np.mean(sc["psnr"])) if len(v) else float("nan"))
    for N in ns:
        out[f"ttb{N}"] = time_to_break(v != 0, N)
    return out


def aggregate(rows: list, ns=NS) -> dict:
    """rows = [dict(pattern, stage, **branch_summary)]. Per pattern x stage and per pattern: means of the shares / errors, share of
    branches that break (ttb >= 0) and the median time to break over the branches that break, per N."""
    def agg(rs):
        d = dict(n_branches=len(rs))
        for k in ("wrong", "unknown", "speed_err", "x_err", "lpips", "psnr"):
            v = np.array([r[k] for r in rs], np.float64)
            d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        for N in ns:
            t = np.array([r[f"ttb{N}"] for r in rs])
            d[f"break_share_N{N}"] = float(np.mean(t >= 0)) if len(t) else float("nan")
            d[f"ttb_median_N{N}"] = float(np.median(t[t >= 0])) if (t >= 0).any() else -1.0
        return d
    out = {}
    for p in sorted({r["pattern"] for r in rows}, key=PATTERNS.index):
        rp = [r for r in rows if r["pattern"] == p]
        out[p] = dict(all=agg(rp), **{STAGE_NAMES[s]: agg([r for r in rp if r["stage"] == s]) for s in sorted({r["stage"] for r in rp})})
    out["ALL"] = dict(all=agg(rows))
    return out


def pattern_flags(summary: dict, n: int = PASS_N, max_share: float = PASS_BREAK_SHARE) -> dict:
    """Provisional per-pattern flag from the aggregate: break share at N <= max_share. patterns_ok = every pattern passes."""
    f = {p: bool(d["all"][f"break_share_N{n}"] <= max_share) for p, d in summary.items() if p != "ALL"}
    return dict(per_pattern=f, N=n, max_break_share=max_share, patterns_ok_PROVISIONAL=bool(f and all(f.values())))


def run_patterns(model, out_dir: str, points=None, patterns=PATTERNS, starts_json: str = STARTS_M3,
                 points_limit: int | None = None, seed: int = 0, n_denoise: int = 1, cfg=None, ensemble=None, calib=None,
                 save_records: bool = True, verbose: bool = True) -> dict:
    """Run item (7). Writes patterns.json, patterns.md, records/*.npz (raw per-frame columns). Returns the summary dict."""
    from src.eval import harness
    own = isinstance(model, str)
    name = model if own else getattr(model, "name", type(model).__name__)
    if own:
        from src.eval import fakes
        model = fakes.make(model)
    if points is None:
        points = select_points(starts_json)
    if points_limit:
        points = points[:int(points_limit)]
    if ensemble is None or calib is None:
        e2, c2 = harness.load_reader()
        ensemble, calib = ensemble or e2, calib or c2
    rec_dir = os.path.join(out_dir, "records")
    os.makedirs(rec_dir, exist_ok=True)
    rows, t_all, t_real, t_model, t_score = [], time.time(), 0.0, 0.0, 0.0
    cur = None
    try:
        for pi, p in enumerate(points):
            if cur != p["start_id"]:
                cur = p["start_id"]
                S.prime_context(model, p["start"], [q["step"] for q in points if q["start_id"] == cur], n_denoise, seed)
            past = S.model_context(model, p["start"], p["step"], None, n_denoise, seed)
            for pat in patterns:
                keys = pattern_keys(pat, p["start_id"])
                t = time.time()
                real = S.real_run(p["path"], p["t_branch"], keys, labels=True)
                t_real += time.time() - t
                t = time.time()
                br = S.run_branch(model, p, keys, past, n_denoise, True, seed, readings_fn=lambda f: dict(
                    speed=np.zeros(len(f)), x=np.zeros(len(f))))      # readings come from score_frames, skip the reader here
                t_model += time.time() - t
                t = time.time()
                sc = score_branch(br["gen"], real, ensemble, calib, cfg)
                t_score += time.time() - t
                stage = int(real["stage"][0])
                row = dict(point=f"{p['start_id']}@{p['label_s']}", start_id=p["start_id"], label=p["label_s"], pattern=pat, stage=stage,
                           t_branch=p["t_branch"], **branch_summary(sc))
                rows.append(row)
                if save_records:
                    np.savez_compressed(os.path.join(rec_dir, f"{p['start_id']}@{p['label_s']}__{pat}.npz"), keys=keys,
                                        **{c: np.asarray(sc[c]) for c in COLS if c in sc}, n_valid=np.int32(real["n_valid"]))
            if verbose and (pi % 5 == 0 or pi == len(points) - 1):
                print(f"[{pi + 1}/{len(points)}] real {t_real:.0f}s model {t_model:.0f}s score {t_score:.0f}s", flush=True)
    finally:
        S.close_all()
        if own:
            model.close()
    res = dict(model=name, PROVISIONAL=True, n_points=len(points), patterns=list(patterns), lengths={p: LENGTHS[p] for p in patterns},
               ns=list(NS), seed=seed, timing_s=dict(total=time.time() - t_all, real=t_real, model=t_model, score=t_score),
               summary=aggregate(rows), rows=rows)
    res["flags"] = pattern_flags(res["summary"])
    with open(os.path.join(out_dir, "patterns.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out_dir, "patterns.md"), "w") as f:
        f.write(to_markdown(res))
    return res


def _f(x, n=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def to_markdown(res: dict) -> str:
    out = [f"# Unusual key patterns (7), model `{res['model']}` (PROVISIONAL)", "",
           f"{res['n_points']} points; timing {res['timing_s']}. Break = N consecutive non-ok frames (wrong or unknown) of the cascade "
           "(option 1) against the real branch under the same keys; break share = branches with a break inside the pattern; "
           "ttb = median first index of the break among those.", "",
           f"Provisional flag: break share at N={res['flags']['N']} <= {res['flags']['max_break_share']} per pattern: {res['flags']['per_pattern']}; "
           f"patterns_ok = {res['flags']['patterns_ok_PROVISIONAL']}.", "",
           "| pattern | branches | wrong | unknown | speed err | x err (px) | LPIPS | break N=1 | N=8 | N=15 | N=30 | ttb N=8 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, d in res["summary"].items():
        a = d["all"]
        out.append(f"| {p} | {a['n_branches']} | {_f(a['wrong'])} | {_f(a['unknown'])} | {_f(a['speed_err'], 1)} | {_f(a['x_err'], 1)} | "
                   f"{_f(a['lpips'], 3)} | " + " | ".join(_f(a[f'break_share_N{N}']) for N in NS) + f" | {_f(a['ttb_median_N8'], 0)} |")
    out += ["", "per stage (wrong share / break share N=8)", "", "| pattern | " + " | ".join(STAGE_NAMES) + " |", "|---|" + "---|" * 5]
    for p, d in res["summary"].items():
        if p == "ALL":
            continue
        out.append(f"| {p} | " + " | ".join((f"{_f(d[s]['wrong'])} / {_f(d[s]['break_share_N8'])}" if s in d else "-") for s in STAGE_NAMES) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--points-limit", type=int, default=None)
    ap.add_argument("--patterns", default=",".join(PATTERNS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    model = a.model
    if os.path.exists(model):
        from src.eval.harness import resolve_model
        model = resolve_model(model)
    r = run_patterns(model, a.out, starts_json=a.starts, points_limit=a.points_limit, patterns=tuple(a.patterns.split(",")), seed=a.seed)
    print(json.dumps(dict(timing_s=r["timing_s"], all=r["summary"]["ALL"]["all"]), indent=1, default=float))


if __name__ == "__main__":
    main()
