"""Summaries of harness records (src/eval/harness.py). Headline N = 15 (M3-5, user decision); N = 1, 8, 30 form the sensitivity table.
summarize(out_dir, name, Ns=(1,8,15,30), headline=15) -> dict, also writes <out_dir>/<name>/report.md and report.json
compare(model_dirs) -> dict across models (paths '<out_dir>/<name>' or (out_dir, name) tuples), writes compare.md/json next to the first.
time-to-break uses bad = verdict in (wrong, unknown); -1 = censored (survived all frames), counted as the run length in medians.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from src.eval.harness import time_to_break

NS = (1, 8, 15, 30)
HEADLINE = 15          # the N of the main verdict; the other Ns go in the sensitivity table
SEC = 15
STAGES = ("day", "snow", "dusk", "night", "fog")
PIXEL_RULES = ("sprite", "edges", "palette", "hud")      # hud is report-only (cascade.CascadeCfg.hud_in_verdict=False)
CURVE_SECONDS = (0, 15, 30, 60)       # 60 s = the last full second of the rollout (second 59 for 900 frames)


def _load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def per_second(x: np.ndarray, sec: int = SEC):
    """(n_sec, 3) median, q25, q75 of x over each `sec`-frame window (full windows only)."""
    m = len(x) // sec
    w = np.asarray(x[:m * sec], np.float64).reshape(m, sec)
    return np.stack([np.median(w, 1), np.percentile(w, 25, 1), np.percentile(w, 75, 1)], 1)


def start_stats(rec: dict, Ns=NS) -> dict:
    v = rec["verdict"]
    n = len(v)
    bad = v != 0
    lv = rec["level"]
    d = dict(id=str(rec["start_id"]), stage=int(rec["stage0"]), n=n, seed=int(rec["seed"]),
             ttb={str(N): time_to_break(bad, N) for N in Ns},
             wrong=float(np.mean(v == 1)), unknown=float(np.mean(v == 2)), ok=float(np.mean(v == 0)))
    fire = {f"pixel_{r}": float(np.mean(rec[f"{r}_applicable"] & ~rec[f"{r}_agree"])) for r in PIXEL_RULES}
    fire["reader_wrong"] = float(np.mean(rec["wrong_reader"]))
    fire["any_pixel"] = float(np.mean(rec["wrong_pixel"]))
    fire["distance_wrong"] = float(np.mean((lv == 2) & (v == 1)))
    fire["familiar"] = float(np.mean(rec["familiar"]))
    d["fire"] = fire
    ps, lp = per_second(rec["psnr"]), per_second(rec["lpips"])
    d["lpips_per_second"], d["psnr_per_second"] = lp.tolist(), ps.tolist()
    return d


def _med_censored(vals, n):
    return float(np.median([n if x < 0 else x for x in vals])) if len(vals) else float("nan")


def summarize(out_dir: str, name: str, Ns=NS, write: bool = True, headline: int = HEADLINE) -> dict:
    files = sorted(glob.glob(os.path.join(out_dir, name, "records", "*.npz")))
    if not files:
        raise FileNotFoundError(f"no records in {os.path.join(out_dir, name, 'records')}")
    recs = [_load(f) for f in files if not f.endswith(".tmp.npz")]
    if headline not in Ns:
        Ns = tuple(sorted(set(Ns) | {headline}))
    stats = [start_stats(r, Ns) for r in recs]
    n = stats[0]["n"]
    S = dict(model=name, n_starts=len(stats), n_frames=n, Ns=list(Ns), headline_N=int(headline), starts=stats)
    S["headline"] = None
    tt = {}
    for N in Ns:
        vals = [s["ttb"][str(N)] for s in stats]
        row = dict(median_censored=_med_censored(vals, n), survive_share=float(np.mean([v < 0 for v in vals])),
                   per_stage={})
        for g in range(5):
            vg = [s["ttb"][str(N)] for s in stats if s["stage"] == g]
            row["per_stage"][STAGES[g]] = dict(n=len(vg), median_censored=_med_censored(vg, n),
                                              survive_share=float(np.mean([v < 0 for v in vg])) if vg else float("nan"))
        tt[str(N)] = row
    S["time_to_break"] = tt
    S["headline"] = dict(N=int(headline), **{k: tt[str(headline)][k] for k in ("median_censored", "survive_share", "per_stage")})
    grid = np.arange(0, n + 1, SEC)
    surv = {}
    for N in Ns:
        vals = np.array([s["ttb"][str(N)] for s in stats])
        surv[str(N)] = [float(np.mean((vals < 0) | (vals > t))) for t in grid]
    S["survival"] = dict(t=grid.tolist(), curves=surv, note="share of starts with no run of N bad frames beginning at or before t")
    S["unknown_share"] = float(np.mean([s["unknown"] for s in stats]))
    S["wrong_share"] = float(np.mean([s["wrong"] for s in stats]))
    S["fire"] = {k: float(np.mean([s["fire"][k] for s in stats])) for k in stats[0]["fire"]}
    curve = {}
    for sec in CURVE_SECONDS:
        j = None
        res = {}
        for key in ("lpips", "psnr"):
            arr = np.array([s[f"{key}_per_second"] for s in stats])      # (starts, n_sec, 3)
            jj = min(sec, arr.shape[1] - 1) if sec < n // SEC else arr.shape[1] - 1
            j = jj
            res[key] = dict(median=float(np.median(arr[:, jj, 0])), iqr_lo=float(np.median(arr[:, jj, 1])),
                            iqr_hi=float(np.median(arr[:, jj, 2])))
        curve[str(sec)] = dict(window_second=int(j), **res)
    S["picture_curve"] = curve
    if write:
        base = os.path.join(out_dir, name)
        with open(os.path.join(base, "report.json"), "w") as f:
            json.dump(S, f, indent=1)
        with open(os.path.join(base, "report.md"), "w") as f:
            f.write(to_markdown(S))
    return S


def to_markdown(S: dict) -> str:
    H = S["headline_N"]
    hd = S["headline"]
    L = [f"# Harness report: {S['model']}", "",
         f"{S['n_starts']} starts x {S['n_frames']} frames. Pixel tolerances final (M3-5a); picture-distance cutoffs provisional. "
         f"Time to break = first frame of the first run of N consecutive wrong-or-unknown frames; censored (survived) = no such run. "
         f"HEADLINE N = {H} (1 s); other N in the sensitivity table. The HUD pixel rule is report-only.", "",
         f"## Time to break (headline, N = {H})", "", "| median (censored at run length) | survive share | " + " | ".join(STAGES) + " |",
         "|---|---|" + "---|" * len(STAGES)]
    cells = " | ".join(f"{hd['per_stage'][g]['median_censored']:.0f} / {hd['per_stage'][g]['survive_share']:.2f}" for g in STAGES)
    L.append(f"| {hd['median_censored']:.0f} | {hd['survive_share']:.2f} | {cells} |")
    L += ["", "Per-stage cells: median / survive share.", "", "## Sensitivity to N", "",
          "| N | median (censored) | survive share | " + " | ".join(STAGES) + " |", "|---|---|---|" + "---|" * len(STAGES)]
    for N in S["Ns"]:
        r = S["time_to_break"][str(N)]
        cells = " | ".join(f"{r['per_stage'][g]['median_censored']:.0f} / {r['per_stage'][g]['survive_share']:.2f}" for g in STAGES)
        L.append(f"| {N}{' (headline)' if N == H else ''} | {r['median_censored']:.0f} | {r['survive_share']:.2f} | {cells} |")
    L += ["", "## Picture quality by second (median over starts of the per-second median)", "",
          "| second | LPIPS median [IQR] | PSNR median [IQR] |", "|---|---|---|"]
    for sec, c in S["picture_curve"].items():
        L.append(f"| {sec} (window {c['window_second']}) | {c['lpips']['median']:.3f} [{c['lpips']['iqr_lo']:.3f}, {c['lpips']['iqr_hi']:.3f}] "
                 f"| {c['psnr']['median']:.1f} [{c['psnr']['iqr_lo']:.1f}, {c['psnr']['iqr_hi']:.1f}] |")
    L += ["", f"## Verdict shares: wrong {S['wrong_share']:.3f}, unknown {S['unknown_share']:.3f}", "", "## Check firing rates (share of frames)", "",
          "| check | share |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in S["fire"].items()]
    Ns = S["Ns"]
    L += ["", "## Per start", "", "| id | stage | " + " | ".join(f"ttb N={N}" for N in Ns) + " | wrong | unknown |",
          "|---|---|" + "---|" * (len(Ns) + 2)]
    for s in S["starts"]:
        L.append(f"| {s['id']} | {STAGES[s['stage']]} | " + " | ".join(str(s["ttb"][str(N)]) for N in Ns)
                 + f" | {s['wrong']:.2f} | {s['unknown']:.2f} |")
    return "\n".join(L) + "\n"


def compare(model_dirs, Ns=NS, write: bool = True, headline: int = HEADLINE) -> dict:
    items = []
    for m in model_dirs:
        o, n = m if isinstance(m, (tuple, list)) else (os.path.dirname(os.path.abspath(m)), os.path.basename(os.path.abspath(m)))
        items.append((o, n, summarize(o, n, Ns, write, headline)))
    Ns = items[0][2]["Ns"]
    C = dict(models=[n for _, n, _ in items], Ns=list(Ns), headline_N=int(headline), rows={})
    for _, n, S in items:
        C["rows"][n] = dict(ttb_median={str(N): S["time_to_break"][str(N)]["median_censored"] for N in Ns},
                            survive_share={str(N): S["time_to_break"][str(N)]["survive_share"] for N in Ns},
                            lpips_s0=S["picture_curve"]["0"]["lpips"]["median"], lpips_s60=S["picture_curve"]["60"]["lpips"]["median"],
                            psnr_s60=S["picture_curve"]["60"]["psnr"]["median"],
                            unknown=S["unknown_share"], wrong=S["wrong_share"])
    H = str(headline)
    L = [f"# Harness comparison (headline N = {headline}; the HUD pixel rule is report-only)", "",
         f"| model | ttb N={headline} median | survive share N={headline} | LPIPS 0 s | LPIPS 60 s | PSNR 60 s | wrong | unknown |", "|---|" + "---|" * 7]
    for n, r in C["rows"].items():
        L.append(f"| {n} | {r['ttb_median'][H]:.0f} | {r['survive_share'][H]:.2f} "
                 f"| {r['lpips_s0']:.3f} | {r['lpips_s60']:.3f} | {r['psnr_s60']:.1f} | {r['wrong']:.3f} | {r['unknown']:.3f} |")
    L += ["", "## Sensitivity to N (median / survive share)", "", "| model | " + " | ".join(f"N={N}" for N in Ns) + " |", "|---|" + "---|" * len(Ns)]
    for n, r in C["rows"].items():
        L.append(f"| {n} | " + " | ".join(f"{r['ttb_median'][str(N)]:.0f} / {r['survive_share'][str(N)]:.2f}" for N in Ns) + " |")
    C["markdown"] = "\n".join(L) + "\n"
    if write:
        o0 = items[0][0]
        with open(os.path.join(o0, "compare.json"), "w") as f:
            json.dump({k: v for k, v in C.items() if k != "markdown"}, f, indent=1)
        with open(os.path.join(o0, "compare.md"), "w") as f:
            f.write(C["markdown"])
    return C
