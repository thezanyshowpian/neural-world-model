"""Shuffled keys vs true keys (M3 harness D3 item 4; ticket p4-m3-3d). No thresholds; headline = obeys_index on speed_err (headline_obeys), wrong-share secondary.

For each start: K = the true recorded keys over 900 steps; S = a seeded permutation of K's positions (shuffle_keys). The REAL game
under S is played with RealBranch(path, t0).run(S, labels=True) (truth_S); truth_K is the stored truth. The model runs twice
(keys K and keys S, harness.rollout(keys=)). Each model run is scored against BOTH truths (harness.score_frames: cascade + reader
readings + LPIPS/PSNR). Four combinations (run keys / truth keys): KK = E_K, SS = E_S, SK = X_S (distance from the truth when fed
shuffled keys), KS = X_K.
Per frame columns (kept raw in <out>/<name>/records/<start id>.npz, each prefixed by the combination KK/SS/SK/KS):
    wrong, unknown (verdict==1/2), speed_err (|reader speed - true speed|), x_err (|reader x - true x|, nan if no true x), lpips, psnr
plus div_model_lpips/psnr (model run K vs model run S, the same step), div_real_lpips/psnr (truth_K vs truth_S frames), and ttb8_<combo>
(time to break, N=8, of verdict != ok; -1 censored).
Aggregates (summary.json / summary.md): per window (0-1, 14-15, 29-30, 59-60 s, overall) and per 15-frame second means of every
column per combination; obeys_index = X_S / (X_S + E_S) per metric (0.5 = ignores the keys, -> 1 follows the shuffled keys).
CLI: python -m src.eval.shuffle_test --model <fake name> --out <dir> [--limit K] [--starts file]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3
from src.eval import harness
from src.eval.key_detective import WINDOWS

N_STEPS = 900
COMBOS = {"KK": ("K", "K"), "SS": ("S", "S"), "SK": ("S", "K"), "KS": ("K", "S")}   # name -> (keys the model was fed, truth keys)
METRICS = ("wrong", "unknown", "speed_err", "x_err", "lpips", "psnr")
PER_SECOND = 15


def shuffle_keys(keys, seed_key: str) -> np.ndarray:
    """Seeded permutation of the positions of `keys` (same multiset of keys, different order). Deterministic in (keys, seed_key).
    Never returns the identity unless the keys are all equal (re-draws a fixed number of times, deterministic)."""
    keys = np.asarray(keys)
    n = len(keys)
    seed = int(hashlib.sha1(seed_key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        p = rng.permutation(n)
        if n < 2 or not np.array_equal(keys[p], keys):
            break
    return keys[p]


def branch_truth(truth_k: dict, path: str, t0: int, keys, n_steps: int = N_STEPS) -> dict:
    """Truth dict of the real game played from (path, t0) with `keys`, laid out like load_truth so that index t0 is frame t0
    (earlier indices are the stored frames, never read by the scoring)."""
    from src.eval.real_branch import RealBranch
    with RealBranch(path, t0) as rb:
        r = rb.run(np.asarray(keys)[:n_steps], labels=True)
    out = dict(actions=np.concatenate([np.asarray(truth_k["actions"])[:t0], np.asarray(keys)[:n_steps]]))
    for k, src in (("frames", "frames"), ("speed", "speed"), ("player_x", "player_x"), ("stage", "stage"), ("car_grid", "car_grid")):
        out[k] = np.concatenate([np.asarray(truth_k[k])[:t0], np.asarray(r[src])])
    out["n_valid"] = int(r["n_valid"])
    return out


def _cols(sc: dict, n: int) -> dict:
    v = np.asarray(sc["verdict"])
    sp = np.abs(np.asarray(sc["reader_speed_mean"], np.float64) - np.asarray(sc["true_speed"], np.float64))
    tx = np.asarray(sc["true_player_x"], np.float64)
    x = np.abs(np.asarray(sc["reader_x_mean"], np.float64) - tx)
    x[~np.isfinite(tx)] = np.nan
    return dict(wrong=(v == 1).astype(np.float32), unknown=(v == 2).astype(np.float32), speed_err=sp.astype(np.float32),
                x_err=x.astype(np.float32), lpips=np.asarray(sc["lpips"], np.float32), psnr=np.asarray(sc["psnr"], np.float32))


def _score(gen, truth, t0, ens, calib, cfg, lp):
    sc = harness.score_frames(gen, truth, t0, ens, calib, cfg, lp)
    return sc, _cols(sc, len(gen))


def shuffle_one(model, start: dict, truth_k: dict, seed: int, ens, calib, cfg=None, lp=None, n_steps: int = N_STEPS,
                n_denoise: int = 1) -> dict:
    from src.eval import picture_distance as pdist
    t0 = int(start["t0"])
    K = np.asarray(truth_k["actions"])[t0:t0 + n_steps].astype(np.int64)
    S = shuffle_keys(K, f"{start['id']}:{seed}")
    truth_s = branch_truth(truth_k, start["path"], t0, S, n_steps)
    runs = {"K": harness.rollout(model, start, n_steps, seed, n_denoise, K, truth_k)["gen"],
            "S": harness.rollout(model, start, n_steps, seed, n_denoise, S, truth_k)["gen"]}
    truths = {"K": truth_k, "S": truth_s}
    rec = dict(keys_K=K.astype(np.int8), keys_S=S.astype(np.int8), n_valid_S=np.int32(truth_s["n_valid"]), t0=np.int32(t0),
               seed=np.int64(seed), stage0=np.int8(start["stage"]), start_id=np.str_(start["id"]))
    from src.eval import cascade as cs
    for name, (rk, tk) in COMBOS.items():
        sc, cols = _score(runs[rk], truths[tk], t0, ens, calib, cfg, lp)
        for m, v in cols.items():
            rec[f"{name}_{m}"] = v
        rec[f"ttb8_{name}"] = np.int32(harness.time_to_break(np.asarray(sc["verdict"]) != cs.OK, 8))
    sl = slice(t0 + 1, t0 + 1 + n_steps)
    dm = pdist.distance(runs["K"], runs["S"], lp)
    dr = pdist.distance(np.asarray(truth_k["frames"][sl]), np.asarray(truth_s["frames"][sl]), lp)
    rec.update(div_model_lpips=dm["lpips"], div_model_psnr=dm["psnr"], div_real_lpips=dr["lpips"], div_real_psnr=dr["psnr"])
    return rec


# ------------------------------------------------------------------ aggregation

def _nanmean(a):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def obeys_index(x_s: float, e_s: float) -> float:
    d = x_s + e_s
    return float(x_s / d) if np.isfinite(d) and d > 0 else float("nan")


def headline_obeys(agg: dict) -> dict:
    """Stage 5 decision 4. HEADLINE obeys measure = the SPEED-ERROR version of obeys_index (X_S/(X_S+E_S) on |reader speed - true speed|):
    it keeps resolving as a model gets worse. The wrong-share version saturates once a model is broken (both X_S and E_S ~ 1 -> 0.5 or ~1
    whatever the model does); it is kept as SECONDARY. Works on aggregate() output or a loaded summary.json. -> {window: {headline, secondary}}"""
    return {w: dict(headline_speed_err=agg["obeys"][w]["speed_err"], secondary_wrong=agg["obeys"][w]["wrong"]) for w in agg["obeys"]}


def aggregate(recs: list) -> dict:
    """recs: list of per-start records (dicts of arrays). Means over starts of the per-start window means."""
    out = dict(n_starts=len(recs), windows=list(WINDOWS), combos={}, obeys={}, divergence={}, ttb8={}, per_second={})
    for name in COMBOS:
        out["combos"][name] = {}
        for w, (a, b) in WINDOWS.items():
            out["combos"][name][w] = {m: _nanmean([_nanmean(r[f"{name}_{m}"][a:b]) for r in recs]) for m in METRICS}
        out["per_second"][name] = {m: [_nanmean([_nanmean(r[f"{name}_{m}"][s * PER_SECOND:(s + 1) * PER_SECOND]) for r in recs])
                                       for s in range(N_STEPS // PER_SECOND)] for m in METRICS}
        t = np.array([int(r[f"ttb8_{name}"]) for r in recs])
        out["ttb8"][name] = dict(values=t.tolist(), censored=int((t < 0).sum()),
                                 median_uncensored=float(np.median(t[t >= 0])) if (t >= 0).any() else None)
    for w in WINDOWS:
        out["obeys"][w] = {m: obeys_index(out["combos"]["SK"][w][m], out["combos"]["SS"][w][m]) for m in METRICS}
        a, b = WINDOWS[w]
        out["divergence"][w] = dict(model_lpips=_nanmean([_nanmean(r["div_model_lpips"][a:b]) for r in recs]),
                                    real_lpips=_nanmean([_nanmean(r["div_real_lpips"][a:b]) for r in recs]),
                                    model_psnr=_nanmean([_nanmean(r["div_model_psnr"][a:b]) for r in recs]),
                                    real_psnr=_nanmean([_nanmean(r["div_real_psnr"][a:b]) for r in recs]))
    return out


def write_summary(agg: dict, out_dir: str, name: str, info: dict | None = None) -> None:
    json.dump(dict(model=name, info=info or {}, **agg), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    L = [f"# Shuffled keys test: {name} ({agg['n_starts']} starts)", "",
         "HEADLINE obeys = speed_err version (below); the wrong-share version is secondary (it saturates once a model is broken).", ""]
    for m in ("wrong", "speed_err", "x_err", "lpips"):
        L += [f"## {m}: E_K=KK, E_S=SS, X_S=SK (run fed S vs truth K), X_K=KS; obeys = X_S/(X_S+E_S)", "",
              "| window | E_K | E_S | X_S | X_K | obeys |", "|---|---|---|---|---|---|"]
        for w in WINDOWS:
            c = agg["combos"]
            L.append(f"| {w} | {c['KK'][w][m]:.3f} | {c['SS'][w][m]:.3f} | {c['SK'][w][m]:.3f} | {c['KS'][w][m]:.3f} | {agg['obeys'][w][m]:.2f} |")
        L.append("")
    L += ["## divergence between the two runs (LPIPS), model vs real", "", "| window | model | real |", "|---|---|---|"]
    L += [f"| {w} | {d['model_lpips']:.3f} | {d['real_lpips']:.3f} |" for w, d in agg["divergence"].items()]
    L += ["", "## time to break (N=8), median of the uncensored starts / censored count", ""]
    L += [f"- {k}: {v['median_uncensored']} / {v['censored']} of {agg['n_starts']}" for k, v in agg["ttb8"].items()]
    open(os.path.join(out_dir, "summary.md"), "w").write("\n".join(L) + "\n")


def run_shuffle(model, out_dir: str, starts=None, name: str | None = None, seed_base: int = 0, ensemble=None, calib=None, cfg=None,
                lp=None, n_steps: int = N_STEPS, n_denoise: int = 1, limit: int | None = None, verbose: bool = True,
                starts_path: str = STARTS_M3) -> dict:
    """Run the shuffled-keys test for `model` over the starts. Per-start files are resumable. -> aggregate dict."""
    from src.eval.truth import load_truth
    if starts is None:
        starts = json.load(open(starts_path))["starts"]
    starts = starts[:limit]
    name = name or getattr(model, "name", type(model).__name__)
    if ensemble is None or calib is None:
        e2, c2 = harness.load_reader()
        ensemble, calib = ensemble or e2, calib or c2
    rec_dir = os.path.join(out_dir, name, "records")
    os.makedirs(rec_dir, exist_ok=True)
    recs, t_all, t_comp = [], time.time(), 0.0
    for si, st in enumerate(starts):
        p = os.path.join(rec_dir, f"{st['id']}.npz")
        if os.path.exists(p):
            with np.load(p) as z:
                recs.append({k: z[k] for k in z.files})
            continue
        t = time.time()
        truth_k = load_truth(st["path"])
        rec = shuffle_one(model, st, truth_k, seed_base + si, ensemble, calib, cfg, lp, n_steps, n_denoise)
        t_comp += time.time() - t
        np.savez_compressed(p + ".tmp.npz", **rec)
        os.replace(p + ".tmp.npz", p)
        recs.append(rec)
        if verbose:
            print(f"[{si + 1}/{len(starts)}] {st['id']} {time.time() - t:.0f}s  wrong KK {rec['KK_wrong'].mean():.2f} SS {rec['SS_wrong'].mean():.2f} "
                  f"SK {rec['SK_wrong'].mean():.2f}", flush=True)
    agg = aggregate(recs)
    write_summary(agg, os.path.join(out_dir, name), name, dict(seconds_total=time.time() - t_all, seconds_compute=t_comp, n_steps=n_steps))
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=0)
    a = ap.parse_args(argv)
    model = harness.resolve_model(a.model)
    agg = run_shuffle(model, a.out, None, a.model, a.seed_base, limit=a.limit, starts_path=a.starts)
    print(json.dumps(dict(obeys=agg["obeys"]["overall"], ttb8=agg["ttb8"]), indent=1))
    if hasattr(model, "close"):
        model.close()


if __name__ == "__main__":
    main()
