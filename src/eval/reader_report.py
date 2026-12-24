"""M3 stage-1 reader acceptance report on the FROZEN test split (every 15th frame). Nothing is fitted or tuned on test.

`make_report(ckpt_dir, out_dir)` loads the ensemble, fits the calibration on calib (+ unfamiliarity covariance on a train subsample),
and reports overall and per stage on test: speed / x MAE vs the predict-the-stage-mean baseline, stage accuracy, grid P/R/F1
(per cell, per distance band, per stage), conformal coverage (bar 88-92 %), interval widths, unfamiliarity (real share under
the cutoff, bar >= 99 %; off-distribution share over it), inference speed. Outputs JSON + markdown under
<runs>/m3/reader/report/ and, if `copy_md` is a path, a markdown copy there (default: none).

Data: packs from ticket p4-m3-1b-1 (<runs>/m3/reader/pack/<role>_frames.npy, <role>_prev.npy, <role>_meta.npz with
stage, speed, player_x, grid [or car_grid]). Tests pass `data={role: (frames, prev_or_None, labels)}` and a fake `ensemble`.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from src.eval import reader_calib as rc

STAGES = ("day", "snow", "dusk", "night", "fog")
BANDS = ("0-20", "20-40", "40-80", "80-120")
THIRDS = ("left", "centre", "right")
OTHER_GAMES = ("Pong", "Breakout", "Freeway", "SpaceInvaders", "Seaquest", "Pitfall", "Asteroids")
BLUR_SIGMAS = (0.5, 1.0, 1.5, 2.0, 3.0)


# ---- data ------------------------------------------------------------------------------------------
def manifest_info() -> dict:
    p = os.path.join(rc.runs_root(), "m3", "reader", "m1_final.snapshot.json")
    if not os.path.exists(p):
        return dict(version=None, sha1=None, note="snapshot missing")
    raw = open(p, "rb").read()
    return dict(version=json.loads(raw).get("version"), sha1=hashlib.sha1(raw).hexdigest(), file=p)


def load_role(role: str):
    d = os.path.join(rc.runs_root(), "m3", "reader", "pack")
    frames = np.load(os.path.join(d, f"{role}_frames.npy"), mmap_mode="r")
    pp = os.path.join(d, f"{role}_prev.npy")
    prev = np.load(pp, mmap_mode="r") if os.path.exists(pp) else None
    z = np.load(os.path.join(d, f"{role}_meta.npz"), allow_pickle=True)
    lab = {k: z[k] for k in z.files}
    return frames, prev, lab


def _predict(ens, frames, prev=None, batch=512):
    frames = np.asarray(frames)
    if getattr(ens, "two_frame", False):
        prev = frames if prev is None else np.asarray(prev)
        return ens.raw_predict(frames, prev, batch=batch)
    return ens.raw_predict(frames, None, batch=batch)


def _sub(frames, prev, lab, max_n):
    n = len(frames)
    idx = np.arange(n) if n <= max_n else np.unique(np.linspace(0, n - 1, max_n).astype(int))
    f = np.asarray(frames[idx])
    p = None if prev is None else np.asarray(prev[idx])
    l = {k: np.asarray(v)[idx] for k, v in lab.items() if getattr(v, "ndim", 0) >= 1 and len(v) == n}
    return f, p, l


# ---- metric blocks ---------------------------------------------------------------------------------
def _prf(pred, true):
    tp = float((pred & true).sum()); fp = float((pred & ~true).sum()); fn = float((~pred & true).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else float("nan")
    return dict(precision=p, recall=r, f1=f, support=int(true.sum()), n=int(true.size))


def _mean(a):
    a = np.asarray(a, float)
    return float(a.mean()) if a.size else float("nan")


def block(o: dict, lab: dict, o_true: dict, base: dict, mask: np.ndarray) -> dict:
    """Metrics on frames `mask`. o = apply() with predicted stage, o_true = apply() with true stage (diagnostic)."""
    ts = np.asarray(lab["stage"]).astype(int)[mask]
    sp = np.asarray(lab["speed"], float)[mask]
    x = np.asarray(lab["player_x"], float)[mask]
    g = rc._grid(lab)[mask]
    r = dict(n=int(mask.sum()))
    if not mask.any():
        return r
    r["speed_mae"] = _mean(np.abs(o["speed_mean"][mask] - sp))
    r["speed_mae_baseline"] = _mean(np.abs(base["speed"][ts] - sp))
    r["x_mae"] = _mean(np.abs(o["x_mean"][mask] - x))
    r["x_mae_baseline"] = _mean(np.abs(base["x"][ts] - x))
    r["stage_acc"] = _mean(o["stage_pred"][mask] == ts)
    for nm, oo, key in (("pred", o, "cov"), ("true", o_true, "cov_truestage")):
        r[f"speed_{key}"] = _mean((sp >= oo["speed_lo"][mask]) & (sp <= oo["speed_hi"][mask]))
        r[f"x_{key}"] = _mean((x >= oo["x_lo"][mask]) & (x <= oo["x_hi"][mask]))
    r["speed_width"] = _mean(o["speed_hi"][mask] - o["speed_lo"][mask])
    r["x_width"] = _mean(o["x_hi"][mask] - o["x_lo"][mask])
    r["stage_set_cov"] = _mean(o["stage_set"][mask][np.arange(mask.sum()), ts])
    r["stage_set_size"] = _mean(o["stage_set"][mask].sum(-1))
    gs = o["grid_set"][mask]                                          # (n,12,2)
    cov = np.take_along_axis(gs, g[..., None].astype(int), -1)[..., 0]
    r["grid_cov"] = _mean(cov)
    r["grid_cov_pos"] = _mean(cov[g]) if g.any() else float("nan")
    r["grid_cov_neg"] = _mean(cov[~g]) if (~g).any() else float("nan")
    r["grid_cant_tell_share"] = _mean(o["grid_state"][mask] == 2)
    pred = o["grid_p"][mask] >= 0.5
    r["grid_micro"] = _prf(pred, g)
    r["grid_band"] = {BANDS[b]: _prf(pred[:, b * 3:b * 3 + 3], g[:, b * 3:b * 3 + 3]) for b in range(4)}
    if "unfam_flag" in o:
        r["unfam_under_cutoff"] = _mean(~o["unfam_flag"][mask])
    return r


def _pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def _f(x, d=2):
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---- off-distribution frames ----------------------------------------------------------------------
def other_game_frames(n: int, seed: int = 0):
    """Frames of other ALE games at 64x64 via src.data.format.resize_frame. Returns (frames, per-game counts, failures)."""
    from src.data.format import resize_frame
    frames, counts, fails = [], {}, {}
    try:
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
    except Exception as e:  # pragma: no cover
        return np.zeros((0, 64, 64, 3), np.uint8), counts, {"all": repr(e)}
    per = max(1, n // len(OTHER_GAMES))
    rng = np.random.default_rng(seed)
    for g in OTHER_GAMES:
        try:
            env = gym.make(f"ALE/{g}-v5", frameskip=4, repeat_action_probability=0.0)
            obs, _ = env.reset(seed=seed)
            got = []
            for t in range(per * 6 + 30):
                obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
                if t >= 30 and t % 6 == 0:
                    got.append(resize_frame(obs))
                if term or trunc:
                    obs, _ = env.reset()
            env.close()
            frames += got[:per]
            counts[g] = len(got[:per])
        except Exception as e:
            fails[g] = repr(e)[:200]
    arr = np.stack(frames) if frames else np.zeros((0, 64, 64, 3), np.uint8)
    return arr, counts, fails


def _shuffled(frames, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        flat = f.reshape(-1, 3)
        out[i] = flat[rng.permutation(len(flat))].reshape(f.shape)
    return out


def _noise(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


def _blur(frames, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(frames.astype(np.float32), sigma=(0, sigma, sigma, 0)).round().clip(0, 255).astype(np.uint8)


# ---- speed -----------------------------------------------------------------------------------------
def inference_speed(ckpt_dir, frames, ens=None, devices=("mps", "cpu")):
    from src.eval.state_reader import ReaderEnsemble
    out = {}
    for dev in devices if ens is None else ("given",):
        try:
            e = ens if ens is not None else ReaderEnsemble(ckpt_dir, dev)
            res = {}
            for bs, n in ((1, 40), (256, 1024)):
                x = np.asarray(frames[:n]) if len(frames) >= n else np.resize(np.asarray(frames), (n,) + frames.shape[1:])
                _predict(e, x[:bs], batch=bs)                          # warm up
                t0 = time.perf_counter()
                for i in range(0, n, bs):
                    _predict(e, x[i:i + bs], batch=bs)
                res[f"batch{bs}_frames_per_s"] = n / (time.perf_counter() - t0)
            out[dev] = res
        except Exception as ex:
            out[dev] = dict(error=repr(ex)[:200])
    return out


# ---- main ------------------------------------------------------------------------------------------
def make_report(ckpt_dir: str, out_dir: str | None = None, data: dict | None = None, ensemble=None, calib_dir: str | None = None,
                train_feat_max: int = 40000, ood_n: int = 1500, copy_md: str | None = None,
                time_devices=("mps", "cpu"), calib_version: str = "v1", calib_role: str | None = None, with_v1: bool = False,
                boot_reps: int = 0, boot_seed: int = 0, v1_calib_dir: str | None = None) -> dict:
    """calib_version "v1" (default): the M3-1B report, unchanged. "v2": calibrate on role `calib_role` (default "calib5") with the
    Mondrian grid rule; with_v1 additionally fits the v1 calibration (role "calib", old rules) on the SAME raw predictions and reports
    it as res["v1"] (the 'before'); boot_reps > 0 adds the episode bootstrap of both on test. Test is predicted once, never fitted on."""
    out_dir = out_dir or os.path.join(rc.runs_root(), "m3", "reader", "report" if calib_version == "v1" else "report_v2")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    if ensemble is None:
        from src.eval.state_reader import ReaderEnsemble
        ens = ReaderEnsemble(ckpt_dir)
    else:
        ens = ensemble
    get = (lambda role: data[role]) if data is not None else load_role

    # train subsample: baseline means + Mahalanobis fit (train only)
    f_tr, p_tr, l_tr = _sub(*get("train"), train_feat_max)
    raw_tr = _predict(ens, f_tr, p_tr)
    base = dict(speed=np.zeros(5), x=np.zeros(5))
    full_tr = get("train")[2]                                         # baselines from ALL train labels
    for s in range(5):
        m = np.asarray(full_tr["stage"]).astype(int) == s
        base["speed"][s] = np.asarray(full_tr["speed"], float)[m].mean() if m.any() else np.asarray(full_tr["speed"], float).mean()
        base["x"][s] = np.asarray(full_tr["player_x"], float)[m].mean() if m.any() else np.asarray(full_tr["player_x"], float).mean()
    # calib
    crole = calib_role or ("calib" if calib_version == "v1" else "calib5")
    f_ca, p_ca, l_ca = _sub(*get(crole), 10 ** 9)
    raw_ca = _predict(ens, f_ca, p_ca)
    calib = rc.fit(raw_ca, l_ca, raw_tr["feat"], l_tr, calib_version=calib_version)
    calib.save(calib_dir, extra_meta=dict(manifest=manifest_info(), calib_role=crole))
    calib_v1 = None
    if with_v1 and calib_version != "v1":
        f1, p1, l1 = _sub(*get("calib"), 10 ** 9)
        calib_v1 = rc.fit(_predict(ens, f1, p1), l1, raw_tr["feat"], l_tr, calib_version="v1")
        if v1_calib_dir:
            calib_v1.save(v1_calib_dir, extra_meta=dict(manifest=manifest_info(), calib_role="calib"))
    # test
    f_te, p_te, l_te = _sub(*get("test"), 10 ** 9)
    raw_te = _predict(ens, f_te, p_te)
    ts = np.asarray(l_te["stage"]).astype(int)
    o = calib.apply(raw_te)
    o_true = calib.apply(raw_te, stage=ts)
    groups = {"all": np.ones(len(ts), bool)}
    for s, nme in enumerate(STAGES):
        groups[nme] = ts == s
    res = dict(manifest=manifest_info(), alpha=calib.alpha, calib_meta=calib.meta,
               per_group={k: block(o, l_te, o_true, base, m) for k, m in groups.items()})
    g = rc._grid(l_te)
    pred = o["grid_p"] >= 0.5
    res["grid_per_cell"] = [dict(cell=c, band=BANDS[c // 3], third=THIRDS[c % 3], **_prf(pred[:, c], g[:, c]),
                                 cant_tell=_mean(o["grid_state"][:, c] == 2)) for c in range(12)]
    res["grid_per_stage_band_f1"] = {nme: {BANDS[b]: _prf(pred[groups[nme]][:, b * 3:b * 3 + 3], g[groups[nme]][:, b * 3:b * 3 + 3])["f1"]
                                           for b in range(4)} for nme in STAGES}
    res["unfam_real_share_under_cutoff"] = {k: res["per_group"][k].get("unfam_under_cutoff") for k in groups}
    res["unfam_cutoff_per_stage"] = calib.a["cutoff"].tolist()
    res["unfam_cutoff_pooled"] = calib.meta["unfam_cutoff_pooled"]
    # pooled-cutoff variant for reference
    pooled_flag = o["unfam"] > calib.meta["unfam_cutoff_pooled"]
    res["unfam_real_share_under_pooled_cutoff"] = _mean(~pooled_flag)

    # off-distribution
    n_ood = min(ood_n, len(f_te))
    base_f = f_te[:n_ood]
    ood = {}

    def ood_flag(name, fr):
        if len(fr) == 0:
            ood[name] = dict(n=0, note="no frames")
            return
        r = _predict(ens, fr, None)
        oo = calib.apply(r)
        ood[name] = dict(n=int(len(fr)), share_over_cutoff=_mean(oo["unfam_flag"]))
        return oo

    ood_flag("pixel_shuffled_real_test", _shuffled(base_f))
    ood_flag("uniform_noise", _noise(n_ood))
    og, counts, fails = other_game_frames(n_ood)
    ood_flag("other_ale_games", og)
    ood["other_ale_games"].update(games_ok=counts, games_failed=fails,
                                  note="" if counts else "NO other ALE game could be rendered; see games_failed")
    dial = {}
    for sg in BLUR_SIGMAS:
        fr = _blur(base_f, sg)
        r = _predict(ens, fr, None if p_te is None else _blur(p_te[:n_ood], sg))
        oo = calib.apply(r)
        tt = ts[:n_ood]
        dial[str(sg)] = dict(share_over_cutoff=_mean(oo["unfam_flag"]), stage_acc=_mean(oo["stage_pred"] == tt),
                             speed_mae=_mean(np.abs(oo["speed_mean"] - np.asarray(l_te["speed"], float)[:n_ood])),
                             x_mae=_mean(np.abs(oo["x_mean"] - np.asarray(l_te["player_x"], float)[:n_ood])))
    ood["blur_dial"] = dial
    res["off_distribution"] = ood
    res["inference_speed"] = inference_speed(ckpt_dir, f_te, None if ensemble is None else ens,
                                             devices=time_devices) if time_devices else {}
    res["calib_version"] = calib_version
    res["calib_role"] = crole
    if boot_reps > 0:
        ep_te = np.asarray(l_te["ep"]).astype(int)
        res["bootstrap"] = dict(reps=boot_reps, seed=boot_seed, n_episodes=int(len(np.unique(ep_te))),
                                cells=bootstrap_cells(o, l_te, groups, ep_te, boot_reps, boot_seed))
        res["pass_rule"] = pass_table(res["bootstrap"]["cells"])
    if calib_v1 is not None:
        o1 = calib_v1.apply(raw_te)
        o1t = calib_v1.apply(raw_te, stage=ts)
        v1 = dict(calib_meta=calib_v1.meta, per_group={k: block(o1, l_te, o1t, base, m) for k, m in groups.items()},
                  unfam_cutoff_per_stage=calib_v1.a["cutoff"].tolist(), calib_role="calib")
        if boot_reps > 0:
            v1["bootstrap"] = dict(reps=boot_reps, seed=boot_seed,
                                   cells=bootstrap_cells(o1, l_te, groups, ep_te, boot_reps, boot_seed))
            v1["pass_rule"] = pass_table(v1["bootstrap"]["cells"])
        res["v1"] = v1
    res["wall_seconds"] = time.time() - t_start

    md = to_markdown(res) if calib_version == "v1" else to_markdown_v2(res)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(md)
    if copy_md:
        os.makedirs(os.path.dirname(copy_md) or ".", exist_ok=True)
        with open(copy_md, "w") as f:
            f.write(md)
    return res


def to_markdown(res: dict) -> str:
    m = res["manifest"]
    pg = res["per_group"]
    L = [f"# M3 stage-1 reader report (frozen test)", "",
         f"Manifest {m.get('version')} sha1 {m.get('sha1')}; conformal alpha {res['alpha']} (bar: coverage 88-92 %).", ""]
    rows = []
    for k, b in pg.items():
        if b["n"] == 0:
            rows.append([k, 0] + ["n/a"] * 9)
            continue
        rows.append([k, b["n"], f"{_f(b['speed_mae'])} / {_f(b['speed_mae_baseline'])}", f"{_f(b['x_mae'])} / {_f(b['x_mae_baseline'])}",
                     _pct(b["stage_acc"]), _pct(b["speed_cov"]), _pct(b["x_cov"]), _pct(b["stage_set_cov"]), _pct(b["grid_cov"]),
                     f"{_f(b['speed_width'])} / {_f(b['x_width'])} / {_f(b['stage_set_size'])}", _pct(b["unfam_under_cutoff"])])
    L += ["## Accuracy, coverage, unfamiliarity (per stage = true stage; coverage uses the PREDICTED stage)", "",
          _table(["stage", "n", "speed MAE / base", "x MAE / base", "stage acc", "speed cov", "x cov", "stage-set cov", "grid-cell cov",
                  "width speed / x / set size", "real under cutoff (bar >=99%)"], rows), ""]
    rows = [[k, _pct(b.get("speed_cov_truestage")), _pct(b.get("x_cov_truestage")), _pct(b.get("grid_cov_pos")), _pct(b.get("grid_cov_neg")),
             _pct(b.get("grid_cant_tell_share"))] for k, b in pg.items() if b["n"]]
    L += ["## Coverage diagnostics", "", _table(["stage", "speed cov (true stage)", "x cov (true stage)", "grid cov occupied cells",
                                                "grid cov empty cells", "grid can't-tell share"], rows), ""]
    rows = [[c["cell"], c["band"], c["third"], c["support"], _f(c["precision"]), _f(c["recall"]), _f(c["f1"]), _pct(c["cant_tell"])]
            for c in res["grid_per_cell"]]
    L += ["## Grid cells (threshold 0.5 on ensemble mean; all stages)", "",
          _table(["cell", "band", "third", "positives", "P", "R", "F1", "can't tell"], rows), ""]
    rows = []
    for k, b in pg.items():
        if b["n"]:
            mi = b["grid_micro"]
            rows.append([k, _f(mi["precision"]), _f(mi["recall"]), _f(mi["f1"])] + [_f(b["grid_band"][bd]["f1"]) for bd in BANDS])
    L += ["## Grid per stage and distance band (F1 per band)", "",
          _table(["stage", "micro P", "micro R", "micro F1"] + [f"F1 {bd}" for bd in BANDS], rows), ""]
    cut = res["unfam_cutoff_per_stage"]
    L += ["## Unfamiliarity", "", f"Cutoffs (99th pct on calib, per predicted stage): "
          + ", ".join(f"{s} {c:.3f}" for s, c in zip(STAGES, cut)) + f"; pooled {res['unfam_cutoff_pooled']:.3f}. "
          f"Real test share under the POOLED cutoff: {_pct(res['unfam_real_share_under_pooled_cutoff'])}.", ""]
    rows = []
    for k, v in res["off_distribution"].items():
        if k == "blur_dial":
            continue
        rows.append([k, v.get("n"), _pct(v.get("share_over_cutoff")), v.get("note", "") or ""])
    L += [_table(["off-distribution set", "n", "share OVER cutoff (want high)", "note"], rows), ""]
    fl = res["off_distribution"].get("other_ale_games", {})
    if fl.get("games_ok") is not None:
        L += [f"Other games rendered: {fl['games_ok']}; failed: {fl.get('games_failed')}", ""]
    rows = [[s, _pct(v["share_over_cutoff"]), _pct(v["stage_acc"]), _f(v["speed_mae"]), _f(v["x_mae"])]
            for s, v in res["off_distribution"]["blur_dial"].items()]
    L += ["Gaussian blur dial on real test frames (sigma in 64x64 pixels):", "",
          _table(["sigma", "share OVER cutoff", "stage acc", "speed MAE", "x MAE"], rows), ""]
    if res.get("inference_speed"):
        rows = [[d, _f(v.get("batch1_frames_per_s"), 0), _f(v.get("batch256_frames_per_s"), 0), v.get("error", "")]
                for d, v in res["inference_speed"].items()]
        L += ["## Inference speed (ensemble)", "", _table(["device", "batch 1 frames/s", "batch 256 frames/s", "error"], rows), ""]
    cm = res["calib_meta"]
    L += ["## Calibration notes", "", f"calib frames per stage: {cm['n_calib_per_stage']}; grid (stage, cell) pairs using the stage-pooled "
          f"threshold: {cm['n_grid_cells_fallback']} (list [stage, cell, pos, neg] in report.json). " + " ".join(cm["notes"]), ""]
    return "\n".join(L)


# ---- episode bootstrap + pass rule (ticket p4-m3-1b-3) ----------------------------------------------
CELLS = ("speed_cov", "x_cov", "grid_all", "grid_present", "grid_absent", "cant_tell", "stage_acc", "unfam_under")
COV_CELLS = ("speed_cov", "x_cov", "grid_all", "grid_present", "grid_absent")


def frame_indicators(o: dict, lab: dict) -> dict:
    """Per-frame (numerator, denominator) arrays for every reported cell; shares are sums over frames / sums of denominators."""
    ts = np.asarray(lab["stage"]).astype(int)
    sp = np.asarray(lab["speed"], float)
    x = np.asarray(lab["player_x"], float)
    g = rc._grid(lab)
    n = len(ts)
    one = np.ones(n)
    cov = np.take_along_axis(o["grid_set"], g[..., None].astype(int), -1)[..., 0]          # (n,12)
    d = dict(speed_cov=((sp >= o["speed_lo"]) & (sp <= o["speed_hi"]), one), x_cov=((x >= o["x_lo"]) & (x <= o["x_hi"]), one),
             grid_all=(cov.sum(1), np.full(n, float(cov.shape[1]))), grid_present=((cov & g).sum(1), g.sum(1)),
             grid_absent=((cov & ~g).sum(1), (~g).sum(1)), cant_tell=((o["grid_state"] == 2).sum(1), np.full(n, float(cov.shape[1]))),
             stage_acc=(o["stage_pred"] == ts, one))
    if "unfam_flag" in o:
        d["unfam_under"] = (~o["unfam_flag"], one)
    return {k: (np.asarray(a, float), np.asarray(b, float)) for k, (a, b) in d.items()}


def episode_bootstrap_share(num: np.ndarray, den: np.ndarray, ep: np.ndarray, reps: int, seed: int = 0, lo=2.5, hi=97.5):
    """Share sum(num)/sum(den) with a percentile interval from resampling whole episodes with replacement."""
    ids, inv = np.unique(ep, return_inverse=True)
    E = len(ids)
    sn = np.bincount(inv, weights=num, minlength=E)
    sd = np.bincount(inv, weights=den, minlength=E)
    point = sn.sum() / sd.sum() if sd.sum() > 0 else float("nan")
    w = np.random.RandomState(seed).multinomial(E, np.full(E, 1.0 / E), size=reps).astype(float)   # (reps,E) episode counts
    d = w @ sd
    est = np.where(d > 0, (w @ sn) / np.where(d > 0, d, 1), np.nan)
    est = est[~np.isnan(est)]
    if len(est) == 0:
        return dict(point=point, lo=float("nan"), hi=float("nan"))
    return dict(point=float(point), lo=float(np.percentile(est, lo)), hi=float(np.percentile(est, hi)))


def bootstrap_cells(o: dict, lab: dict, groups: dict, ep: np.ndarray, reps: int, seed: int = 0) -> dict:
    """{group: {cell: {point, lo, hi}}}; groups = {name: bool mask} (stage = TRUE stage, as in `block`). Same episode draw for all cells."""
    ind = frame_indicators(o, lab)
    out = {}
    for gname, m in groups.items():
        out[gname] = {}
        for c, (a, b) in ind.items():
            out[gname][c] = (episode_bootstrap_share(a[m], b[m], ep[m], reps, seed) if m.any() else dict(point=float("nan"), lo=float("nan"), hi=float("nan")))
    return out


def cell_pass(cell: str, r: dict):
    """Decided by the team (not in the original M3-1B bar): coverage cells pass if the point is in 88-92 % OR the 95 % bootstrap
    interval contains 90 %; unfamiliarity passes if >= 99 % OR the interval contains 99 %. Other cells have no pass rule."""
    if cell in COV_CELLS:
        t = 0.90
        return (0.88 <= r["point"] <= 0.92) or (r["lo"] <= t <= r["hi"])
    if cell == "unfam_under":
        return r["point"] >= 0.99 or (r["lo"] <= 0.99 <= r["hi"])
    return None


def pass_table(cells: dict) -> dict:
    per = {g: {c: cell_pass(c, r) for c, r in d.items() if cell_pass(c, r) is not None} for g, d in cells.items()}
    fails = [[g, c] for g, d in per.items() for c, v in d.items() if not v]
    return dict(per_cell=per, fails=fails, n_cells=sum(len(d) for d in per.values()), verdict="PASS" if not fails else "FAIL")


def _ci(r):
    return f"{_pct(r['point'])} [{_pct(r['lo'])}, {_pct(r['hi'])}]"


def to_markdown_v2(res: dict) -> str:
    m = res["manifest"]
    L = ["# M3 stage-1 reader report v2 (frozen test, option B calibration)", "",
         f"Manifest {m.get('version')} snapshot sha1 {m.get('sha1')} (the live manifest hash has since changed; the snapshot is the one used). "
         f"alpha {res['alpha']}; calibration role {res['calib_role']} (n={res['calib_meta']['n_calib']}); stage = ensemble top answer.", "",
         "Pass rule (extension decided by the team, not part of the original bar): a coverage cell passes if the point estimate is in "
         "88-92 % OR its episode-bootstrap 95 % interval contains 90 %; unfamiliarity (real test frames under the per-stage cutoff) passes if "
         ">= 99 % OR its interval contains 99 %. Verdict counts all 6 groups (all + 5 stages) x the 6 cells with a rule.", ""]
    if "bootstrap" in res:
        L += [f"Bootstrap: {res['bootstrap']['reps']} resamples of the {res['bootstrap']['n_episodes']} test episodes (whole episodes, with replacement).", ""]
    names = {"speed_cov": "speed cov", "x_cov": "x cov", "grid_all": "grid all", "grid_present": "grid present", "grid_absent": "grid absent",
             "cant_tell": "can't-tell", "unfam_under": "unfam under cutoff", "stage_acc": "stage acc"}
    ver = [("before (v1)", res.get("v1")), ("after (v2)", res)]
    for title, r in ver:
        if r is None or "bootstrap" not in r:
            continue
        L += [f"## {title}: each cell as point [95 % episode-bootstrap interval]", ""]
        rows = []
        for g, d in r["bootstrap"]["cells"].items():
            rows.append([g] + [_ci(d[c]) for c in CELLS])
        L += [_table(["stage"] + [names[c] for c in CELLS], rows), ""]
    for title, r in ver:
        if r is None or "pass_rule" not in r:
            continue
        L += [f"## {title}: pass / fail per cell", ""]
        pr = r["pass_rule"]["per_cell"]
        rows = [[g] + [("PASS" if d[c] else "FAIL") for c in COV_CELLS + ("unfam_under",)] for g, d in pr.items()]
        L += [_table(["stage"] + [names[c] for c in COV_CELLS + ("unfam_under",)], rows), "",
              f"Verdict {title}: **{r['pass_rule']['verdict']}** ({len(r['pass_rule']['fails'])} of {r['pass_rule']['n_cells']} cells fail"
              + (": " + ", ".join(f"{g}/{c}" for g, c in r["pass_rule"]["fails"]) if r["pass_rule"]["fails"] else "") + ")", ""]
    if res.get("v1"):
        rows = []
        for g in res["per_group"]:
            b1, b2 = res["v1"]["per_group"][g], res["per_group"][g]
            if not b2["n"]:
                continue
            rows.append([g] + [f"{_f(b1['grid_band'][bd]['f1'])} / {_f(b2['grid_band'][bd]['f1'])}" for bd in BANDS])
        L += ["## Grid F1 per distance band, before (v1) / after (v2)", "",
              "(F1 is on the 0.5 threshold of the ensemble mean, so it does not depend on calibration and should be identical.)", "",
              _table(["stage"] + list(BANDS), rows), ""]
        L += ["## Unfamiliarity cutoffs per predicted stage (99th pct on calib)", "",
              _table(["", *STAGES], [["v1 (calib, every 15th)"] + [f"{c:.3f}" for c in res["v1"]["unfam_cutoff_per_stage"]],
                                    ["v2 (calib5, every 5th)"] + [f"{c:.3f}" for c in res["unfam_cutoff_per_stage"]]]), "",
              f"Pooled cutoff v2: {res['unfam_cutoff_pooled']:.3f}.", ""]
    cm = res["calib_meta"]
    L += ["## Calibration notes (v2)", "", f"calib frames per stage: {cm['n_calib_per_stage']}; "
          f"grid groups (stage, cell, label) pooled over the cells of the stage: {cm.get('n_grid_groups_pooled')} "
          f"(list [stage, cell, label(0 absent, 1 present), n, n_pooled] in report.json). " + " ".join(cm["notes"]), ""]
    rows = [[k, _pct(b.get("grid_cov_pos")), _pct(b.get("grid_cov_neg")), _pct(b.get("grid_cant_tell_share"))] for k, b in res["per_group"].items() if b["n"]]
    L += ["## v2 per-group grid diagnostics (point estimates)", "", _table(["stage", "present cov", "absent cov", "can't-tell"], rows), ""]
    fl = res["off_distribution"]
    rows = [[k, v.get("n"), _pct(v.get("share_over_cutoff"))] for k, v in fl.items() if k != "blur_dial"]
    L += ["## Off-distribution share over the v2 cutoffs (want high)", "", _table(["set", "n", "share over cutoff"], rows), ""]
    return "\n".join(L)
