"""M3 rollout harness (design: internal notes D2). PROVISIONAL, stops at stage 5 (no final thresholds).

rollout(model, start, n_steps, seed, n_denoise, keys) -> dict(gen, keys, first_true_index)
evaluate(model, name, starts, out_dir, ...) -> per-start records <out_dir>/<name>/records/<start id>.npz
time_to_break(bad, N=HEADLINE_N=15) -> first index of the first run of N consecutive bad frames, else -1 (censored)
CLI: python -m src.eval.harness run --model <fake name | ckpt> --starts <src/eval/starts/m3_starts.json, the default> --out runs/m3/harness/<name>
     python -m src.eval.harness report --out runs/m3/harness/<name>
The model sees ONLY the WorldModel interface (src/eval/world_model.py); maybe_begin is the fake-only hook. Real frames after t0
are never given to the model; gen[i] is compared with truth frame t0+1+i.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3
from src.eval.world_model import maybe_begin

N_STEPS = 900
HEADLINE_N = 15           # M3-5: a run of 15 bad frames (1 s at 15 steps/s) = broken; 1, 8, 30 are the sensitivity values
KEEP_FRAMES = 15          # keep gen frames: first/last 30 and every KEEP_FRAMES-th
KEEP_EDGE = 30


def time_to_break(bad, N: int = HEADLINE_N) -> int:
    """Index of the first frame of the first run of >= N consecutive True in `bad` (wrong-or-unknown), else -1 (censored)."""
    b = np.asarray(bad, bool).reshape(-1)
    N = int(N)
    if N < 1:
        raise ValueError("N must be >= 1")
    if len(b) < N:
        return -1
    c = np.concatenate([[0], np.cumsum(b)])
    win = c[N:] - c[:-N]                       # win[i] = number of bad frames in b[i:i+N]
    hit = np.nonzero(win == N)[0]
    return int(hit[0]) if len(hit) else -1


def _check_frame(f, i):
    f = np.asarray(f)
    if f.shape != (64, 64, 3) or f.dtype != np.uint8:
        raise ValueError(f"model.step returned shape {f.shape} dtype {f.dtype} at step {i}; need (64,64,3) uint8")
    return f


def rollout(model, start: dict, n_steps: int = N_STEPS, seed: int = 0, n_denoise: int = 1, keys=None, truth=None) -> dict:
    """Free-running rollout from start['path'] at t0. Real frames t0-k+1..t0 are the initial context, nothing real afterwards."""
    from src.eval.truth import load_truth
    truth = truth if truth is not None else load_truth(start["path"])
    t0 = int(start["t0"])
    acts = np.asarray(truth["actions"])
    if keys is None:
        keys = acts[t0:t0 + n_steps]
    keys = np.asarray(keys, np.int64)
    if len(keys) < n_steps:
        raise ValueError(f"need {n_steps} keys from t0={t0}, have {len(keys)} (episode too short)")
    keys = keys[:n_steps]
    maybe_begin(model, start["path"], t0)
    model.reset(int(seed))
    k = max(1, min(int(model.context_len), t0 + 1))
    past = [np.asarray(f, np.uint8) for f in truth["frames"][t0 - k + 1:t0 + 1]]
    gen = np.zeros((n_steps, 64, 64, 3), np.uint8)
    for i in range(n_steps):
        f = _check_frame(model.step(np.stack(past), int(keys[i]), n_denoise), i)
        gen[i] = f
        past.append(f.copy())
        if len(past) > model.context_len:
            past.pop(0)
    return dict(gen=gen, keys=keys, first_true_index=t0 + 1)


def keep_index(n: int, every: int = KEEP_FRAMES, edge: int = KEEP_EDGE) -> np.ndarray:
    i = np.arange(n)
    m = (i < edge) | (i >= n - edge)
    if every:
        m |= i % every == 0
    return i[m]


CALIB_NAME = "calib_v2"      # <runs>/m3/reader/<CALIB_NAME>: the calibration the final metrics use


def load_reader(device: str = "auto"):
    from src.eval import reader_calib as rc
    from src.eval import state_reader as sr
    root = rc.runs_root()
    return sr.ReaderEnsemble(os.path.join(root, "m3", "reader", "ckpt"), device), rc.Calib.load(os.path.join(root, "m3", "reader", CALIB_NAME))


def score_frames(gen, truth, t0, ensemble, calib, cfg=None, lp=None, tol=None) -> dict:
    """Reader + pixel rules + picture distance + cascade for gen[i] vs truth frame/labels t0+1+i. Returns every raw column."""
    from src.eval import cascade as cs
    from src.eval import picture_distance as pdist
    from src.eval import pixel_rules
    n = len(gen)
    sl = slice(t0 + 1, t0 + 1 + n)
    tf = np.asarray(truth["frames"][sl])
    if len(tf) != n:
        raise ValueError("truth shorter than the rollout")
    lab = dict(speed=truth["speed"][sl], player_x=truth["player_x"][sl], stage=truth["stage"][sl], grid=truth["car_grid"][sl])
    if getattr(ensemble, "two_frame", False):
        prev = np.concatenate([np.asarray(truth["frames"][t0:t0 + 1]), gen[:-1]])
        raw = ensemble.raw_predict(gen, prev)
    else:
        raw = ensemble.raw_predict(gen)
    reader = calib.apply(raw)                      # without the true stage: no truth leaks into the familiarity flag
    pixel = pixel_rules.check(gen, tf) if tol is None else pixel_rules.check(gen, tf, tol)
    dist = pdist.distance(gen, tf, lp)
    out = cs.cascade(reader, lab, pixel, dist, cfg)
    for k, v in reader.items():
        v = np.asarray(v)
        if v.ndim >= 1 and len(v) == n:
            out[f"rd_{k}"] = v
    for k, v in pixel.items():
        v = np.asarray(v)
        if v.ndim >= 1 and len(v) == n:
            out[f"px_{k}"] = v
    out["true_speed"], out["true_player_x"], out["true_stage"] = lab["speed"], lab["player_x"], lab["stage"]
    out["true_grid"] = lab["grid"]
    return out


def evaluate(model, name: str, starts, out_dir: str, n_denoise: int = 1, seed_base: int = 0, ensemble=None, calib=None, cfg=None,
             keys_fn=None, n_steps: int = N_STEPS, keep_frames: int = KEEP_FRAMES, lp=None, tol=None, verbose: bool = True) -> dict:
    """Roll out every start, score it, write <out_dir>/<name>/records/<start id>.npz. Returns timing and the list of files."""
    from src.eval.truth import load_truth
    if ensemble is None or calib is None:
        e2, c2 = load_reader()
        ensemble, calib = ensemble or e2, calib or c2
    rec_dir = os.path.join(out_dir, name, "records")
    os.makedirs(rec_dir, exist_ok=True)
    files, t_roll, t_eval, nfr = [], 0.0, 0.0, 0
    for si, st in enumerate(starts):
        truth = load_truth(st["path"])
        seed = int(seed_base) + si
        keys = keys_fn(st, truth) if keys_fn else None
        t = time.time()
        ro = rollout(model, st, n_steps, seed, n_denoise, keys, truth)
        t_roll += time.time() - t
        t = time.time()
        sc = score_frames(ro["gen"], truth, int(st["t0"]), ensemble, calib, cfg, lp, tol)
        t_eval += time.time() - t
        n = len(ro["gen"])
        nfr += n
        ki = keep_index(n, keep_frames)
        rec = dict(sc)
        rec.update(step=np.arange(n, dtype=np.int32), keys=ro["keys"].astype(np.int8), seed=np.int64(seed),
                   t0=np.int32(st["t0"]), first_true_index=np.int32(ro["first_true_index"]), n_denoise=np.int32(n_denoise),
                   stage0=np.int8(st["stage"]), kept_idx=ki.astype(np.int32), kept_gen=ro["gen"][ki],
                   start_id=np.str_(st["id"]), model=np.str_(name))
        p = os.path.join(rec_dir, f"{st['id']}.npz")
        np.savez_compressed(p + ".tmp.npz", **rec)
        os.replace(p + ".tmp.npz", p)
        files.append(p)
        if verbose:
            v = sc["verdict"]
            print(f"[{si + 1}/{len(starts)}] {st['id']} wrong {np.mean(v == 1):.2f} unknown {np.mean(v == 2):.2f} "
                  f"ttb1 {time_to_break(v != 0, 1)}", flush=True)
    info = dict(model=name, n_starts=len(starts), n_frames=nfr, rollout_s=t_roll, eval_s=t_eval,
                eval_ms_per_frame=1000 * t_eval / max(nfr, 1), rollout_ms_per_frame=1000 * t_roll / max(nfr, 1),
                n_denoise=n_denoise, seed_base=seed_base, files=files)
    with open(os.path.join(out_dir, name, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def resolve_model(spec: str):
    """A model spec. Forms:
      wm:<module.path>:<ClassName>:<ckpt>   import module, getattr ClassName, call ClassName.load(ckpt)   (any WorldModel)
      yuvraj_m2:<ckpt>                      the packaged Yuvraj M2 adapter (fakes.make)
      <fake name>                           src/eval/fakes.py registry
      <existing path>                       checkpoint path (WorldModel.load)"""
    if spec.startswith("wm:"):
        parts = spec.split(":", 3)
        if len(parts) != 4 or not all(parts[1:]):
            raise SystemExit(f"malformed model spec {spec!r}: expected wm:<module.path>:<ClassName>:<ckpt> (all three parts non-empty)")
        _, mod, cls, ckpt = parts
        import importlib
        try:
            m = importlib.import_module(mod)
        except ImportError as e:
            raise SystemExit(f"model spec {spec!r}: cannot import module {mod!r}: {e}")
        c = getattr(m, cls, None)
        if c is None or not callable(getattr(c, "load", None)):
            raise SystemExit(f"model spec {spec!r}: module {mod!r} has no class {cls!r} with a load(ckpt) classmethod")
        return c.load(ckpt)
    if os.path.exists(spec) and not spec.startswith("yuvraj_m2:"):
        try:
            from src.p2.world_model import WorldModel          # not written yet when this was coded; see the report
        except ImportError as e:
            raise SystemExit(f"checkpoint loading needs a concrete WorldModel.load (not available: {e})")
        return WorldModel.load(spec)
    try:
        from src.eval import fakes
    except ImportError as e:
        raise SystemExit(f"src/eval/fakes.py not available ({e}); cannot resolve fake {spec!r}")
    return fakes.make(spec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--starts", default=STARTS_M3)
    r.add_argument("--out", required=True)
    r.add_argument("--n-steps", type=int, default=N_STEPS)
    r.add_argument("--n-denoise", type=int, default=1)
    r.add_argument("--seed-base", type=int, default=0)
    r.add_argument("--limit", type=int, default=None, help="only the first K starts (smoke)")
    r.add_argument("--keep-frames", type=int, default=KEEP_FRAMES)
    q = sub.add_parser("report")
    q.add_argument("--out", required=True, nargs="+")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out if isinstance(a.out, str) else a.out[0])
    if a.cmd == "run":
        starts = json.load(open(a.starts))["starts"][:a.limit]
        model = resolve_model(a.model)
        info = evaluate(model, os.path.basename(out), starts, os.path.dirname(out), a.n_denoise, a.seed_base,
                        n_steps=a.n_steps, keep_frames=a.keep_frames)
        print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1))
    else:
        from src.eval import harness_report as hr
        outs = [os.path.abspath(o) for o in a.out]
        for o in outs:
            hr.summarize(os.path.dirname(o), os.path.basename(o))
        if len(outs) > 1:
            hr.compare(outs)


if __name__ == "__main__":
    main()
