"""Blend comparison with a FROZEN test list (internal task; gate of the M1 mix designer).

    python -m src.data.mix.compare --manifest data/splits/m1_final.json --data-root data \
        --blend D=v4+hybrid --blend B=v4+hybrid+explorer_yuvraj --k 24 --seeds 3 --steps 3000 --out DIR [--device cpu]

For every blend: K train episodes are drawn from the blend's TRAIN entries, per-track counts proportional to each track's
train HOURS (largest remainder, seeded), uniform inside a track (stratified over sub-folders). The fixed tiny-CNN recipe
(sensitivity.TinyNet, same training loop and eval-window rule as sensitivity._run_seed) is trained per seed; evaluation uses
the same frozen test windows for every blend: the main test set (split == "test"), (a) its expert-only subset, (b) the
explorer_val episodes. Each dataset is built once, so the eval window index set never depends on the blend.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from src.data.loader import EnduroWindows
from src.data.mix.split import _rank, is_explorer, largest_remainder, load_manifest, manifest_paths
from src.data.sensitivity import BATCH, CONTEXT, LR, N_EVAL, TinyNet, _batch, _psnr, n_params

GATE_DB = 0.5


def draw_train(manifest: dict, blend: list[str], k: int, seed: int) -> tuple[list[dict], list[str]]:
    """K train entries for a blend. Returns (entries, warnings). Empty/pending tracks warn and are skipped."""
    warns = []
    avail = {}
    for t in blend:
        es = [e for e in manifest["episodes"] if e["track"] == t and e["split"] == "train"]
        if not es:
            why = "pending" if t in manifest.get("pending", []) else "has no train episodes"
            warns.append(f"track {t} {why}: skipped in this blend")
            continue
        avail[t] = es
    if not avail:
        return [], warns
    hrs = {t: sum(e["hours"] for e in v) for t, v in avail.items()}
    q = largest_remainder(hrs, k, caps={t: len(v) for t, v in avail.items()})
    out = []
    for t, v in avail.items():
        by = defaultdict(list)
        for e in v:
            by[e["stratum"]].append(e)
        for s in by:
            by[s].sort(key=lambda e: _rank(seed, e["path"]))
        sh = largest_remainder({s: sum(e["hours"] for e in x) for s, x in by.items()}, q[t],
                               caps={s: len(x) for s, x in by.items()})
        for s in sorted(by):
            out += by[s][:sh[s]]
    return out, warns


def _train_eval(dtr, dtes: dict, seed: int, steps: int, device, n_eval: int) -> dict:
    """Same training and eval-window rule as sensitivity._run_seed, but one model is evaluated on several test sets.
    For the first test set the numbers are identical to _run_seed (checked in the tests)."""
    torch.manual_seed(seed)
    model = TinyNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(dtr), (BATCH,), generator=g)
        past, act, nxt = _batch(dtr, idx, device)
        loss = F.mse_loss(model(past, act), nxt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    res = {}
    for name, dte in dtes.items():
        if dte is None or len(dte) == 0:
            res[name] = None
            continue
        n = min(n_eval, len(dte))
        eidx = torch.randperm(len(dte), generator=torch.Generator().manual_seed(seed + 1))[:n]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 2))
        pt, ps = [], []
        with torch.no_grad():
            for s in range(0, n, 128):
                past, act, nxt = _batch(dte, eidx[s:s + 128], device)
                pt.append(_psnr(model(past, act), nxt))
                sh = _batch(dte, eidx[perm[s:s + 128]], device)[1]
                ps.append(_psnr(model(past, sh), nxt))
        t, s_ = torch.cat(pt).mean().item(), torch.cat(ps).mean().item()
        res[name] = dict(psnr_true=t, psnr_shuffled=s_, drop_db=t - s_, n_windows=n)
    res["n_params"] = n_params(model)
    return res


def _agg(per: list) -> dict | None:
    per = [r for r in per if r is not None]
    if not per:
        return None
    out = dict(n_windows=per[0]["n_windows"], per_seed=per)
    for k in ("psnr_true", "psnr_shuffled", "drop_db"):
        a = np.array([r[k] for r in per])
        out[k], out[k + "_std"] = float(a.mean()), float(a.std())
    return out


def resolve_device(device=None) -> str:
    """None/"auto" -> mps if available else cpu (as score.py)."""
    if device in (None, "auto"):
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return str(device)


def _compare_sets(train_lists: dict, dtes: dict, n_seeds: int, steps: int, device, size: int, n_eval: int) -> dict:
    """THE training/eval code path. train_lists {name: [paths]}, dtes {set name: EnduroWindows | None} (built once, shared).
    -> {name: {set name: aggregate | None, n_params, n_train_windows, seconds}}."""
    out = {}
    dev = torch.device(resolve_device(device))
    for name, paths in train_lists.items():
        t0 = time.time()
        dtr = EnduroWindows([str(p) for p in paths], CONTEXT, size=size, cache=True)
        if len(dtr) == 0:
            raise ValueError(f"{name}: no train windows")
        runs = [_train_eval(dtr, dtes, 10 * i, steps, dev, n_eval) for i in range(n_seeds)]
        r = {key: _agg([x[key] for x in runs]) for key in dtes}
        r.update(n_params=runs[0]["n_params"], n_train_windows=len(dtr), seconds=time.time() - t0)
        out[name] = r
    return out


def compare_lists(train_lists: dict, test_paths: list, seeds: int = 3, steps: int = 3000, device=None,
                  n_eval: int = N_EVAL, size: int = 64) -> dict:
    """Public API. Train the fixed tiny-CNN recipe (sensitivity.TinyNet) once per name and seed on its episode list and
    evaluate every name on the SAME test windows (test dataset built once; the eval window index set depends only on the
    seed and the test set). Model seeds are 0, 10, 20, ... device None/"auto" = mps if available else cpu.
    -> {name: dict(drop_db_per_seed=[...], drop_db_mean, drop_db_std, psnr_true, psnr_true_std, psnr_shuffled,
                   psnr_shuffled_std, psnr_true_per_seed, psnr_shuffled_per_seed, n_windows)}"""
    dte = EnduroWindows([str(p) for p in test_paths], CONTEXT, size=size, cache=True)
    if len(dte) == 0:
        raise ValueError("no test windows")
    res = _compare_sets(train_lists, dict(test=dte), seeds, steps, device, size, n_eval)
    out = {}
    for name, r in res.items():
        a = r["test"]
        out[name] = dict(drop_db_per_seed=[x["drop_db"] for x in a["per_seed"]], drop_db_mean=a["drop_db"],
                         drop_db_std=a["drop_db_std"], psnr_true=a["psnr_true"], psnr_true_std=a["psnr_true_std"],
                         psnr_shuffled=a["psnr_shuffled"], psnr_shuffled_std=a["psnr_shuffled_std"],
                         psnr_true_per_seed=[x["psnr_true"] for x in a["per_seed"]],
                         psnr_shuffled_per_seed=[x["psnr_shuffled"] for x in a["per_seed"]], n_windows=a["n_windows"])
    return out


def run_compare(manifest: dict, data_root: str, blends: dict, k: int = 24, n_seeds: int = 3, steps: int = 3000,
                device: str | None = None, size: int = 64, n_eval: int = N_EVAL, seed: int | None = None, log=print) -> dict:
    seed = manifest["seed"] if seed is None else seed
    ents = {e["path"]: e for e in manifest["episodes"]}
    test_p = manifest_paths(manifest, data_root, "test")
    expert_p = [p for p in test_p if not is_explorer(ents[os.path.relpath(p, data_root)]["track"])]
    val_p = manifest_paths(manifest, data_root, "explorer_val")
    mk = lambda ps: EnduroWindows(ps, CONTEXT, size=size, cache=True) if ps else None
    dtes = dict(main_test=mk(test_p), expert_test=mk(expert_p), explorer_val=mk(val_p))  # built once, shared by all blends
    if dtes["main_test"] is None or len(dtes["main_test"]) == 0:
        raise ValueError("manifest has no test windows")
    out = dict(manifest_version=manifest["version"], k=k, n_seeds=n_seeds, steps=steps, seed=seed, n_eval=n_eval,
               device=resolve_device(device),
               test_episodes=dict(main_test=len(test_p), expert_test=len(expert_p), explorer_val=len(val_p)),
               blends={}, warnings=[])
    for name, tr in blends.items():
        ents_tr, warns = draw_train(manifest, tr, k, seed)
        for w in warns:
            warnings.warn(f"blend {name}: {w}")
            out["warnings"].append(f"{name}: {w}")
        if not ents_tr:
            out["blends"][name] = dict(tracks=tr, skipped="no train episodes")
            continue
        res = _compare_sets({name: [os.path.join(data_root, e["path"]) for e in ents_tr]}, dtes, n_seeds, steps, device,
                            size, n_eval)[name]
        cnt = defaultdict(int)
        for e in ents_tr:
            cnt[e["track"]] += 1
        b = dict(tracks=tr, n_train_episodes=len(ents_tr), train_per_track=dict(cnt),
                 train_hours=round(sum(e["hours"] for e in ents_tr), 3), n_train_windows=res["n_train_windows"],
                 seconds=res["seconds"], n_params=res["n_params"])
        for key in dtes:
            b[key] = res[key]
        out["blends"][name] = b
        log(f"[{name}] {b['train_per_track']} drop_db main={b['main_test']['drop_db']:.3f} +- {b['main_test']['drop_db_std']:.3f} "
            f"({b['seconds']:.0f}s)")
    return out


def gate(result: dict, b: str = "B", d: str = "D") -> dict | None:
    bl = result["blends"]
    if b not in bl or d not in bl or "main_test" not in bl[b] or "main_test" not in bl[d]:
        return None
    mb, md = bl[b]["main_test"], bl[d]["main_test"]
    diff = mb["drop_db"] - md["drop_db"]
    spread = max(mb["drop_db_std"], md["drop_db_std"])  # gain is reported next to its seed spread
    # Gate (user decision 2026-12-23): B > D, and B >= 0.5 dB ABSOLUTE (PASS_DROP_DB), not a required gain.
    return dict(b=b, d=d, diff_db=diff, b_db=mb["drop_db"], spread_db=spread, gain_outside_noise=bool(diff > spread),
                passed=bool(diff > 0 and mb["drop_db"] >= GATE_DB), threshold_db=GATE_DB)


def markdown(result: dict, g: dict | None) -> str:
    L = [f"# Blend comparison (k={result['k']}, seeds={result['n_seeds']}, steps={result['steps']}, manifest "
         f"{result['manifest_version']})", "", f"test episodes: {result['test_episodes']}", "",
         "| blend | train eps | set | psnr_true | psnr_shuffled | drop_db |", "|---|---|---|---|---|---|"]
    for n, b in result["blends"].items():
        if "main_test" not in b:
            L.append(f"| {n} | skipped | | | | |")
            continue
        for key in ("main_test", "expert_test", "explorer_val"):
            r = b[key]
            if r is None:
                L.append(f"| {n} | {b['train_per_track']} | {key} | n/a | n/a | n/a |")
            else:
                L.append(f"| {n} | {b['train_per_track']} | {key} | {r['psnr_true']:.2f} +- {r['psnr_true_std']:.2f} | "
                         f"{r['psnr_shuffled']:.2f} +- {r['psnr_shuffled_std']:.2f} | {r['drop_db']:.3f} +- {r['drop_db_std']:.3f} |")
    if g:
        L += ["", f"GATE ({g['b']} vs {g['d']}, main test drop_db): {g['b']} = {g['b_db']:.3f} dB, gain = {g['diff_db']:+.3f} dB "
              f"(seed spread +- {g['spread_db']:.3f}, {'outside' if g['gain_outside_noise'] else 'INSIDE'} the noise); need gain > 0 and "
              f"{g['b']} >= {g['threshold_db']} dB absolute -> {'PASS' if g['passed'] else 'FAIL'}"]
    else:
        L += ["", "GATE: not evaluated (blend B or D missing)"]
    for w in result["warnings"]:
        L.append(f"- warning: {w}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", default=None, help="default: parent of the manifest's folder")
    ap.add_argument("--blend", action="append", required=True, metavar="NAME=track1+track2")
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", help="auto = mps if available else cpu")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--gate-b", default="B")
    ap.add_argument("--gate-d", default="D")
    a = ap.parse_args(argv)
    m = load_manifest(a.manifest)
    root = a.data_root or os.path.dirname(os.path.dirname(os.path.abspath(a.manifest)))
    blends = {}
    for s in a.blend:
        n, _, t = s.partition("=")
        blends[n] = [x for x in t.split("+") if x]
    res = run_compare(m, root, blends, a.k, a.seeds, a.steps, a.device, a.size)
    g = gate(res, a.gate_b, a.gate_d)
    res["gate"] = g
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    md = markdown(res, g)
    with open(os.path.join(a.out, "compare.md"), "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
