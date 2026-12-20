"""Dataset scoreboard: python -m src.data.score <folder> [--quick] [--name NAME] [--out md]

Prints targets 1-6 of project/specs/dataset.md section 5 with pass/fail flags and one markdown table row."""
from __future__ import annotations

import argparse
import os

import numpy as np

from src.data import format as fmt
from src.data.events import detect_events
from src.data.loader import find_episodes, split_report
from src.data.sensitivity import BASELINE, action_sensitivity

TARGET_HOURS, TARGET_ACTION_PCT, STAGE_WELL_PCT, STAGE_MISSING_PCT = 20.0, 5.0, 5.0, 1.0
BRAKE_ACTION_PCT = 3.0  # iter-3 D5: brake actions 4/5/6 floor 3 %, other actions 5 %
BASELINE_JSON = os.path.join(os.path.dirname(__file__), "baseline.json")
PASS_DROP_DB = 0.5  # the one pass constant: full-recipe 3-seed mean drop >= 0.5 dB (user decision 2026-12-20; ratio rule dropped)


def load_baseline(quick: bool) -> float:
    """Recipe-measured baseline drop (dB) of a trial-style, mostly-FIRE dataset; calibrated in spec section 8."""
    import json
    try:
        with open(BASELINE_JSON) as f:
            d = json.load(f)
        return float(d["quick" if quick else "full"]["drop_db"])
    except (OSError, KeyError, TypeError, ValueError):
        return BASELINE["drop_db"]


def drop_threshold(quick: bool) -> float:
    """PASS = drop >= PASS_DROP_DB (absolute). The baseline is reference only. `quick` is accepted for API stability."""
    return PASS_DROP_DB
HEADER = ("| name | hours | frames | min action % | stage shares (day/snow/dusk/night/fog) | overtakes/h | crashes/h | "
          "brake/h | swerve/h | split ok | PSNR true | PSNR shuffled | drop dB |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def action_target(i: int) -> float:
    return BRAKE_ACTION_PCT if i in (4, 5, 6) else TARGET_ACTION_PCT


def flag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def collect(paths, test_fraction: float = 0.1, split_seed: int = 0) -> dict:
    """Targets 1-5 from the episode files. Duplicate episodes (same content hash) are counted once."""
    split = split_report(paths, test_fraction, split_seed) if paths else None
    dup = {a for a, _ in split["duplicates_dropped"]} if split else set()
    n_total = len(paths)
    paths = [p for p in paths if p not in dup]
    n_steps, acts = 0, np.zeros(fmt.N_ACTIONS, np.int64)
    stages = np.zeros(len(fmt.STAGE_NAMES), np.int64)
    ev = {k: 0 for k in ("overtakes", "passed", "crashes", "braking", "swerving")}
    sources: dict[str, set] = {k: set() for k in ev}
    lens = []
    for p in paths:
        ep = fmt.read_episode(p)
        if ep["frames"].shape[1] != fmt.SIZE:
            raise ValueError(f"{p}: size {ep['frames'].shape[1]} != {fmt.SIZE}; the scoreboard accepts only 64x64")
        T = len(ep["actions"])
        n_steps += T
        lens.append(T)
        acts += np.bincount(ep["actions"].astype(np.int64), minlength=fmt.N_ACTIONS)
        stages += np.bincount(ep["stages"].astype(np.int64), minlength=len(fmt.STAGE_NAMES))
        for k, v in detect_events(ep).items():
            ev[k] += v["count"]
            sources[k].add(v["source"])
    hours = n_steps / fmt.STEPS_PER_SECOND / 3600
    return dict(n_episodes=len(paths), n_files=n_total, n_duplicates=len(dup), event_sources={k: sorted(v) for k, v in sources.items()}, frames=n_steps, hours=hours, episode_len=lens, action_counts=acts,
                action_pct=100 * acts / max(acts.sum(), 1), stage_pct=100 * stages / max(stages.sum(), 1),
                events=ev, events_per_hour={k: (v / hours if hours else 0.0) for k, v in ev.items()},
                split=split)


def score_folder(folder: str, quick: bool = False, name: str | None = None, steps: int | None = None,
                 device: str | None = None, test_fraction: float = 0.1, seed: int = 0) -> dict:
    paths = find_episodes(folder)
    if not paths:
        raise SystemExit(f"no .npz episodes under {folder}")
    r = collect(paths, test_fraction, 0)
    r["name"] = name or os.path.basename(os.path.normpath(folder))
    r["sens"] = action_sensitivity(paths, quick=quick, seed=seed, device=device, steps=steps, test_fraction=test_fraction)
    r["quick"] = quick
    return r


def report(r: dict) -> str:
    L = [f"== {r['name']}: {r['n_episodes']} episodes ==", ""]
    h = r["hours"]
    if r["n_duplicates"]:
        L.append(f"    NOTE: {r['n_duplicates']} duplicate episodes (identical content hash) of {r['n_files']} files counted once")
    L.append(f"[1] hours/frames: {h:.2f} h, {r['frames']} frames (agent steps; 15/s)  target >= {TARGET_HOURS:g} h: "
             f"{flag(h >= TARGET_HOURS)}")
    el = r["episode_len"]
    L.append(f"    episode length steps: min {min(el)} / median {int(np.median(el))} / max {max(el)}")
    L.append("[2] action histogram (target >= 5%, brakes 4/5/6 >= 3%):")
    for i, nm in enumerate(fmt.ACTION_NAMES):
        L.append(f"    {i} {nm:<10} {r['action_pct'][i]:6.2f}%  {flag(r['action_pct'][i] >= action_target(i))}")
    L.append("[3] stage share of frames (well covered >= 5%, missing < 1%):")
    for i, nm in enumerate(fmt.STAGE_NAMES):
        p = r["stage_pct"][i]
        st = "OK" if p >= STAGE_WELL_PCT else ("MISSING" if p < STAGE_MISSING_PCT else "THIN")
        L.append(f"    {nm:<6} {p:6.2f}%  {st}")
    L.append("[4] events per hour (info, no threshold):")
    for k, v in r["events_per_hour"].items():
        L.append(f"    {k:<9} {v:8.1f}/h  ({r['events'][k]} total, source: {'/'.join(r['event_sources'][k])})")
    sp = r["split"]
    L.append(f"[5] split (whole episodes, test_fraction={sp['test_fraction']}, seed={sp['seed']}): train {sp['n_train']} eps / "
             f"test {sp['n_test']} eps; missing stages in test: {sp['stages_missing_in_test'] or 'none'}; "
             f"present: {sp['stages_present']}; test per policy {sp['test_per_policy']}  {flag(sp['ok'])}")
    for w in sp["warnings"]:
        L.append(f"    WARNING: {w}")
    s = r["sens"]
    thr = drop_threshold(r.get("quick", True))
    L.append(f"[6] action sensitivity ({s['steps']} steps x {s['n_seeds']} seeds, {s['seconds']:.0f}s, {s['n_params']} params, "
             f"{s['n_train_episodes']} train / {s['n_test_episodes']} test eps {s['test_policies']}, {s['n_eval_windows']} windows):")
    L.append(f"    PSNR true {pm(s, 'psnr_true')}, shuffled {pm(s, 'psnr_shuffled')}, drop {pm(s, 'drop_db')} dB; "
             f"PASS needs drop >= {thr:.2f} dB (absolute; trial-style baseline for reference {load_baseline(r.get('quick', True)):.2f} dB)  "
             f"{flag(s['drop_db'] >= thr)}")
    L += ["", HEADER, row(r)]
    return "\n".join(L)


def pm(s: dict, k: str) -> str:
    return f"{s[k]:.2f}+-{s[k + '_std']:.2f}"


def row(r: dict) -> str:
    sp, s, e = r["split"], r["sens"], r["events_per_hour"]
    shares = "/".join(f"{p:.0f}" for p in r["stage_pct"])
    return (f"| {r['name']} | {r['hours']:.2f} | {r['frames']} | {r['action_pct'].min():.1f} | {shares} | "
            f"{e['overtakes']:.0f} | {e['crashes']:.0f} | {e['braking']:.0f} | {e['swerving']:.0f} | "
            f"{'yes' if sp['ok'] else 'NO'} | {pm(s, 'psnr_true')} | {pm(s, 'psnr_shuffled')} | {pm(s, 'drop_db')} |")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m src.data.score")
    ap.add_argument("folder")
    ap.add_argument("--quick", action="store_true", help="shorter sensitivity recipe (600 steps instead of 3000)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None, help="markdown file to append the table row to (header written if new)")
    ap.add_argument("--steps", type=int, default=None, help="override sensitivity steps (testing only; not comparable)")
    ap.add_argument("--device", default="auto", help="auto = mps if available else cpu")
    ap.add_argument("--test-fraction", type=float, default=0.1)
    a = ap.parse_args(argv)
    dev = a.device
    if dev == "auto":
        import torch
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    r = score_folder(a.folder, a.quick, a.name, a.steps, dev, a.test_fraction)
    print(report(r))
    if a.out:
        new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
        with open(a.out, "a") as f:
            f.write((HEADER + "\n") if new else "")
            f.write(row(r) + "\n")


if __name__ == "__main__":
    main()
