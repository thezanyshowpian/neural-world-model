"""Checks for the explorer data, against the targets of the noisy-explorer brief. Builds on rl/yuvraj/checks.py.
  cheap : integrity, hours, key balance (each key 8-25%), stages, duplicates, rare situations vs the expert tracks, novelty,
          key x situation coverage. Also writes target.json (what is still missing) for the policy to steer by.
  final : cheap + the complete `python -m src.data.score` (3 seeds, keys-matter >= 1.5 dB) + a test-candidate list.
The TinyNet test in between is `python -m src.data.policies.rl.yuvraj.checks <data> <out> --level intermediate`."""
import argparse, glob, json, os, subprocess, sys
import numpy as np

from src.data import format as fmt
from src.data import loader
from src.data.policies.explorer.yuvraj import situations as sit
from src.data.policies.rl.yuvraj import checks as base_checks

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASELINES = [os.path.join(HERE, "baseline_hybrid.json")]
KEY_TARGET = np.array([.0967, .14, .0967, .0967, .0967, .0967, .0967, .14, .14])   # what the controller aims for (sums to 1)
KEY_MIN, KEY_MAX = 8.0, 25.0          # brief target 2, in % of steps
MIN_DROP_DB = 1.5                     # brief target 3
MIN_HOURS = 3.8                       # "about 4 h"
CELL_GOAL = 40                        # samples per (situation, key) cell we try for
CELL_FILLED = 10                      # a cell counts as covered with this many samples
NOVEL_BOX_SHARE = 0.001               # a situation box with < 0.1% of the expert frames is "barely visited"
MIN_NOVELTY = 0.10                    # my own threshold: at least 10% of explorer frames in barely visited boxes
RARE_ALL = ("standing_still", "road_edge", "passed", "crashes", "brake_at_speed", "steer_no_car")


def policy_style(path):
    return json.loads(str(np.load(path)["settings"]))["extra"].get("policy_style", {})


def explorer_stats(data, out):
    """Per episode: cell counts and rare-situation counts the policy kept (cached)."""
    cache_file = os.path.join(out, "explorer_stats.json")
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    for p in base_checks.episodes(data):
        key = os.path.relpath(p, data)
        if key not in cache:
            st = policy_style(p)
            if "cells" in st:
                cache[key] = {"cells": st["cells"], "rare": st["rare"], "kind": st.get("kind"), "style": st.get("main_style")}
    json.dump(cache, open(cache_file, "w"))
    return cache


def load_baselines(paths):
    return [json.load(open(p)) | {"name": os.path.basename(p)} for p in paths if os.path.exists(p)]


def cheap(data, out, baselines=None):
    os.makedirs(out, exist_ok=True)
    by_path, broken = base_checks.cached_stats(data, out)
    stats = list(by_path.values())
    ex = explorer_stats(data, out)
    steps = sum(s["steps"] for s in stats)
    hours = steps / fmt.STEPS_PER_SECOND / 3600
    keys = 100 * np.sum([s["actions"] for s in stats], 0) / max(steps, 1)
    stages = np.sum([s["stages"] for s in stats], 0).astype(float)
    stages = 100 * stages / max(stages.sum(), 1)
    cells = np.sum([e["cells"] for e in ex.values()], 0) if ex else np.zeros(sit.N_CELL)
    rare = {k: sum(e["rare"][k] for e in ex.values()) / max(hours, 1e-9) for k in sit.RARE}
    ev = {k: sum(s["events"][k] for s in stats) / max(hours, 1e-9) for k in base_checks.EVENTS}
    rates = {"standing_still": rare["standing_still"], "road_edge": rare["road_edge"], "passed": ev["passed"],
             "crashes": ev["crashes"], "brake_at_speed": rare["brake_at_speed"], "steer_no_car": rare["steer_no_car"]}
    # key need: positive = too little of that key so far, negative = too much
    share = keys / 100
    key_need = np.clip((KEY_TARGET - share) / KEY_TARGET, -1, 1)
    cell_need = np.clip(1 - cells / CELL_GOAL, 0, 1)
    baselines = load_baselines(DEFAULT_BASELINES if baselines is None else baselines)
    top = {k: max([{**b["rare_per_hour"], **b["events_per_hour"]}[k] for b in baselines] or [1.0]) for k in RARE_ALL}
    rare_need = {k: round(float(np.clip(1 - rates[k] / (1.25 * max(top[k], 1.0)), 0, 1)), 3) for k in RARE_ALL}
    json.dump({"key_need": [round(float(x), 3) for x in key_need], "cell_need": [round(float(x), 2) for x in cell_need],
               "rare_need": rare_need}, open(os.path.join(out, "target.json"), "w"))
    # rare situations and novelty against the expert tracks
    beats = {}
    for b in baselines:
        brates = {**b["rare_per_hour"], **b["events_per_hour"]}
        beats[b["name"]] = {k: rates[k] > brates[k] for k in RARE_ALL}
    boxes = cells.reshape(sit.N_BOX, sit.N_ACT).sum(1)
    novelty, new_cells, base_filled = None, None, None
    if baselines:
        bcells = np.sum([np.array(b["cells"]) for b in baselines], 0)
        bbox = bcells.reshape(sit.N_BOX, sit.N_ACT).sum(1)
        rare_box = bbox / max(bbox.sum(), 1) < NOVEL_BOX_SHARE
        novelty = float(boxes[rare_box].sum() / max(boxes.sum(), 1))
        base_filled = int((bcells >= CELL_FILLED).sum())
        new_cells = int(((cells + bcells >= CELL_FILLED) & (bcells < CELL_FILLED)).sum())
        union = (cells + bcells).reshape(sit.N_BOX, sit.N_ACT).sum(1)
    else:
        union = boxes
    seen = np.nonzero(union)[0]
    emptiest = [sit.box_name(int(i)) + f" ({int(union[i])} frames)" for i in seen[np.argsort(union[seen])][:6]]
    div = base_checks.diversity(stats)
    checks = {
        "1 integrity": not broken,
        f"2 hours >= {MIN_HOURS}": hours >= MIN_HOURS,
        f"3 every key {KEY_MIN:.0f}-{KEY_MAX:.0f}%": bool(((keys >= KEY_MIN) & (keys <= KEY_MAX)).all()),
        "4 every stage >= 5%": bool((stages >= 5).all()),
        "5 no duplicate episodes": len({s["hash"] for s in stats}) == len(stats),
        "6 rare situations beat every expert track": bool(beats) and all(all(v.values()) for v in beats.values()),
        f"7 novelty >= {MIN_NOVELTY:.0%} of frames": novelty is not None and novelty >= MIN_NOVELTY,
    }
    return {"episodes": len(stats), "hours": hours, "key_pct": keys.tolist(), "stage_pct": stages.tolist(),
            "rates_per_hour": rates, "beats": beats, "novelty": novelty, "cells_filled": int((cells >= CELL_FILLED).sum()),
            "cells_filled_expert": base_filled, "new_cells": new_cells, "emptiest": emptiest, "never_seen_boxes":
            int((union == 0).sum()), "broken": broken, "route_overlap": div["route_overlap"], "stopped": div["stopped_share"],
            "kinds": {k: sum(1 for e in ex.values() if e["kind"] == k) for k in ("pure", "anchored")}, "checks": checks}


def summary(r):
    failed = [k for k, v in r["checks"].items() if not v]
    lines = [f"{r['hours']:.2f} h, {r['episodes']} episodes {r['kinds']}: " + ("all checks pass" if not failed else "FAIL " + "; ".join(failed)),
             "  keys %: " + " ".join(f"{a:.1f}" for a in r["key_pct"]) + f"   (need {KEY_MIN:.0f}-{KEY_MAX:.0f})",
             "  stages day/snow/dusk/night/fog %: " + " ".join(f"{a:.0f}" for a in r["stage_pct"]),
             "  per hour: " + ", ".join(f"{k} {v:.0f}" for k, v in r["rates_per_hour"].items())]
    for name, b in r["beats"].items():
        lines.append(f"  beats {name}: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in b.items()))
    if r["novelty"] is not None:
        lines.append(f"  novelty {100 * r['novelty']:.1f}% of frames in boxes the expert barely visits; cells with >= {CELL_FILLED} "
                     f"samples: expert {r['cells_filled_expert']}, explorer {r['cells_filled']}, new from explorer {r['new_cells']} "
                     f"(of {sit.N_CELL}); {r['never_seen_boxes']} of {sit.N_BOX} situation boxes never seen")
    lines.append("  emptiest boxes: " + "; ".join(r["emptiest"]))
    return "\n".join(lines + [f"  BROKEN {b}" for b in r["broken"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--level", choices=["cheap", "final"], default="cheap")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=None, help="shorter TinyNet run, smoke test only")
    ap.add_argument("--baseline", nargs="*", default=None, help="baseline json files (default: my hybrid-track baseline)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = cheap(a.data, a.out, a.baseline)
    if a.level == "cheap":
        text = summary(r)
    else:
        row_file = os.path.join(a.out, "scoreboard_row.md")
        if os.path.exists(row_file):
            os.remove(row_file)
        cmd = [sys.executable, "-m", "src.data.score", a.data, "--device", a.device, "--name", "yuvraj_explorer", "--out", row_file]
        report = subprocess.run(cmd + (["--steps", str(a.steps)] if a.steps else []), check=True, capture_output=True, text=True).stdout
        row = open(row_file).read().strip().splitlines()[-1].split("|")[-2].strip()
        drop = float(row.split("+-")[0])
        r["drop_db"] = drop
        r["checks"][f"8 keys matter: drop >= {MIN_DROP_DB} dB (3 seeds)"] = drop >= MIN_DROP_DB
        paths = base_checks.episodes(a.data)
        train, test = loader.split_episodes(paths, 0.07, 0)
        json.dump({"test_candidates": sorted(os.path.relpath(p, a.data) for p in test), "seed": 0, "test_fraction": 0.07},
                  open(os.path.join(a.out, "explorer_test_candidates.json"), "w"), indent=1)
        base_checks.sample_frames(a.data, os.path.join(a.out, "sample_frames.png"))
        ok = all(r["checks"].values())
        text = (f"QUALITY: {'ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'}\n\n{summary(r)}\n  test candidates: {len(test)} whole "
                f"episodes (explorer_test_candidates.json)\n\n" + "\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in r["checks"].items())
                + f"\n\n(score.py's own hours target of 20 h does not apply to a 4 h track)\n\n" + report)
        open(os.path.join(a.out, "quality_report.txt"), "w").write(text)
    json.dump(r, open(os.path.join(a.out, "latest.json"), "w"), default=float)
    open(os.path.join(a.out, "history.md"), "a").write(f"[{a.level}] {text}\n\n")
    print(text, flush=True)
