"""Staged data checks, built on the team's src/data code.
  cheap        : integrity, action mix, stage coverage, events, duplicates, train/test split, driving diversity
  intermediate : the team's TinyNet action-sensitivity test (full 3000-step recipe, 1 seed)
  final        : the cheap checks, the complete `python -m src.data.score` pipeline (3 seeds) and sample frames"""
import argparse, json, os, subprocess, sys
import numpy as np
from PIL import Image

from src.data import format as fmt
from src.data import loader, score
from src.data.events import detect_events
from src.data.sensitivity import action_sensitivity

_episode_meta = loader.episode_meta        # the original; cached_stats() swaps loader.episode_meta for a cached one
EVENTS = ("overtakes", "passed", "crashes", "braking", "swerving")
MAX_ROUTE_OVERLAP = 0.35   # share of moments at which two episodes are at the same lane position and speed
MIN_LANE_SPREAD = 0.60     # 1.0 = every lane position used equally
MAX_STOPPED = 0.15         # share of frames at (almost) zero speed
MIN_CRASHES_PER_HOUR = 50  # fewer means the driving has become too safe to show collisions
MAX_GROUP_SHARE = 0.45     # no single driver group may dominate the data


def episodes(data):
    return [p for p in loader.find_episodes(data) if not p.endswith(".tmp.npz")]


def episode_stats(path):
    """Everything the cheap checks need from one episode (read once, then cached)."""
    ep = fmt.read_episode(path)            # validates shapes, ranges and version
    frames = ep["frames"]
    if frames.shape[1] != fmt.SIZE or frames[::50].std() < 5:
        raise ValueError(f"bad frames: size {frames.shape[1]}, std {frames[::50].std():.1f}")
    if "ram_speed" not in ep:
        raise ValueError("no ram_speed stored")
    ev = detect_events(ep)
    v = ep["ram_speed"].astype(int)
    x = -ep["ram_player_x"].astype(np.int8).astype(int)
    meta = _episode_meta(path)
    return {"steps": len(ep["actions"]), "cars": float(ep["rewards"].sum()), "policy": meta["policy"],
            "hash": meta["hash"], "meta_stages": sorted(meta["stages"]),
            "actions": np.bincount(ep["actions"].astype(int), minlength=fmt.N_ACTIONS).tolist(),
            "stages": np.bincount(ep["stages"].astype(int), minlength=len(fmt.STAGE_NAMES)).tolist(),
            "events": {k: int(ev[k]["count"]) for k in EVENTS}, "stopped": int((v <= 6).sum()),
            "x_hist": np.histogram(x, bins=16, range=(-48, 48))[0].tolist(),
            "route": [[int(a), int(b)] for a, b in zip(x[::20], v[::20])]}


def cached_stats(data, out):
    """-> ({path: stats}, broken). Also makes the team's split code reuse the cache instead of re-reading frames."""
    os.makedirs(out, exist_ok=True)
    cache_file = os.path.join(out, "episode_stats.json")
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    stats, broken = {}, []
    for p in episodes(data):
        key = os.path.relpath(p, data)
        if key not in cache:
            try:
                cache[key] = episode_stats(p)
            except Exception as e:
                broken.append(f"{key}: {e}")
                continue
        stats[p] = cache[key]
    json.dump(cache, open(cache_file, "w"))
    if not stats:
        raise RuntimeError(f"no valid episodes under {data}: {broken[:3]}")
    orig = getattr(loader.episode_meta, "_orig", loader.episode_meta)

    def cached_meta(p):
        if p not in stats:          # any other folder: fall back to the team's loader
            return orig(p)
        return {"policy": stats[p]["policy"], "hash": stats[p]["hash"], "stages": set(stats[p]["meta_stages"])}

    cached_meta._orig = orig
    loader.episode_meta = cached_meta
    return stats, broken


def diversity(stats):
    rng = np.random.default_rng(0)
    n, same, total = len(stats), 0, 0
    for _ in range(min(600, n * (n - 1) // 2)):
        i, j = rng.choice(n, 2, replace=False)
        a, b = np.array(stats[i]["route"]), np.array(stats[j]["route"])
        m = min(len(a), len(b))
        same += int(((np.abs(a[:m, 0] - b[:m, 0]) <= 4) & (np.abs(a[:m, 1] - b[:m, 1]) <= 5)).sum())
        total += m
    h = np.sum([s["x_hist"] for s in stats], 0).astype(float)
    p = h[h > 0] / h.sum()
    steps = sum(s["steps"] for s in stats)
    return {"route_overlap": same / max(total, 1), "lane_spread": float(-(p * np.log(p)).sum() / np.log(len(h))),
            "stopped_share": sum(s["stopped"] for s in stats) / max(steps, 1)}


def cheap(data, out):
    by_path, broken = cached_stats(data, out)
    stats = list(by_path.values())
    steps = sum(s["steps"] for s in stats)
    hours = steps / fmt.STEPS_PER_SECOND / 3600
    actions = 100 * np.sum([s["actions"] for s in stats], 0) / max(steps, 1)
    stages = np.sum([s["stages"] for s in stats], 0).astype(float)
    stages = 100 * stages / max(stages.sum(), 1)
    events = {k: sum(s["events"][k] for s in stats) / max(hours, 1e-9) for k in EVENTS}
    split = loader.split_report(list(by_path), 0.1, 0)
    div = diversity(stats)
    groups = {}
    for s in stats:
        g = groups.setdefault(s["policy"], {"episodes": 0, "steps": 0, "cars": 0.0, "day2": 0})
        g["episodes"] += 1; g["steps"] += s["steps"]; g["cars"] += s["cars"]; g["day2"] += s["steps"] > 3328
    short = [i for i in range(9) if actions[i] < score.action_target(i)]
    checks = {
        "1 integrity": not broken,
        "2 action distribution": not short,
        "3 stage coverage": bool((stages >= score.STAGE_WELL_PCT).all()),
        "4 events": events["overtakes"] >= 500 and events["crashes"] >= 20 and events["braking"] > 0
                    and events["swerving"] > 0,
        "5 no duplicates": len({s["hash"] for s in stats}) == len(stats),
        "6 train/test split": bool(split["ok"]),
        "diversity: routes differ": div["route_overlap"] <= MAX_ROUTE_OVERLAP,
        "diversity: lanes used": div["lane_spread"] >= MIN_LANE_SPREAD,
        "diversity: not too safe": events["crashes"] >= MIN_CRASHES_PER_HOUR,
        "diversity: not mostly stopped": div["stopped_share"] <= MAX_STOPPED,
        "diversity: no dominant driver": max(g["steps"] for g in groups.values()) <= MAX_GROUP_SHARE * steps,
    }
    return {"episodes": len(stats), "hours": hours, "action_pct": actions.tolist(), "stage_pct": stages.tolist(),
            "events_per_hour": events, "diversity": div, "broken": broken, "test_episodes": split["n_test"],
            "past_day_1": sum(g["day2"] for g in groups.values()) / max(len(stats), 1), "groups": groups,
            "checks": checks}


def summary(r):
    d = r["diversity"]
    failed = [k for k, v in r["checks"].items() if not v]
    return "\n".join([
        f"{r['hours']:.2f} h of play, {r['episodes']} episodes: " + ("all checks pass" if not failed else "FAIL " + ", ".join(failed)),
        "  actions %: " + " ".join(f"{a:.1f}" for a in r["action_pct"]),
        "  stages day/snow/dusk/night/fog %: " + " ".join(f"{a:.0f}" for a in r["stage_pct"]),
        "  events per hour: " + ", ".join(f"{k} {v:.0f}" for k, v in r["events_per_hour"].items()),
        f"  diversity: route overlap {d['route_overlap']:.2f}, lane spread {d['lane_spread']:.2f}, stopped "
        f"{100 * d['stopped_share']:.1f}%, past day 1 {100 * r['past_day_1']:.0f}%, test episodes {r['test_episodes']}",
        "  groups: " + "; ".join(f"{k} {g['episodes']} eps {g['cars'] / g['episodes']:.0f} cars" for k, g in r["groups"].items())]
        + [f"  BROKEN {b}" for b in r["broken"]])


def sample_frames(data, path):
    paths, rng = episodes(data), np.random.default_rng(0)
    rows = []
    for p in rng.choice(len(paths), min(10, len(paths)), replace=False):
        f = fmt.read_episode(paths[p])["frames"]
        rows.append(np.concatenate([f[i] for i in np.linspace(0, len(f) - 1, 10).astype(int)], 1))
    sheet = np.concatenate(rows, 0)
    Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--level", choices=["cheap", "intermediate", "final"], default="cheap")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=None, help="shorter TinyNet run, smoke test only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.level == "cheap":
        r = cheap(a.data, a.out)
        text = summary(r)
        json.dump(r, open(os.path.join(a.out, "latest.json"), "w"), default=float)

    elif a.level == "intermediate":
        by_path, _ = cached_stats(a.data, a.out)
        t = action_sensitivity(list(by_path), device=a.device, n_seeds=1, steps=a.steps)
        hours = sum(s["steps"] for s in by_path.values()) / fmt.STEPS_PER_SECOND / 3600
        t["hours"] = hours
        json.dump(t, open(os.path.join(a.out, "tinynet.json"), "w"), default=float)
        text = (f"TinyNet at {hours:.2f} h: PSNR true {t['psnr_true']:.2f}, shuffled {t['psnr_shuffled']:.2f}, drop "
                f"{t['drop_db']:.2f} dB (final run needs {score.drop_threshold(False):.2f}; 1 seed)")

    else:
        r = cheap(a.data, a.out)
        row_file = os.path.join(a.out, "scoreboard_row.md")
        if os.path.exists(row_file):
            os.remove(row_file)
        cmd = [sys.executable, "-m", "src.data.score", a.data, "--device", a.device, "--name", "yuvraj_hybrid",
               "--out", row_file] + (["--steps", str(a.steps)] if a.steps else [])
        report = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout      # the team's full pipeline
        drop = float(open(row_file).read().strip().splitlines()[-1].split("|")[-2].strip().split("+-")[0])
        r["checks"]["7 TinyNet action sensitivity (3 seeds)"] = drop >= score.drop_threshold(False)
        r["checks"]["at least 20 hours"] = r["hours"] >= score.TARGET_HOURS
        ok = all(r["checks"].values())
        text = (f"QUALITY: {'ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'}\n\n{summary(r)}\n\n"
                + "\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in r["checks"].items()) + "\n\n" + report)
        open(os.path.join(a.out, "quality_report.txt"), "w").write(text)
        sample_frames(a.data, os.path.join(a.out, "sample_frames.png"))
        json.dump(r, open(os.path.join(a.out, "latest.json"), "w"), default=float)
    open(os.path.join(a.out, "history.md"), "a").write(f"[{a.level}] {text}\n\n")
    print(text, flush=True)
