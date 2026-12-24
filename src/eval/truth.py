"""Ground truth for harness rollouts: stored frames/actions + exact per-frame labels from an ALE replay (every=1).
load_truth(episode_path) -> dict(frames (T+1,64,64,3) u8, actions (T,), speed, player_x, stage, car_grid (T+1,12), ram_speed)
Cache: <NWM_RUNS_ROOT>/m3/harness/truth/<track>__<name>.npz (git-ignored), checked against the episode content hash.
CLI: python -m src.eval.truth --workers 8   (--starts defaults to the packaged src/eval/starts/m3_starts.json)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from src.eval.paths import STARTS_M3

CACHE_VERSION = 1


def runs_root() -> str:
    from src.eval.reader_calib import runs_root as rr
    return rr()


def cache_path(episode_path: str) -> str:
    key = hashlib.sha1(episode_path.encode()).hexdigest()[:8]
    return os.path.join(runs_root(), "m3", "harness", "truth", f"{os.path.basename(episode_path)[:-4]}_{key}.npz")


def _file_sha1(p: str) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def compute_truth(episode_path: str) -> dict:
    from src.data import format as fmt
    from src.eval import state_labels as sl
    full = sl.resolve(episode_path)
    ep = fmt.read_episode(full)
    lab = sl.labels_for_episode(episode_path, every=1)
    n = len(ep["frames"])
    assert len(lab["speed"]) == n, (len(lab["speed"]), n)
    return dict(frames=np.asarray(ep["frames"], np.uint8), actions=np.asarray(ep["actions"], np.int64),
                speed=lab["speed"], player_x=lab["player_x"], stage=lab["stage"], car_grid=lab["car_grid"],
                ram_speed=np.asarray(ep["ram_speed"], np.uint8) if "ram_speed" in ep else lab["speed"],
                src_sha1=np.str_(_file_sha1(full)), cache_version=np.int32(CACHE_VERSION))


def load_truth(episode_path: str, cache: bool = True) -> dict:
    from src.eval import state_labels as sl
    cp = cache_path(episode_path)
    if cache and os.path.exists(cp):
        with np.load(cp) as z:
            d = {k: z[k] for k in z.files}
        if int(d.get("cache_version", -1)) == CACHE_VERSION and str(d["src_sha1"]) == _file_sha1(sl.resolve(episode_path)):
            return d
    d = compute_truth(episode_path)
    if cache:
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        tmp = cp[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **d)
        os.replace(tmp, cp)
    return d


def _one(p):
    load_truth(p)
    return p


def precompute(paths, workers: int = 4) -> None:
    paths = sorted(set(paths))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, p in enumerate(pool.imap_unordered(_one, paths)):
                print(f"[{i + 1}/{len(paths)}] {p}", flush=True)
    else:
        for i, p in enumerate(paths):
            _one(p)
            print(f"[{i + 1}/{len(paths)}] {p}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    precompute([s["path"] for s in json.load(open(a.starts))["starts"]], a.workers)


if __name__ == "__main__":
    main()
