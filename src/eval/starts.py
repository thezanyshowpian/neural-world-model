"""M3 test rollout start points (design: internal notes D2). PROVISIONAL.

select_starts(manifest_path, n_per_stage=6, ctx=16, horizon=900, seed_key="m3-v1") -> dict (JSON-able):
  from the `test` episodes of the live manifest. Candidate start t of an episode for stage s: stored stages[t] == s,
  t >= ctx, t + horizon <= T. Per (episode, stage) the start is the candidate t with the smallest
  sha1(f"{seed_key}:{content_hash}:{stage}:{t}"); per stage the n_per_stage episodes with the smallest
  sha1(f"{seed_key}:{content_hash}:{stage}") win. Everything is keyed on content_hash, so adding or removing an episode
  changes at most one start per stage. Fails loudly if a stage has fewer than n_per_stage candidate episodes
  (distinct episodes are never traded away silently).
Episode paths are manifest-relative (resolved with state_labels.resolve, root = env NWM_DATA_ROOT).
CLI: python -m src.eval.starts --manifest data/splits/m1_final.json --out <path> (default: the packaged src/eval/starts/m3_starts.json)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

import numpy as np

from src.eval.paths import STARTS_M3

STAGE_NAMES = ("day", "snow", "dusk", "night", "fog")


def sha1_str(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _stages_of(path: str) -> np.ndarray:
    from src.eval.state_labels import resolve
    with np.load(resolve(path)) as z:               # only the stages array: frames are not decompressed
        return np.asarray(z["stages"]).astype(int)


def select_starts(manifest_path: str, n_per_stage: int = 6, ctx: int = 16, horizon: int = 900, seed_key: str = "m3-v1",
                  stages_fn=None, split: str = "test") -> dict:
    stages_fn = stages_fn or _stages_of
    man = json.load(open(manifest_path))
    eps = [e for e in man["episodes"] if e["split"] == split]
    # per (stage, episode): the chosen t
    cand = {s: [] for s in range(len(STAGE_NAMES))}
    for e in eps:
        st = stages_fn(e["path"])
        T = len(st) - 1
        ts = np.arange(len(st))
        ok = (ts >= ctx) & (ts + horizon <= T)
        for s in cand:
            tt = ts[ok & (st == s)]
            if len(tt):
                t0 = min(tt.tolist(), key=lambda t: sha1_str(f"{seed_key}:{e['content_hash']}:{s}:{t}"))
                cand[s].append((sha1_str(f"{seed_key}:{e['content_hash']}:{s}"), e, int(t0), T))
    starts = []
    for s, lst in cand.items():
        if len(lst) < n_per_stage:
            raise ValueError(f"stage {s} ({STAGE_NAMES[s]}) has only {len(lst)} candidate episodes, need {n_per_stage}")
        for _, e, t0, T in sorted(lst, key=lambda x: x[0])[:n_per_stage]:
            starts.append(dict(id=f"s{s}_{e['content_hash'][:8]}", stage=s, stage_name=STAGE_NAMES[s], path=e["path"],
                               content_hash=e["content_hash"], t0=t0, T=T, track=e["track"]))
    return dict(version=f"m3-starts-{seed_key}", seed_key=seed_key, ctx=ctx, horizon=horizon, n_per_stage=n_per_stage,
                manifest_version=man.get("version"), manifest_sha1=sha1_file(manifest_path), split=split,
                n_candidate_episodes=len(eps), starts=starts)


def spread(doc: dict) -> dict:
    st = doc["starts"]
    return dict(n=len(st), per_stage=dict(collections.Counter(s["stage_name"] for s in st)),
                per_track=dict(collections.Counter(s["track"] for s in st)),
                n_distinct_episodes=len({s["content_hash"] for s in st}),
                per_stage_distinct_episodes={n: len({s["content_hash"] for s in st if s["stage_name"] == n}) for n in STAGE_NAMES},
                t0_range=[min(s["t0"] for s in st), max(s["t0"] for s in st)])


def load_starts(path: str) -> list:
    return json.load(open(path))["starts"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=STARTS_M3)
    ap.add_argument("--n-per-stage", type=int, default=6)
    a = ap.parse_args(argv)
    from src.eval.state_labels import data_root
    man = a.manifest or os.path.join(data_root(), "splits", "m1_final.json")
    doc = select_starts(man, a.n_per_stage)
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(spread(doc), indent=1))


if __name__ == "__main__":
    main()
