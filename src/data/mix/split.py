"""M1 frozen split / manifest builder (internal task; design: internal notes).

Writes a manifest (default <data-root>/splits/m1_final.json) that assigns every episode of every track to one split:
train / val / test / explorer_val / unused. The .npz files are never copied or changed.

    python -m src.data.mix.split --data-root data [--out data/splits/m1_final.json] [--seed 0] [--track NAME=FOLDER ...]

Rules (all deterministic given the inputs and --seed):
* Dedupe by content hash across tracks (first track in the order v4, hybrid, explorers, extras, v3 wins; dropped ones are
  listed under "dropped_duplicates").
* Main test = N_TEST (40) whole episodes: one explorer episode per explorer track slot (explorer_yuvraj, explorer_adnan;
  the Adnan slot is "pending" while his folder is not given) + the rest expert episodes split between the expert tracks
  by track HOURS (largest remainder). Tracks with a frozen split (v4) draw test/val ONLY from its frozen "test" list.
  Other expert tracks (hybrid) are stratified over their sub-folders (proportional to hours, >= 1 each).
* val = rest of the frozen v4 list + N_OTHER_VAL (10) stratified episodes of the other expert tracks; explorer_val = one
  explorer episode per explorer slot, distinct from the test one. train = everything else of the blend tracks. v3 = unused.
* The union of test episodes must contain every stage present in the data; otherwise episodes are swapped deterministically.
* Hard checks: no frozen v4 test episode in train, no episode in two splits, no duplicate hash among kept episodes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from collections import defaultdict

import numpy as np

from src.data import format as fmt
from src.data.loader import _hash_key, find_episodes, STAGE_MIN_SHARE

M1_DATASET_VERSION = "m1-v1"
N_TEST = 40
N_EXPLORER_SLOTS = 2          # one test slot per half (explorer_yuvraj, explorer_adnan)
N_OTHER_VAL = 10              # val episodes of the expert tracks without a frozen split (hybrid)
SPLITS = ("train", "val", "test", "explorer_val", "unused")
DEFAULT_TRACKS = {"v4": "adnan/scripted_v4", "hybrid": "yuvraj_ref", "explorer_yuvraj": "yuvraj_explorer_ref",
                  "v3_excluded": "adnan/scripted_v3"}
FROZEN_FILES = {"v4": "adnan/scripted_v4/split_98_22_30.json"}  # relative to the data root
UNUSED_TRACKS = ("v3_excluded",)
PENDING_EXPLORERS = ("explorer_adnan",)
DEFAULT_CANDIDATES = {"explorer_yuvraj": "internal notes"}
EXPLORER_FALLBACK_FRACTION = 0.07


def is_explorer(name: str) -> bool:
    return name.startswith("explorer")


def track_order(names) -> list[str]:
    base = ["v4", "hybrid", "explorer_yuvraj", "explorer_adnan"]
    names = list(names)
    head = [n for n in base if n in names]
    mid = sorted(n for n in names if n not in base and n not in UNUSED_TRACKS)
    tail = [n for n in UNUSED_TRACKS if n in names]
    return head + mid + tail


def largest_remainder(weights: dict, total: int, caps: dict | None = None, min_one: bool = False) -> dict:
    """Integer shares of `total` proportional to `weights` (largest remainder, ties by key). Optional per-key caps
    (excess moves to the next largest remainder) and min_one (every key gets >= 1 when total >= number of keys)."""
    keys = sorted(weights)
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    caps = caps or {}
    cap = {k: caps.get(k, total) for k in keys}
    total = min(total, sum(cap.values()))
    W = float(sum(weights.values())) or 1.0
    want = {k: total * weights[k] / W for k in keys}
    out = {k: min(int(want[k]), cap[k]) for k in keys}
    if min_one and total >= len(keys):
        for k in keys:
            if out[k] == 0 and cap[k] > 0:
                out[k] = 1
        while sum(out.values()) > total:  # take back from the largest share
            k = max((q for q in keys if out[q] > 1), key=lambda q: (out[q] - want[q], q))
            out[k] -= 1
    order = sorted(keys, key=lambda k: (-(want[k] - int(want[k])), k))
    while sum(out.values()) < total:
        grew = False
        for k in order:
            if sum(out.values()) >= total:
                break
            if out[k] < cap[k]:
                out[k] += 1
                grew = True
        if not grew:
            break
    return out


def hours_of(n_steps: int, frameskip: int = fmt.FRAMESKIP) -> float:
    return n_steps * frameskip / 60.0 / 3600.0


def _scan(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        ep = dict(actions=z["actions"], frames=z["frames"])
        st = z["stages"]
        fs = fmt.FRAMESKIP
        if "settings" in z.files:
            try:
                fs = int(json.loads(str(z["settings"])).get("frameskip", fs))
            except (ValueError, TypeError):
                pass
    cnt = np.bincount(st.astype(np.int64), minlength=len(fmt.STAGE_NAMES))
    stages = sorted(int(s) for s in np.nonzero(cnt >= STAGE_MIN_SHARE * max(len(st), 1))[0])
    return dict(content_hash=fmt.content_hash(ep), n_steps=int(len(ep["actions"])), frameskip=fs, stages=stages)


def _rank(seed: int, rel: str) -> str:
    return _hash_key(seed, rel)


def _pick(cands: list[dict], n: int, seed: int) -> list[dict]:
    """n episodes from cands, stratified over `stratum` (hours-proportional, >= 1 each), hash order inside a stratum."""
    if n <= 0 or not cands:
        return []
    by = defaultdict(list)
    for e in cands:
        by[e["stratum"]].append(e)
    hrs = {s: sum(e["hours"] for e in v) for s, v in by.items()}
    q = largest_remainder(hrs, min(n, len(cands)), caps={s: len(v) for s, v in by.items()}, min_one=True)
    out = []
    for s in sorted(by):
        out += sorted(by[s], key=lambda e: _rank(seed, e["path"]))[:q[s]]
    return out


def _read_candidates(file: str, track_dir: str, root: str) -> list[str]:
    """Ordered candidate rel paths from an explorer_test_candidates.json (tolerant: list, or dict with test/val/candidates)."""
    with open(file) as f:
        d = json.load(f)
    if isinstance(d, dict):
        seq = []
        for k in ("test_candidates", "test", "val", "candidates", "explorer_val"):
            if isinstance(d.get(k), list):
                seq += d[k]
        if not seq:
            seq = [x for v in d.values() if isinstance(v, list) for x in v]
    else:
        seq = d
    out = []
    for x in seq:
        p = x.get("path") if isinstance(x, dict) else x
        if not isinstance(p, str):
            continue
        for base in (os.path.join(root, track_dir), root):
            if os.path.exists(os.path.join(base, p)):
                out.append(os.path.relpath(os.path.join(base, p), root))
                break
    return out


def build_manifest(data_root: str, tracks: dict | None = None, seed: int = 0, frozen: dict | None = None,
                   candidates: dict | None = None, n_test: int = N_TEST, n_other_val: int = N_OTHER_VAL,
                   created: str | None = None, quiet: bool = True) -> dict:
    """tracks: {name: folder relative to data_root}. frozen: {track: {"test": [rel to the track folder], ...}} (default:
    FROZEN_FILES under data_root, when present). candidates: {explorer track: json file}. Returns the manifest dict."""
    tracks = dict(DEFAULT_TRACKS if tracks is None else tracks)
    root = os.path.abspath(data_root)
    if frozen is None:
        frozen = {}
        for t, rel in FROZEN_FILES.items():
            fp = os.path.join(root, rel)
            if t in tracks and os.path.exists(fp):
                with open(fp) as f:
                    frozen[t] = json.load(f)
    cand_files = dict(candidates) if candidates is not None else {k: v for k, v in DEFAULT_CANDIDATES.items()}
    names = track_order(tracks)
    pending = [t for t in PENDING_EXPLORERS if t not in tracks]
    # 1. scan + dedupe
    eps, dropped, seen = [], [], {}
    for t in names:
        tdir = tracks[t]
        for p in find_episodes(os.path.join(root, tdir)):
            rel = os.path.relpath(p, root)
            sub = os.path.relpath(p, os.path.join(root, tdir)).split(os.sep)
            m = _scan(p)
            if m["content_hash"] in seen:
                dropped.append(dict(path=rel, track=t, duplicate_of=seen[m["content_hash"]]))
                continue
            seen[m["content_hash"]] = rel
            eps.append(dict(track=t, path=rel, content_hash=m["content_hash"], n_steps=m["n_steps"], split=None,
                            stratum=sub[0] if len(sub) > 1 else "", hours=hours_of(m["n_steps"], m["frameskip"]),
                            stages=m["stages"]))
    by_track = {t: [e for e in eps if e["track"] == t] for t in names}
    blend_tracks = [t for t in names if t not in UNUSED_TRACKS]
    expert = [t for t in blend_tracks if not is_explorer(t)]
    explorer = [t for t in blend_tracks if is_explorer(t)]
    for e in eps:
        if e["track"] in UNUSED_TRACKS:
            e["split"] = "unused"
    thours = {t: sum(e["hours"] for e in by_track[t]) for t in names}
    # frozen eligibility
    frozen_test = {}
    for t in expert:
        if t in frozen:
            fz = {os.path.normpath(os.path.join(tracks[t], p)) for p in frozen[t]["test"]}
            frozen_test[t] = fz
    eligible = {t: [e for e in by_track[t] if (t not in frozen_test or e["path"] in frozen_test[t])] for t in expert}
    # 2. expert test quotas by track hours
    n_slots = N_EXPLORER_SLOTS if (explorer or pending) else 0
    n_expert_test = n_test - n_slots
    quota = largest_remainder({t: thours[t] for t in expert}, n_expert_test,
                              caps={t: len(eligible[t]) for t in expert})
    test_eps = {t: _pick(eligible[t], quota[t], seed) for t in expert}
    # 3. stage coverage by swapping
    present = set().union(*(set(e["stages"]) for e in eps if e["track"] in blend_tracks)) if eps else set()
    # explorers (test + explorer_val)
    ex_test, ex_val = {}, {}
    for t in explorer:
        ranked = sorted(by_track[t], key=lambda e: _rank(seed, e["path"]))
        cl = []
        if t in cand_files and cand_files[t] and os.path.exists(cand_files[t]):
            cl = _read_candidates(cand_files[t], tracks[t], root)
        known = {e["path"]: e for e in by_track[t]}
        cl = sorted((known[c] for c in cl if c in known), key=lambda e: _rank(seed, e["path"]))
        if not cl and len(ranked) >= 2:  # no candidates file: >= 1 per sub-folder, 7% of the episodes, hash-ranked
            firsts = [next(e for e in ranked if e["stratum"] == st) for st in sorted({e["stratum"] for e in ranked})]
            extra = [e for e in ranked if e not in firsts][:max(0, round(EXPLORER_FALLBACK_FRACTION * len(ranked)) - len(firsts))]
            cl = sorted(firsts + extra, key=lambda e: _rank(seed, e["path"]))
        if cl:
            ex_test[t] = cl[0]
            alt = [e for e in cl[1:] if e["stratum"] != cl[0]["stratum"]] or cl[1:] or [e for e in ranked if e is not cl[0]]
            ex_val[t] = alt[0] if alt else None
        elif ranked:
            ex_test[t], ex_val[t] = ranked[0], (ranked[1] if len(ranked) > 1 else None)
    main_test = lambda: [e for t in expert for e in test_eps[t]] + list(ex_test.values())
    covered = lambda lst: set().union(*(set(e["stages"]) for e in lst)) if lst else set()
    for _ in range(20):
        miss = sorted(present - covered(main_test()))
        if not miss:
            break
        s = miss[0]
        done = False
        for t in expert:
            cur = test_eps[t]
            chosen = {e["path"] for e in cur}
            for cand in sorted((e for e in eligible[t] if s in e["stages"] and e["path"] not in chosen),
                               key=lambda e: _rank(seed, e["path"])):
                for out in sorted((e for e in cur if e["stratum"] == cand["stratum"]), key=lambda e: _rank(seed, e["path"])):
                    new = [x for x in cur if x is not out] + [cand]
                    rest = [e for tt in expert for e in (new if tt == t else test_eps[tt])] + list(ex_test.values())
                    if covered(rest) >= covered(main_test()) | {s}:
                        test_eps[t] = new
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if not done:
            raise RuntimeError(f"cannot cover stage {fmt.STAGE_NAMES[s]} in the test split by swapping")
    test_paths = {e["path"] for e in main_test()}
    for e in main_test():
        e["split"] = "test"
    for t, e in ex_val.items():
        if e is not None:
            e["split"] = "explorer_val"
    # 4. val
    for t in expert:
        if t in frozen_test:
            for e in eligible[t]:
                if e["path"] not in test_paths:
                    e["split"] = "val"
    other = [t for t in expert if t not in frozen_test]
    vq = largest_remainder({t: thours[t] for t in other}, n_other_val,
                           caps={t: sum(e["split"] is None for e in by_track[t]) for t in other})
    for t in other:
        for e in _pick([e for e in by_track[t] if e["split"] is None], vq[t], seed):
            e["split"] = "val"
    for e in eps:
        if e["split"] is None:
            e["split"] = "train"
    # 5. hard checks
    paths = [e["path"] for e in eps]
    assert len(paths) == len(set(paths)), "episode listed twice"
    assert len({e["content_hash"] for e in eps}) == len(eps), "duplicate content hash survived"
    for t, fz in frozen_test.items():
        bad = [e["path"] for e in by_track[t] if e["split"] == "train" and e["path"] in fz]
        assert not bad, f"frozen {t} test episodes in train: {bad[:3]}"
    assert covered([e for e in eps if e["split"] == "test"]) >= present, "stage missing from test"
    rows = [dict(track=e["track"], path=e["path"], content_hash=e["content_hash"], n_steps=e["n_steps"],
                 split=e["split"], stratum=e["stratum"], hours=round(e["hours"], 6)) for e in
            sorted(eps, key=lambda e: (names.index(e["track"]), e["path"]))]
    m = dict(version=M1_DATASET_VERSION, seed=seed, created=created or datetime.date.today().isoformat(),
             frameskip=fmt.FRAMESKIP, n_test_target=n_test, tracks={t: tracks[t] for t in names}, pending=pending,
             pending_slots={t: dict(test=1, explorer_val=1) for t in pending},
             dropped_duplicates=dropped, episodes=rows)
    m["counts"], m["hours"] = summarize(m)
    return m


def summarize(m: dict):
    names = list(m["tracks"]) + [t for t in m.get("pending", [])]
    counts = {t: {s: 0 for s in SPLITS} for t in names}
    hours = {t: {s: 0.0 for s in SPLITS} for t in names}
    for e in m["episodes"]:
        counts[e["track"]][e["split"]] += 1
        hours[e["track"]][e["split"]] += e.get("hours", hours_of(e["n_steps"]))
    for t in names:
        hours[t] = {s: round(h, 3) for s, h in hours[t].items()}
        counts[t]["total"] = sum(counts[t][s] for s in SPLITS)
        hours[t]["total"] = round(sum(hours[t][s] for s in SPLITS), 3)
    return counts, hours


def save_manifest(m: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(m, f, indent=1)


def load_manifest(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def manifest_paths(m: dict, data_root: str, split: str | None = None, tracks=None) -> list[str]:
    """Absolute paths of the episodes with the given split (and in the given tracks), manifest order."""
    return [os.path.join(data_root, e["path"]) for e in m["episodes"]
            if (split is None or e["split"] == split) and (tracks is None or e["track"] in tracks)]


def format_table(m: dict) -> str:
    cols = list(SPLITS) + ["total"]
    lines = [f"manifest {m['version']} seed={m['seed']} pending={m['pending']}",
             f"{'track':<18}" + "".join(f"{c:>16}" for c in cols)]
    for t in m["counts"]:
        lines.append(f"{t:<18}" + "".join(f"{m['counts'][t][c]:>6} {m['hours'][t][c]:>7.2f}h " for c in cols))
    lines.append("(each cell: episodes, hours)")
    if m["dropped_duplicates"]:
        lines.append(f"dropped duplicates: {len(m['dropped_duplicates'])}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=None, help="default <data-root>/splits/m1_final.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--track", action="append", default=[], metavar="NAME=FOLDER",
                    help="extra/override track, folder relative to data-root (or absolute)")
    ap.add_argument("--explorer-candidates", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--created", default=None)
    a = ap.parse_args(argv)
    tracks = dict(DEFAULT_TRACKS)
    root = os.path.abspath(a.data_root)
    for s in a.track:
        n, _, f = s.partition("=")
        if os.path.isdir(os.path.join(root, f)):
            tracks[n] = os.path.normpath(f)
        elif os.path.isdir(f):
            tracks[n] = os.path.relpath(os.path.abspath(f), root)
        else:
            ap.error(f"--track {s}: folder not found (relative to data-root or cwd)")
    cands = dict(DEFAULT_CANDIDATES)
    for s in a.explorer_candidates:
        n, _, f = s.partition("=")
        cands[n] = f
    tracks = {t: f for t, f in tracks.items() if os.path.isdir(os.path.join(root, f))}  # missing default folders skipped
    m = build_manifest(a.data_root, tracks, a.seed, candidates=cands, created=a.created)
    out = a.out or os.path.join(a.data_root, "splits", "m1_final.json")
    save_manifest(m, out)
    print(format_table(m))
    print("wrote", out)


if __name__ == "__main__":
    main()
