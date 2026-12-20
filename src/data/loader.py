"""Windowed loader and episode-level splits (spec: project/specs/dataset.md section 4)."""
from __future__ import annotations

import glob
import hashlib
import json
import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import format as fmt

STAGE_MIN_SHARE = 0.01  # an episode "has" a stage if >= 1% of its frames are in it


def find_episodes(folder: str) -> list[str]:
    """All episode files under folder (recursive), sorted."""
    return sorted(glob.glob(os.path.join(folder, "**", "*.npz"), recursive=True))


def _episode_id(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _hash_key(seed: int, path: str) -> str:
    return hashlib.sha256(f"{seed}:{_episode_id(path)}".encode()).hexdigest()


def episode_stage_set(path: str) -> set[int]:
    """Stages with >= 1% of the episode's frames."""
    with np.load(path, allow_pickle=False) as z:
        st = z["stages"]
    cnt = np.bincount(st.astype(np.int64), minlength=len(fmt.STAGE_NAMES))
    return {int(s) for s in np.nonzero(cnt >= STAGE_MIN_SHARE * max(len(st), 1))[0]}


class EnduroWindows(Dataset):
    """Item = dict(past (max_context,3,S,S) f32 in [-1,1] oldest first, mask (max_context,) bool (True = real frame),
    action int64, next (3,S,S), stage int, [action_history (k,) int64 if action_history=k]).

    Window t uses frames[t-L+1..t], actions[t], target frames[t+1] with L = context frames (fixed mode, t in [C-1, T-1],
    no padding). random_context=True draws L uniformly in 1..max_context per sample (deterministic given seed, epoch and
    index; call set_epoch to redraw), t in [0, T-1], and left-pads `past` with zeros to max_context (mask False on pads;
    L is also capped by t+1). max_context defaults to context. action_history=k adds the actions at steps t-k+1..t
    (last entry == action), left-padded with 0 (NOOP) before the episode start.
    cache=True keeps every episode's uint8 arrays in memory; otherwise a small LRU is used.
    """

    def __init__(self, paths, context: int = 4, size: int = 64, cache: bool = False, lru: int = 4,
                 max_context: int | None = None, random_context: bool = False, action_history: int = 0, seed: int = 0):
        self.paths = [str(p) for p in paths]
        self.context, self.size, self.cache, self.lru = context, size, cache, max(1, lru)
        self.max_context = max_context if max_context is not None else context
        if self.max_context < context:
            raise ValueError("max_context must be >= context")
        self.random_context, self.action_history, self.seed, self.epoch = random_context, action_history, seed, 0
        self._lru: OrderedDict = OrderedDict()
        self._mem: dict = {}
        min_len = 1 if random_context else context
        lens = []
        for p in self.paths:
            with np.load(p, allow_pickle=False) as z:
                T = len(z["actions"])
                if z["frames"].shape[1] != size:
                    raise ValueError(f"{p}: stored size {z['frames'].shape[1]} != size {size}")
            lens.append(max(T - min_len + 1, 0))
        self.min_len = min_len
        self.counts = np.asarray(lens, dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.counts)])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.cum[-1])

    def _get(self, i: int):
        if self.cache and i in self._mem:
            return self._mem[i]
        if i in self._lru:
            self._lru.move_to_end(i)
            return self._lru[i]
        with np.load(self.paths[i], allow_pickle=False) as z:
            ep = (z["frames"], z["actions"], z["stages"])
        if self.cache:
            self._mem[i] = ep
        else:
            self._lru[i] = ep
            while len(self._lru) > self.lru:
                self._lru.popitem(last=False)
        return ep

    def locate(self, idx: int) -> tuple[int, int]:
        """(episode index, t) of window idx."""
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        e = int(np.searchsorted(self.cum, idx, side="right") - 1)
        return e, int(idx - self.cum[e]) + self.min_len - 1

    def context_length(self, idx: int, t: int) -> int:
        if not self.random_context:
            return self.context
        L = int(np.random.default_rng((self.seed, self.epoch, idx)).integers(1, self.max_context + 1))
        return min(L, t + 1)

    def __getitem__(self, idx: int) -> dict:
        if idx < 0:
            idx += len(self)
        e, t = self.locate(idx)
        frames, actions, stages = self._get(e)
        L, M = self.context_length(idx, t), self.max_context
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        past = torch.zeros(M, 3, self.size, self.size)
        past[M - L:] = to_t(frames[t - L + 1:t + 1])
        mask = torch.zeros(M, dtype=torch.bool)
        mask[M - L:] = True
        item = dict(past=past, mask=mask, action=torch.tensor(int(actions[t]), dtype=torch.int64),
                    next=to_t(frames[t + 1:t + 2])[0], stage=int(stages[t]))
        if self.action_history:
            k = self.action_history
            h = torch.zeros(k, dtype=torch.int64)
            lo = max(0, t - k + 1)
            h[k - (t + 1 - lo):] = torch.from_numpy(actions[lo:t + 1].astype(np.int64))
            item["action_history"] = h
        return item


MIN_TEST_EPISODES = 30
BIG_DATA = 100   # from this many (unique) episodes on, the test split has at least MIN_TEST_EPISODES episodes


def episode_meta(path: str) -> dict:
    """policy, content hash and stage set of one episode (reads actions, frames, stages, policy)."""
    with np.load(path, allow_pickle=False) as z:
        ep = dict(actions=z["actions"], frames=z["frames"])
        pol = str(z["policy"]) if "policy" in z.files else _episode_id(path).rsplit("-s", 1)[0]
        st = z["stages"]
    cnt = np.bincount(st.astype(np.int64), minlength=len(fmt.STAGE_NAMES))
    stages = {int(x) for x in np.nonzero(cnt >= STAGE_MIN_SHARE * max(len(st), 1))[0]}
    return dict(policy=pol, hash=fmt.content_hash(ep), stages=stages)


def make_split(paths, test_fraction: float = 0.1, seed: int = 0, dedupe: bool = True) -> dict:
    """Deterministic whole-episode split. Returns dict(train, test, dropped (list of (dropped, kept) duplicate pairs),
    warnings, policies).

    1. dedupe by format.content_hash (Enduro is deterministic: same actions give identical frames); the first episode by
       (episode_id, path) is kept, the rest are dropped from both sides.
    2. test size: N >= 100 unique episodes -> max(30, round(test_fraction*N)); smaller data -> round(test_fraction*N) with a
       warning (target of 30 not reachable), at least 1.
    3. stratified by policy: every policy with >= 2 episodes gets >= 1 test episode, the rest of the quota is shared in
       proportion to policy size (largest remainder); inside a policy episodes are taken in sha256(seed:episode_id) order.
    4. stage cover: every stage present in the data that the test set misses gets the best-ranked episode containing it
       added (may exceed the quota). Stages of an episode = those with >= 1% of its frames."""
    paths = sorted((str(p) for p in paths), key=lambda p: (_episode_id(p), p))
    warnings: list[str] = []
    if not paths:
        return dict(train=[], test=[], dropped=[], warnings=warnings, policies={})
    meta = {p: episode_meta(p) for p in paths}
    dropped, seen, keep = [], {}, []
    for p in paths:
        h = meta[p]["hash"]
        if dedupe and h in seen:
            dropped.append((p, seen[h]))
        else:
            seen[h] = p
            keep.append(p)
    n = len(keep)
    if dropped:
        warnings.append(f"dropped {len(dropped)} duplicate episodes (identical content hash)")
    ranked = sorted(keep, key=lambda p: _hash_key(seed, p))
    by_pol: dict[str, list[str]] = {}
    for p in ranked:
        by_pol.setdefault(meta[p]["policy"], []).append(p)
    if test_fraction <= 0 or n < 2:
        n_test = 0
    elif n >= BIG_DATA:
        n_test = max(MIN_TEST_EPISODES, int(round(test_fraction * n)))
    else:
        n_test = max(1, int(round(test_fraction * n)))
        warnings.append(f"only {n} unique episodes: test split has {n_test} (< {MIN_TEST_EPISODES} wanted for a stable score)")
    n_test = min(n_test, n - 1) if n >= 2 else 0
    quota = {pol: (1 if len(v) >= 2 and n_test else 0) for pol, v in by_pol.items()}
    rest = max(n_test - sum(quota.values()), 0)
    if rest:
        want = {pol: rest * len(v) / n for pol, v in by_pol.items()}
        base = {pol: int(w) for pol, w in want.items()}
        left = rest - sum(base.values())
        for pol in sorted(by_pol, key=lambda q: (-(want[q] - base[q]), q))[:left]:
            base[pol] += 1
        for pol in by_pol:
            quota[pol] = min(quota[pol] + base[pol], len(by_pol[pol]) - (1 if len(by_pol[pol]) >= 2 else 0))
    test: list[str] = []
    for pol, v in by_pol.items():
        test += v[:quota[pol]]
    covered = set().union(*(meta[p]["stages"] for p in test)) if test else set()
    if n >= 2 and test_fraction > 0:
        present = set().union(*(meta[p]["stages"] for p in keep))
        for st in sorted(present - covered):
            cands = [p for p in ranked if st in meta[p]["stages"] and p not in test]
            if len(cands) and len(test) < n - 1:
                best = max(cands, key=lambda p: len(meta[p]["stages"] - covered))
                test.append(best)
                covered |= meta[best]["stages"]
    ts = set(test)
    return dict(train=[p for p in keep if p not in ts], test=[p for p in keep if p in ts], dropped=dropped,
                warnings=warnings, policies={pol: len(v) for pol, v in by_pol.items()}, meta=meta)


def split_episodes(paths, test_fraction: float = 0.1, seed: int = 0, dedupe: bool = True):
    """(train_paths, test_paths); see make_split. Duplicates are dropped from both; warnings are emitted with warnings.warn."""
    import warnings as _w
    sp = make_split(paths, test_fraction, seed, dedupe)
    for w in sp["warnings"]:
        _w.warn(w, stacklevel=2)
    return sp["train"], sp["test"]


def _stage_frames(paths) -> np.ndarray:
    cnt = np.zeros(len(fmt.STAGE_NAMES), np.int64)
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            cnt += np.bincount(z["stages"].astype(np.int64), minlength=len(fmt.STAGE_NAMES))
    return cnt


def split_report(paths, test_fraction: float = 0.1, seed: int = 0, dedupe: bool = True) -> dict:
    """Report on the split make_split(paths, ...) produces."""
    sp = make_split(paths, test_fraction, seed, dedupe)
    tr, te, meta = sp["train"], sp["test"], sp["meta"]
    present = {s for p in tr + te for s in meta[p]["stages"]}
    test_stages = {s for p in te for s in meta[p]["stages"]}
    missing = sorted(present - test_stages)
    n_tr, n_te = _stage_frames(tr), _stage_frames(te)
    names = fmt.STAGE_NAMES
    pol_test = {pol: sum(meta[p]["policy"] == pol for p in te) for pol in sp["policies"]}
    policy_ok = all(pol_test[q] >= 1 for q in pol_test if sp["policies"][q] >= 2)
    return dict(
        n_train=len(tr), n_test=len(te), seed=seed, test_fraction=test_fraction,
        train_frames=int(n_tr.sum()), test_frames=int(n_te.sum()),
        train_stage_frames={names[i]: int(n_tr[i]) for i in range(len(names))},
        test_stage_frames={names[i]: int(n_te[i]) for i in range(len(names))},
        stages_present=[names[s] for s in sorted(present)],
        stages_missing_in_test=[names[s] for s in missing],
        disjoint=not (set(tr) & set(te)), policies=sp["policies"], test_per_policy=pol_test,
        n_duplicates_dropped=len(sp["dropped"]), duplicates_dropped=[(a, b) for a, b in sp["dropped"]],
        warnings=sp["warnings"],
        ok=bool(te) and not missing and not (set(tr) & set(te)) and policy_ok,
        test=te, train=tr)


def save_split(path: str, train, test, seed: int = 0, test_fraction: float = 0.1, root: str | None = None) -> None:
    """Write {"train","test","seed","test_fraction"} JSON with paths RELATIVE to root (default: the parent of the folder
    that holds `path`, e.g. data/ for data/splits/x.json). No absolute path is stored."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    rel = lambda p: os.path.relpath(os.path.abspath(p), os.path.abspath(root))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(train=[rel(p) for p in train], test=[rel(p) for p in test], seed=seed,
                       test_fraction=test_fraction), f, indent=1)


def load_split(path: str, root: str | None = None):
    """-> (train_paths, test_paths) joined with root (default: parent of the folder holding the json)."""
    with open(path) as f:
        d = json.load(f)
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    return [os.path.join(root, p) for p in d["train"]], [os.path.join(root, p) for p in d["test"]]
