"""Training data without a DataLoader: every episode's frames go into ONE uint8 memmap (written once, shared by processes through
the page cache), and a batch is a fancy-indexed gather. 1.4 M frames = 17 GB on disk, never all in process memory.

A sample is a frame index t (inside one episode, t >= K-1, K = 4 unless asked): past = frames t-K+1..t (oldest first), action = actions[t],
target = frames[t+1]. Windows never cross episodes."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CONTEXT, SIZE = 4, 64


def episode_length(path: str) -> int:
    with np.load(path) as z:
        return int(z["actions"].shape[0])


def build_cache(items, out_dir: str, workers: int = 4) -> dict:
    """items: list of (group, episode path). Writes frames.npy, actions.npy, valid.npy, group.npy and meta.json to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    lens = [episode_length(p) for _, p in items]
    offsets = np.concatenate([[0], np.cumsum([T + 1 for T in lens])]).astype(np.int64)
    n = int(offsets[-1])
    groups = sorted({g for g, _ in items})
    frames = np.lib.format.open_memmap(os.path.join(out_dir, "frames.npy"), mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    actions, valid, group = np.zeros(n, np.int8), np.zeros(n, bool), np.zeros(n, np.int8)

    def fill(i):
        g, p = items[i]
        o, T = int(offsets[i]), lens[i]
        with np.load(p) as z:
            fr, ac = z["frames"], z["actions"]
        assert fr.shape == (T + 1, SIZE, SIZE, 3), f"{p}: frames {fr.shape}"
        frames[o:o + T + 1] = fr
        actions[o:o + T] = ac
        valid[o + CONTEXT - 1:o + T] = True          # t in [3, T-1]: four past frames and a target frame exist
        group[o:o + T + 1] = groups.index(g)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fill, range(len(items))))
    frames.flush()
    for name, arr in (("actions", actions), ("valid", valid), ("group", group)):
        np.save(os.path.join(out_dir, name + ".npy"), arr)
    meta = {"groups": groups, "frames": n, "episodes": [
        {"group": g, "path": p, "offset": int(offsets[i]), "length": lens[i]} for i, (g, p) in enumerate(items)]}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"))
    return meta


class Windows:
    def __init__(self, cache_dir: str, groups=None, context: int = CONTEXT):
        self.context = context
        self.meta = json.load(open(os.path.join(cache_dir, "meta.json")))
        self.frames = np.load(os.path.join(cache_dir, "frames.npy"), mmap_mode="r")
        self.actions = np.load(os.path.join(cache_dir, "actions.npy"))
        sel = np.zeros(len(self.actions), bool)           # t in [context-1, T-1] of every episode: K past frames and a target exist
        for e in self.meta["episodes"]:
            sel[e["offset"] + context - 1:e["offset"] + e["length"]] = True
        if groups:
            ids = [self.meta["groups"].index(g) for g in groups]
            sel &= np.isin(np.load(os.path.join(cache_dir, "group.npy")), ids)
        self.index = np.nonzero(sel)[0]
        start = np.zeros(len(self.actions), np.int64)             # frame position of the episode start, for "how far into its episode is t"
        for e in self.meta["episodes"]:
            start[e["offset"]:e["offset"] + e["length"] + 1] = e["offset"]
        self.pos = self.index - start[self.index]                  # t - episode start (>= context - 1 for every window)
        self._deep = {}

    def __len__(self):
        return len(self.index)

    def batch_deep(self, rng, size: int, extra: int, device):
        """Windows with `extra` more real frames in front, for own-rollout training (the model replays the last `extra` steps itself).
        Returns frames (B, K+extra, 3, H, W) in [-1, 1] oldest first, actions (B, extra+1) = a[t-extra .. t], target frame t+1."""
        import torch
        if extra not in self._deep:
            self._deep[extra] = self.index[self.pos >= self.context - 1 + extra]
        pool = self._deep[extra]
        assert len(pool) > 0, f"no window has {extra} extra frames in front"
        idx = pool[rng.integers(len(pool), size=size)]
        past = self.frames[idx[:, None] + np.arange(-self.context + 1 - extra, 1)[None]]       # (B, K+extra, 64, 64, 3)
        acts = self.actions[idx[:, None] + np.arange(-extra, 1)[None]].astype(np.int64)         # (B, extra+1)
        return to_tensor_frames(past, device), torch.from_numpy(acts).to(device), to_tensor_frames(self.frames[idx + 1], device)

    def gather(self, idx):
        past = self.frames[idx[:, None] + np.arange(-self.context + 1, 1)[None]]          # (B,K,64,64,3)
        return past, self.actions[idx].astype(np.int64), self.frames[idx + 1]

    def batch(self, rng, size: int, device):
        return to_tensors(*self.gather(self.index[rng.integers(len(self.index), size=size)]), device)

    def fixed(self, n: int, seed: int, device):
        idx = np.sort(np.random.default_rng(seed).choice(self.index, size=min(n, len(self.index)), replace=False))
        return to_tensors(*self.gather(idx), device)


def to_tensor_frames(a, device):
    """uint8 [..., H, W, 3] -> float [..., 3, H, W] in [-1, 1]."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(a)).to(device)
    return t.movedim(-1, -3).float() / 127.5 - 1


def to_tensors(past, act, target, device):
    import torch
    p = to_tensor_frames(past, device)                            # (B,K,3,H,W)
    return p.reshape(p.shape[0], -1, p.shape[-2], p.shape[-1]), torch.from_numpy(act).to(device), to_tensor_frames(target, device)
