"""Data pack + on-device augmentation + episode-bootstrap batch sampler for the M3 state reader (ticket p4-m3-1b-1).

Roots: env NWM_RUNS_ROOT (default <repo>/runs) holds runs/m3/reader/{labels,pack,ckpt}; env NWM_DATA_ROOT holds data/.
pack(role): role in train | calib | test. Writes <pack>/<role>_frames.npy, <role>_prev.npy (uint8 (N,64,64,3), prev = frame t-1,
t=0 uses frame 0), <role>_meta.npz (ep, t, stage, speed, player_x, grid) and <role>_info.json (manifest version + sha1, episode paths).
The test role must only be packed by the report code; the training / probe scripts never call it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import queue

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROLE_SPLITS = {"train": ("train",), "calib": ("val", "explorer_val"), "calib5": ("val", "explorer_val"), "test": ("test",)}


def runs_root() -> str:
    return os.environ.get("NWM_RUNS_ROOT", os.path.join(ROOT, "runs"))


def reader_dir() -> str:
    return os.path.join(runs_root(), "m3", "reader")


def snapshot_path() -> str:
    return os.path.join(reader_dir(), "m1_final.snapshot.json")


def manifest_info(snapshot: str | None = None) -> dict:
    p = snapshot or snapshot_path()
    with open(p, "rb") as f:
        raw = f.read()
    return dict(manifest_version=json.loads(raw)["version"], manifest_sha1=hashlib.sha1(raw).hexdigest(), snapshot=p)


def _data_path(rel: str) -> str:
    if os.path.isabs(rel) or os.path.exists(rel):
        return rel
    return os.path.join(os.environ.get("NWM_DATA_ROOT", os.path.join(ROOT, "data")), rel)


def role_episodes(role: str, snapshot: str | None = None) -> list:
    """Manifest episodes of this role, in manifest order: dicts with track, path, label name."""
    man = json.load(open(snapshot or snapshot_path()))
    out = []
    for e in man["episodes"]:
        if e["split"] in ROLE_SPLITS[role]:
            out.append(dict(track=e["track"], path=e["path"], name=f"{e['track']}__{os.path.basename(e['path'])}",
                            split=e["split"]))
    return out


def pack(role: str, labels_dir: str | None = None, out_dir: str | None = None, snapshot: str | None = None,
         episodes: list | None = None, log=print) -> dict:
    """Build the pack for `role`. `episodes` (optional) overrides the manifest list (tests). Missing label files are an error."""
    from src.data import format as fmt
    labels_dir = labels_dir or os.path.join(reader_dir(), "labels", role)
    out_dir = out_dir or os.path.join(reader_dir(), "pack")
    os.makedirs(out_dir, exist_ok=True)
    eps = episodes if episodes is not None else role_episodes(role, snapshot)
    labs = []
    for e in eps:
        with np.load(os.path.join(labels_dir, e["name"]), allow_pickle=False) as z:
            labs.append({k: z[k] for k in ("t", "speed", "player_x", "stage", "car_grid")})
    n = int(sum(len(l["t"]) for l in labs))
    fr = np.lib.format.open_memmap(os.path.join(out_dir, f"{role}_frames.npy"), "w+", np.uint8, (n, 64, 64, 3))
    pv = np.lib.format.open_memmap(os.path.join(out_dir, f"{role}_prev.npy"), "w+", np.uint8, (n, 64, 64, 3))
    i = 0
    for k, (e, l) in enumerate(zip(eps, labs)):
        ep = fmt.read_episode(_data_path(e["path"]))
        t = l["t"].astype(np.int64)
        assert int(t.max()) < len(ep["frames"])
        fr[i:i + len(t)] = ep["frames"][t]
        pv[i:i + len(t)] = ep["frames"][np.maximum(t - 1, 0)]
        i += len(t)
        if log and k % 50 == 0:
            log(f"pack {role}: {k}/{len(eps)}")
    fr.flush(); pv.flush()
    cat = lambda key: np.concatenate([l[key] for l in labs])
    ep_idx = np.concatenate([np.full(len(l["t"]), k, np.int32) for k, l in enumerate(labs)])
    np.savez(os.path.join(out_dir, f"{role}_meta.npz"), ep=ep_idx, t=cat("t"), stage=cat("stage"), speed=cat("speed"),
             player_x=cat("player_x"), grid=cat("car_grid"))
    info = dict(role=role, n=n, n_episodes=len(eps), episodes=[e["path"] for e in eps], names=[e["name"] for e in eps],
                tracks=[e["track"] for e in eps], **(manifest_info(snapshot) if episodes is None or snapshot else {}))
    json.dump(info, open(os.path.join(out_dir, f"{role}_info.json"), "w"), indent=1)
    return info


class Pack:
    """Memmapped pack of one role."""

    def __init__(self, role: str, pack_dir: str | None = None):
        pack_dir = pack_dir or os.path.join(reader_dir(), "pack")
        self.role = role
        self.frames = np.load(os.path.join(pack_dir, f"{role}_frames.npy"), mmap_mode="r")
        self.prev = np.load(os.path.join(pack_dir, f"{role}_prev.npy"), mmap_mode="r")
        m = np.load(os.path.join(pack_dir, f"{role}_meta.npz"))
        self.meta = {k: m[k] for k in m.files}
        self.info = json.load(open(os.path.join(pack_dir, f"{role}_info.json")))
        ep = self.meta["ep"]
        self.n_episodes = int(ep.max()) + 1
        starts = np.searchsorted(ep, np.arange(self.n_episodes), "left")
        ends = np.searchsorted(ep, np.arange(self.n_episodes), "right")
        self.ranges = np.stack([starts, ends], 1)          # frame index range per episode (ep is sorted by construction)

    def __len__(self):
        return len(self.meta["ep"])

    def subset_rows(self, episodes) -> np.ndarray:
        """Row indices of the given episode list (duplicates kept: a bootstrap sample is a multiset of episodes)."""
        return np.concatenate([np.arange(*self.ranges[e]) for e in episodes]) if len(episodes) else np.zeros(0, np.int64)

    def get(self, rows: np.ndarray, two_frame: bool = False):
        """uint8 arrays for the given rows (any order, duplicates ok)."""
        order = np.argsort(rows, kind="stable")
        r = rows[order]
        inv = np.empty_like(order); inv[order] = np.arange(len(order))
        f = np.asarray(self.frames[r])[inv]
        p = np.asarray(self.prev[r])[inv] if two_frame else None
        return f, p

    def targets(self, rows: np.ndarray) -> dict:
        m = self.meta
        return dict(speed=m["speed"][rows].astype(np.float32), x=m["player_x"][rows].astype(np.float32),
                    stage=m["stage"][rows].astype(np.int64), grid=m["grid"][rows].astype(np.float32))


def bootstrap_episodes(n_episodes: int, seed: int) -> list:
    """Resample the episode list with replacement (by EPISODE, not by frame)."""
    return np.random.RandomState(seed).randint(0, n_episodes, size=n_episodes).tolist()


def sample_rows(rng: np.random.RandomState, ranges: np.ndarray, episodes, batch: int) -> np.ndarray:
    """Draw a batch of frame rows: pick an episode (uniform over the multiset) then a frame inside it."""
    eps = np.asarray(episodes)
    e = eps[rng.randint(0, len(eps), size=batch)]
    lo, hi = ranges[e, 0], ranges[e, 1]
    return lo + (rng.random_sample(batch) * (hi - lo)).astype(np.int64)


class Loader:
    """Background-thread batch producer: yields dict(frames uint8 (B,64,64,3), prev or None, speed, x, stage, grid) numpy."""

    def __init__(self, pk: Pack, episodes, batch: int, seed: int, two_frame: bool, prefetch: int = 6):
        self.pk, self.episodes, self.batch, self.two = pk, list(episodes), batch, two_frame
        self.rng = np.random.RandomState(seed)
        self.q: queue.Queue = queue.Queue(prefetch)
        self.stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop:
            rows = sample_rows(self.rng, self.pk.ranges, self.episodes, self.batch)
            f, p = self.pk.get(rows, self.two)
            b = dict(frames=f, prev=p, **self.pk.targets(rows))
            while not self.stop:
                try:
                    self.q.put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    def next(self) -> dict:
        return self.q.get()

    def close(self):
        self.stop = True


# ------------------------------------------------------------------ augmentation (torch, on device, batch-wise)

def _dct_matrix(n: int = 8):
    import torch
    k = torch.arange(n).float()[:, None]
    i = torch.arange(n).float()[None, :]
    m = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m


_QBASE = None


def _qtable():
    """JPEG luminance quantisation table (8x8)."""
    import torch
    return torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
                         [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                         [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)


def augment(x, prev=None, gen=None, p_blur=0.5, p_jpeg=0.3, noise=0.02, jitter=0.06, blur_sigma=0.8):
    """x, prev: float tensors (B,3,H,W) in [0,1] (same device). Returns (x, prev) augmented with the SAME random parameters
    per sample (the pair is transformed identically); output clamped to [0,1], same dtype/shape. Mild by construction."""
    import torch
    import torch.nn.functional as F
    B, C, H, W = x.shape
    dev = x.device
    two = prev is not None
    z = torch.cat([x, prev], 1) if two else x                   # (B, C or 2C, H, W): channel groups share parameters
    G = z.shape[1] // 3

    def rnd(*shape):
        return torch.rand(*shape, device=dev, generator=gen)

    # colour jitter: brightness, contrast, per-channel gain, all +-jitter
    br = (rnd(B, 1, 1, 1) * 2 - 1) * jitter
    ct = 1 + (rnd(B, 1, 1, 1) * 2 - 1) * jitter
    gain = 1 + (rnd(B, 3, 1, 1) * 2 - 1) * jitter * 0.5
    gain = gain.repeat(1, G, 1, 1)
    mean = z.mean((1, 2, 3), keepdim=True)
    z = ((z - mean) * ct + mean) * gain + br
    # gaussian blur sigma in (0.3, blur_sigma], p_blur (sigma 0 => identity kernel)
    sig = 0.3 + rnd(B) * (blur_sigma - 0.3)
    sig = sig * (rnd(B) < p_blur).float()
    r = 2
    xs = torch.arange(-r, r + 1, device=dev).float()
    k = torch.exp(-0.5 * (xs[None] / sig.clamp(min=1e-3)[:, None]) ** 2)
    k = torch.where((sig > 0)[:, None], k, (xs == 0).float()[None].expand(B, -1))
    k = k / k.sum(1, keepdim=True)                              # (B,5)
    Cz = z.shape[1]
    zz = z.reshape(1, B * Cz, H, W)
    kk = k[:, None, :].repeat_interleave(Cz, 0)                 # (B*Cz,1,5)
    zz = F.conv2d(F.pad(zz, (r, r, 0, 0), mode="replicate"), kk[:, :, None, :], groups=B * Cz)
    zz = F.conv2d(F.pad(zz, (0, 0, r, r), mode="replicate"), kk[:, :, :, None], groups=B * Cz)
    z = zz.reshape(B, Cz, H, W)
    # noise
    std = rnd(B, 1, 1, 1) * noise
    z = z + std * (torch.randn(z.shape, device=dev, generator=gen) if gen is not None else torch.randn_like(z))
    z = z.clamp(0, 1)
    # JPEG-like: 8x8 block DCT quantisation, quality scale per sample, p_jpeg
    if H % 8 == 0 and W % 8 == 0:
        q = (_qtable().to(dev) / 255.0)[None, None, None, None]            # (1,1,1,1,8,8) pixel [0,1] units
        scale = 0.25 + rnd(B, 1, 1, 1, 1, 1) * 0.75                          # quality 60-95 -> mild table scale
        D = _dct_matrix().to(dev)
        blk = z.reshape(B, Cz, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5)   # (B,C,h,w,8,8)
        co = D @ blk @ D.T
        qs = q * scale * 8                                                    # orthonormal DCT: coef scale ~ 8x pixel
        co = torch.round(co / qs) * qs
        rec = (D.T @ co @ D).permute(0, 1, 2, 4, 3, 5).reshape(B, Cz, H, W)
        use = (rnd(B, 1, 1, 1) < p_jpeg).float()
        z = (use * rec + (1 - use) * z).clamp(0, 1)
    z = z.to(x.dtype)
    return (z[:, :3], z[:, 3:]) if two else (z, None)
