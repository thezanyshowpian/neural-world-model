"""M3 stage-1 state reader: small multi-head CNN, 5-reader ensemble (ticket p4-m3-1b-1).

Inputs: uint8 frames (N,64,64,3) in the stored 64x64 format (src/data/format.py); optional prev frames (N,64,64,3) for the 2-frame variant.
Raw ensemble output of `raw_predict` (R readers, N frames, F feature width):
    speed        float32 (R,N)    speed byte units (0..~60)
    x            float32 (R,N)    player x, native px (perception.player_x scale)
    stage_logits float32 (R,N,5)  day, snow, dusk, night, fog
    grid_logits  float32 (R,N,12) cell = band*3 + third (bands 0-20/20-40/40-80/80-120 native px ahead; thirds left/centre/right of the road)
    feat         float32 (R,N,F)  penultimate (last-layer) features, input of the heads
Everything downstream (conformal, Mahalanobis, report) consumes only this dict (src/eval/reader_calib.py, src/eval/reader_report.py).

Model: coordinate channels + stem conv + 4 strided conv blocks (BN, ReLU) + global average pool -> F=128 features -> linear heads.
Training lives here too: train_reader(...), CLI `python -m src.eval.state_reader train ...`.
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

STAGES = ("day", "snow", "dusk", "night", "fog")
N_CELLS = 12
FEAT = 128


def _torch():
    import torch
    return torch


def make_net(in_ch: int = 3, width: int = 32):
    torch = _torch()
    nn = torch.nn

    def cbr(i, o, s):
        return [nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            chans = [w, int(w * 1.5), 2 * w, 3 * w, FEAT]
            layers = cbr(in_ch + 2, chans[0], 2)       # stem: 64 -> 32
            c = chans[0]
            for o in chans[1:]:                                                                  # 32->16->8->4->2
                layers += cbr(c, o, 2) + cbr(o, o, 1)
                c = o
            self.body = nn.Sequential(*layers)
            self.speed = nn.Linear(FEAT, 1)
            self.x = nn.Linear(FEAT, 1)
            self.stage = nn.Linear(FEAT, 5)
            self.grid = nn.Linear(FEAT, N_CELLS)
            self.register_buffer("coord", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64),
                                                                     indexing="ij"))[None])

        def forward(self, x):
            x = torch.cat([x, self.coord.expand(x.shape[0], -1, -1, -1).to(x.dtype)], 1)
            f = self.body(x).mean((2, 3))
            return dict(speed=self.speed(f)[:, 0], x=self.x(f)[:, 0], stage=self.stage(f), grid=self.grid(f), feat=f)

    return Net()


def to_input(frames: np.ndarray, prev: np.ndarray | None, device):
    """uint8 (B,64,64,3) [+ prev] -> float (B,3|6,64,64) in [0,1]."""
    torch = _torch()
    x = torch.from_numpy(np.array(frames)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    if prev is not None:
        p = torch.from_numpy(np.array(prev)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        return x, p
    return x, None


def pick_device(device: str = "auto") -> str:
    torch = _torch()
    if device != "auto":
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def norm_stats(meta: dict, rows: np.ndarray | None = None) -> dict:
    sel = slice(None) if rows is None else rows
    sp = meta["speed"][sel].astype(np.float64)
    px = meta["player_x"][sel].astype(np.float64)
    px = px[np.isfinite(px)]
    g = meta["grid"][sel].astype(np.float64)
    pos = g.mean(0).clip(1e-4, 1 - 1e-4)
    pw = np.clip(np.sqrt((1 - pos) / pos), 1.0, 8.0)
    return dict(speed_mean=float(sp.mean()), speed_std=float(sp.std() + 1e-6), x_mean=float(px.mean()),
                x_std=float(px.std() + 1e-6), pos_weight=pw.tolist())


def compute_loss(out: dict, tgt: dict, st: dict, pos_weight):
    torch = _torch()
    F = torch.nn.functional
    ts = (tgt["speed"] - st["speed_mean"]) / st["speed_std"]
    tx = (tgt["x"] - st["x_mean"]) / st["x_std"]
    ok = torch.isfinite(tx)
    l_x = F.smooth_l1_loss(out["x"][ok], tx[ok]) if ok.any() else out["x"].sum() * 0
    l_s = F.smooth_l1_loss(out["speed"], ts)
    l_c = F.cross_entropy(out["stage"], tgt["stage"])
    l_g = F.binary_cross_entropy_with_logits(out["grid"], tgt["grid"], pos_weight=pos_weight)
    total = l_s + l_x + 0.5 * l_c + l_g
    return total, dict(speed=float(l_s.detach()), x=float(l_x.detach()), stage=float(l_c.detach()), grid=float(l_g.detach()))


def train_reader(pk, episodes, seed: int, two_frame: bool, steps: int, batch: int = 128, device: str = "auto", lr: float = 2e-3,
                 out_path: str | None = None, width: int = 32, log=print, log_every: int = 200, aug: bool = True,
                 stats_rows: np.ndarray | None = None, extra: dict | None = None) -> dict:
    """Train one reader on `episodes` (list of pack episode indices, duplicates = bootstrap). Fixed step budget.
    Returns dict(model, config, log). Saves a checkpoint to out_path if given."""
    from src.eval import reader_data as rd
    torch = _torch()
    device = pick_device(device)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(seed) if device == "cpu" else None
    rows = pk.subset_rows(episodes)
    st = norm_stats(pk.meta, rows)
    in_ch = 6 if two_frame else 3
    net = make_net(in_ch, width).to(device)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    pw = torch.tensor(st["pos_weight"], dtype=torch.float32, device=device)
    loader = rd.Loader(pk, episodes, batch, seed, two_frame)
    hist, t0, run = [], time.time(), None
    net.train()
    for it in range(1, steps + 1):
        b = loader.next()
        x, p = to_input(b["frames"], b["prev"], device)
        if aug:
            x, p = rd.augment(x, p, gen=gen)
        inp = torch.cat([x, p], 1) if p is not None else x
        tgt = dict(speed=torch.from_numpy(b["speed"]).to(device), x=torch.from_numpy(b["x"]).to(device),
                   stage=torch.from_numpy(b["stage"]).to(device), grid=torch.from_numpy(b["grid"]).to(device))
        out = net(inp)
        loss, parts = compute_loss(out, tgt, st, pw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        lv = float(loss.detach())
        run = lv if run is None else 0.98 * run + 0.02 * lv
        if it % log_every == 0 or it == steps:
            hist.append(dict(step=it, loss=lv, loss_ema=run, **parts, wall=time.time() - t0))
            if log:
                log(f"seed {seed} step {it}/{steps} loss {lv:.4f} ema {run:.4f} {parts} {time.time() - t0:.0f}s")
    loader.close()
    config = dict(in_ch=in_ch, two_frame=two_frame, width=width, feat=FEAT, params=n_par, steps=steps, batch=batch, lr=lr,
                  seed=seed, **st, final_loss_ema=run, train_wall_s=time.time() - t0, device=device)
    res = dict(model=net, config=config, log=hist)
    if out_path:
        torch.save(dict(state=net.state_dict(), config=config, bootstrap_episodes=list(map(int, episodes)), log=hist,
                        pack_info={k: pk.info.get(k) for k in ("manifest_version", "manifest_sha1", "role", "n", "n_episodes")},
                        **(extra or {})), out_path)
    return res


class ReaderEnsemble:
    """Loads reader_*.pt from a directory (runs/m3/reader/ckpt) and runs them on a device (mps/cpu)."""

    def __init__(self, ckpt_dir: str, device: str = "auto"):
        torch = _torch()
        self.device = pick_device(device)
        files = sorted(glob.glob(os.path.join(ckpt_dir, "reader_*.pt")))
        if not files:
            raise FileNotFoundError(f"no reader_*.pt in {ckpt_dir}")
        self.files, self.configs, self.nets = files, [], []
        for f in files:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            c = ck["config"]
            net = make_net(c["in_ch"], c["width"])
            net.load_state_dict(ck["state"])
            self.nets.append(net.to(self.device).eval())
            self.configs.append(c)
        tf = {bool(c["two_frame"]) for c in self.configs}
        if len(tf) != 1:
            raise ValueError("mixed one-frame and two-frame readers in one ensemble")
        self._two = tf.pop()

    @property
    def two_frame(self) -> bool:
        return self._two

    def raw_predict(self, frames: np.ndarray, prev: np.ndarray | None = None, batch: int = 512) -> dict:
        torch = _torch()
        if self._two and prev is None:
            raise ValueError("two-frame ensemble needs prev frames")
        R, N = len(self.nets), len(frames)
        out = dict(speed=np.zeros((R, N), np.float32), x=np.zeros((R, N), np.float32),
                   stage_logits=np.zeros((R, N, 5), np.float32), grid_logits=np.zeros((R, N, N_CELLS), np.float32),
                   feat=np.zeros((R, N, FEAT), np.float32))
        with torch.no_grad():
            for i in range(0, N, batch):
                x, p = to_input(frames[i:i + batch], prev[i:i + batch] if self._two else None, self.device)
                inp = torch.cat([x, p], 1) if p is not None else x
                for r, (net, c) in enumerate(zip(self.nets, self.configs)):
                    o = net(inp)
                    out["speed"][r, i:i + batch] = (o["speed"] * c["speed_std"] + c["speed_mean"]).cpu().numpy()
                    out["x"][r, i:i + batch] = (o["x"] * c["x_std"] + c["x_mean"]).cpu().numpy()
                    out["stage_logits"][r, i:i + batch] = o["stage"].cpu().numpy()
                    out["grid_logits"][r, i:i + batch] = o["grid"].cpu().numpy()
                    out["feat"][r, i:i + batch] = o["feat"].cpu().numpy()
        return out


def predict_single(ckpt: str, frames, prev=None, device="auto", batch: int = 512) -> dict:
    """Run one checkpoint file (used by the probe)."""
    import tempfile
    d = tempfile.mkdtemp()
    os.symlink(os.path.abspath(ckpt), os.path.join(d, "reader_0.pt"))
    return ReaderEnsemble(d, device).raw_predict(frames, prev, batch)


# ------------------------------------------------------------------ CLI

def _main(argv=None):
    import argparse
    from src.eval import reader_data as rd
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack"); a.add_argument("roles", nargs="+")
    t = sub.add_parser("train")
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    t.add_argument("--two-frame", action="store_true")
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--ckpt-dir", default=None)
    t.add_argument("--note", default="")
    a_ = ap.parse_args(argv)
    if a_.cmd == "pack":
        for r in a_.roles:
            if r == "test":
                raise SystemExit("test pack is made by the report code only")
            print(rd.pack(r))
        return
    pk = rd.Pack("train")
    ck = a_.ckpt_dir or os.path.join(rd.reader_dir(), "ckpt")
    os.makedirs(ck, exist_ok=True)
    summary = []
    for s in a_.seeds:
        eps = rd.bootstrap_episodes(pk.n_episodes, s)
        t0 = time.time()
        r = train_reader(pk, eps, s, a_.two_frame, a_.steps, a_.batch, out_path=os.path.join(ck, f"reader_{s}.pt"),
                         extra=dict(note=a_.note, **rd.manifest_info()))
        summary.append(dict(seed=s, final_loss_ema=r["config"]["final_loss_ema"], wall_s=time.time() - t0))
        json.dump(summary, open(os.path.join(ck, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    _main()
