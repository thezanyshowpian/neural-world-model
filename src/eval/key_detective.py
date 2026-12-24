"""Key detective: an inverse-dynamics CNN (M3 harness D3 item 3; ticket p4-m3-3d). PROVISIONAL, stops at stage 5.

Input two consecutive 64x64 frames (t, t+1) (or, 3-frame variant, (t-1, t, t+1)) -> the key pressed at t (9 classes, the 3x3 grid of lateral x longitudinal).
Trained on the m1-v1 TRAIN split only (val for early stopping, NEVER test). The ceiling is the accuracy on REAL test pairs.

    train(manifest, out_dir, ...)                      -> trains, saves out_dir/{model.pt,config.json}
    KeyDetective.load(dir).predict(f_t, f_t1)          -> probs (N,9)
    accuracy_report(probs, keys, stages=None, speed=None, locked=None) -> dict
    evaluate_rollout(det, gen, keys, window=None, start_frame=None) -> accuracy per window of a generated rollout
    run_rollout_eval(model, starts, out_dir, det, ceiling) -> json + md of acc per window / stage and ratio to the ceiling

Key alignment in a rollout: gen[i] is the frame produced by keys[i] from the previous frame, so the pair (gen[i], gen[i+1])
was produced by keys[i+1]. The pair is assigned to step i+1 (the later frame), windows are on that step. With `start_frame`
the pair (start, gen[0]) with keys[0] is included too.
3-frame variant (n_frames 3, "2 pairs"): the triple (seq[j-1], seq[j], seq[j+1]) predicts the key at j, i.e. the key that produced seq[j+1]
from seq[j] (same key as the 2-frame pair (seq[j], seq[j+1]); the extra earlier frame only adds context). It needs j >= 1, so the first pair
of a rollout is dropped (with `start_frame` it is the pair (start, gen[0]) that is dropped; the first triple is (start, gen[0], gen[1]) -> keys[1]).
CLI: python -m src.eval.key_detective train|ceiling|rollout ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from src.eval.paths import STARTS_M3

N_ACTIONS = 9
# action -> (lateral, longitudinal); lateral 0 L, 1 none, 2 R; longitudinal 0 FIRE, 1 none, 2 DOWN
LAT_OF = np.array([1, 1, 2, 0, 1, 2, 0, 2, 0], np.int64)
LON_OF = np.array([1, 0, 1, 1, 2, 2, 2, 0, 0], np.int64)
LAT_NAMES = ("L", "none", "R")
LON_NAMES = ("fire", "none", "down")
ACTION_NAMES = ("NOOP", "FIRE", "RIGHT", "LEFT", "DOWN", "DOWNRIGHT", "DOWNLEFT", "RIGHTFIRE", "LEFTFIRE")
SPEED_EDGES = (0, 1, 30, 60, 100, 1000)           # buckets of ram_speed: [0,1) stopped, [1,30), [30,60), [60,100), >=100
SPEED_NAMES = ("0", "1-29", "30-59", "60-99", "100+")
WINDOWS = {"0-1s": (0, 15), "14-15s": (210, 225), "29-30s": (435, 450), "59-60s": (885, 900), "overall": (0, 900)}
STAGE_NAMES = ("day", "snow", "dusk", "night", "fog")


def _device(device="auto"):
    import torch
    if device != "auto":
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _net(width: int = 32, n_frames: int = 2):
    """n_frames 2: input (t, t+1) -> key t. n_frames 3: input (t-1, t, t+1) -> key t (the 2-pair variant)."""
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()

            def blk(i, o, st):
                return nn.Sequential(nn.Conv2d(i, o, 3, st, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

            w = width
            # 6 channels in (t, t+1); the difference is added inside -> 9 channels
            s.f = nn.Sequential(blk(3 * n_frames + 3 * (n_frames - 1), w, 1), blk(w, w, 2), blk(w, 2 * w, 1), blk(2 * w, 2 * w, 2),
                                blk(2 * w, 4 * w, 1), blk(4 * w, 4 * w, 2), blk(4 * w, 4 * w, 2))   # 4x4 map, positions kept
            s.fc = nn.Sequential(nn.Flatten(), nn.Linear(4 * w * 16, 256), nn.ReLU(inplace=True), nn.Dropout(0.2))
            s.h9, s.hlat, s.hlon = nn.Linear(256, 9), nn.Linear(256, 3), nn.Linear(256, 3)

        def forward(s, x):                      # x float (N,3*n_frames,64,64) in [0,1]; the frame differences are added inside
            import torch
            d = [(x[:, 3 * (i + 1):3 * (i + 2)] - x[:, 3 * i:3 * (i + 1)]) * 4.0 for i in range(n_frames - 1)]
            h = s.fc(s.f(torch.cat([x] + d, 1)))
            return s.h9(h), s.hlat(h), s.hlon(h)

    return Net()


# ------------------------------------------------------------------ data

def _manifest_sha1(path: str) -> str:
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def load_pairs(manifest: str, split: str, every: int = 4, offset: int = 0, max_pairs: int | None = None, seed: int = 0,
               max_episodes: int | None = None, verbose: bool = False, n_frames: int = 2) -> dict:
    """Pairs (frame t, frame t+1, key t) of every `every`-th t of the `split` episodes. -> dict(ab uint8 (N,64,64,3*n_frames), keys, stage, speed, ep)
    n_frames 3: (t-1, t, t+1) -> key t (t >= 1). max_pairs subsamples uniformly over episodes (seeded)."""
    from src.data import format as fmt
    from src.eval import state_labels as sl
    man = json.load(open(manifest))
    eps = [e for e in man["episodes"] if e["split"] == split]
    if max_episodes:
        eps = eps[:max_episodes]
    rng = np.random.default_rng(seed)
    per_ep = None if max_pairs is None else int(np.ceil(max_pairs / max(len(eps), 1)))
    ab, keys, stage, speed, epi = [], [], [], [], []
    t_start = time.time()
    for j, e in enumerate(eps):
        ep = fmt.read_episode(sl.resolve(e["path"]))
        T = len(ep["actions"])
        ts = np.arange(offset % every, T, every)
        if n_frames == 3:
            ts = ts[ts >= 1]
        if per_ep is not None and len(ts) > per_ep:
            ts = np.sort(rng.choice(ts, per_ep, replace=False))
        fr = ep["frames"]
        ab.append(np.concatenate(([fr[ts - 1]] if n_frames == 3 else []) + [fr[ts], fr[ts + 1]], axis=-1))
        keys.append(np.asarray(ep["actions"])[ts])
        stage.append(np.asarray(ep["stages"])[ts])
        speed.append(np.asarray(ep["ram_speed"])[ts] if "ram_speed" in ep else np.full(len(ts), 255, np.uint8))
        epi.append(np.full(len(ts), j, np.int32))
        if verbose and j % 50 == 0:
            print(f"  load {split} {j + 1}/{len(eps)} {time.time() - t_start:.0f}s", flush=True)
    return dict(ab=np.concatenate(ab), keys=np.concatenate(keys).astype(np.int64), stage=np.concatenate(stage).astype(np.int64),
                speed=np.concatenate(speed), ep=np.concatenate(epi))


# ------------------------------------------------------------------ detective

class KeyDetective:
    def __init__(self, net, device="auto", meta=None):
        self.device = _device(device)
        self.net = net.to(self.device).eval()
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str, device="auto") -> "KeyDetective":
        import torch
        cfg = json.load(open(os.path.join(path, "config.json")))
        net = _net(cfg.get("width", 32), cfg.get("n_frames", 2))     # old (2-frame) configs have no n_frames
        net.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location="cpu"))
        return cls(net, device, cfg)

    def save(self, path: str, extra: dict | None = None) -> None:
        import torch
        os.makedirs(path, exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()}, os.path.join(path, "model.pt"))
        cfg = dict(self.meta)
        cfg.update(extra or {})
        json.dump(cfg, open(os.path.join(path, "config.json"), "w"), indent=1)

    def predict_ab(self, ab: np.ndarray, batch: int = 1024, groups: bool = False):
        """ab uint8 (N,64,64,3*n_frames) -> probs (N,9) [and (lat (N,3), lon (N,3)) if groups]."""
        import torch
        out, lat, lon = [], [], []
        with torch.no_grad():
            for i in range(0, len(ab), batch):
                x = torch.from_numpy(np.ascontiguousarray(ab[i:i + batch])).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
                a, b, c = self.net(x)
                out.append(a.softmax(1).cpu())
                lat.append(b.softmax(1).cpu())
                lon.append(c.softmax(1).cpu())
        if not out:
            z = np.zeros((0, 9), np.float32)
            return (z, np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)) if groups else z
        p = torch.cat(out).numpy()
        return (p, torch.cat(lat).numpy(), torch.cat(lon).numpy()) if groups else p

    @property
    def n_frames(self) -> int:
        return int(self.meta.get("n_frames", 2))

    def predict(self, frames_t: np.ndarray, frames_t1: np.ndarray, batch: int = 1024, frames_tm1: np.ndarray | None = None) -> np.ndarray:
        """frames (N,64,64,3) uint8 each -> probs (N,9) for the key at t. The 3-frame variant also needs frames_tm1 (frame t-1)."""
        ft, ft1 = np.asarray(frames_t, np.uint8), np.asarray(frames_t1, np.uint8)
        if ft.shape != ft1.shape or ft.ndim != 4 or ft.shape[1:] != (64, 64, 3):
            raise ValueError(f"need two (N,64,64,3) uint8 arrays, got {ft.shape} and {ft1.shape}")
        parts = [ft, ft1]
        if self.n_frames == 3:
            if frames_tm1 is None:
                raise ValueError("this detective uses 3 frames (t-1, t, t+1): pass frames_tm1")
            fm = np.asarray(frames_tm1, np.uint8)
            if fm.shape != ft.shape:
                raise ValueError(f"frames_tm1 shape {fm.shape} != {ft.shape}")
            parts = [fm] + parts
        return self.predict_ab(np.concatenate(parts, axis=-1), batch)


def _conf(true, pred, n):
    c = np.zeros((n, n), np.int64)
    np.add.at(c, (np.asarray(true), np.asarray(pred)), 1)
    return c


def _acc_block(probs, keys) -> dict:
    pred = probs.argmax(1)
    k = np.asarray(keys)
    n = len(k)
    if n == 0:
        return dict(n=0, acc9=float("nan"), lateral=float("nan"), longitudinal=float("nan"))
    return dict(n=int(n), acc9=float((pred == k).mean()), lateral=float((LAT_OF[pred] == LAT_OF[k]).mean()),
                longitudinal=float((LON_OF[pred] == LON_OF[k]).mean()))


def accuracy_report(probs, keys, stages=None, speed=None, locked=None) -> dict:
    """9-class, lateral, longitudinal accuracy, 9x9 confusion (rows true, cols predicted), confusion over the lateral and
    longitudinal groups (3x3 each) and the joint 3x3 group of the grid, per stage, per speed bucket and per locked flag."""
    probs = np.asarray(probs)
    keys = np.asarray(keys).astype(np.int64)
    pred = probs.argmax(1)
    rep = _acc_block(probs, keys)
    rep["balanced_acc9"] = float(np.nanmean([(pred[keys == c] == c).mean() if (keys == c).any() else np.nan for c in range(9)]))
    rep["per_class_recall"] = [float((pred[keys == c] == c).mean()) if (keys == c).any() else None for c in range(9)]
    rep["per_class_n"] = [int((keys == c).sum()) for c in range(9)]
    rep["confusion9"] = _conf(keys, pred, 9).tolist()
    rep["confusion_lateral"] = _conf(LAT_OF[keys], LAT_OF[pred], 3).tolist()
    rep["confusion_longitudinal"] = _conf(LON_OF[keys], LON_OF[pred], 3).tolist()
    rep["lateral_names"], rep["longitudinal_names"], rep["action_names"] = list(LAT_NAMES), list(LON_NAMES), list(ACTION_NAMES)
    if stages is not None:
        st = np.asarray(stages).astype(int)
        rep["per_stage"] = {STAGE_NAMES[s]: _acc_block(probs[st == s], keys[st == s]) for s in range(5) if (st == s).any()}
    if speed is not None:
        sp = np.asarray(speed).astype(int)
        b = np.digitize(sp, SPEED_EDGES[1:-1])
        rep["per_speed_bucket"] = {SPEED_NAMES[i]: _acc_block(probs[b == i], keys[b == i]) for i in range(len(SPEED_NAMES)) if (b == i).any()}
    if locked is not None:
        lk = np.asarray(locked, bool)
        rep["per_locked"] = {"locked": _acc_block(probs[lk], keys[lk]), "free": _acc_block(probs[~lk], keys[~lk])}
    return rep


# ------------------------------------------------------------------ training

def train(manifest: str, out_dir: str, seed: int = 0, minutes: float = 10.0, max_steps: int | None = None, batch: int = 256,
          max_pairs: int | None = 120000, val_pairs: int = 20000, width: int = 32, lr: float = 2e-3, eval_every: int = 500,
          device: str = "auto", train_data: dict | None = None, val_data: dict | None = None, verbose: bool = True,
          n_frames: int = 2, every: int = 4) -> KeyDetective:
    """Train on split 'train' ONLY (val for model selection). Seeded. Stops at `minutes` or `max_steps`. Keeps the best val state."""
    import torch
    import torch.nn.functional as F
    dev = _device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t_load = time.time()
    tr = train_data or load_pairs(manifest, "train", every, 0, max_pairs, seed, verbose=verbose, n_frames=n_frames)
    va = val_data or load_pairs(manifest, "val", 15, 0, val_pairs, seed, verbose=verbose, n_frames=n_frames)
    t_load = time.time() - t_load
    if verbose:
        print(f"train pairs {len(tr['keys'])} val pairs {len(va['keys'])} load {t_load:.0f}s device {dev}", flush=True)
    net = _net(width, n_frames).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    total = max_steps or 10 ** 9
    tdata = torch.from_numpy(tr["ab"]).to(dev)                               # uint8 (N,64,64,6) kept on the device
    tk = torch.from_numpy(tr["keys"]).to(dev)
    lat_of, lon_of = torch.from_numpy(LAT_OF).to(dev), torch.from_numpy(LON_OF).to(dev)
    det = KeyDetective(net, dev, dict(width=width, seed=seed, n_frames=n_frames))
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    n = len(tr["keys"])
    perm, pos, step = torch.from_numpy(rng.permutation(n)).to(dev), 0, 0
    sched_total = max_steps or int(minutes * 60 * 8)                         # cosine over an estimated horizon, floor 5% lr
    while step < total and (time.time() - t0) < minutes * 60:
        if pos + batch > n:
            perm, pos = torch.from_numpy(rng.permutation(n)).to(dev), 0
        idx = perm[pos:pos + batch]
        pos += batch
        x = tdata[idx].permute(0, 3, 1, 2).float().div_(255.0)
        g = 1.0 + 0.1 * (torch.rand(len(idx), 1, 1, 1, device=dev) * 2 - 1)   # mild brightness jitter, same for both frames
        x = (x * g).clamp_(0, 1)
        y = tk[idx]
        for gp in opt.param_groups:
            gp["lr"] = lr * max(0.05, 0.5 * (1 + np.cos(np.pi * min(step / sched_total, 1.0))))
        net.train()
        a, b, c = net(x)
        loss = F.cross_entropy(a, y) + 0.5 * F.cross_entropy(b, lat_of[y]) + 0.5 * F.cross_entropy(c, lon_of[y])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % eval_every == 0 or step == total:
            net.eval()
            acc = _acc_block(det.predict_ab(va["ab"]), va["keys"])["acc9"]
            hist.append(dict(step=step, sec=time.time() - t0, loss=float(loss.detach()), val_acc9=acc))
            if verbose:
                print(f"step {step} {time.time() - t0:.0f}s loss {float(loss.detach()):.3f} val acc9 {acc:.4f}", flush=True)
            if acc > best:
                best, best_state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.eval()
    acc = _acc_block(det.predict_ab(va["ab"]), va["keys"])["acc9"]
    hist.append(dict(step=step, sec=time.time() - t0, loss=float(loss.detach()) if step else None, val_acc9=acc))
    if acc > best or best_state is None:
        best, best_state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    has_man = os.path.exists(manifest)
    meta = dict(width=width, seed=seed, n_frames=n_frames, every=every, manifest=os.path.abspath(manifest), manifest_sha1=_manifest_sha1(manifest) if has_man else None,
                manifest_version=json.load(open(manifest)).get("version") if has_man else None, train_split="train", val_split="val",
                n_train_pairs=int(n), n_val_pairs=int(len(va["keys"])), steps=step, train_seconds=time.time() - t0,
                load_seconds=t_load, best_val_acc9=best, device=dev, history=hist)
    det.meta = meta
    det.save(out_dir)
    return det


# ------------------------------------------------------------------ ceiling and rollouts

def real_test_pairs(manifest: str, every: int = 15, max_episodes: int | None = None, verbose: bool = False, n_frames: int = 2) -> dict:
    return load_pairs(manifest, "test", every, 0, None, 0, max_episodes, verbose, n_frames)


def ceiling_report(det: KeyDetective, manifest: str, every: int = 15, max_episodes: int | None = None) -> dict:
    d = real_test_pairs(manifest, every, max_episodes, n_frames=det.n_frames)
    return accuracy_report(det.predict_ab(d["ab"]), d["keys"], d["stage"], d["speed"], d["speed"] == 0)


def evaluate_rollout(det: KeyDetective, gen_frames, keys, window=None, start_frame=None) -> dict:
    """Detective accuracy on pairs of a generated rollout. gen_frames (n,64,64,3), keys (n,) (keys[i] produced gen[i]).
    window None -> all WINDOWS; (a,b) -> that step range only; a name of WINDOWS also works. Returns dict(window -> block)."""
    gen = np.asarray(gen_frames, np.uint8)
    keys = np.asarray(keys).astype(np.int64)
    if len(keys) < len(gen):
        raise ValueError("need one key per generated frame")
    if start_frame is not None:
        seq = np.concatenate([np.asarray(start_frame, np.uint8)[None], gen])
        step = np.arange(-1, len(gen))                 # step index of each frame in seq
    else:
        seq, step = gen, np.arange(len(gen))
    later = step[1:]                                   # pair j = (seq[j], seq[j+1]) assigned to the step of seq[j+1]
    if getattr(det, "n_frames", 2) == 3:
        # 3-frame detective: (seq[j-1], seq[j], seq[j+1]) -> key of step later[j] (= the key that produced seq[j+1] from seq[j]); needs j >= 1
        if len(seq) > 2:
            probs = det.predict(seq[1:-1], seq[2:], frames_tm1=seq[:-2])
        else:
            probs = np.zeros((0, 9), np.float32)
        later = later[1:]
    else:
        probs = det.predict(seq[:-1], seq[1:]) if len(seq) > 1 else np.zeros((0, 9), np.float32)
    pk = keys[later]
    if window is None:
        wins = WINDOWS
    elif isinstance(window, str):
        wins = {window: WINDOWS[window]}
    else:
        wins = {f"{window[0]}-{window[1]}": tuple(window)}
    out = {}
    for name, (a, b) in wins.items():
        m = (later >= a) & (later < b)
        out[name] = _acc_block(probs[m], pk[m])
        out[name]["_correct"], out[name]["_n"] = int((probs[m].argmax(1) == pk[m]).sum()), int(m.sum())
    return out


def run_rollout_eval(model, starts, out_dir: str, det: KeyDetective, ceiling: float, name: str = "model", n_steps: int = 900,
                     seed_base: int = 0, n_denoise: int = 1, keys_fn=None, verbose: bool = True) -> dict:
    """Roll `model` (harness.rollout) from every start, score pairs with the detective. Writes <out_dir>/<name>_detective.{json,md}.
    ratio = acc_gen / ceiling per window; per stage by the start stage."""
    from src.eval import harness
    from src.eval.truth import load_truth
    os.makedirs(out_dir, exist_ok=True)
    per_start, t0 = {}, time.time()
    for si, st in enumerate(starts):
        truth = load_truth(st["path"])
        keys = keys_fn(st, truth) if keys_fn else None
        ro = harness.rollout(model, st, n_steps, seed_base + si, n_denoise, keys, truth)
        r = evaluate_rollout(det, ro["gen"], ro["keys"], None, np.asarray(truth["frames"][int(st["t0"])]))
        per_start[st["id"]] = dict(stage=int(st["stage"]), windows=r)
        if verbose:
            print(f"[{si + 1}/{len(starts)}] {st['id']} overall acc {r['overall']['acc9']:.3f}", flush=True)

    def agg(sel):
        res = {}
        for w in WINDOWS:
            c = sum(v["windows"][w]["_correct"] for v in sel)
            n = sum(v["windows"][w]["_n"] for v in sel)
            acc = c / n if n else float("nan")
            res[w] = dict(n=n, acc9=acc, ratio=acc / ceiling if ceiling else float("nan"))
        return res
    allv = list(per_start.values())
    stages = {STAGE_NAMES[s]: agg([v for v in allv if v["stage"] == s]) for s in range(5) if any(v["stage"] == s for v in allv)}
    rep = dict(model=name, ceiling=ceiling, n_starts=len(starts), seconds=time.time() - t0, windows=agg(allv), per_stage=stages,
               per_start={k: {w: dict(acc9=b["acc9"], n=b["_n"]) for w, b in v["windows"].items()} for k, v in per_start.items()})
    json.dump(rep, open(os.path.join(out_dir, f"{name}_detective.json"), "w"), indent=1)
    lines = [f"# Key detective on {name} rollouts (ceiling {ceiling:.3f})", "", "| window | n | acc9 | ratio |", "|---|---|---|---|"]
    lines += [f"| {w} | {b['n']} | {b['acc9']:.3f} | {b['ratio']:.2f} |" for w, b in rep["windows"].items()]
    lines += ["", "per stage (overall): " + ", ".join(f"{s} {b['overall']['acc9']:.3f} ({b['overall']['ratio']:.2f})" for s, b in stages.items())]
    open(os.path.join(out_dir, f"{name}_detective.md"), "w").write("\n".join(lines) + "\n")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--manifest", default=None)
    t.add_argument("--out", default=None)
    t.add_argument("--minutes", type=float, default=10.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-pairs", type=int, default=120000)
    t.add_argument("--frames", type=int, default=2, choices=(2, 3), help="3 = the 2-pair variant (t-1, t, t+1)")
    t.add_argument("--every", type=int, default=4)
    c = sub.add_parser("ceiling")
    c.add_argument("--detective", default=None)
    c.add_argument("--manifest", default=None)
    c.add_argument("--out", default=None)
    r = sub.add_parser("rollout")
    r.add_argument("--model", required=True)
    r.add_argument("--detective", default=None)
    r.add_argument("--ceiling", type=float, required=True)
    r.add_argument("--starts", default=STARTS_M3)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    from src.eval import reader_calib as rc
    root = rc.runs_root()
    live = os.path.join(root, "m3", "reader", "m1_final.live.json")
    ddir = getattr(a, "detective", None) or os.path.join(root, "m3", "detective")
    if a.cmd == "train":
        from src.eval.state_labels import data_root
        man = a.manifest or os.path.join(data_root(), "splits", "m1_final.json")
        train(man, a.out or ddir, a.seed, a.minutes, max_pairs=a.max_pairs, n_frames=a.frames, every=a.every)
    elif a.cmd == "ceiling":
        rep = ceiling_report(KeyDetective.load(ddir), a.manifest or live)
        out = a.out or os.path.join(ddir, "ceiling.json")
        json.dump(rep, open(out, "w"), indent=1)
        print(json.dumps({k: v for k, v in rep.items() if k in ("n", "acc9", "lateral", "longitudinal", "balanced_acc9")}))
    else:
        from src.eval.harness import resolve_model
        starts = json.load(open(a.starts))["starts"][:a.limit]
        run_rollout_eval(resolve_model(a.model), starts, a.out, KeyDetective.load(ddir), a.ceiling, a.model)


if __name__ == "__main__":
    main()
