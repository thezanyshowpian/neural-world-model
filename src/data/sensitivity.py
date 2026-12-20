"""Target 6: action-sensitivity of a FIXED tiny next-frame model (same recipe for every dataset).

Recipe (do not change per dataset, scores must be comparable; calibrated in project/specs/dataset.md section 8):
  model   : small conv net, ~94k params. Input = 4 past frames (12 ch, [-1,1]) + the action as a 9-channel one-hot
            plane stack; the action also modulates every conv layer through a learned per-layer scale/shift (FiLM, zero init).
            Output = residual added to the last past frame, clamped to [-1,1].
  data    : train split episodes (deduped, policy-stratified split of loader.split_episodes; a seeded policy-round-robin subset
            of at most max_train_eps) / held-out test split episodes (at most max_test_eps, same stratified pick, evaluated on
            a fixed seeded subsample of n_eval windows).
  training: Adam lr 2e-3, batch 64, MSE, `steps` = 3000 (full) or 600 (quick); 3 seeds (model init, window sampling, eval
            subsample and shuffle all depend on the seed); mean and std over seeds are reported.
  metric  : per-window PSNR on the [0,1] range ((x+1)/2), mean over windows. psnr_true uses the real action,
            psnr_shuffled a random permutation of the test actions (fixed generator). drop_db = true - shuffled.
  rule    : PASS = full-recipe 3-seed mean drop >= 0.5 dB (absolute, score.PASS_DROP_DB); baseline in src/data/baseline.json is reference only.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.loader import EnduroWindows, split_episodes

FULL_STEPS, QUICK_STEPS = 3000, 600
BATCH, LR, CONTEXT, N_EVAL = 64, 2e-3, 4, 1024
BASELINE = dict(psnr_true=31.7, psnr_shuffled=31.4, drop_db=0.3)  # the trial's own number, kept for reference only


class TinyNet(nn.Module):
    def __init__(self, ctx: int = CONTEXT, n_act: int = 9, w: int = 48):
        super().__init__()
        self.n_act = n_act
        self.c1 = nn.Conv2d(3 * ctx + n_act, w, 3, padding=1)
        self.c2 = nn.Conv2d(w, w, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(w, w, 3, padding=1)
        self.c4 = nn.Conv2d(w, w, 3, padding=1)
        self.film = nn.ModuleList([nn.Embedding(n_act, 2 * w) for _ in range(4)])  # per-layer scale/shift from the action
        for e in self.film:
            nn.init.zeros_(e.weight)
        self.up = nn.ConvTranspose2d(w, w // 2, 4, stride=2, padding=1)
        self.out = nn.Conv2d(w // 2 + 3, 3, 3, padding=1)

    def _f(self, h, i, action):
        g, b = self.film[i](action)[:, :, None, None].chunk(2, 1)
        return F.relu(h * (1 + g) + b)

    def forward(self, past, action):  # past (B,C,3,S,S), action (B,)
        B, C, _, S, _ = past.shape
        x = past.reshape(B, C * 3, S, S)
        oh = F.one_hot(action, self.n_act).float()[:, :, None, None].expand(B, self.n_act, S, S)
        h = self._f(self.c1(torch.cat([x, oh], 1)), 0, action)
        h = self._f(self.c2(h), 1, action)
        h = self._f(self.c3(h), 2, action)
        h = self._f(self.c4(h), 3, action)
        h = F.relu(self.up(h))
        res = self.out(torch.cat([h, past[:, -1]], 1))
        return (past[:, -1] + res).clamp(-1, 1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _psnr(pred, target):  # tensors in [-1,1]; per-sample PSNR on [0,1] range
    mse = (((pred - target) / 2) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
    return -10 * torch.log10(mse)


def _batch(ds, idx, device):
    items = [ds[int(i)] for i in idx]
    return (torch.stack([it["past"] for it in items]).to(device), torch.stack([it["action"] for it in items]).to(device),
            torch.stack([it["next"] for it in items]).to(device))


def _policy_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0].rsplit("-s", 1)[0]


def _pick(paths, k, seed):
    """Seeded subset of at most k episodes, taken round-robin over policies (stratified)."""
    paths = sorted(paths)
    if len(paths) <= k:
        return paths
    rng = np.random.default_rng(seed)
    pools = {}
    for p in paths:
        pools.setdefault(_policy_of(p), []).append(p)
    for v in pools.values():
        rng.shuffle(v)
    out = []
    while len(out) < k:
        for pol in sorted(pools):
            if pools[pol] and len(out) < k:
                out.append(pools[pol].pop())
    return sorted(out)


def _run_seed(dtr, dte, seed, steps, device, n_eval):
    torch.manual_seed(seed)
    model = TinyNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(dtr), (BATCH,), generator=g)
        past, act, nxt = _batch(dtr, idx, device)
        loss = F.mse_loss(model(past, act), nxt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    ge = torch.Generator().manual_seed(seed + 1)
    n = min(n_eval, len(dte))
    eidx = torch.randperm(len(dte), generator=ge)[:n]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 2))
    model.eval()
    pt, ps = [], []
    with torch.no_grad():
        for s in range(0, n, 128):
            past, act, nxt = _batch(dte, eidx[s:s + 128], device)
            pt.append(_psnr(model(past, act), nxt))
            sh = _batch(dte, eidx[perm[s:s + 128]], device)[1]  # actions of other test windows
            ps.append(_psnr(model(past, sh), nxt))
    return torch.cat(pt).mean().item(), torch.cat(ps).mean().item(), n_params(model), n


def action_sensitivity(paths, quick: bool = False, seed: int = 0, device=None, steps: int | None = None,
                       test_fraction: float = 0.1, max_train_eps: int | None = None, max_test_eps: int | None = None,
                       n_eval: int = N_EVAL, split_seed: int = 0, n_seeds: int = 3) -> dict:
    """paths: all episode files. Split by episode (loader.split_episodes: dedupe, stratified by policy), train on the train
    split, evaluate on the test split. Runs n_seeds seeds (seed, seed+10, ...) on the same episodes and reports mean and std.
    Keys: psnr_true, psnr_shuffled, drop_db (means), *_std, per_seed, steps, seconds, ..."""
    t0 = time.time()
    device = torch.device(device or "cpu")
    steps = steps if steps is not None else (QUICK_STEPS if quick else FULL_STEPS)
    max_train_eps = max_train_eps or (6 if quick else 16)
    max_test_eps = max_test_eps or (3 if quick else 6)
    tr, te = split_episodes(paths, test_fraction, split_seed)
    if not te:  # a single episode cannot be split: report honestly by evaluating on the train episode
        te = tr
    tr, te = _pick(tr, max_train_eps, split_seed), _pick(te, max_test_eps, split_seed)
    dtr, dte = EnduroWindows(tr, CONTEXT, cache=True), EnduroWindows(te, CONTEXT, cache=True)
    if len(dtr) == 0 or len(dte) == 0:
        raise ValueError("no windows to train/evaluate on")
    per = []
    for k in range(n_seeds):
        pt, ps, npar, n = _run_seed(dtr, dte, seed + 10 * k, steps, device, n_eval)
        per.append(dict(seed=seed + 10 * k, psnr_true=pt, psnr_shuffled=ps, drop_db=pt - ps))
    col = lambda key: np.array([r[key] for r in per])
    out = dict(steps=steps, seconds=time.time() - t0, n_params=npar, n_seeds=n_seeds, n_train_episodes=len(tr),
               n_test_episodes=len(te), test_policies=sorted({_policy_of(p) for p in te}), n_eval_windows=n,
               per_seed=per, baseline=BASELINE)
    for key in ("psnr_true", "psnr_shuffled", "drop_db"):
        out[key], out[key + "_std"] = float(col(key).mean()), float(col(key).std())
    return out
