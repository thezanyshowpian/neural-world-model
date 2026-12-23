"""Recording driver: interleaved episodes of the three explorer kinds, with a track-level key-balance controller.
python -m src.data.policies.explorer.adnan.run --out data/adnan/explorer_v1 --counts 40,16,10 --workers 8 --wave 8"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

from . import make_policy
from .balance import TrackBalance

KINDS = ('anchored', 'crawler', 'wanderer')
KEYS = ('NOOP', 'FIRE', 'R', 'L', 'D', 'DR', 'DL', 'RF', 'LF')
MEAN_STEPS = dict(crawler=3000, wanderer=3600, anchored=3700)


def schedule(counts, seed0=0):
    """Deterministic interleave: list of (index, kind, seed). Largest remaining fraction goes first (ties by KINDS order)."""
    left = dict(zip(KINDS, counts)); tot = dict(left); out = []
    while sum(left.values()) > 0:
        k = max((k for k in KINDS if left[k] > 0), key=lambda k: left[k] / tot[k])
        left[k] -= 1; i = len(out); out.append((i, k, seed0 + i))
    return out


def counts_from_shares(shares, episodes, mean_steps=None):
    """Step-share fractions -> episode counts (largest remainder) using mean episode steps per kind."""
    ms = dict(MEAN_STEPS, **(mean_steps or {})); f = np.array([s / ms[k] for s, k in zip(shares, KINDS)]); f = f / f.sum() * episodes
    c = np.floor(f).astype(int)
    for j in np.argsort(-(f - c))[: episodes - c.sum()]: c[j] += 1
    return [int(x) for x in c]


def job(a):
    kind, seed, out, idx, bias = a
    from src.data.record import record_episode
    path = record_episode(make_policy(kind, key_bias=bias), seed, out, track='adnan', index=idx)
    return kind, path


def action_counts(path):
    return np.bincount(np.load(path)['actions'].astype(int), minlength=9)[:9]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/adnan/explorer_v1'); ap.add_argument('--episodes', type=int, default=0)
    ap.add_argument('--seed0', type=int, default=0); ap.add_argument('--shares', default='0.4,0.3,0.3', help='step fractions anchored,crawler,wanderer')
    ap.add_argument('--counts', default=None, help='episode counts anchored,crawler,wanderer (overrides --shares/--episodes)')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--wave', type=int, default=8)
    ap.add_argument('--bias-strength', type=float, default=1.0); ap.add_argument('--planned-hours', type=float, default=4.0)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args(argv)
    if a.counts: counts = [int(x) for x in a.counts.split(',')]
    else: counts = counts_from_shares([float(x) for x in a.shares.split(',')], a.episodes)
    sched = schedule(counts, a.seed0)
    if a.dry:
        for i, k, s in sched: print(i, k, s)
        return sched
    tb = TrackBalance(planned_steps=a.planned_hours * 3600 * 15); steps = 0
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        for w0 in range(0, len(sched), a.wave):
            bias = (tb.bias() ** a.bias_strength) if a.bias_strength > 0 else None
            res = pool.map(job, [(k, s, a.out, i, bias) for i, k, s in sched[w0:w0 + a.wave]])
            c = sum(action_counts(p) for _, p in res); tb.update(c); steps += int(c.sum())
            print(f"wave {w0 // a.wave}: {len(res)} eps, shares " + ' '.join(f"{n}={100 * x / max(c.sum(), 1):.1f}" for n, x in zip(KEYS, c))
                  + f" | adnan half {steps / 15 / 3600:.2f} h", flush=True)
    return sched


if __name__ == '__main__':
    main()
