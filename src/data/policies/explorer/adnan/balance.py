"""Key-share balancing: per-episode rolling Balance (verbatim from the probe) and the track-level TrackBalance."""
import numpy as np

# Yuvraj's explorer, the fixed external half of the combined track.
YUVRAJ_REF = dict(steps=4.868740740740741 * 3600 * 15,
                  shares=np.array([8.48, 16.95, 8.16, 8.08, 9.10, 8.21, 8.28, 16.29, 16.45]) / 100.0)


class Balance:
    """Rolling per-key share (exponential decay per step); boost(k) = clip(target/share, lo, hi)."""
    def __init__(self, target=0.105, decay=0.9993, lo=0.25, hi=8.0, cap=None):
        self.cap = cap; self.t, self.d, self.lo, self.hi = target, decay, lo, hi; self.c = np.full(9, 1.0 / 9); self.n = 1.0
    def update(self, a):
        self.c *= self.d; self.c[a] += 1 - self.d
    def boost(self):
        b = np.clip(self.t / np.maximum(self.c, 1e-3), self.lo, self.hi)
        if getattr(self, 'cap', None): b = np.where(self.c > self.cap, 0.02, b)     # hard cap: keys above cap almost never picked
        return b


def hold_len(rng, kind, mean):
    if kind == 'geom': return int(min(30, 1 + rng.geometric(1.0 / max(mean, 1.0)) - 1 or 1))
    if kind == 'logn': return int(np.clip(round(rng.lognormal(np.log(mean), 0.7)), 1, 30))
    if kind == 'mix': return int(rng.integers(1, 4)) if rng.random() < 0.5 else int(rng.integers(6, 31))
    raise ValueError(kind)


class TrackBalance:
    """Track-level, deficit-first key bias. Projects the combined share of the whole track (Yuvraj's fixed half + the
    realised Adnan half + the not yet recorded rest at a uniform prior) and returns b_k = clip(goal / s_k, 0.3, 6)."""
    def __init__(self, floor=0.08, cap=0.25, goal=0.115, ref_counts=YUVRAJ_REF, planned_steps=4.0 * 3600 * 15):
        self.floor, self.cap, self.goal = floor, cap, goal
        self.ref_steps = float(ref_counts['steps']); self.ref = np.asarray(ref_counts['shares'], float) * self.ref_steps
        self.planned = float(planned_steps); self.counts = np.zeros(9)
    @property
    def steps(self):
        return float(self.counts.sum())
    def update(self, actions_counts_9):
        self.counts += np.asarray(actions_counts_9, float)
    def shares(self):
        rest = max(self.planned - self.steps, 0.0)
        return (self.ref + self.counts + rest / 9.0) / (self.ref_steps + max(self.planned, self.steps))
    def bias(self):
        return np.clip(self.goal / np.maximum(self.shares(), 1e-6), 0.3, 6.0) ** 1.0
