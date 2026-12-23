"""Expert-anchored explorer: AdnanExpert with eps bursts. Port of the probe `Anchored`, plus the default-off key_bias."""
import numpy as np
from src.data.policies.scripted.adnan import perception as P
from src.data.policies.scripted.adnan.policy import AdnanExpert
from .balance import Balance


class Anchored:
    """AdnanExpert + eps bursts. eps per episode; burst starts with prob q (x trigger boosts); min gap = recovery."""
    needs_ram = True
    def __init__(self, eps=(0.05, 0.30), triggers=True, balance=True, hold_mean=6, gap=(20, 60), target=0.105, hi=8.0, cap=None, vceil=None, aimed=0.0, near_mult=2.5, key_bias=None):
        self.near_mult = near_mult
        self.hi, self.cap, self.vceil, self.aimed = hi, cap, vceil, aimed
        self.eps_rng, self.triggers, self.use_bal, self.hold_mean, self.gap_rng, self.target = eps, triggers, balance, hold_mean, gap, target
        self.key_bias = None if key_bias is None else np.asarray(key_bias, float)
        self.name = 'explorer_anchored'; self.exp = AdnanExpert()
    def reset(self, seed):
        self.rng = np.random.default_rng([int(seed), 23]); self.exp.reset(int(seed)); self.eps = float(self.rng.uniform(*self.eps_rng))
        self.bal = Balance(self.target, hi=self.hi, cap=self.cap); self.left = 0; self.key = 0; self.gap = 0; self.prev_v = 6; self.since_crash = 999; self.burst_steps = 0; self.t = 0
        self.edges = P.DEFAULT_EDGES
        self.vc = float(self.rng.uniform(*self.vceil)) if (self.vceil and self.rng.random() < 0.5) else 99.0
    def describe(self): return dict(eps=round(self.eps, 3), triggers=self.triggers, expert=self.exp.describe())
    def act(self, obs, info):
        a_exp = int(self.exp.act(obs, info)); r = info['ram']; v = int(r[22]); self.t += 1
        if v > self.vc and self.left <= 0:       # per-episode speed ceiling: brake variant that keeps the expert's steering side
            a_exp = 5 if a_exp in (2, 5, 7) else 6 if a_exp in (3, 6, 8) else 4
        crashed = v - self.prev_v <= -15; self.prev_v = v; self.since_crash = 0 if crashed else self.since_crash + 1
        if self.left > 0:
            self.left -= 1; self.bal.update(self.key); self.burst_steps += 1
            if self.left == 0: self.gap = int(self.rng.integers(*self.gap_rng))
            return self.key
        self.gap = max(0, self.gap - 1)
        if self.gap > 0: self.bal.update(a_exp); return a_exp
        # burst start probability: base so that burst share ~ eps (mean burst len hold_mean)
        q = self.eps / (self.hold_mean * (1 - self.eps) + 1e-9)
        if self.triggers:
            px = P.player_x(r); cars = P.cars_from_ram(r)
            near = any(0 < 143 - y < 40 and abs(x + 4 - px) < 24 for _, y, x in cars)
            q *= (self.near_mult if near else 1.0) * (3.0 if self.since_crash < 15 else 1.0)
        if self.rng.random() < q:
            w = np.ones(9)
            if self.use_bal: w = w * self.bal.boost()
            if self.key_bias is not None: w = w * self.key_bias
            self.key = int(self.rng.choice(9, p=w / w.sum()))
            if self.triggers and self.aimed and near and self.rng.random() < self.aimed:   # aimed burst: steer toward the near car's side
                cx = min(((abs(x + 4 - px), x + 4 - px) for _, y, x in cars if 0 < 143 - y < 40 and abs(x + 4 - px) < 24))[1]
                self.key = int(self.rng.choice((2, 5, 7) if cx > 0 else (3, 6, 8)))
            self.left = max(0, int(np.clip(round(self.rng.lognormal(np.log(self.hold_mean), 0.6)), 1, 20)) - 1)
            self.bal.update(self.key); self.burst_steps += 1; return self.key
        self.bal.update(a_exp); return a_exp
