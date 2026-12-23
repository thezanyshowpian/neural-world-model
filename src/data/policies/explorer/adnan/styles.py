"""Held explorer (crawler / wanderer / uniform): port of the probe `Held`, plus the default-off key_bias."""
import numpy as np
from src.data.policies.scripted.adnan import perception as P
from .balance import Balance, hold_len

FIRE_FAM, BRAKE_FAM, STEER = (1, 7, 8), (4, 5, 6), (2, 3, 5, 6, 7, 8)


class Held:
    """pure explorer. style crawler | wanderer | uniform"""
    needs_ram = True
    def __init__(self, style='crawler', balance=True, hold='logn', hold_mean=8, vfloor=None, target=0.105, hi=8.0, cap=None, vcap=None, stall_n=12, key_bias=None):
        self.hi, self.cap, self.vcap_arg, self.stall_n = hi, cap, vcap, stall_n
        self.style, self.use_bal, self.hold_kind, self.hold_mean, self.vfloor_arg, self.target = style, balance, hold, hold_mean, vfloor, target
        self.key_bias = None if key_bias is None else np.asarray(key_bias, float)
        self.name = 'explorer_' + style
    def reset(self, seed):
        self.rng = np.random.default_rng([int(seed), 17]); r = self.rng
        self.bal = Balance(self.target, hi=self.hi, cap=self.cap); self.key, self.left = 0, 0; self.edges = P.DEFAULT_EDGES; self.t = 0
        if self.style == 'crawler':
            self.vcap = r.uniform(12, 26) if self.vcap_arg is None else r.uniform(*self.vcap_arg); self.vfloor = 6 if self.vfloor_arg is None else self.vfloor_arg
            self.w = np.array([3, 1.5, 1, 1, 1.2, 1, 1, .6, .6])
        elif self.style == 'wanderer':
            self.vcap = 99; self.vfloor = r.uniform(18, 32) if self.vfloor_arg is None else self.vfloor_arg
            self.w = np.array([.6, 1, 1.2, 1.2, .7, .8, .8, 1.5, 1.5]); self.side = r.choice([-1, 1]); self.side_left = int(r.integers(60, 200))
            self.tgt = r.uniform(.65, .9)
        else:
            self.vcap = 99; self.vfloor = 14 if self.vfloor_arg is None else self.vfloor_arg; self.w = np.ones(9)
        self.stall = 0
    def describe(self): return dict(style=self.style, vcap=round(float(self.vcap), 1), vfloor=round(float(self.vfloor), 1), hold=self.hold_kind)
    def _pick(self, v, lat):
        w = self.w.copy()
        if self.style == 'wanderer':
            self.side_left -= 1
            if self.side_left <= 0: self.side = -self.side if self.rng.random() < .7 else self.side; self.side_left = int(self.rng.integers(60, 200))
            err = self.side * self.tgt - lat      # >0: need to move right
            if abs(err) > .12:
                good = (2, 5, 7) if err > 0 else (3, 6, 8); w[list(good)] *= 4.0 * min(abs(err) / .3, 2.5)
        if self.use_bal: w = w * self.bal.boost()
        if self.key_bias is not None: w = w * self.key_bias
        if v > self.vcap: w[list(BRAKE_FAM)] *= 6
        if v < self.vfloor and self.stall > self.stall_n:     # keep the car moving: forced FIRE family
            w[:] = 0; w[list(FIRE_FAM)] = [1, 1, 1]
        p = w / w.sum(); k = int(self.rng.choice(9, p=p))
        return k
    def act(self, obs, info):
        r = info['ram']; v = int(r[22]); px = P.player_x(r); l, rt = P.road_edges(obs, self.edges); self.edges = (l, rt)
        lat = (px - (l + rt) / 2) / max((rt - l) / 2, 1)
        self.stall = self.stall + 1 if v < self.vfloor else 0
        if self.left <= 0 or (v > self.vcap and self.key not in BRAKE_FAM):
            self.key = self._pick(v, lat); self.left = hold_len(self.rng, self.hold_kind, self.hold_mean)
        self.left -= 1; self.bal.update(self.key); self.t += 1
        return self.key
