"""Noisy explorer (Yuvraj's half): drives badly on purpose, in a controlled way, to show the world model what good
drivers never show. Two kinds, recorded with src/data/record.py:

  pure      no expert inside. Keys are chosen at random and HELD for 1-30 steps (many short taps, some long holds).
            Styles: drunk (mostly accelerate with random swerves), brake (brake-happy with stop-and-go), mixed
            (balanced, a little accelerate bias). A speed governor keeps the car moving so it meets traffic.
  anchored  a skilled driver (the Hybrid policy of rl/yuvraj) with controlled randomness: bursts of random held keys,
            started more often in interesting moments (car close ahead, night/fog, right after a crash), after which
            the skilled driver takes over again, so the data also shows recovery.

Both kinds steer toward what is still missing: a key-need table (9 numbers) and a cell-need table (situation x key) are
read from the file in YE_TARGET_FILE (written by the notebook after each round) and bias which key is chosen next.
Environment: YE_KIND pure|anchored, YE_STYLE drunk|brake|mixed|auto, YE_LEAD expert|varied|rl (anchored), YE_CKPTS json,
YE_GROUP (folder name), YE_TARGET_FILE (json {"key_need": [9], "cell_need": [1215]})."""
import json
import os

import numpy as np

from src.data.policies.explorer.yuvraj import situations as sit

# actions: 0 NOOP 1 FIRE 2 RIGHT 3 LEFT 4 DOWN 5 DOWNRIGHT 6 DOWNLEFT 7 RIGHTFIRE 8 LEFTFIRE
STYLES = {
    "drunk": [.05, .33, .07, .07, .05, .05, .05, .165, .165],
    "brake": [.08, .20, .06, .06, .20, .10, .10, .10, .10],
    "mixed": [.11, .15, .11, .11, .11, .11, .11, .115, .115],
}
GO = (1, 7, 8)                 # keys that accelerate
HOLDS = ((0.35, 1, 3), (0.40, 4, 12), (0.25, 13, 30))   # pure: (share, shortest, longest) = taps, short holds, long holds
BURST_HOLDS = ((0.50, 1, 3), (0.35, 4, 8), (0.15, 9, 16))   # anchored: shorter, or the skilled driver never gets going
GOVERN_BELOW, GOVERN_AFTER = 12, 30     # pure explorer: below speed 12 for 30 steps (outside stop-and-go) -> accelerate burst
KEY_GAIN, CELL_GAIN = 3.5, 4.0


def draw_hold(rng, holds=HOLDS):
    p = np.array([h[0] for h in holds])
    _, lo, hi = holds[int(rng.choice(len(holds), p=p / p.sum()))]
    return int(rng.integers(lo, hi + 1))


class Needs:
    """What is still missing, read from the notebook's table (all zeros when there is none)."""
    def __init__(self, path):
        self.key, self.cell = np.zeros(sit.N_ACT), np.zeros(sit.N_CELL)
        self.rare = dict.fromkeys(("standing_still", "road_edge", "passed", "crashes", "brake_at_speed", "steer_no_car"), 0.0)
        if path and os.path.exists(path):
            d = json.load(open(path))
            self.key, self.cell = np.asarray(d["key_need"], float), np.asarray(d["cell_need"], float)
            self.rare.update(d.get("rare_need", {}))

    def go_key(self, rng):
        """Which accelerating key to hold for a speed-up: the less used one is more likely."""
        w = np.clip(1 + KEY_GAIN * self.key[list(GO)], 0.15, 5.0)
        return int(rng.choice(GO, p=w / w.sum()))

    def weights(self, base, box, speed=0, car=1):
        """base key weights x (1 + gain x need), key need in -1..1 (negative = too much of that key already).
        The rare-situation needs (0..1, how far below the expert tracks we still are) push the keys that create them."""
        w = np.asarray(base, float) * np.clip(1 + KEY_GAIN * self.key, 0.15, 5.0)
        w = w * (1 + CELL_GAIN * self.cell[box * sit.N_ACT:(box + 1) * sit.N_ACT])
        if speed >= sit.FAST_BRAKE_SPEED:
            w[list(sit.BRAKES)] *= 1 + 3 * self.rare["brake_at_speed"]
        if car == 0:
            w[list(sit.STEER)] *= 1 + 1.5 * self.rare["steer_no_car"]
        return w / w.sum()


class Explorer:
    needs_ram = True

    def __init__(self):
        self.kind = os.environ.get("YE_KIND", "pure")
        self.style_pref = os.environ.get("YE_STYLE", "auto")
        self.lead = os.environ.get("YE_LEAD", "expert")
        self.needs = Needs(os.environ.get("YE_TARGET_FILE"))
        self.name = "yuvraj_" + os.environ.get("YE_GROUP", self.kind)
        self.hybrid = None
        if self.kind == "anchored":
            from src.data.policies.rl.yuvraj.policy import Hybrid
            os.environ.update(YV_LEAD=self.lead, YV_EXPLORE="0", YV_CKPTS=os.environ.get("YE_CKPTS", "[]"),
                              YV_GROUP="anchor")
            os.environ.pop("YV_WEIGHTS", None)
            self.hybrid = Hybrid()

    def reset(self, seed=0):
        self.rng = np.random.default_rng([int(seed), 11])
        self.tracker = sit.Tracker()
        if self.hybrid:
            self.hybrid.reset(seed)
        names = list(STYLES)
        self.main = self.style_pref if self.style_pref in STYLES else str(self.rng.choice(names))
        self.eps = float(os.environ.get("YE_EPS") or self.rng.uniform(0.03, 0.15))   # anchored: share of steps taken over by random keys
        self.style, self.window = self.main, 0
        self.key, self.left = 1, 0
        self.slow, self.stop_left, self.since_crash, self.last_speed = 0, 0, 999, 60
        self.bursts = [0]
        # record.py calls describe() before the episode and saves the dict after it: the live objects below keep filling
        self.desc = {"kind": self.kind, "main_style": self.main, "epsilon": round(self.eps, 3), "bursts": self.bursts,
                     "cells": self.tracker.cells, "rare": self.tracker.rare}
        if self.hybrid:
            self.desc["anchor"] = self.hybrid.describe()

    def describe(self):
        return self.desc

    def _pick(self, box, speed, car=1):
        base = STYLES[self.style]
        k = int(self.rng.choice(sit.N_ACT, p=self.needs.weights(base, box, speed, car)))
        hold = draw_hold(self.rng, HOLDS if self.kind == "pure" else BURST_HOLDS)
        if k in sit.STEER:                                     # longer steering holds reach the road edge
            hold = min(int(hold * (1 + self.needs.rare["road_edge"])), 30)
        return k, hold

    def act(self, obs, info):
        ram = info["ram"]
        p, speed, _ = sit.box_parts(obs, ram)
        box = sit.box_index(p)
        self.since_crash = 0 if speed <= self.last_speed - 15 else self.since_crash + 1
        self.last_speed = speed
        a = self._pure(box, speed, p) if self.kind == "pure" else self._anchored(obs, info, box, speed, p)
        self.tracker.update(p, speed, a)
        return a

    # ---- pure explorer ----
    def _pure(self, box, speed, p):
        if self.window == 0:                                   # new style window (the main style is most likely)
            names = list(STYLES)
            probs = np.array([0.6 if n == self.main else 0.2 for n in names])
            self.style = str(self.rng.choice(names, p=probs / probs.sum()))
            self.window = int(self.rng.integers(300, 1200))
        self.window -= 1
        self.slow = self.slow + 1 if speed < GOVERN_BELOW else 0
        if self.stop_left > 0:                                  # stop-and-go: stand still for a while
            self.stop_left -= 1
            return 0 if speed < sit.STILL_SPEED + 6 else 4
        if self.slow > GOVERN_AFTER:                            # keep the car moving so it meets traffic
            self.slow, self.key, self.left = 0, self.needs.go_key(self.rng), int(self.rng.integers(8, 16))
        if self.left == 0:
            r = self.needs.rare
            still = max(r["standing_still"], r["passed"])         # being passed happens when we are slow among traffic
            if speed >= 20 and self.rng.random() < (0.012 if self.style == "brake" else 0.004) * (1 + 3 * still):
                self.stop_left = int(self.rng.integers(12, 40))
            if speed < 40 and self.rng.random() < 0.03 + 0.07 * r["crashes"]:   # a run at speed: random keys there end in crashes
                self.key, self.left = self.needs.go_key(self.rng), int(self.rng.integers(12, 25))
            else:
                self.key, self.left = self._pick(box, speed, p[3])
        self.left -= 1
        return self.key

    # ---- expert-anchored explorer ----
    def _anchored(self, obs, info, box, speed, p):
        base = int(self.hybrid.act(obs, info))                  # every step, so the driver's own state stays right
        if self.left > 0:
            self.left -= 1
            return self.key
        mean_hold = sum(h[0] * (h[1] + h[2]) / 2 for h in BURST_HOLDS) / sum(h[0] for h in BURST_HOLDS)
        rate = self.eps / max(mean_hold * (1 - self.eps), 1.0)  # chance per step of starting a burst
        boost = 1.0 + 1.0 * (p[3] == 2) + 0.5 * (p[0] >= 3) + 1.5 * (self.since_crash < 15)
        boost *= 1 + 2.0 * float(self.needs.cell[box * sit.N_ACT:(box + 1) * sit.N_ACT].mean())
        if speed >= 40 and p[3] == 2:
            boost *= 1 + 2.0 * self.needs.rare["crashes"]          # random keys at speed next to a car make crashes
        if self.rng.random() < min(rate * boost, 0.5):
            self.style = str(self.rng.choice(list(STYLES)))
            self.key, self.left = self._pick(box, speed, p[3])
            self.left -= 1
            self.bursts[0] += 1
            return self.key
        return base


def make():
    return Explorer()
