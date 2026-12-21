"""Hybrid driver for recording with src/data/record.py. One policy, three ingredients:
  1. scripted expert behaviour  (Adnan's expert: our best settings, and its default personalities)
  2. learned RL behaviour       (network that imitated the expert and was then improved with PPO)
  3. controlled exploration     (short windows of held random actions, after which the driver recovers)
Who drives and how much it explores both change every few seconds, so no episode follows one fixed route.
Environment: YV_LEAD = expert | varied | rl, YV_CKPTS = json list of .sb3 files,
YV_EXPLORE (scales exploration), YV_GROUP (dataset sub-folder), YV_WEIGHTS (json: 9 action weights, used by the top-up)."""
import json
import os

import numpy as np
import torch
from stable_baselines3 import PPO

from src.data.policies.scripted.adnan.policy import AdnanExpert
from src.data.policies.rl.yuvraj.common import gray84
from src.data.policies.rl.yuvraj.teacher import best_expert

# actions: 0 NOOP 1 FIRE 2 RIGHT 3 LEFT 4 DOWN 5 DOWNRIGHT 6 DOWNLEFT 7 RIGHTFIRE 8 LEFTFIRE
ANY = [1.2, .3, 1, 1, .8, .8, .8, .6, .6]
MODES = {  # window type: (how often, share of steps overridden, longest burst, window length, action weights)
    "clean":  (0.48, 0.00, 2,  (200, 700), ANY),
    "drive":  (0.18, 0.12, 8,  (150, 500), ANY),
    "wander": (0.14, 0.32, 12, (100, 300), ANY),                                  # recoveries from bad positions
    "swerve": (0.09, 0.45, 20, (100, 250), [0, 0, 1, 1, 0, .5, .5, 1.5, 1.5]),    # side to side, road edges
    "brake":  (0.08, 0.50, 16, (60, 200),  [.3, 0, 0, 0, 1.6, 1, 1, 0, 0]),         # braking, being overtaken
    "crawl":  (0.03, 0.70, 45, (60, 180),  [3, .2, .3, .3, .5, .2, .2, 0, 0]),    # stops and restarts
}
LEADS = {  # who drives, per window
    "expert": {"expert": 0.75, "varied": 0.15, "rl": 0.10},
    "varied": {"expert": 0.10, "varied": 0.80, "rl": 0.10},
    "rl":     {"expert": 0.10, "varied": 0.10, "rl": 0.80},
    "eval_rl":     {"rl": 1.0},          # skill check only: no mixing
    "eval_expert": {"expert": 1.0},
}


class Hybrid:
    needs_ram = True

    def __init__(self):
        torch.set_num_threads(1)
        self.lead = os.environ.get("YV_LEAD", "expert")
        self.explore = float(os.environ.get("YV_EXPLORE", "1.0"))
        self.fill = json.loads(os.environ.get("YV_WEIGHTS", "null"))
        self.ckpts = json.loads(os.environ.get("YV_CKPTS", "[]"))
        self.nets = [PPO.load(p, device="cpu").policy for p in self.ckpts]
        self.name = "yuvraj_" + os.environ.get("YV_GROUP", self.lead)

    def reset(self, seed=0):
        self.rng = np.random.default_rng([int(seed), 7])
        self.best = best_expert(int(seed))
        self.varied = AdnanExpert()
        self.varied.reset(int(seed))
        self.k = int(self.rng.integers(len(self.nets))) if self.nets else -1
        self.temp = float(self.rng.uniform(0.6, 1.15))
        self.stack = np.zeros((4, 84, 84), np.uint8)
        self.left, self.burst, self.window, self.driver, self.mode = 0, 0, 0, "expert", "clean"
        self.steps = {m: 0 for m in [*MODES, "fill", "expert", "varied", "rl"]}

    def describe(self):
        name = lambda p: os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p)
        return {"lead": self.lead, "expert_personality": self.varied.personality,
                "rl_checkpoint": name(self.ckpts[self.k]) if self.nets else None,
                "temperature": round(self.temp, 2), "explore": self.explore, "fill_weights": self.fill}

    def _new_window(self):
        weights = dict(LEADS[self.lead])
        if not self.nets:
            weights.pop("rl", None)
        p = np.array(list(weights.values()))
        self.driver = str(self.rng.choice(list(weights), p=p / p.sum()))
        if self.fill and self.rng.random() < 0.5:          # top-up: half the windows push the missing actions
            self.mode, self.cfg = "fill", (0.6, 6, self.fill)
            self.window = int(self.rng.integers(100, 300))
            return
        names = list(MODES)
        self.mode = str(self.rng.choice(names, p=[MODES[m][0] for m in names]))
        _, share, longest, (lo, hi), acts = MODES[self.mode]
        self.cfg = (min(share * self.explore, 0.8), longest, acts)
        self.window = int(self.rng.integers(lo, hi))

    def act(self, obs, info):
        # both experts see every step, so their internal state stays right when they take over
        a_best, a_varied = self.best.act(obs, info), self.varied.act(obs, info)
        self.stack = np.concatenate([self.stack[1:], gray84(obs)[None]])
        if self.window == 0:
            self._new_window()
            self.left = 0
        self.window -= 1
        self.steps[self.mode] += 1
        share, longest, weights = self.cfg
        if self.left == 0 and share > 0:
            mean = (2 + longest) / 2
            if self.rng.random() < share / ((1 - share) * mean + 1e-9):
                w = np.asarray(weights, float)
                self.burst = int(self.rng.choice(9, p=w / w.sum()))
                self.left = int(self.rng.integers(2, longest + 1))
        if self.left > 0:
            self.left -= 1
            return self.burst
        self.steps[self.driver] += 1
        if self.driver == "rl":
            with torch.no_grad():
                dist = self.nets[self.k].get_distribution(torch.as_tensor(self.stack[None])).distribution
                p = dist.probs[0].numpy().astype(float) ** (1 / self.temp)
            return int(self.rng.choice(9, p=p / p.sum()))
        return a_best if self.driver == "expert" else a_varied


def make():
    return Hybrid()
