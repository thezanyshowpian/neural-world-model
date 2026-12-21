"""Hybrid driver (scripted expert + learned network + exploration windows). Needs no ROM and no trained network."""
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
from src.data import format as fmt
from src.data import record as rec
from src.data.policies.rl.yuvraj import common, policy, teacher


def frame(t=0):
    o = np.zeros((210, 160, 3), np.uint8)
    o[:] = (50, 100, 50)
    o[:100] = (100, 150, 200)
    o[20, 30] = (100, 150, 200)
    o[120, 10] = (50, 100, 50)
    o[150, (t * 3) % 150:(t * 3) % 150 + 8] = 255
    return o


def ram(t=0):
    r = np.zeros(128, np.uint8)
    r[22], r[46], r[49] = 30 + t % 20, (t * 5) % 256, 255
    return r


class FakeEnv:
    class action_space:
        n = 9

    def __init__(self, n=40):
        self.n, self.ale = n, self

    def getRAM(self):
        return ram(self.t)

    def reset(self, seed=None):
        self.t = 0
        return frame(0), {}

    def step(self, a):
        self.t += 1
        return frame(self.t), float(a == 1), self.t >= self.n, False, {}

    def close(self):
        pass


def run(seed, steps=600, **env):
    for k, v in env.items():
        pytest.MonkeyPatch().setenv(k, v)
    p = policy.make()
    p.reset(seed)
    return [p.act(frame(t), {"ram": ram(t)}) for t in range(steps)], p


def test_gray84_shape():
    g = common.gray84(frame())
    assert g.shape == (84, 84) and g.dtype == np.uint8


def test_best_expert_uses_both_sides_of_the_road():
    assert teacher.best_expert(1).describe()["knobs"]["B"] == -teacher.best_expert(2).describe()["knobs"]["B"]


def test_actions_valid_deterministic_and_described(monkeypatch):
    monkeypatch.setenv("YV_LEAD", "varied")
    a1, p = run(3, 400)
    a2, _ = run(3, 400)
    assert a1 == a2 and set(a1) <= set(range(9))
    d = p.describe()
    json.dumps(d)
    assert d["lead"] == "varied" and d["rl_checkpoint"] is None
    assert run(4, 400)[0] != a1                      # another seed drives differently


def test_group_names_the_folder(monkeypatch):
    monkeypatch.setenv("YV_GROUP", "long_rl")
    assert policy.make().name == "yuvraj_long_rl"


def test_lead_without_networks_falls_back(monkeypatch):
    monkeypatch.setenv("YV_LEAD", "rl")               # no checkpoints given: the experts drive instead
    acts, _ = run(5, 300)
    assert len(acts) == 300


def test_exploration_scale_changes_how_much_is_overridden(monkeypatch):
    monkeypatch.setenv("YV_LEAD", "expert")
    rng_acts = {}
    for scale in ("0", "1.8"):
        monkeypatch.setenv("YV_EXPLORE", scale)
        acts, _ = run(6, 1500)
        rng_acts[scale] = len(set(acts))
    assert rng_acts["1.8"] >= rng_acts["0"]


def test_top_up_weights_push_the_missing_actions(monkeypatch):
    monkeypatch.setenv("YV_LEAD", "expert")
    base, _ = run(7, 3000)
    monkeypatch.setenv("YV_WEIGHTS", json.dumps([0, 0, 0, 0, 1, 0, 0, 0, 0]))     # only action 4 is missing
    fill, _ = run(7, 3000)
    assert np.mean(np.array(fill) == 4) > np.mean(np.array(base) == 4)


def test_record_roundtrip_keeps_style_and_ram(tmp_path, monkeypatch):
    monkeypatch.setenv("YV_GROUP", "explore_expert")
    path = rec.record_episode(policy.make(), 11, str(tmp_path), track="t", env=FakeEnv(30), size=16)
    ep = fmt.read_episode(path)
    assert ep["policy"] == "yuvraj_explore_expert" and len(ep["actions"]) == 30
    assert "ram_speed" in ep and ep["settings"]["extra"]["policy_style"]["lead"] == "expert"
