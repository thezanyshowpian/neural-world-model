import json
import os

import numpy as np
import pytest

from src.data import format as fmt
from src.data import record as rec


class FakeEnv:
    """Tiny stand-in: native-size frames, ends (terminated) after `n` steps."""

    class action_space:
        n = 9

    def __init__(self, n=6):
        self.n = n
        self.ale = self  # fake ALE handle: getRAM() below

    def getRAM(self):
        r = np.zeros(128, np.uint8)
        r[22], r[46] = self.t % 256, (250 + self.t) % 256
        return r

    def reset(self, seed=None):
        self.rng, self.t = np.random.default_rng(seed), 0
        return self._obs(), {}

    def _obs(self):
        o = self.rng.integers(0, 255, (210, 160, 3), dtype=np.uint8)
        o[20, 30] = o[120, 10] = (0, 0, 0)  # any palette; stage code just has to be valid
        return o

    def step(self, a):
        self.t += 1
        return self._obs(), float(a == 1), self.t >= self.n, False, {}

    def close(self):
        pass


class Counter:
    name = "My Pol!"

    def reset(self, seed=0):
        self.i = seed

    def act(self, obs, info):
        self.i += 1
        return self.i % 9


def test_fake_env_roundtrip_and_naming(tmp_path):
    p = rec.record_episode(Counter(), 3, str(tmp_path), track="t", env=FakeEnv(6), size=16)
    assert p.endswith(os.path.join("my_pol", "my_pol-s3-000.npz"))
    ep = fmt.read_episode(p)
    assert ep["frames"].shape == (7, 16, 16, 3) and len(ep["actions"]) == 6 and ep["terminated"]
    assert ep["actions"].tolist() == [(3 + k) % 9 for k in range(1, 7)]
    assert ep["settings"]["track"] == "t" and ep["settings"]["size"] == 16 and ep["seed"] == 3


def test_max_steps_truncates_and_callable_name(tmp_path):
    def fn_policy(obs, info):
        return 1
    p = rec.record_episode(fn_policy, 0, str(tmp_path), max_steps=3, env=FakeEnv(50))
    ep = fmt.read_episode(p)
    assert os.path.basename(os.path.dirname(p)) == "fn_policy"
    assert len(ep["actions"]) == 3 and ep["truncated"] and not ep["terminated"]
    assert ep["rewards"].tolist() == [1.0] * 3


def test_record_indices_continue_and_seeds(tmp_path):
    out = str(tmp_path)
    a = rec.record(Counter(), 2, 10, out, env=FakeEnv(2))
    b = rec.record(Counter(), 1, 10, out, env=FakeEnv(2))
    assert [os.path.basename(x) for x in a + b] == ["my_pol-s10-000.npz", "my_pol-s11-001.npz", "my_pol-s10-002.npz"]


def test_reproducible(tmp_path):
    p1 = rec.record_episode("random_persist4", 5, str(tmp_path / "a"), env=FakeEnv(20))
    p2 = rec.record_episode("random_persist4", 5, str(tmp_path / "b"), env=FakeEnv(20))
    e1, e2 = fmt.read_episode(p1), fmt.read_episode(p2)
    assert np.array_equal(e1["actions"], e2["actions"]) and np.array_equal(e1["frames"], e2["frames"])


def test_resolve_policy():
    assert rec.policy_name(rec.resolve_policy("random")) == "random"
    assert rec.policy_name(rec.resolve_policy("random_persist4")) == "random_persist4"
    assert rec.policy_name(rec.resolve_policy("enduro_scripted")) == "enduro_scripted"
    assert rec.policy_name(rec.resolve_policy("src.p1.policies.base:Policy")) == "base"
    with pytest.raises(ValueError):
        rec.resolve_policy("nonsense")


def test_policy_exception_leaves_no_file(tmp_path):
    class Boom(Counter):
        def act(self, obs, info):
            raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        rec.record_episode(Boom(), 0, str(tmp_path), env=FakeEnv(5))
    assert not [f for _, _, fs in os.walk(tmp_path) for f in fs]


def test_play_recorder_assembly(tmp_path):
    pr = rec.PlayRecorder(str(tmp_path), seed=0, size=16)
    env = FakeEnv(3)
    obs, _ = env.reset(seed=0)
    for k in range(4):  # 3-step episode then 1 more step of a new one, flushed as truncated
        o2, r, te, tr, _ = env.step(1)
        pr(obs, o2, 1, r, te, tr, {})
        obs = o2
        if te:
            obs = env.reset(seed=1)  # gymnasium play passes the (obs, info) tuple here
    pr.flush()
    assert [os.path.basename(p) for p in pr.paths] == ["human-s0-000.npz", "human-s0-001.npz"]
    e0, e1 = (fmt.read_episode(p) for p in pr.paths)
    assert len(e0["actions"]) == 3 and e0["terminated"] and len(e1["actions"]) == 1 and e1["truncated"]
    assert e0["policy"] == "human"


def test_real_env_short(tmp_path):
    p, s = rec.record_episode("random", 0, str(tmp_path), max_steps=30, return_summary=True)
    ep = fmt.read_episode(p)
    assert ep["frames"].shape == (31, 64, 64, 3) and s["steps"] == 30
    assert json.loads(json.dumps(ep["settings"]))["frameskip"] == 4


def test_ram_arrays_and_no_ram(tmp_path):
    ep = fmt.read_episode(rec.record_episode(Counter(), 0, str(tmp_path / "a"), env=FakeEnv(4)))
    assert ep["ram_speed"].tolist() == [0, 1, 2, 3, 4] and ep["ram_player_x"].tolist() == [250, 251, 252, 253, 254]
    ep = fmt.read_episode(rec.record_episode(Counter(), 0, str(tmp_path / "b"), env=FakeEnv(4), ram=False))
    assert "ram_speed" not in ep and "ram_player_x" not in ep


def test_duplicate_warning(tmp_path, capsys):
    rec.record(Counter(), 1, 7, str(tmp_path), env=FakeEnv(3))
    assert "duplicates" not in capsys.readouterr().err
    rec.record(Counter(), 1, 7, str(tmp_path), env=FakeEnv(3))  # same policy+seed -> identical episode
    assert "duplicates" in capsys.readouterr().err
    rec.record(Counter(), 1, 8, str(tmp_path), env=FakeEnv(3))
    assert "duplicates" not in capsys.readouterr().err
    assert os.path.exists(tmp_path / "my_pol" / ".hashes.json")


def test_play_keymap():
    pygame = pytest.importorskip("pygame")
    m = rec.play_keys_to_action()
    assert sorted(m.values()) == list(range(1, 9))
    assert m[(pygame.K_SPACE,)] == 1 and m[tuple(sorted((pygame.K_SPACE, pygame.K_RIGHT)))] == 7
