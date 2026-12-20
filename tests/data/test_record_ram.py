import numpy as np
import pytest

from src.data import format as fmt
from src.data import record as rec
from tests.data.test_record import FakeEnv


class Stub:
    def __init__(self, needs_ram=None, styles=None):
        if needs_ram is not None:
            self.needs_ram = needs_ram
        self.styles, self.n_reset, self.infos = styles, 0, []

    name = "stub"

    def reset(self, seed=0):
        self.n_reset += 1

    def describe(self):
        return self.styles[self.n_reset - 1]

    def act(self, obs, info):
        self.infos.append(info)
        return 0


def test_needs_ram_every_act(tmp_path):
    pol = Stub(True, [{"a": 1}])
    rec.record_episode(pol, 0, str(tmp_path), env=FakeEnv(4), ram=False)
    assert len(pol.infos) == 4
    for i in pol.infos:
        assert i["ram"].dtype == np.uint8 and len(i["ram"]) == 128


def test_no_needs_ram_no_ram(tmp_path):
    pol = Stub(None, [{}])
    rec.record_episode(pol, 0, str(tmp_path), env=FakeEnv(3))
    assert pol.infos and all("ram" not in i for i in pol.infos)


def test_fake_env_without_ale_skips(tmp_path):
    class Bare(FakeEnv):
        def __init__(self):
            super().__init__(3)
            del self.ale
    pol = Stub(True, [{}])
    rec.record_episode(pol, 0, str(tmp_path), env=Bare(), ram=False)
    assert all("ram" not in i for i in pol.infos)


def test_policy_style_saved_per_episode(tmp_path):
    pol = Stub(False, [{"s": "fast"}, {"s": "slow"}])
    extra = {"k": 1}
    paths = rec.record(pol, 2, 0, str(tmp_path), env=FakeEnv(2), extra=extra)
    ex = [fmt.read_episode(p)["settings"]["extra"] for p in paths]
    assert ex[0]["policy_style"] == {"s": "fast"} and ex[1]["policy_style"] == {"s": "slow"}
    assert ex[0]["k"] == 1 and extra == {"k": 1}


def test_real_env_ram_matches_stored_speed(tmp_path):
    pytest.importorskip("ale_py")
    try:
        env = rec.make_env()
    except Exception as e:  # ROM missing
        pytest.skip(str(e))
    pol = Stub(True, [{}])
    pol.act = lambda obs, info: (pol.infos.append(info), 1)[1]
    try:
        p = rec.record_episode(pol, 0, str(tmp_path), max_steps=30, env=env)
    finally:
        env.close()
    stored = fmt.read_episode(p)["ram_speed"]
    assert len(pol.infos) == 30
    for t, i in enumerate(pol.infos):
        assert i["ram"][22] == stored[t]
