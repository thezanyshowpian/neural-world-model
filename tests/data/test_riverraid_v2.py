"""Tests for RiverRaidV2 (ticket p1-002): fuel reader sanity and a short episode smoke test."""
import numpy as np
import pytest

from src.p1.policies.riverraid_v2 import RiverRaidV2, depot_boxes, needle_col, read_fuel

NEEDLE = (252, 252, 84)


def _hud(col):
    f = np.zeros((210, 160, 3), np.uint8)
    f[179:189, col:col + 2] = NEEDLE
    return f


def test_reader_synthetic_needle():
    assert read_fuel(_hud(99)) == pytest.approx(251.5)      # full
    assert read_fuel(_hud(68)) == pytest.approx(3.5)        # empty end
    assert read_fuel(_hud(83)) == pytest.approx(123.5)
    assert needle_col(np.zeros((210, 160, 3), np.uint8)) is None
    assert read_fuel(np.zeros((210, 160, 3), np.uint8), last=77.0) == 77.0


def test_depot_boxes_separate_components():
    m = np.zeros((162, 160), bool)
    m[10:30, 20:28] = True
    m[100:120, 120:128] = True
    b = sorted(depot_boxes(m))
    assert len(b) == 2 and b[0][2] == 20 and b[1][3] == 127


def test_act_on_blank_play_area_is_valid():
    f = np.zeros((210, 160, 3), np.uint8)
    f[:162] = (45, 50, 184)                                   # all water
    f[140:148, 78:86] = (232, 232, 74)                        # jet
    pol = RiverRaidV2()
    pol.reset(0)
    a = pol.act(f, {})
    assert isinstance(a, int) or np.issubdtype(type(a), np.integer)
    assert 0 <= a < 18


def test_reader_vs_ram_and_short_episode():
    pytest.importorskip("ale_py")
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    env = gym.make("ALE/Riverraid-v5", full_action_space=False)
    obs, info = env.reset(seed=0)
    pol = RiverRaidV2()
    pol.reset(0)
    errs = []
    for t in range(60):
        a = pol.act(obs, info)
        assert 0 <= a < 18
        obs, r, te, tr, info = env.step(a)
        errs.append(abs(read_fuel(obs) - int(env.unwrapped.ale.getRAM()[55])))
        if te or tr:
            break
    assert np.mean(errs) < 8
    # calibration check: set RAM fuel (test only), the needle follows it within one column (8 units)
    for v in (10, 100, 200):
        env.unwrapped.ale.setRAM(55, v)
        for _ in range(3):
            obs, *_ = env.step(0)
        assert abs(read_fuel(obs) - int(env.unwrapped.ale.getRAM()[55])) <= 8
    env.close()


def test_run_episode_registers_scripted_v2():
    pytest.importorskip("ale_py")
    from src.p1.policies.run import run_episode
    ep = run_episode(("riverraid", "scripted_v2", 100, 80, 0))
    assert 1 <= ep["steps"] <= 80 and len(ep["fuel_ram"]) == ep["steps"]
    assert ep["fuel_rd"].shape == ep["fuel_ram"].shape
