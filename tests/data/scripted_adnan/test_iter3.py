"""Iteration flag + dim-stage knobs (ticket p1-011). Synthetic fixtures like test_iter2.py; the regression test replays
3 stored iteration-2 episodes (fixture iter2_regression.npz, first 1500 actions each) through the real ALE env."""
import os

import numpy as np
import pytest

from src.data.policies.scripted.adnan import policy as pol_mod
from src.data.policies.scripted.adnan.policy import AdnanExpert, ITER_DEFAULTS
from tests.data.scripted_adnan.test_iter2 import BASE, DAY, NIGHT, Cars, frame, mk, ram

HERE = os.path.dirname(__file__)


def test_flag_resolution_table():
    assert ITER_DEFAULTS[2] == dict(xm=10.0, night_brake=True)
    p = AdnanExpert(iteration=2)
    assert (p.iteration, p.xm, p.night_mult, p.night_brake, p.side_choice) == (2, 10.0, 1.3, True, False)
    p = AdnanExpert()
    assert (p.iteration, p.xm, p.night_mult, p.night_brake, p.side_choice, p.ot_margin) == (3, 0.0, 1.15, True, False, -6.0)
    p = AdnanExpert(iteration=2, xm=0, night_brake=False)
    assert (p.xm, p.night_mult, p.night_brake) == (0.0, 1.0, False)
    p = AdnanExpert(night_brake=1.15, xm=5, side_choice=True)
    assert (p.xm, p.night_mult, p.night_brake, p.side_choice) == (5.0, 1.15, True, True)
    for off in (0, 0.0, 1.0, 0.8):
        p = AdnanExpert(night_brake=off)
        assert p.night_mult == 1.0 and p.night_brake is False
    assert AdnanExpert(night_brake=np.bool_(True)).night_mult == 1.3
    for bad in (1, 4, 99):
        with pytest.raises(ValueError):
            AdnanExpert(iteration=bad)
    with pytest.raises(ValueError):
        AdnanExpert(xm=-1)


def test_describe_keys():
    d = AdnanExpert(iteration=2, night_brake=1.15, xm=4).describe()
    for k in ("personality", "knobs", "perception", "random_steps", "iteration", "night_brake"):
        assert k in d
    assert d["iteration"] == 2 and d["xm"] == 4.0 and d["night_mult"] == 1.15 and d["side_choice"] is False
    assert AdnanExpert().describe()["iteration"] == 3


def _L(p, stage):
    seen = {}
    orig = p._decide
    p._decide = lambda v, px, cars, kn, bad, L, G, ce, s: seen.setdefault("L", L) and orig(v, px, cars, kn, bad, L, G, ce, s)
    r = ram(40)
    with Cars([], r):
        p.act(frame(**stage), {"ram": r})
    return seen["L"]


def test_night_mult_changes_L_at_dim_stage_only():
    for m, f in ((1.0, 1.0), (1.15, 1.15), (1.3, 1.3)):
        assert _L(mk(night_brake=m), NIGHT) == pytest.approx(50 * f)
        assert _L(mk(night_brake=m), DAY) == 50.0
    assert _L(mk(night_brake=True), NIGHT) == pytest.approx(65.0)
    assert _L(mk(night_brake=False), NIGHT) == 50.0


def _thr_window(xm, stage):
    """Car 25 px right of the player at d=30: threat only if |dx| < Geff + xm (Geff = 20 here)."""
    p = mk(xm=xm, knobs=dict(L=60, G=8, s=1.0))
    p.prev_nd = None
    r = ram(40)
    with Cars([(30, 25)], r):
        p.act(frame(**stage), {"ram": r})
    return p.encounter


def test_xm_changes_threat_window_at_dim_stage_only():
    assert _thr_window(10.0, NIGHT) is True
    assert _thr_window(0.0, NIGHT) is False
    assert _thr_window(10.0, DAY) is _thr_window(0.0, DAY) is False


def test_iteration2_regression_replays_stored_actions():
    pytest.importorskip("ale_py")
    from src.data import record
    try:
        env = record.make_env()
    except Exception as e:  # ROM unavailable
        pytest.skip(f"ALE env unavailable: {e}")
    fx = np.load(os.path.join(HERE, "fixtures", "iter2_regression.npz"))
    try:
        for seed in fx["seeds"]:
            seed = int(seed)
            ref = fx[f"actions_{seed}"].astype(int)
            for kw in (dict(iteration=2),):
                pol = AdnanExpert(perception=str(fx[f"perception_{seed}"]), night_brake=bool(fx[f"night_brake_{seed}"]), **kw)
                pol.reset(seed)
                obs, info = env.reset(seed=seed)
                acts = []
                for _ in range(len(ref)):
                    a = int(pol.act(obs, {**info, "ram": record.ale_ram(env)}))
                    acts.append(a)
                    obs, _, term, trunc, info = env.step(a)
                    if term or trunc:
                        break
                assert np.array_equal(np.array(acts), ref[:len(acts)]) and len(acts) == len(ref), (seed, kw)
    finally:
        env.close()
