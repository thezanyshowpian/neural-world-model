import time

import numpy as np
import pytest

from src.data.policies.scripted.adnan import knobs as K
from src.data.policies.scripted.adnan import perception as P
from src.data.policies.scripted.adnan.policy import AdnanExpert

BASE = dict(s=1.0, C=40, L=50, G=10, A=0.8, B=0.0, H=3, D=0.6, M=0, W=0.55, R=3)


SPEC = K.load_ranges("/nonexistent/spec_only.json")  # hermetic: spec ranges, never the tuned file

def frame(ground=(50, 100, 50), sky=(100, 150, 200)):
    o = np.zeros((210, 160, 3), np.uint8)
    o[:] = ground
    o[:100] = sky
    o[20, 30] = sky
    o[120, 10] = ground
    return o


def ram(v=40, drift=0, slots=None, r59=0):
    r = np.zeros(128, np.uint8)
    r[22] = v
    r[46] = drift & 255
    r[59] = r59
    r[49] = 255
    for i, b in (slots or {}).items():
        r[27 + i] = b
    return r


def mk(**kw):
    k = dict(BASE)
    k.update(kw.pop("knobs", {}))
    p = AdnanExpert(personality="wildcard", knobs=k, governor=kw.pop("governor", False), **kw)
    p.reset(0)
    return p


def test_actions_in_range_and_describe():
    p = mk()
    o = frame()
    for t in range(50):
        a = p.act(o, {"ram": ram(v=30 + t % 5)})
        assert isinstance(a, int) and 0 <= a <= 8
    d = p.describe()
    assert set(d) == {"personality", "knobs", "perception", "random_steps", "iteration", "night_brake", "xm", "night_mult", "side_choice"}
    import json
    json.dumps(d)
    assert d["perception"] == "auto" and d["random_steps"] == 0 and d["iteration"] == 3 and d["night_brake"] is True


def test_seeds_differ_and_personalities():
    seen, ks = set(), set()
    for sd in range(20):
        p = AdnanExpert()
        p.reset(sd)
        d = p.describe()
        seen.add(d["personality"])
        ks.add(tuple(d["knobs"].values()))
        p2 = AdnanExpert()
        p2.reset(sd)
        assert p2.describe() == d
    assert len(ks) == 20 and len(seen) >= 3
    for name, rg in SPEC.items():
        for sd in range(5):
            p = AdnanExpert(personality=name, ranges=SPEC)
            p.reset(sd)
            kn = p.describe()["knobs"]
            for n in K.KNOB_NAMES:
                lo, hi = rg.get(n, K.FULL_RANGES[n])
                v = abs(kn[n]) if n == "B" else kn[n]
                assert lo - 1e-9 <= v <= hi + 1e-9, (name, n, v)


def test_knob_drift_stays_in_window():
    p = AdnanExpert(personality="racer", ranges=SPEC)
    p.reset(3)
    rg = SPEC["racer"]
    o, r = frame(), ram()
    for t in range(1500):
        p.act(o, {"ram": r})
        for n in ("C", "L", "G", "A", "s"):
            lo, hi = rg[n]
            w = hi - lo
            assert lo - 0.1 * w - 1e-6 <= p.kn[n] <= hi + 0.1 * w + 1e-6, (n, p.kn[n])
    assert any(abs(p.kn[n] - p.knobs0[n]) > 1e-6 for n in ("C", "L", "G"))  # it does drift


def test_crash_recovery_steers_to_centre_keeps_fire():
    p = mk()
    o = frame()
    p.act(o, {"ram": ram(v=40, drift=-30)})          # px = 85.09 + 17 = 102 (right of centre)
    acts = [p.act(o, {"ram": ram(v=6, drift=-30)}) for _ in range(3)]
    assert acts == [8, 8, 8]  # LEFT+FIRE for the R=3 recovery steps (iter 2: FIRE is no longer suppressed)
    p2 = mk(knobs=dict(R=2))
    p2.act(o, {"ram": ram(v=40, drift=30)})          # px left of centre
    assert p2.act(o, {"ram": ram(v=6, drift=30)}) == 7


def test_boxed_in_brakes():
    p = mk(knobs=dict(L=60, G=8))
    o = frame()
    # slot bytes: three cars at the same depth rows ahead: centre, left, right (x from OCAtari formulas)
    r = ram(v=55, slots={})
    # craft cars through perception: monkeypatch cars_from_ram to return exact positions (y -> d = 143 - y)
    import src.data.policies.scripted.adnan.policy as pol_mod
    orig = pol_mod.P.cars_from_ram
    px = P.player_x(r)
    pol_mod.P.cars_from_ram = lambda r_: [(1, 123, int(px) - 4), (2, 125, int(px) - 40), (3, 125, int(px) + 32)]
    try:
        a = p.act(o, {"ram": r})
    finally:
        pol_mod.P.cars_from_ram = orig
    assert a in (4, 5, 6)


def test_stage_multiplier_night_vs_day():
    day = mk(knobs=dict(C=60, W=0.55, M=0))
    night = mk(knobs=dict(C=60, W=0.55, M=0))
    r = ram(v=58)
    assert day.act(frame(), {"ram": r}) not in (4, 5, 6)               # 58 <= 60+3
    a = night.act(frame(ground=(0, 0, 0), sky=(0, 0, 0)), {"ram": r})   # V* = 33 -> brake
    assert a in (4, 5, 6)
    assert P.stage_of(frame(ground=(0, 0, 0))) == "night"


def test_governor_biases_underrepresented():
    r, o = ram(v=40), frame()
    off = mk(governor=False, knobs=dict(D=0.0))
    off.t = 1  # no knob drift on this step
    assert off.act(o, {"ram": r}) == 0
    on = AdnanExpert(personality="wildcard", knobs=dict(BASE, D=0.0), governor=True)
    on.reset(0)
    on.t = 1
    for _ in range(300):  # a long history of NOOP only: everything else is under-represented
        on.win.append(0)
        on.counts[0] += 1
    a = on.act(o, {"ram": r})
    assert a != 0


def test_epsilon_cap_and_count():
    p = mk()
    p.epsilon = 0.9  # capped at 5%
    o, r = frame(), ram()
    for _ in range(2000):
        p.act(o, {"ram": r})
    assert 0 < p.describe()["random_steps"] <= 0.08 * 2000


def test_speed():
    p = AdnanExpert(personality="racer")
    p.reset(1)
    o, r = frame(), ram(v=40, slots={1: 22, 3: 54})
    t0 = time.perf_counter()
    for _ in range(2000):
        p.act(o, {"ram": r})
    assert (time.perf_counter() - t0) / 2000 < 0.5e-3


@pytest.fixture(scope="module")
def rollouts():
    from src.data.record import make_env
    env = make_env()
    out = {}
    for key, seed in (("a", 5), ("a2", 5), ("b", 6)):
        p = AdnanExpert(personality="racer", perception="ram")  # keeps working explicitly
        obs, info = env.reset(seed=seed)
        p.reset(seed)
        ale = env.unwrapped.ale
        info["ram"] = ale.getRAM().copy()
        acts, frames, rams = [], [], []
        for t in range(300):
            frames.append(obs.copy())
            rams.append(info["ram"].copy())
            a = p.act(obs, info)
            acts.append(a)
            obs, r, te, tr, info = env.step(a)
            info["ram"] = ale.getRAM().copy()
        out[key] = (acts, frames, rams)
    return out


def test_real_rollout_deterministic(rollouts):
    assert rollouts["a"][0] == rollouts["a2"][0]
    assert rollouts["a"][0] != rollouts["b"][0]
    assert all(0 <= a <= 8 for a in rollouts["a"][0])


def test_ram_vs_pixel_agree(rollouts):
    _, frames, rams = rollouts["a"]
    n = ok = nb = 0
    for o, r in zip(frames, rams):
        for i, y, xl in P.cars_from_ram(r):
            if i > 3 or not (60 < y < 135):
                continue
            n += 1
            xr = xl + 4.0
            xp = P.pixel_car_x(o, y, xr)
            ok += abs(xp - xr) <= 6
    assert n > 20, n
    assert ok / n >= 0.7, (ok, n)
