"""Iteration-2 changes (ticket p1-010), one synthetic RAM/obs fixture test per change. Hermetic: no tuned file, no data/, no runs/."""
import numpy as np

import src.data.policies.scripted.adnan.policy as pol_mod
from src.data import events
from src.data.policies.scripted.adnan import perception as P
from src.data.policies.scripted.adnan.policy import AdnanExpert

BASE = dict(s=1.0, C=40, L=50, G=10, A=0.8, B=0.0, H=3, D=0.0, M=0, W=0.55, R=3)
DAY = dict(ground=(50, 100, 50), sky=(100, 150, 200))
NIGHT = dict(ground=(0, 0, 0), sky=(0, 0, 0))


def frame(ground, sky):
    o = np.zeros((210, 160, 3), np.uint8)
    o[:] = ground
    o[:100] = sky
    o[20, 30] = sky
    o[120, 10] = ground
    return o


def ram(v=40):
    r = np.zeros(128, np.uint8)
    r[22] = v
    r[49] = 255
    return r


def mk(governor=False, **kw):
    k = dict(BASE)
    k.update(kw.pop("knobs", {}))
    p = AdnanExpert(personality="wildcard", knobs=k, governor=governor, **kw)
    p.reset(0)
    p.t = 1  # no knob drift on the first act
    return p


class Cars:
    """Patch perception.cars_from_ram with exact (slot, y, x_left) cars given as (d, dx_ram_centre)."""

    def __init__(self, cars, r):
        px = P.player_x(r)
        self.fake = [(i + 1, P.PLAYER_Y - d, int(round(px + dx - 4))) for i, (d, dx) in enumerate(cars)]

    def __enter__(self):
        self.orig = pol_mod.P.cars_from_ram
        pol_mod.P.cars_from_ram = lambda r_: list(self.fake)

    def __exit__(self, *a):
        pol_mod.P.cars_from_ram = self.orig


def test_1_ram_crashes_excludes_final_step_reset():
    assert events.ram_crashes(np.array([40, 40, 6, 6, 20])) == [1]
    assert events.ram_crashes(np.array([40, 40, 30, 28, 0])) == []          # episode-end reset on the last step
    assert events.ram_crashes(np.array([40, 6, 20, 30, 0])) == [0]          # real crash kept, final reset dropped
    assert events.ram_crashes(np.array([40, 6])) == []


def test_2_boxed_brakes_by_time_to_contact_not_by_speed():
    r = ram(v=30)  # v <= V_CAR + 2: iter 1 held without braking here
    for d_front, expect_brake in ((17, True), (45, False)):
        p = mk(knobs=dict(L=60, G=8, s=1.0))
        with Cars([(d_front, 0), (d_front, -40), (d_front, 36)], r):
            a = p.act(frame(**DAY), {"ram": r})
        assert (a in (4, 5, 6)) == expect_brake, (d_front, a)
    # contact distance is 12 rows: ttc = (d - 12) / closing, closing >= 1
    p = mk()
    assert p._ttc(18, 30) == 6.0 and p._ttc(30, 55) < p._ttc(30, 30)
    assert not p._need_brake(8, 15, 0, 20) and p._need_brake(40, 20, 0, 20)  # never at v <= 8


def test_3_fire_whenever_below_target_even_with_zero_duty():
    p = mk(knobs=dict(C=50, D=0.0))
    assert p.act(frame(**DAY), {"ram": ram(v=30)}) in (1, 7, 8)  # v < Vs - 3: always FIRE
    p = mk(knobs=dict(C=50, D=0.0))
    assert p.act(frame(**DAY), {"ram": ram(v=48)}) == 0           # within 3 of the target: duty (0) decides
    p = mk()
    p.recover = 2
    assert p.act(frame(**DAY), {"ram": ram(v=6)}) in (1, 7, 8)    # recovery keeps FIRE


def test_4_block_margin_alongside_left_bias_and_geff_clamp():
    r = ram(v=45)
    # lane keeping wants to go right (B = +0.8); a car alongside (d = -8) at dx = +22 blocks it, at +40 it does not
    for dx, blocked in ((22, True), (40, False)):
        p = mk(knobs=dict(B=0.8, C=45))
        with Cars([(-8, dx)], r):
            a = p.act(frame(**DAY), {"ram": r})
        assert (a not in (2, 5, 7)) == blocked, (dx, a)
    # left car: RAM dx is corrected by +3.5 px; -28 -> -24.5 blocks, -32 -> -28.5 does not (block margin 26)
    for dx, blocked in ((-28, True), (-32, False)):
        p = mk(knobs=dict(B=-0.8, C=45))
        with Cars([(-8, dx)], r):
            a = p.act(frame(**DAY), {"ram": r})
        assert (a not in (3, 6, 8)) == blocked, (dx, a)
    # G_eff >= CONTACT + 2: a car at |dx| = 19 is a threat even for G = 6 (iter 1: G_eff = 16)
    p = mk(knobs=dict(G=6, C=45))
    with Cars([(30, 19)], r):
        p.act(frame(**DAY), {"ram": r})
    assert p.encounter


def test_5_auto_perception_pixel_by_day_ram_plus_margin_at_night():
    r = ram(v=45)
    seen = {}

    class Spy(AdnanExpert):
        def _decide(self, v, px, cars, *a, **k):
            seen["cars"] = list(cars)
            return super()._decide(v, px, cars, *a, **k)

    px = P.player_x(r)
    d, dx_ram, dx_pix = 30, 22, 14
    for name, kw in (("day", DAY), ("night", NIGHT)):
        o = frame(**kw)
        y = P.PLAYER_Y - d
        xc = int(px + dx_pix)
        o[y:y + 10, xc - 5:xc + 5] = (200, 40, 40)  # a blob centred at dx_pix
        p = Spy(personality="wildcard", knobs=dict(BASE), governor=False)
        p.reset(0)
        p.t = 1
        with Cars([(d, dx_ram)], r):
            p.act(o, {"ram": r})
        got = seen["cars"][0][1]
        if name == "day":
            assert abs(got - (dx_pix - 0.5)) < 2.0, got     # blob x (pixel) used in day
        else:
            assert abs(got - dx_ram) < 1.5, got             # RAM x at night
    # night: threat/block tests get +10 px: |dx| = 28 is a threat at night (G_eff 20 + 10) but not by day
    for kw, expect in ((DAY, False), (NIGHT, True)):
        p = mk(knobs=dict(G=10, C=45, W=0.9), iteration=2)  # xm=10 is the iteration-2 default
        with Cars([(30, 28)], r):
            p.act(frame(**kw), {"ram": r})
        assert p.encounter == expect
    for mode in ("ram", "pixel"):
        q = AdnanExpert(personality="wildcard", knobs=dict(BASE), perception=mode)
        q.reset(0)
        assert 0 <= q.act(frame(**DAY), {"ram": r}) <= 8


def test_6_night_brake_extends_lookahead_at_night_only():
    r = ram(v=45)
    res = {}
    for nb in (True, False):
        for name, kw in (("night", NIGHT), ("day", DAY)):
            p = mk(night_brake=nb, knobs=dict(L=40, C=45, W=0.9))
            with Cars([(48, 0)], r):  # beyond L = 40, inside 1.3 L = 52
                p.act(frame(**kw), {"ram": r})
            res[(nb, name)] = p.encounter
    assert res == {(True, "night"): True, (True, "day"): False, (False, "night"): False, (False, "day"): False}
    assert mk().describe()["night_brake"] is True and mk(night_brake=False).describe()["night_brake"] is False


def _gov(v, **kw):
    p = mk(governor=True, **kw)
    for _ in range(400):  # only FIRE in the history: every brake is in deficit (share 0 < 3.4 %)
        p.win.append(1)
        p.counts[1] += 1
    return p


def test_7_brake_tap_isolated_free_at_floor_followed_by_fire():
    r6, o = ram(v=6), frame(**DAY)
    p = _gov(6)
    a1 = p.act(o, {"ram": r6})
    assert a1 in (4, 5, 6)                       # tap at the floor (free) although safety brakes never fire at v <= 8
    a2 = p.act(o, {"ram": r6})
    assert a2 in (1, 7, 8)                       # always followed by FIRE
    assert a2 not in (4, 5, 6)                   # isolated: never two brake steps in a row
    # not allowed between 9 and 19 (costly, not free), allowed at v >= 20
    assert _gov(12).act(o, {"ram": ram(v=12)}) not in (4, 5, 6)
    assert _gov(30).act(o, {"ram": ram(v=30)}) in (4, 5, 6)
    # no tap while a threat is engaged
    p = _gov(6)
    with Cars([(20, 0)], r6):
        assert p.act(o, {"ram": r6}) not in (4, 5, 6)
    # no tap when every brake share is already >= 3.4 %
    p = mk(governor=True)
    for i in range(400):
        p.win.append(4 + i % 3 if i % 20 < 3 else 1)
    p.counts[:] = np.bincount(list(p.win), minlength=9)
    p.counts[4:7] = [20, 20, 20]
    p.counts[1] = len(p.win) - 60
    assert p.act(o, {"ram": r6}) not in (4, 5, 6)


def test_7b_overshoot_only_with_deficit_no_random_dip():
    # no brake deficit and v at the target: never a brake over many steps (iter 1 had a 0.4-probability dip)
    p = mk(governor=True, knobs=dict(C=40, M=2))
    for _ in range(400):
        p.win.append(0)
    p.counts[:] = [100, 100, 40, 40, 40, 40, 40, 0, 0]  # brakes 10 % each: no deficit; others irrelevant here
    p.counts[7:] = 0
    o, r = frame(**DAY), ram(v=38)
    for _ in range(100):
        assert p.act(o, {"ram": r}) not in (4, 5, 6)


def test_attempt2_kwargs_exposed_and_effective():
    p = mk()
    assert (p.ot_margin, p.ttc_em, p.steer_noop_v) == (-6.0, 2.0, 0.0)
    strict = mk(ot_margin=2.0)
    assert p._ttc(30, 40) == strict._ttc(30, 40)
    # a larger margin brakes in situations the default tolerates
    assert strict._need_brake(40, 40, 0, 20) and not p._need_brake(40, 40, 0, 20)
