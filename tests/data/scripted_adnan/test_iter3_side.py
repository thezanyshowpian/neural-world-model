"""internal task: side_choice flag (overtake only on the side away from the threat). Synthetic fixtures, hermetic."""
from tests.data.scripted_adnan.test_iter2 import Cars, DAY, frame, mk, ram

R = ram(v=40)
STEER_L, STEER_R = (3, 6, 8), (2, 5, 7)
BRAKE = (4, 5, 6)


def run(cars, side_choice, d=30, v=40, **kw):
    r = ram(v=v)
    p = mk(side_choice=side_choice, knobs=dict(A=1.0, L=50, G=10, C=45, **kw.pop("knobs", {})), **kw)
    with Cars(cars, r):
        a = p.act(frame(**DAY), {"ram": r})
    return a, p


def test_threat_right_left_free_steers_left():
    for flag in (True, False):
        a, p = run([(30, 10)], flag)
        assert a in STEER_L and p.ot_dir == -1, (flag, a)


def test_threat_left_right_free_steers_right():
    a, p = run([(30, -10)], True)
    assert a in STEER_R and p.ot_dir == 1, a


def test_threat_right_left_blocked_no_steer_and_flag_off_crosses():
    cars = [(30, 10), (35, -22)]  # blocker occupies the left lane
    a_off, p_off = run(cars, False)
    assert p_off.ot_dir == 1 and a_off in STEER_R  # old behaviour: steers across the threat
    a, p = run(cars, True)
    assert p.ot_dir == 0 and a not in STEER_L + STEER_R


def test_blocked_brakes_when_ttc_low_else_holds():
    cars = [(20, 10), (25, -22)]
    p = mk(side_choice=True, knobs=dict(A=1.0, L=50, G=10, C=45))
    assert p._ttc(20, 40) < 6.0
    assert run(cars, False)[1].ot_dir == 1  # not boxed in: flag off overtakes across
    a, p = run(cars, True)
    assert a == 4 and p.ot_dir == 0
    cars = [(45, 10), (48, -22)]  # far: ttc >= 6 -> no brake
    a, p = run(cars, True)
    assert p.ot_dir == 0 and a not in BRAKE + STEER_L + STEER_R


def test_threat_dead_ahead_same_as_flag_off():
    for cars in ([(30, 2)], [(30, -3)], [(30, 3), (35, -9)], [(30, -3), (35, 9)]):
        a1, p1 = run(cars, True)
        a0, p0 = run(cars, False)
        assert a1 == a0 and p1.ot_dir == p0.ot_dir, cars


def test_flag_off_default_and_stored():
    assert mk().side_choice is False and mk(side_choice=True).describe()["side_choice"] is True


def test_threat_left_right_blocked_no_steer():
    assert run([(30, -8), (35, 22)], False)[1].ot_dir == -1  # old: steers left across the threat (not a boxed-in case)
    a, p = run([(30, -8), (35, 22)], True)
    assert p.ot_dir == 0 and a not in STEER_L + STEER_R
