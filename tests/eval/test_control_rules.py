"""Rule-checklist tests (ticket p4-m3-3e). Estimators and analyses run on synthetic arrays anywhere; data tests (real game + fakes with an
exact-frame lookup instead of the reader) skip without NWM_DATA_ROOT."""
import os

import numpy as np
import pytest

from src.eval import control as C
from src.eval import control_rules as CR
from src.eval import scenarios as S
from src.eval import state_labels as sl

EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), EP)), reason="data missing")


# ---------------------------------------------------------------- estimators
def _crash_curve(n=60, c=5, lock=30):
    s = np.full(n, 40.0)
    s[c:] = 6.0
    s[c + lock:] = 6 + 2 * (1 + np.arange(n - c - lock))
    return s


def test_crash_and_speed_locks():
    s = _crash_curve(c=5, lock=30)
    assert CR.crash_in(s) == 5 and CR.crash_in(s, n_valid=4) == -1
    assert CR.crash_in([40, 30, 20, 10]) == -1                               # braking is not a crash
    assert CR.speed_lock_exact(s, 5) == 30
    assert CR.speed_lock_thr(s, 5) == pytest.approx(32, abs=1)               # threshold base+4 is reached ~2 steps after the rise
    assert np.isnan(CR.speed_lock_exact(np.full(60, 6.0), 5))                # never rises: censored
    assert CR.speed_lock_thr(np.full(60, 40.0), 5, frozen_max=12) == 0.0     # model that never froze
    assert np.isnan(CR.speed_lock_thr(np.full(60, 6.0), 5))                  # frozen for the whole window: censored


def test_steer_lock():
    n, c, lock = 60, 4, 25
    t = np.arange(n, dtype=float)
    xl = 80 - 0.9 * np.maximum(t - (c + lock), 0) + 0 * t
    xr = 84.6 + 0.9 * np.maximum(t - (c + lock), 0) + 0 * t                  # gap 4.6 px, flat during the lock then opens
    xr[:c + 1] = 80 + 0.0
    assert CR.steer_lock(xl, xr, c) == pytest.approx(lock + 2, abs=1.5)
    assert np.isnan(CR.steer_lock(np.full(n, 80.0), np.full(n, 84.0), c))    # never reacts: censored
    assert CR.steer_lock(t * -1.0, t * 1.0, c) == 3                          # reacts at once: lock of 3 (the sustain window)


def test_crash_landing_anchor():
    s = np.array([62, 47, 47, 40, 6, 6.0])                                   # a 15-unit bump that does not land on the floor
    assert CR.crash_in(s) == 1 and CR.crash_in(s, land_max=8) == 4


def test_lock_stats_and_range():
    st = CR.lock_stats([30, 33, np.nan, 36])
    assert st["n"] == 4 and st["n_censored"] == 1 and st["median"] == 33
    assert CR.in_range([20, 30, np.nan, 50], 25, 40).tolist() == [False, True, False, False]


# ---------------------------------------------------------------- analyze_locks on synthetic raw arrays
def _synth_locks(E=6, L=60, model="same"):
    ev = [dict(id=f"e{i}", stage=i % 5, stage_name=C.STAGE_NAMES[i % 5], t_c=100) for i in range(E)]
    R = {k: np.full((E, 3, L + 1), np.nan, np.float32) for k in ("real_speed", "real_x", "rdreal_speed", "rdreal_x", "model_speed", "model_x")}
    t = np.arange(L + 1, dtype=float)
    for e in range(E):
        lock = 28 + e
        for k in range(3):
            sp = _crash_curve(L + 1, 3, lock) if k == 2 else np.where(t >= 3, 6.0, 40.0)
            R["real_speed"][e, k] = R["rdreal_speed"][e, k] = sp
        xl = 80 - 0.9 * np.maximum(t - (3 + lock), 0)
        xr = 84.6 + 0.9 * np.maximum(t - (3 + lock), 0)
        xr[:4] = 80
        R["real_x"][e, 0] = R["rdreal_x"][e, 0] = xl
        R["real_x"][e, 1] = R["rdreal_x"][e, 1] = xr
        R["real_x"][e, 2] = R["rdreal_x"][e, 2] = 80
    R["n_valid"] = np.full((E, 3), L + 1, np.int16)
    R["real_stage"] = np.zeros(E, np.int8)
    if model == "same":
        R["model_speed"], R["model_x"] = R["rdreal_speed"].copy(), R["rdreal_x"].copy()
    else:                                                                    # copy_last: nothing moves, speed stays high
        R["model_speed"][:], R["model_x"][:] = 40.0, 80.0
    return R, ev


def test_analyze_locks_perfect_and_copy_last():
    R, ev = _synth_locks()
    a = CR.analyze_locks(R, ev)
    assert a["real"]["speed_exact_ram"]["median"] == pytest.approx(30.5) and a["n_clean_steer_events"] == 6
    assert a["flags"]["lock_ok_PROVISIONAL"] and a["flags"]["speed"]["share_in_range"] == 1.0
    R, ev = _synth_locks(model="copy_last")
    a = CR.analyze_locks(R, ev)
    assert not a["flags"]["lock_ok_PROVISIONAL"] and a["flags"]["speed"]["share_in_range"] == 0.0
    assert not a["flags"]["steer"]["lock_ok"]                                # censored steer lock
    import json
    json.dumps(a, default=float)


# ---------------------------------------------------------------- analyze_edges
def _synth_edges(model_fn, P=8, L=80):
    t = np.arange(L + 1, dtype=float)
    left, right = np.maximum(85 - 0.9 * t, 71.0), np.minimum(85 + 0.9 * t, 100.5)
    R = dict(real_x=np.tile(np.stack([left, right])[None], (P, 1, 1)).astype(np.float32),
             real_speed=np.full((P, 2, L + 1), 40, np.float32), n_valid=np.full((P, 2), L + 1, np.int16),
             real_stage=np.array([0, 1, 3, 4] * 2, np.int8)[:P])
    R["model_x"] = model_fn(R["real_x"])
    return R


def test_edges_real_stuck_and_overshoot():
    a = CR.analyze_edges(_synth_edges(lambda x: x.copy()))
    g = a["groups"]["all"]
    assert g["real_lo"] == pytest.approx(71.0) and g["real_hi"] == pytest.approx(100.5) and g["share_beyond"] == 0 and g["stays_on_road_ok"] and g["reaches_edges_ok"]
    a = CR.analyze_edges(_synth_edges(lambda x: np.full_like(x, 85.0)))      # copy_last: x never moves, nothing beyond but no saturation
    assert a["groups"]["all"]["share_beyond"] == 0 and not a["groups"]["all"]["reach_left"] and a["stays_on_road_ok"] and not a["reaches_edges_ok"]
    a = CR.analyze_edges(_synth_edges(lambda x: x + np.array([-20.0, 20.0])[None, :, None]))   # leaves the road
    assert a["groups"]["all"]["share_beyond"] > 0.05 and not a["stays_on_road_ok"]
    a = CR.analyze_edges(_synth_edges(lambda x: x[:, ::-1].copy()))          # wrong keys: LEFT and RIGHT swapped, still on the road, no reach per key
    g = a["groups"]["all"]
    assert a["stays_on_road_ok"] and not a["reaches_edges_ok"] and not g["reach_left"] and not g["reach_right"]


# ---------------------------------------------------------------- night / fog slicing of a control raw
def test_slice_control_night_fog():
    from tests.eval.test_control import _synth
    R, meta = _synth(lambda k, sp, x: (sp[k], x[k]), P=12)
    for i, p in enumerate(meta["points"]):
        p["label_s"] = ("0", "15", "30")[i % 3]
        R["real_stage"][i] = (0, 3, 4)[(i // 3) % 3]                          # points 0-2 day, 3-5 night, 6-8 fog, 9-11 day
    out = CR.slice_control(R, meta, min_points=3)
    assert out["res"]["night"]["n_points"] == 3 and out["res"]["day"]["n_points"] == 6 and out["res"]["fog"]["n_points"] == 3
    assert out["night_over_day"]["agree_ratio"] == pytest.approx(1.0) and out["night_fog_ok_PROVISIONAL"]
    out = CR.slice_control(R, meta, min_points=4)                             # fewer than the required points: not ok
    assert not out["night_fog_ok_PROVISIONAL"]


# ---------------------------------------------------------------- real game
def _lookup_fn(table):
    def fn(frames):
        v = [table[np.asarray(f).tobytes()] for f in frames]
        return dict(speed=np.array([a for a, _ in v]), x=np.array([b for _, b in v]), stage=np.zeros(len(v), np.int64),
                    familiar=np.ones(len(v), bool))
    return fn


def _table(items, L):
    from src.data.policies.scripted.adnan import perception as per
    table = {}
    for path, t in items:
        for k, pre in [(k, pre) for k in (S.LEFT, S.RIGHT, S.FIRE) for pre in (False, True)]:
            keys = S.hold(k, L)
            if pre:
                keys = np.concatenate([S._episode(path)["actions"][t:t + CR.PRE], keys[CR.PRE:]])
            r = S.real_run(path, t, keys)
            for f, ram in zip(r["frames"], r["ram"]):
                table.setdefault(f.tobytes(), (float(ram[22]), float(per.player_x(ram))))
    return table


@needs_data
def test_real_lock_measured_on_real_branch(tmp_path):
    from src.data import events as ev
    from src.data import format as fmt
    ep = fmt.read_episode(sl.resolve(EP))
    tc = ev.ram_crashes(ep["ram_speed"])[0] + 1
    event = dict(id="t", stage=int(ep["stages"][tc]), stage_name="x", path=EP, t0=tc - 3, T=len(ep["actions"]), t_c=tc, content_hash="h", track="v4")
    try:
        table = _table([(EP, tc - 3)], CR.L_LOCK)
        fn = _lookup_fn(table)
        R = CR._real_lock_arrays([event], fn, None)
        a = CR.analyze_locks(R, [event])
        assert a["crash_share"]["FIRE"] == 1.0 and a["real"]["speed_exact_ram"]["n"] == 1
        c = int(a["per_event"][0]["cF"])
        assert 1 <= c <= 20                                                   # a crash inside the window (FIRE can delay it)
        lk = a["per_event"][0]["speed_exact_ram"]
        assert lk is None or 15 <= lk <= 45                                   # the freeze is ~22-36 steps in the real game
        for name, expect in (("real_game", True), ("copy_last", False)):
            res = CR.run_rules(name, str(tmp_path / name), events=[event], readings_fn=fn, do=("locks",), verbose=False)
            assert res["locks"]["flags"]["speed"]["lock_ok"] is expect, name
            assert os.path.exists(tmp_path / name / "rules.json") and os.path.exists(tmp_path / name / "rules.md")
    finally:
        S.close_all()


@needs_data
def test_edges_real_game_passes_copy_last_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(CR, "L_EDGE", 40)
    st = [dict(id="t1", stage=0, path=EP, t0=300, T=2000, content_hash="h", track="v4")]
    pts = S.points_from_starts(st, (0, 100))
    try:
        table = {}
        from src.data.policies.scripted.adnan import perception as per
        for p in pts:
            for k in (S.LEFT, S.RIGHT):
                r = S.real_run(p["path"], p["t_branch"], S.hold(k, 40))
                for f, ram in zip(r["frames"], r["ram"]):
                    table.setdefault(f.tobytes(), (float(ram[22]), float(per.player_x(ram))))
        fn = _lookup_fn(table)
        ok = CR.run_rules("real_game", str(tmp_path / "rg"), points=pts, readings_fn=fn, do=("edges",), verbose=False)
        bad = CR.run_rules("copy_last", str(tmp_path / "cl"), points=pts, readings_fn=fn, do=("edges",), verbose=False)
    finally:
        S.close_all()
    assert ok["edges"]["groups"]["all"]["share_beyond"] == 0 and ok["edges"]["stays_on_road_ok"] and ok["edges"]["reaches_edges_ok"]
    assert bad["edges"]["stays_on_road_ok"] and not bad["edges"]["reaches_edges_ok"]
    assert ok["flags"]["stays_on_road"] and ok["flags"]["reaches_edges"] and not bad["flags"]["reaches_edges"]
