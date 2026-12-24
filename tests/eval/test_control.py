"""Control-score tests. Pure statistics and `analyze` run anywhere; data tests (real game + fakes) skip without NWM_DATA_ROOT.
The data tests replace the reader by an exact-frame lookup built from the real branches (readings_fn), so they need no reader and
the model readings equal RAM truth: real_game then has agreement 1.0 and curve error 0."""
import json
import os

import numpy as np
import pytest

from src.eval import control as C
from src.eval import scenarios as S
from src.eval import state_labels as sl

EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), EP)), reason="data missing")


# ---------------------------------------------------------------- pure statistics
def test_crash_slope_and_error():
    sp = np.array([30, 31, 32, 33, 34, 20, 6, 6.0])
    assert C.crash_step(sp) == 5 and C.crash_step([30, 26, 22, 18]) == -1       # DOWN (-4/step) is not a crash
    d = np.arange(11, dtype=float) * 2.0
    assert C.ls_slope(d, 10) == pytest.approx(2.0) and C.early_slope(d, crash=5) == pytest.approx(2.0)
    assert np.isnan(C.early_slope(d, crash=1))
    assert C.curve_error(d, d + 1.5) == pytest.approx(1.5)
    assert np.isnan(C.curve_error([0, np.nan], [0, 1]))


def test_whatif_row_deadband_rules():
    assert C.whatif_row(10, 8, 4)["agree"] and C.whatif_row(-10, -5, 4)["agree"]
    r = C.whatif_row(10, 3, 4)                                   # model difference inside the deadband: disagreement
    assert r["counted"] and not r["agree"]
    assert not C.whatif_row(10, -9, 4)["agree"]
    r = C.whatif_row(1, 0, 4)                                    # real difference inside the deadband: not counted
    assert not r["counted"] and np.isnan(r["ratio"])
    assert C.whatif_row(10, 5, 4)["ratio"] == pytest.approx(0.5) and C.whatif_row(10, 5, 4)["rel_err"] == pytest.approx(0.5)


# ---------------------------------------------------------------- analyze on synthetic raw arrays
def _synth(model_fn, P=6, H=15, L=30):
    keys = list(C.KEYS)
    meta = dict(model="synth", H=H, L=L, keys=keys, pairs=[list(p) for p in C.PAIRS], seed=0, n_denoise=1, steps=[0],
                timing_s=dict(total=0, context=0, branches=0, lpips=0),
                points=[dict(start_id=f"s{i}", label_s="0", stage_of_start=0, step=0) for i in range(P)])
    t = np.arange(L + 1, dtype=np.float32)
    speed = {S.NOOP: 30 + 0 * t, S.FIRE: 30 + t, S.DOWN: np.maximum(30 - 4 * t, 6), S.LEFT: 30 + 0 * t, S.RIGHT: 30 + 0 * t}
    x = {S.NOOP: 80 + 0 * t, S.FIRE: 80 + 0 * t, S.DOWN: 80 + 0 * t, S.LEFT: 80 - 1.2 * t, S.RIGHT: 80 + 1.2 * t}
    R = dict(real_speed=np.zeros((P, 5, L + 1), np.float32), real_x=np.zeros((P, 5, L + 1), np.float32),
             real_xram=np.zeros((P, 5, L + 1), np.float32), real_stage=np.zeros((P, 5, L + 1), np.int8),
             model_speed=np.zeros((P, 5, L + 1), np.float32), model_x=np.zeros((P, 5, L + 1), np.float32),
             model_stage=np.zeros((P, 5, L + 1), np.int8), model_familiar=np.ones((P, 5, L + 1), bool),
             start_speed=np.full((P, 2), 30, np.float32), start_x=np.full((P, 2), 80, np.float32),
             n_valid=np.full((P, 5), L + 1, np.int16), lpips_model=np.full((P, len(C.PAIRS), H), .1, np.float32),
             lpips_real=np.full((P, len(C.PAIRS), H), .2, np.float32))
    for i, k in enumerate(keys):
        R["real_speed"][:, i], R["real_x"][:, i] = speed[k], x[k]
        R["model_speed"][:, i], R["model_x"][:, i] = model_fn(k, speed, x)
    return R, meta


def test_analyze_perfect_zero_and_wrong():
    R, meta = _synth(lambda k, sp, x: (sp[k], x[k]))                       # perfect
    a = C.analyze(R, meta)
    w = a["groups"]["all"]["whatif"]["all"]
    assert w["share_agree"] == 1.0 and w["n_counted"] > 0 and w["median_ratio"] == pytest.approx(1.0)
    assert a["groups"]["all"]["curves"]["FIRE/speed"]["slope_ratio_median"] == pytest.approx(1.0)
    assert a["groups"]["all"]["curves"]["FIRE/speed"]["curve_err_median"] == pytest.approx(0.0)
    assert a["flags"]["all"]["control_pass_PROVISIONAL"] and a["PROVISIONAL"]
    assert a["flags"]["all"]["control_pass"] and a["pass_thresholds"]["sign"] == 0.8 and a["pass_thresholds"]["slope"][0] == 0.5   # final lines
    assert a["pass_thresholds"]["slope"][1] > 100                                                                                    # no upper slope bound
    R, meta = _synth(lambda k, sp, x: (sp[S.NOOP], x[S.NOOP]))             # copy-last style: all keys identical
    a = C.analyze(R, meta)
    assert a["groups"]["all"]["whatif"]["all"]["share_agree"] == 0.0
    assert not a["flags"]["all"]["control_pass_PROVISIONAL"]
    perm = {S.NOOP: S.FIRE, S.FIRE: S.DOWN, S.DOWN: S.NOOP, S.LEFT: S.RIGHT, S.RIGHT: S.LEFT}
    R, meta = _synth(lambda k, sp, x: (sp[perm[k]], x[perm[k]]))           # wrong keys
    a = C.analyze(R, meta)
    assert a["groups"]["all"]["whatif"]["all"]["share_agree"] < 0.5
    json.dumps(a, default=float)


def test_analyze_masks_ended_games():
    R, meta = _synth(lambda k, sp, x: (sp[k], x[k]))
    R["n_valid"][:] = 10                                                   # game ended before H: nothing counted, no crash
    a = C.analyze(R, meta)
    assert a["groups"]["all"]["whatif"]["all"]["n_counted"] == 0


# ---------------------------------------------------------------- real game + fakes (lookup oracle, no reader)
def _oracle_for(points, L, table):
    from src.data.policies.scripted.adnan import perception as per
    for p in points:
        for k in C.KEYS:
            r = S.real_run(p["path"], p["t_branch"], S.hold(k, L))
            for f, ram in zip(r["frames"], r["ram"]):
                table.setdefault(f.tobytes(), (float(ram[22]), float(per.player_x(ram))))

    def fn(frames):
        v = [table[np.asarray(f).tobytes()] for f in frames]
        return dict(speed=np.array([a for a, _ in v]), x=np.array([b for _, b in v]), stage=np.zeros(len(v), np.int64),
                    familiar=np.ones(len(v), bool))
    return fn


def _run(name, tmp_path, steps=(0,), H=8, L=12, lpips=False):
    st = [dict(id="t1", stage=0, path=EP, t0=300, T=2000, content_hash="h", track="v4")]
    pts = S.points_from_starts(st, steps)
    table = {}
    try:
        fn = _oracle_for(pts, L, table)
        res = C.run_control(name, str(tmp_path / name), points=pts, H=H, L=L, readings_fn=fn, lpips=lpips, verbose=False)
    finally:
        S.close_all()
    return res


@needs_data
def test_real_game_agreement_one_and_zero_curve_error(tmp_path):
    res = _run("real_game", tmp_path, steps=(0, 40), lpips=True)
    g = res["groups"]["all"]
    assert g["whatif"]["all"]["n_counted"] > 0
    assert g["whatif"]["all"]["share_agree"] == 1.0 and g["whatif"]["all"]["median_ratio"] == pytest.approx(1.0)
    assert g["whatif"]["lpips_ratio_median"] == pytest.approx(1.0, abs=1e-3) and g["whatif"]["lpips_real_median"] > 0
    for k, v in g["curves"].items():
        # not exactly 0: the first 1-2 frames after a start can be pixel-identical for keys whose RAM speed differs
        # (speed is not visible yet), so the exact-frame lookup is ambiguous there (checked: 2 collisions per point)
        assert v["curve_err_median"] < 0.5, k
        assert v["curve_err_own_median"] < 0.5, k
    assert os.path.exists(tmp_path / "real_game" / "raw.npz") and os.path.exists(tmp_path / "real_game" / "control.md")
    R, meta = C.load_raw(str(tmp_path / "real_game"))
    assert R["real_speed"].shape == (2, 5, 13) and meta["provisional"]
    C.analyze(R, meta, deadband=dict(speed=1.0))                           # re-analysis from raw with other thresholds


@needs_data
def test_copy_last_has_no_difference(tmp_path):
    res = _run("copy_last", tmp_path)
    w = res["groups"]["all"]["whatif"]["all"]
    assert w["n_counted"] > 0 and w["share_agree"] == 0.0                   # identical frames for every key: model delta is 0
    assert not res["flags"]["all"]["control_pass_PROVISIONAL"]


@needs_data
def test_wrong_keys_disagrees(tmp_path):
    res = _run("wrong_keys", tmp_path)
    assert res["groups"]["all"]["whatif"]["all"]["share_agree"] < 0.5
    assert not res["flags"]["all"]["control_pass_PROVISIONAL"]
