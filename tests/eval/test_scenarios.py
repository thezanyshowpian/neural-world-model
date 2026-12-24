"""Scenario infrastructure tests. Data tests skip without data (NWM_DATA_ROOT), reader tests without runs (NWM_RUNS_ROOT)."""
import os

import numpy as np
import pytest

from src.eval import scenarios as S
from src.eval import state_labels as sl

STARTS = "project/specs/m3_starts.json"
needs_starts = pytest.mark.skipif(not os.path.exists(STARTS), reason="starts json missing")
_ep = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), _ep)), reason="data missing")


def test_action_grid_is_3x3():
    assert len({(int(S.LATERAL[a]), int(S.LONG[a])) for a in range(9)}) == 9
    assert set(S.LATERAL.tolist()) == {-1, 0, 1} and set(S.LONG.tolist()) == {-1, 0, 1}
    from src.data import format as fmt
    names = fmt.ACTION_NAMES
    assert (S.NOOP, S.FIRE, S.DOWN, S.LEFT, S.RIGHT) == tuple(names.index(n) for n in ("NOOP", "FIRE", "DOWN", "LEFT", "RIGHT"))
    for a in range(9):
        assert S.action_of(S.LATERAL[a], S.LONG[a]) == a
    n = names
    assert S.LATERAL[n.index("DOWNLEFT")] == -1 and S.LONG[n.index("DOWNLEFT")] == -1
    assert S.LATERAL[n.index("RIGHTFIRE")] == 1 and S.LONG[n.index("RIGHTFIRE")] == 1
    assert S.LATERAL[n.index("FIRE")] == 0 and S.LONG[n.index("FIRE")] == 1


def test_hold():
    h = S.hold(3, 5)
    assert h.shape == (5,) and h.dtype == np.int64 and (h == 3).all()
    assert len(S.hold(0, 0)) == 0
    with pytest.raises(ValueError):
        S.hold(9, 3)


@needs_starts
def test_points_from_starts_120_and_labels():
    pts = S.points_from_starts(STARTS)
    assert len(pts) == 120
    assert [p["label_s"] for p in pts[:4]] == ["0", "15", "30", "60"]
    assert [p["step"] for p in pts[:4]] == [0, 225, 450, 860]
    for p in pts:
        assert p["t_branch"] == p["t0"] + p["step"] and p["t_branch"] + 40 <= p["T"]
    assert len({p["start_id"] for p in pts}) == 30


def test_points_last_label_clipped_inside_episode():
    st = [dict(id="x", stage=0, path="p.npz", t0=100, T=100 + 300, content_hash="h", track="v4")]
    pts = S.points_from_starts(st, steps=(0, 225, 860), min_after=40)
    assert [p["step"] for p in pts] == [0, 225, 260] and pts[-1]["step_nominal"] == 860
    assert pts[-1]["t_branch"] + 40 == pts[-1]["T"]
    with pytest.raises(ValueError):
        S.points_from_starts([dict(st[0], T=120)], steps=(0,))


@needs_data
def test_model_context_and_run_branch_copy_last():
    from src.eval import fakes
    from src.eval.truth import load_truth
    m = fakes.make("copy_last")
    st = dict(id="t", stage=0, path=_ep, t0=300, T=900, content_hash="h", track="v4")
    pt = S.points_from_starts([st], steps=(0, 20))
    tr = load_truth(_ep)
    try:
        c0 = S.model_context(m, st, 0)
        assert c0.shape == (4, 64, 64, 3) and np.array_equal(c0, tr["frames"][297:301])
        c20 = S.model_context(m, st, 20)                       # copy_last freezes on the last real context frame
        assert c20.shape == (4, 64, 64, 3) and (c20 == tr["frames"][300]).all()
        rd = lambda f: dict(speed=f.reshape(len(f), -1).mean(1).astype(float), x=np.zeros(len(f)))
        br = S.run_branch(m, pt[1], S.hold(S.FIRE, 6), c20, readings_fn=rd)
        assert br["gen"].shape == (6, 64, 64, 3) and br["real"]["frames"].shape == (7, 64, 64, 3)
        assert br["real"]["speed"].shape == (7,) and len(br["rd_real"]["speed"]) == 7 and len(br["rd_start"]["speed"]) == 1
        assert (br["gen"] == tr["frames"][300]).all()
        # a second call is bit-identical (restore is exact, the cache returns the same arrays)
        br2 = S.run_branch(m, pt[1], S.hold(S.FIRE, 6), c20, readings_fn=rd)
        assert np.array_equal(br["real"]["ram"], br2["real"]["ram"])
    finally:
        S.close_all()


@pytest.mark.skipif(not os.path.exists(os.path.join(os.environ.get("NWM_RUNS_ROOT", "runs"), "m3", "reader", "ckpt")), reason="reader missing")
@needs_data
def test_reader_readings_shapes():
    from src.eval.truth import load_truth
    tr = load_truth(_ep)
    r = S.reader_readings(tr["frames"][:6])
    assert r["speed"].shape == (6,) and r["x"].shape == (6,) and r["stage"].shape == (6,)
    assert r["grid_state"].shape == (6, 12) and r["familiar"].dtype == bool and r["unfam"].shape == (6,)
    assert np.all(np.abs(r["speed"] - tr["speed"][:6]) < 20)
