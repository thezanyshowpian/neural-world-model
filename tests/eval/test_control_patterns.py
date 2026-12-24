"""Unusual-key-pattern tests (ticket p4-m3-3e). Key arrays and aggregation run anywhere; the data test needs the real game and the
reader checkpoint (runs/m3/reader/ckpt), it uses 1 point and 2 patterns."""
import json
import os

import numpy as np
import pytest

from src.eval import control_patterns as CP
from src.eval import scenarios as S
from src.eval import state_labels as sl

EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), EP)), reason="data missing")


def _ckpt():
    from src.eval.reader_calib import runs_root
    return os.path.exists(os.path.join(runs_root(), "m3", "reader", "ckpt"))


def test_pattern_keys_deterministic_and_shaped():
    for p in CP.PATTERNS:
        a, b = CP.pattern_keys(p, "s0_abc"), CP.pattern_keys(p, "s0_abc")
        assert np.array_equal(a, b) and a.dtype == np.int64 and len(a) == CP.LENGTHS[p] and a.min() >= 0 and a.max() <= 8
    assert CP.pattern_keys("alt_lr")[:4].tolist() == [S.LEFT, S.RIGHT, S.LEFT, S.RIGHT]
    assert CP.pattern_keys("alt_fire_down")[:3].tolist() == [S.FIRE, S.DOWN, S.FIRE]
    assert set(CP.pattern_keys("hold_down")) == {S.DOWN} and set(CP.pattern_keys("hold_noop")) == {S.NOOP}
    assert set(CP.pattern_keys("hold_fire")) == {S.FIRE}
    assert sorted(set(CP.pattern_keys("cycle"))) == list(range(9)) and len(CP.pattern_keys("cycle")) == 63
    m1, m2 = CP.pattern_keys("mash", "s0_a"), CP.pattern_keys("mash", "s1_b")
    assert not np.array_equal(m1, m2) and len(set(m1)) > 5
    assert CP.pattern_keys("mash", "s0_a").tolist() == [int(x) for x in m1]       # stable across calls (sha1, not hash())
    with pytest.raises(KeyError):
        CP.pattern_keys("nope")


def test_pattern_keys_stable_across_processes():
    import subprocess
    import sys
    code = "from src.eval import control_patterns as C; print(C.pattern_keys('mash','s3_x').tolist())"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=str(h),
            PYTHONPATH=os.getcwd())).stdout for h in (1, 2)}
    assert len(outs) == 1 and outs.pop().strip().startswith("[")


def test_select_points_counts():
    starts = [dict(id=f"s{i}", stage=i % 5, path="p", t0=100, T=2000) for i in range(30)]
    pts = S.points_from_starts(starts, (0, 225, 450))
    keep = {s["id"] for s in starts[::3]}
    sel = [p for p in pts if p["step_nominal"] == 0 or p["start_id"] in keep]
    assert len(sel) == 30 + 2 * 10


def test_pattern_flags():
    mk = lambda share: dict(all=dict(break_share_N8=share))
    assert CP.pattern_flags(dict(mash=mk(0.0), cycle=mk(0.1), ALL=mk(1.0)))["patterns_ok_PROVISIONAL"]
    f = CP.pattern_flags(dict(mash=mk(0.0), cycle=mk(0.5)))
    assert not f["patterns_ok_PROVISIONAL"] and f["per_pattern"] == dict(mash=True, cycle=False)


def test_aggregate_and_branch_summary():
    n = 40
    v = np.zeros(n, np.int8)
    v[10:20] = 1
    v[30:32] = 2
    sc = dict(verdict=v, speed_err=np.ones(n), x_err=np.full(n, 2.0), lpips=np.full(n, .1), psnr=np.full(n, 30.0))
    r = CP.branch_summary(sc)
    assert r["ttb1"] == 10 and r["ttb8"] == 10 and r["ttb15"] == -1 and r["ttb30"] == -1
    assert r["wrong"] == pytest.approx(10 / 40) and r["unknown"] == pytest.approx(2 / 40) and r["x_err"] == 2.0
    rows = [dict(pattern="mash", stage=0, **r), dict(pattern="mash", stage=3, **dict(r, ttb8=-1)), dict(pattern="cycle", stage=0, **r)]
    s = CP.aggregate(rows)
    assert s["mash"]["all"]["n_branches"] == 2 and s["mash"]["all"]["break_share_N8"] == 0.5 and s["mash"]["night"]["break_share_N8"] == 0.0
    assert list(s)[:2] == ["mash", "cycle"] or list(s)[:2] == ["cycle", "mash"]
    assert s["ALL"]["all"]["n_branches"] == 3
    json.dumps(s)


@needs_data
@pytest.mark.skipif(not _ckpt(), reason="reader checkpoint missing")
def test_run_patterns_real_game_passes_copy_last_breaks(tmp_path):
    st = [dict(id="t1", stage=0, path=EP, t0=300, T=2000, content_hash="h", track="v4")]
    pts = S.points_from_starts(st, (0,))
    pats = ("alt_lr", "hold_fire")
    ok = CP.run_patterns("real_game", str(tmp_path / "rg"), points=pts, patterns=pats, verbose=False)
    bad = CP.run_patterns("copy_last", str(tmp_path / "cl"), points=pts, patterns=pats, verbose=False)
    a, b = ok["summary"]["ALL"]["all"], bad["summary"]["ALL"]["all"]
    assert a["wrong"] < 0.15 and a["break_share_N8"] == 0.0 and a["lpips"] == 0.0     # perfect model: identical frames, reader noise only
    assert b["wrong"] > 0.3 and b["break_share_N8"] > 0.0 and b["lpips"] > 0.005       # copy_last: frames freeze while the real game moves
    assert ok["flags"]["patterns_ok_PROVISIONAL"] and not bad["flags"]["patterns_ok_PROVISIONAL"]
    assert os.path.exists(tmp_path / "rg" / "patterns.md") and len(os.listdir(tmp_path / "rg" / "records")) == 2
