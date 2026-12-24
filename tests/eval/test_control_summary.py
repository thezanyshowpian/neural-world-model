import json
import os

import pytest

from src.eval import control_summary as cs

W = ("0-1s", "14-15s", "29-30s", "59-60s", "overall")


def _w(d, p, obj):
    os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
    json.dump(obj, open(os.path.join(d, p), "w"))


def _make(root, name, agree=0.97, ratio=0.9, share_beyond=0.0, reach=True, lock=True, nf=True, phase3=False, with_rules=True):
    base = os.path.join(root, "m3", "phase3" if phase3 else "")
    curves = {f"{k}/speed": dict(n_slope=20, slope_ratio_median=ratio) for k in ("FIRE", "DOWN")}
    curves["NOOP/x"] = dict(n_slope=1, slope_ratio_median=0.0)                      # < 5 counted: ignored
    _w(base, f"control/{name}/control.json", dict(n_points=120, groups=dict(all=dict(whatif=dict(all=dict(share_agree=agree)), curves=curves))))
    _w(base, f"shuffle/{name}/summary.json", dict(obeys={w: dict(speed_err=0.9, wrong=0.5) for w in W}))
    _w(base, f"detective/{name}/{name}_detective.json" if phase3 else f"detective/rollouts/{name}_detective.json",
       dict(ceiling=0.5, windows={w: dict(acc9=0.5, ratio=1.0, n=10) for w in W}))
    _w(base, f"patterns/{name}/patterns.json", dict(summary=dict(a=dict(all=dict(break_share_N15=0.2, n_branches=10)),
                                                                  b=dict(all=dict(break_share_N15=0.0, n_branches=30)))))
    if with_rules:
        _w(base, f"rules/{name}/rules.json", dict(locks_prefix=dict(flags=dict(lock_ok_PROVISIONAL=lock)),
                                                   edges=dict(groups=dict(all=dict(share_beyond=share_beyond, reach_left=reach, reach_right=reach))),
                                                   nightfog=dict(night_fog_ok_PROVISIONAL=nf)))


def test_pass_and_each_failure_mode(tmp_path):
    r = str(tmp_path)
    _make(r, "good")
    s = cs.summarize_model("good", r)
    assert s["control_pass"] is True and s["missing"] == [] and s["headline"]["obeys_speed_err"]["overall"] == 0.9
    assert s["patterns"]["break_share_N15"] == pytest.approx(0.05) and s["core"]["n_lines_counted"] == 2
    for kw in (dict(agree=0.79), dict(ratio=0.49), dict(share_beyond=0.2), dict(reach=False), dict(lock=False), dict(nf=False)):
        _make(r, "bad", **kw)
        assert cs.summarize_model("bad", r)["control_pass"] is False, kw


def test_edge_split_stays_vs_reaches(tmp_path):
    r = str(tmp_path)
    _make(r, "stuck", reach=False)                       # on the road but never reaches the edges: stays passes, reaches fails
    s = cs.summarize_model("stuck", r)
    assert s["rules"]["stays_on_road_ok"] is True and s["rules"]["reaches_edges_ok"] is False and s["control_pass"] is False


def test_phase3_tree_missing_parts_and_table(tmp_path):
    r = str(tmp_path)
    _make(r, "p3", phase3=True)
    assert cs.summarize_model("p3", r)["control_pass"] is True
    _make(r, "norules", with_rules=False)
    s = cs.summarize_model("norules", r)
    assert s["control_pass"] is None and set(s["missing"]) == {"reaches_edges", "stays_on_road", "crash_lock", "night_fog"}
    t = cs.compare_table(["p3", "norules"], r)
    assert t.count("\n") == 4 and "CONTROL PASS" in t and "pass" in t.splitlines()[2]


def test_v2_detective_preferred(tmp_path):
    r = str(tmp_path)
    _make(r, "m")
    _w(r, "m3/detective_v2/rollouts/m_detective.json", dict(ceiling=0.6, windows={w: dict(acc9=0.3, ratio=0.5, n=10) for w in W}))
    h = cs.summarize_model("m", r)["headline"]
    assert h["detective_version"] == "v2" and h["detective_ratio"]["overall"] == 0.5 and h["detective_ceiling"] == 0.6
