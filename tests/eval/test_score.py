"""src/eval/score.py: CLI, spec resolver, starts exclusion, summary builder, check(), pack-artifacts, packaged start lists."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from src.eval import harness, paths, score

REPO = paths.REPO_DIR
SPEC_STARTS = os.path.join(REPO, "project", "specs")


class DummyWM:
    context_len = 2
    name = "?"

    def __init__(self, ckpt):
        self.ckpt = ckpt

    @classmethod
    def load(cls, ckpt):
        return cls(ckpt)


def test_packaged_start_lists_exist_absolute():
    for p in (paths.STARTS_M3, paths.STARTS_YUVRAJ_M2):
        assert os.path.isabs(p) and os.path.exists(p)
        assert json.load(open(p))["starts"]
    assert os.path.isdir(os.path.dirname(paths.STARTS_M3)) and not os.path.exists(os.path.join(paths.PKG_DIR, "starts", "__init__.py"))


@pytest.mark.skipif(not os.path.exists(os.path.join(SPEC_STARTS, "m3_starts.json")), reason="project/specs not in this checkout")
@pytest.mark.parametrize("fn", ["m3_starts.json", "m3_starts_yuvraj_m2.json"])
def test_packaged_equals_specs(fn):
    assert open(os.path.join(paths.PKG_DIR, "starts", fn), "rb").read() == open(os.path.join(SPEC_STARTS, fn), "rb").read()


def test_cli_defaults():
    a = score.build_parser().parse_args(["run", "--model", "copy_last", "--name", "t"])
    assert a.starts == paths.STARTS_M3 and os.path.isabs(a.starts) and os.path.exists(a.starts)
    assert a.n_denoise == 3 and a.stages == "all" and a.start_stride == 1 and a.out is None and a.exclude_trained is None
    a = score.build_parser().parse_args(["check"])
    assert a.starts is None
    with pytest.raises(SystemExit):
        score.build_parser().parse_args(["run", "--model", "x"])


def test_no_project_defaults_left():
    import inspect
    from src.eval import control, control_patterns, control_rules, shuffle_test
    for fn in (control.run_control, control_rules.run_rules, control_rules.measure_real, control_patterns.select_points,
               control_patterns.run_patterns, shuffle_test.run_shuffle):
        for p in inspect.signature(fn).parameters.values():
            assert not (isinstance(p.default, str) and "project/" in p.default), (fn, p)
    assert inspect.signature(control.run_control).parameters["starts_json"].default == paths.STARTS_M3


def test_parse_stages():
    assert score.parse_stages("all") == list(score.STAGES)
    assert score.parse_stages("rules,control") == ["control", "rules"]
    with pytest.raises(SystemExit):
        score.parse_stages("nope")


def test_resolve_wm_spec():
    m = harness.resolve_model(f"wm:{__name__}:DummyWM:/some/ckpt:with:colons")
    assert isinstance(m, DummyWM) and m.ckpt == "/some/ckpt:with:colons"
    for bad in ("wm:", "wm:a:b", "wm:a:b:", "wm::C:x", f"wm:{__name__}:Nope:x", "wm:no_such_module_zz:C:x", f"wm:{__name__}:REPO:x"):
        with pytest.raises(SystemExit):
            harness.resolve_model(bad)


def test_resolve_fake():
    m = harness.resolve_model("copy_last")
    assert m.name == "copy_last"


def test_calib_name_constant():
    assert harness.CALIB_NAME == "calib_v2" == score.CALIB_NAME


# ---------------------------------------------------------------- starts exclusion
def _starts_file(tmp_path):
    st = [dict(id=f"s{i}", stage=i % 2, stage_name=("day", "snow")[i % 2], path=f"grp/ep{i // 2}.npz", t0=10) for i in range(6)]
    p = tmp_path / "starts.json"
    json.dump(dict(version="v-test", starts=st, horizon=900), open(p, "w"))
    return str(p)


def test_exclusion_list_and_basename(tmp_path):
    sp = _starts_file(tmp_path)
    ex = tmp_path / "ex.json"
    json.dump(["grp/ep0.npz", "other_dir/ep1.npz", "never/seen.npz"], open(ex, "w"))
    out = str(tmp_path / "o")
    r = score.prepare_starts(sp, out, str(ex), 1)
    assert r["n"] == 2 and r["n_excluded"] == 4 and r["excluded_episodes"] == ["grp/ep0.npz", "grp/ep1.npz"]
    assert r["unmatched"] == ["never/seen.npz"]
    assert r["path"] == os.path.join(out, "starts_used.json")
    u = json.load(open(r["path"]))
    assert u["version"] == "v-test" and len(u["starts"]) == 2 and u["stride"] == 1 and u["n_excluded"] == 4 and u["excluded_episodes"]


def test_exclusion_train_dict(tmp_path):
    sp = _starts_file(tmp_path)
    ex = tmp_path / "ex.json"
    json.dump({"train": ["grp/ep2.npz"], "val": ["grp/ep0.npz"]}, open(ex, "w"))
    r = score.prepare_starts(sp, str(tmp_path / "o"), str(ex), 1)
    assert r["n"] == 4 and r["excluded_episodes"] == ["grp/ep2.npz"]
    bad = tmp_path / "bad.json"
    json.dump({"nope": []}, open(bad, "w"))
    with pytest.raises(ValueError):
        score.prepare_starts(sp, str(tmp_path / "o2"), str(bad), 1)


def test_stride_and_untouched_path(tmp_path):
    sp = _starts_file(tmp_path)
    r = score.prepare_starts(sp, str(tmp_path / "o"), None, 1)
    assert r["path"] == sp and r["n"] == 6 and not os.path.exists(tmp_path / "o")
    r = score.prepare_starts(sp, str(tmp_path / "o"), None, 4)
    assert r["n"] == 2 and r["stride"] == 4 and [s["id"] for s in json.load(open(r["path"]))["starts"]] == ["s0", "s4"]


# ---------------------------------------------------------------- summary on synthetic stage outputs
def _w(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))


def _synthetic_run(out, name):
    ps = {s: dict(n=3, median_censored=100.0, survive_share=0.1) for s in ("day", "snow", "dusk", "night", "fog")}
    ttb = {N: dict(median_censored=50.0 + int(N), survive_share=0.2, per_stage=ps) for N in score.NS}
    curve = {s: dict(window_second=int(s), lpips=dict(median=0.1, iqr_lo=0.05, iqr_hi=0.2), psnr=dict(median=20.0, iqr_lo=18.0, iqr_hi=22.0))
             for s in score.CURVE}
    _w(score.done_file(out, "harness", name), dict(time_to_break=ttb, picture_curve=curve, wrong_share=0.3, unknown_share=0.1))
    W = ("0-1s", "14-15s", "29-30s", "59-60s", "overall")
    _w(score.done_file(out, "control", name), dict(n_points=2, groups=dict(all=dict(
        whatif=dict(all=dict(share_agree=0.9)),
        curves={"L_speed": dict(n_slope=6, slope_ratio_median=0.8), "R_speed": dict(n_slope=7, slope_ratio_median=0.6),
                "F_x": dict(n_slope=2, slope_ratio_median=0.1)}))))
    _w(score.done_file(out, "shuffle", name), dict(obeys={w: dict(speed_err=0.5, wrong=0.2) for w in W}))
    _w(score.done_file(out, "detective", name), dict(ceiling=0.6, windows={w: dict(ratio=0.7, acc9=0.42) for w in W}))
    _w(score.done_file(out, "rules", name), dict(locks_prefix=dict(flags=dict(lock_ok_PROVISIONAL=True)),
                                                 edges=dict(groups=dict(all=dict(share_beyond=0.01, reach_left=True, reach_right=True))),
                                                 nightfog=dict(night_fog_ok_PROVISIONAL=True)))
    _w(score.done_file(out, "patterns", name), dict(summary=dict(p1=dict(all=dict(break_share_N15=0.25, n_branches=4)))))


def test_summary_and_report(tmp_path):
    out, name = str(tmp_path), "m"
    _synthetic_run(out, name)
    starts = dict(path="/x/starts.json", source="/x/starts.json", version="v", n=3, n_excluded=1, excluded_episodes=["a.npz"], stride=2,
                  per_stage={"day": 3}, starts=[], unmatched=[])
    S = score.build_summary(out, name, "copy_last", 3, starts, {"harness": dict(seconds=1.0)})
    assert set(S) == {"model", "name", "spec", "n_denoise", "stages_done", "starts", "time_to_break", "headline_N", "wrong_share", "unknown_share",
                      "picture", "control", "headline", "timing", "versions"}
    assert S["stages_done"] == list(score.STAGES) and S["headline_N"] == 15
    assert set(S["time_to_break"]) == {"1", "8", "15", "30"} and S["time_to_break"]["15"]["median_censored"] == 65.0
    assert set(S["picture"]) == {"0", "15", "30", "60"} and S["picture"]["30"]["lpips"]["median"] == 0.1
    c = S["control"]
    assert c["control_pass"] is True and c["missing"] == [] and set(c["parts"]) == {"core_lines", "reaches_edges", "stays_on_road", "crash_lock", "night_fog"}
    assert c["whatif_agreement"] == 0.9 and c["min_slope_ratio"] == 0.6 and c["slope_bad"] == [] and c["break_share_N15"] == 0.25
    assert c["stays_on_road"] and c["crash_lock"] and c["reaches_edges"] and c["night_fog"]
    assert S["headline"]["detective_ratio"]["overall"] == 0.7 and S["headline"]["detective_ceiling"] == 0.6
    assert S["headline"]["obeys_speed_err"]["0-1s"] == 0.5
    assert S["starts"]["n_excluded"] == 1 and S["starts"]["stride"] == 2
    json.dumps(S, allow_nan=False)
    score.write_outputs(out, S)
    md = open(os.path.join(out, "report.md")).read()
    for needle in ("Time to break", "N = 15", "LPIPS", "CONTROL PASS: pass", "what-if sign agreement", "min slope ratio", "detective ratio",
                   "obeys speed-error", "Starts used", "excluded: 1 starts", "Wrong share 0.300, unknown share 0.100"):
        assert needle in md, needle


def test_summary_partial_is_null(tmp_path):
    out = str(tmp_path)
    _w(score.done_file(out, "shuffle", "m"), dict(obeys={w: dict(speed_err=0.5, wrong=0.2) for w in
                                                         ("0-1s", "14-15s", "29-30s", "59-60s", "overall")}))
    S = score.build_summary(out, "m", "s", 3, None)
    assert S["stages_done"] == ["shuffle"] and S["time_to_break"] is None and S["picture"] is None and S["wrong_share"] is None
    assert S["control"]["control_pass"] is None and S["control"]["whatif_agreement"] is None and S["headline"]["detective_ratio"] is None
    assert "(harness stage not done)" in score.build_report_md(S)


def test_run_rules_needs_control(tmp_path):
    a = score.build_parser().parse_args(["run", "--model", "copy_last", "--name", "t", "--stages", "rules", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="control"):
        score.cmd_run(a)


# ---------------------------------------------------------------- check / pack
def test_check_empty_roots(tmp_path):
    r = score.check(data_root=str(tmp_path / "d"), runs_root=str(tmp_path / "r"))
    assert r["ok"] is False
    by = {i["name"]: i for i in r["items"]}
    for k in ("data root", "reader ensemble ckpt", "reader calibration calib_v2", "key detective v2"):
        assert by[k]["ok"] is False and str(tmp_path) in by[k]["path"]
    assert "reader_0.pt" in by["reader ensemble ckpt"]["detail"]
    assert "missing" in by["data root"]["detail"]


def test_check_cli_exit_code(tmp_path):
    env = dict(os.environ, NWM_DATA_ROOT=str(tmp_path / "d"), NWM_RUNS_ROOT=str(tmp_path / "r"), PYTHONPATH=REPO)
    p = subprocess.run([sys.executable, "-m", "src.eval.score", "check"], env=env, cwd=str(tmp_path), capture_output=True, text=True)
    assert p.returncode == 1 and "MISSING reader ensemble ckpt: expected at" in p.stdout and "NOT READY" in p.stdout


def _tiny_runs(root):
    rng = np.random.RandomState(0)
    for rel, files in ((score.REL_READER, score.READER_FILES), (score.REL_CALIB, score.CALIB_FILES), (score.REL_DETECTIVE, score.DETECTIVE_PACK_FILES)):
        for f in files:
            p = os.path.join(root, rel, f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(rng.bytes(100 + len(f)))


def test_pack_artifacts(tmp_path):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "pack")
    _tiny_runs(runs)
    man = score.pack_artifacts(out, runs)
    assert len(man["files"]) == 5 + 2 + 4 and man["total_bytes"] == sum(f["bytes"] for f in man["files"])
    m2 = json.load(open(os.path.join(out, "MANIFEST.json")))
    assert m2["source_runs_root"] == os.path.abspath(runs) and m2["created"]
    for f in m2["files"]:
        p = os.path.join(out, f["path"])
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == f["sha256"] and os.path.getsize(p) == f["bytes"]
    assert os.path.exists(os.path.join(out, "m3", "reader", "ckpt", "reader_4.pt"))
    assert os.path.exists(os.path.join(out, "m3", "reader", "calib_v2", "calib.npz"))
    assert os.path.exists(os.path.join(out, "m3", "detective_v2", "chosen.json"))
    # the packed tree satisfies check() for the runs items
    r = score.check(data_root=str(tmp_path / "nodata"), runs_root=out)
    by = {i["name"]: i for i in r["items"]}
    assert by["reader ensemble ckpt"]["ok"] and by["reader calibration calib_v2"]["ok"] and by["key detective v2"]["ok"]


def test_pack_missing_source_fails(tmp_path):
    runs = str(tmp_path / "runs")
    _tiny_runs(runs)
    os.remove(os.path.join(runs, score.REL_DETECTIVE, "model.pt"))
    with pytest.raises(SystemExit, match="model.pt"):
        score.pack_artifacts(str(tmp_path / "pack"), runs)


_REAL = os.path.isdir(os.path.join(paths.data_root(), "splits")) and os.path.exists(os.path.join(paths.runs_root(), "m3", "detective_v2", "model.pt"))


@pytest.mark.skipif(not _REAL, reason="needs real NWM_DATA_ROOT and NWM_RUNS_ROOT")
def test_check_real_roots_has_all_items():
    r = score.check()
    assert {i["name"] for i in r["items"]} >= {"data root", "ALE + Enduro ROM", "reader ensemble ckpt", "key detective v2", "lpips + alex.pth"}
    by = {i["name"]: i for i in r["items"]}
    assert by["reader ensemble ckpt"]["ok"] and by["key detective v2"]["ok"]
