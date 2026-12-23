import json
import os

import numpy as np
import pytest

from src.data import format as fmt
from src.data.mix import compare as cmp
from src.data.mix import split as sp
from src.data.sensitivity import CONTEXT, _run_seed
from src.data.loader import EnduroWindows

SIZE = 8


def make_ep(root, folder, name, T, stages, seed):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, (T + 1, SIZE, SIZE, 3), dtype=np.uint8)
    st = np.zeros(T + 1, np.int8)
    for s, c in zip(stages, np.array_split(np.arange(T + 1), len(stages))):
        st[c] = s
    p = os.path.join(root, folder, f"{name}.npz")
    fmt.write_episode(p, frames, rng.integers(0, 9, T), np.zeros(T), st, False, True, name, "pol", seed,
                      fmt.default_settings(size=SIZE))
    return p


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("data"))
    n = 0

    def add(folder, k, T0=24):
        nonlocal n
        for i in range(k):
            n += 1
            stages = [0, 1, 2, 3, 4] if n % 3 == 0 else [0, 1]
            make_ep(root, folder, f"ep-s{n}-{i:03d}", T0 + (i % 5), stages, n)
    add("a/v4/x", 30)
    add("hy/s1", 14)
    add("hy/s2", 14)
    add("hy/s3", 8)
    add("ex/e1", 6)
    add("ex/e2", 6)
    add("a/v3/x", 5)
    frozen_test = sorted(os.path.relpath(p, os.path.join(root, "a/v4")) for p in
                         [os.path.join(root, "a/v4/x", f) for f in sorted(os.listdir(os.path.join(root, "a/v4/x")))][:12])
    frozen = {"v4": dict(test=frozen_test)}
    tracks = {"v4": "a/v4", "hybrid": "hy", "explorer_yuvraj": "ex", "v3_excluded": "a/v3"}
    kw = dict(tracks=tracks, frozen=frozen, candidates={}, n_test=10, n_other_val=4, created="2000-01-01")
    return root, kw, frozen_test


def test_deterministic_and_roundtrip(data, tmp_path):
    root, kw, _ = data
    m1, m2 = sp.build_manifest(root, **kw), sp.build_manifest(root, **kw)
    assert m1 == m2
    p = str(tmp_path / "splits" / "m.json")
    sp.save_manifest(m1, p)
    assert sp.load_manifest(p) == json.loads(json.dumps(m1))
    assert sp.build_manifest(root, seed=1, **kw)["episodes"] != m1["episodes"]


def test_rules(data):
    root, kw, frozen_test = data
    m = sp.build_manifest(root, **kw)
    E = m["episodes"]
    assert len({e["path"] for e in E}) == len(E)
    fz = {os.path.join("a/v4", p) for p in frozen_test}
    for e in E:
        if e["path"] in fz:
            assert e["split"] in ("val", "test")  # never train
        if e["track"] == "v3_excluded":
            assert e["split"] == "unused"
    assert not [e for e in E if e["track"] == "v4" and e["path"] in fz and e["split"] == "train"]
    assert not [e for e in E if e["track"] == "v4" and e["path"] not in fz and e["split"] in ("val", "test")]
    test = [e for e in E if e["split"] == "test"]
    assert sum(e["track"] == "explorer_yuvraj" for e in test) == 1
    assert len(test) == 9  # 10 target - pending Adnan slot
    assert sum(e["split"] == "explorer_val" for e in E) == 1
    assert m["pending"] == ["explorer_adnan"] and m["pending_slots"]["explorer_adnan"] == dict(test=1, explorer_val=1)
    # hybrid test covers every stratum
    assert {e["stratum"] for e in test if e["track"] == "hybrid"} == {"s1", "s2", "s3"}
    # every stage in test
    stages = set()
    for e in test:
        stages |= set(sp._scan(os.path.join(root, e["path"]))["stages"])
    assert stages == {0, 1, 2, 3, 4}
    assert sum(e["split"] == "val" and e["track"] == "hybrid" for e in E) == 4
    # explorer val differs from explorer test
    assert [e["path"] for e in E if e["split"] == "explorer_val"][0] not in {e["path"] for e in test}
    assert m["counts"]["v4"]["total"] == 30 and m["hours"]["v4"]["total"] > 0


def test_adnan_explorer_added(data):
    root, kw, _ = data
    tr = dict(kw["tracks"], explorer_adnan="ex")  # same files -> all duplicates, dropped
    m = sp.build_manifest(root, **dict(kw, tracks=tr))
    assert m["pending"] == [] and len(m["dropped_duplicates"]) == 12


def test_duplicates_dropped(data, tmp_path):
    root, kw, _ = data
    m = sp.build_manifest(root, **dict(kw, tracks=dict(kw["tracks"], hybrid2="a/v4")))
    assert len(m["dropped_duplicates"]) == 30


def test_largest_remainder():
    q = sp.largest_remainder({"a": 9.8, "b": 24.3}, 38)
    assert q == {"a": 11, "b": 27}
    for w, t in [({"a": 1, "b": 1, "c": 1}, 10), ({"a": 5, "b": 0.1}, 7), ({"a": 1}, 3)]:
        assert sum(sp.largest_remainder(w, t).values()) == t
    assert sp.largest_remainder({"a": 100, "b": 1}, 4, min_one=True) == {"a": 3, "b": 1}
    assert sum(sp.largest_remainder({"a": 1, "b": 1}, 5, caps={"a": 1, "b": 9}).values()) == 5


def test_draw_train_hours_proportional(data):
    root, kw, _ = data
    m = sp.build_manifest(root, **kw)
    ents, w = cmp.draw_train(m, ["v4", "hybrid", "explorer_yuvraj"], 12, 0)
    assert len(ents) == 12 and not w and len({e["path"] for e in ents}) == 12
    assert all(e["split"] == "train" for e in ents)
    assert ents == cmp.draw_train(m, ["v4", "hybrid", "explorer_yuvraj"], 12, 0)[0]
    ents, w = cmp.draw_train(m, ["v4", "explorer_adnan"], 5, 0)
    assert len(ents) == 5 and w and "pending" in w[0]
    assert cmp.draw_train(m, ["explorer_adnan"], 5, 0)[0] == []


def test_compare_end_to_end_same_test(data, tmp_path):
    root, kw, _ = data
    m = sp.build_manifest(root, **kw)
    res = cmp.run_compare(m, root, {"D": ["v4", "hybrid"], "B": ["v4", "hybrid", "explorer_yuvraj"],
                                    "X": ["v4", "explorer_adnan"], "Z": ["explorer_adnan"]},
                          k=6, n_seeds=2, steps=2, size=SIZE, n_eval=64, log=lambda *a: None)
    D, B = res["blends"]["D"], res["blends"]["B"]
    assert D["main_test"]["n_windows"] == B["main_test"]["n_windows"]
    assert D["main_test"]["per_seed"][0]["n_windows"] == B["main_test"]["per_seed"][0]["n_windows"]
    assert "skipped" in res["blends"]["Z"] and res["warnings"]
    assert D["expert_test"]["n_windows"] > 0 and B["explorer_val"] is not None
    g = cmp.gate(res)
    assert g and set(g) >= {"diff_db", "passed"}
    assert "GATE" in cmp.markdown(res, g)
    # the multi-set evaluation reproduces sensitivity._run_seed on the main test set
    ents, _ = cmp.draw_train(m, ["v4", "hybrid"], 6, m["seed"])
    dtr = EnduroWindows([os.path.join(root, e["path"]) for e in ents], CONTEXT, size=SIZE, cache=True)
    dte = EnduroWindows(sp.manifest_paths(m, root, "test"), CONTEXT, size=SIZE, cache=True)
    pt, ps, _, n = _run_seed(dtr, dte, 0, 2, "cpu", 64)
    assert abs(pt - D["main_test"]["per_seed"][0]["psnr_true"]) < 1e-4 and abs(ps - D["main_test"]["per_seed"][0]["psnr_shuffled"]) < 1e-4


def test_cli(data, tmp_path):
    root, kw, _ = data
    out = str(tmp_path / "o")
    # build manifest through the library, then run the compare CLI
    mp = os.path.join(root, "splits", "m.json")
    sp.save_manifest(sp.build_manifest(root, **kw), mp)
    cmp.main(["--manifest", mp, "--data-root", root, "--blend", "D=v4+hybrid", "--blend", "B=v4+hybrid+explorer_yuvraj",
              "--steps", "1", "--k", "4", "--seeds", "1", "--size", str(SIZE), "--out", out])
    assert os.path.exists(os.path.join(out, "compare.json")) and os.path.exists(os.path.join(out, "compare.md"))


def test_compare_lists_api(data):
    root, kw, _ = data
    m = sp.build_manifest(root, **kw)
    tr = {"D": [os.path.join(root, e["path"]) for e in cmp.draw_train(m, ["v4", "hybrid"], 5, 0)[0]],
          "B": [os.path.join(root, e["path"]) for e in cmp.draw_train(m, ["v4", "explorer_yuvraj"], 5, 0)[0]]}
    te = sp.manifest_paths(m, root, "test")
    r = cmp.compare_lists(tr, te, seeds=2, steps=2, device="cpu", n_eval=64, size=SIZE)
    assert set(r) == {"D", "B"} and r["D"]["n_windows"] == r["B"]["n_windows"]
    assert len(r["D"]["drop_db_per_seed"]) == 2 and abs(np.mean(r["D"]["drop_db_per_seed"]) - r["D"]["drop_db_mean"]) < 1e-9
    assert {"psnr_true", "psnr_shuffled", "drop_db_std", "psnr_true_std"} <= set(r["D"])


def test_candidates_file(data, tmp_path):
    root, kw, _ = data
    cl = sorted(os.path.relpath(os.path.join(dp, f), os.path.join(root, "ex")) for dp, _, fs in os.walk(os.path.join(root, "ex"))
                for f in fs)
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"test_candidates": [cl[0], cl[7], cl[3]], "seed": 0}))
    m = sp.build_manifest(root, **dict(kw, candidates={"explorer_yuvraj": str(f)}))
    t = [e for e in m["episodes"] if e["split"] == "test" and e["track"] == "explorer_yuvraj"][0]
    v = [e for e in m["episodes"] if e["split"] == "explorer_val"][0]
    assert t["path"][3:] in {cl[0], cl[7], cl[3]} and v["path"][3:] in {cl[0], cl[7], cl[3]} and t["stratum"] != v["stratum"]
