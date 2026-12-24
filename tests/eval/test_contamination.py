import json

import pytest

from src.eval import contamination as C


def mk(tmp_path):
    eps = ["yuvraj_ref/g1/a-000.npz", "yuvraj_ref/g1/b-001.npz", "yuvraj_explorer_ref/g2/c-002.npz", "adnan/v4/d-003.npz"]
    man = {"episodes": [{"path": p, "split": "test"} for p in eps]}
    split = {"train": ["hybrid/g1/a-000.npz", "explorer/g2/c-002.npz"], "test": []}
    mp, sp = tmp_path / "man.json", tmp_path / "split.json"
    json.dump(man, open(mp, "w")); json.dump(split, open(sp, "w"))
    return str(mp), str(sp), eps


def test_training_episodes_by_groups(tmp_path):
    mp, sp, _ = mk(tmp_path)
    assert C.training_episodes({"groups": "hybrid"}, sp, mp) == {"yuvraj_ref/g1/a-000.npz"}
    assert C.training_episodes({"args": {"groups": "hybrid,explorer"}}, sp, mp) == {
        "yuvraj_ref/g1/a-000.npz", "yuvraj_explorer_ref/g2/c-002.npz"}
    assert C.training_episodes({"groups": ["explorer"]}, sp, mp) == {"yuvraj_explorer_ref/g2/c-002.npz"}


def test_unmatched_raises_and_is_reported(tmp_path):
    mp, sp, _ = mk(tmp_path)
    s = json.load(open(sp)); s["train"].append("hybrid/g1/zzz-9.npz"); json.dump(s, open(sp, "w"))
    with pytest.raises(ValueError):
        C.training_episodes({"groups": "hybrid"}, sp, mp)
    assert C.map_split(s["train"], mp)[1]["unmatched"] == ["hybrid/g1/zzz-9.npz"]
    assert len(C.training_episodes({"groups": "hybrid"}, sp, mp, strict=False)) == 1


def test_filter_starts_and_episodes(tmp_path):
    _, _, eps = mk(tmp_path)
    starts = [{"id": f"s{i}", "stage": i % 2, "path": p} for i, p in enumerate(eps)]
    kept, dropped, rep = C.filter_starts(starts, {eps[0]}, extra_exclude=[eps[3]])
    assert [k["id"] for k in kept] == ["s1", "s2"] and len(dropped) == 2
    assert rep["n_kept"] == 2 and rep["n_dropped"] == 2 and rep["dropped_episodes"] == sorted([eps[0], eps[3]])
    assert rep["per_stage"]["0"] == {"kept": 1, "dropped": 1} and rep["per_stage"]["1"] == {"kept": 1, "dropped": 1}
    assert {d["reasons"][0] for d in rep["dropped"]} == {"trained_on", "extra_exclude"}
    k2, d2, r2 = C.filter_test_episodes(eps, {eps[1]})
    assert k2 == [eps[0], eps[2], eps[3]] and d2 == [eps[1]] and r2["n_dropped"] == 1
    k3, _, _ = C.filter_test_episodes([{"path": p} for p in eps], set(), [eps[0]])
    assert len(k3) == 3


def test_real_split_maps_cleanly():
    import os
    from src.eval.state_labels import resolve
    mp = resolve("splits/m1_final.json")
    if not os.path.exists(mp):
        pytest.skip("manifest not available")
    a = C.training_episodes({"groups": "hybrid"}, manifest_path=mp)
    b = C.training_episodes({"groups": "hybrid,explorer"}, manifest_path=mp)
    assert len(a) == 280 and len(b) == 356 and a < b
