import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.data import format as fmt
from src.data.loader import (EnduroWindows, find_episodes, load_split, save_split, split_episodes,
                             split_report)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def make_ep(folder, name, T=10, stage_plan=(0,), seed=0, size=8, policy="pol"):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, (T + 1, size, size, 3), dtype=np.uint8)
    frames[:, 0, 0, 0] = np.arange(T + 1) % 256  # marks frame index
    st = np.zeros(T + 1, np.int8)
    chunks = np.array_split(np.arange(T + 1), len(stage_plan))
    for s, c in zip(stage_plan, chunks):
        st[c] = s
    p = os.path.join(folder, policy, f"{name}.npz")
    fmt.write_episode(p, frames, rng.integers(0, 9, T), np.zeros(T), st, False, True, name, policy, seed,
                      fmt.default_settings(size=size))
    return p


@pytest.fixture
def eps(tmp_path):
    return [make_ep(str(tmp_path), f"pol-s0-{i:03d}", T=10 + i, stage_plan=plan, seed=i)
            for i, plan in enumerate([(0,), (0, 1), (0, 2), (3,), (0, 4), (0,), (0, 1), (0,), (0,), (0,)])]


def test_window_semantics(eps):
    ds = EnduroWindows(eps[:2], context=4, size=8)
    assert len(ds) == (10 - 3) + (11 - 3)
    it = ds[0]
    assert it["past"].shape == (4, 3, 8, 8) and it["next"].shape == (3, 8, 8)
    assert it["past"].dtype == torch.float32 and it["action"].dtype == torch.int64
    assert -1 <= float(it["past"].min()) and float(it["past"].max()) <= 1
    # window 0 -> t=3: frames 0..3, target frame 4
    ep = fmt.read_episode(eps[0])
    np.testing.assert_allclose(it["past"][0].numpy(), ep["frames"][0].transpose(2, 0, 1) / 127.5 - 1, atol=1e-6)
    np.testing.assert_allclose(it["next"].numpy(), ep["frames"][4].transpose(2, 0, 1) / 127.5 - 1, atol=1e-6)
    assert int(it["action"]) == ep["actions"][3]
    last = ds[6]  # last window of episode 0: t=9, target frame 10
    np.testing.assert_allclose(last["next"].numpy(), ep["frames"][10].transpose(2, 0, 1) / 127.5 - 1, atol=1e-6)
    first1 = ds[7]  # first window of episode 1 must not use episode 0 frames
    ep1 = fmt.read_episode(eps[1])
    np.testing.assert_allclose(first1["past"][0].numpy(), ep1["frames"][0].transpose(2, 0, 1) / 127.5 - 1, atol=1e-6)
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_cache_and_lru_equal(eps):
    a, b = EnduroWindows(eps, size=8, cache=True), EnduroWindows(eps, size=8, cache=False, lru=1)
    for i in (0, len(a) // 2, len(a) - 1, 3):
        np.testing.assert_array_equal(a[i]["past"].numpy(), b[i]["past"].numpy())
    assert len(b._lru) <= 1


def test_short_episode_has_no_windows(tmp_path):
    p = make_ep(str(tmp_path), "pol-s0-000", T=2)
    assert len(EnduroWindows([p], context=4, size=8)) == 0


def test_split_properties(eps):
    tr, te = split_episodes(eps, 0.1, 0)
    assert sorted(tr + te) == sorted(eps) and not set(tr) & set(te)
    assert (tr, te) == split_episodes(list(reversed(eps)), 0.1, 0)
    rep = split_report(eps, 0.1, 0)
    assert rep["ok"] and rep["stages_missing_in_test"] == [] and rep["disjoint"]
    assert set(rep["stages_present"]) == {"day", "snow", "dusk", "night", "fog"}
    assert rep["n_test"] == len(te)


def test_split_seed_changes_and_single(eps, tmp_path):
    fill = [make_ep(str(tmp_path / "x"), f"pol-s0-{i:03d}", stage_plan=(0,), seed=i) for i in range(30)]
    t0 = split_episodes(fill, 0.2, 0)[1]
    assert len(t0) == 6
    assert t0 != split_episodes(fill, 0.2, 1)[1]
    assert split_episodes(fill[:1], 0.5, 0) == (fill[:1], [])
    assert split_episodes([], 0.5, 0) == ([], [])


def test_split_deterministic_across_processes(eps):
    code = ("import sys,json;from src.data.loader import split_episodes;"
            "tr,te=split_episodes(sys.argv[1:],0.3,5);print(json.dumps(te))")
    outs = []
    for h in ("0", "123"):
        r = subprocess.run([sys.executable, "-c", code, *eps], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": h})
        assert r.returncode == 0, r.stderr
        outs.append(json.loads(r.stdout))
    assert outs[0] == outs[1] == split_episodes(eps, 0.3, 5)[1]


def test_stage_threshold_ignores_blips(tmp_path):
    p = make_ep(str(tmp_path), "pol-s0-000", T=399, stage_plan=(0,))
    ep = fmt.read_episode(p)
    ep["stages"][:2] = 3  # 2/400 frames = 0.5% < 1%
    fmt.write_episode(p, ep["frames"], ep["actions"], ep["rewards"], ep["stages"], False, True, "pol-s0-000", "pol", 0,
                      ep["settings"])
    from src.data.loader import episode_stage_set
    assert episode_stage_set(p) == {0}


def test_save_load_roundtrip(eps, tmp_path):
    tr, te = split_episodes(eps, 0.2, 0)
    out = str(tmp_path / "splits" / "s.json")
    save_split(out, tr, te, seed=0, test_fraction=0.2, root=str(tmp_path))
    d = json.load(open(out))
    assert "root" not in d and not os.path.isabs(d["train"][0]) and d["seed"] == 0 and d["test_fraction"] == 0.2
    assert load_split(out) == (tr, te)
    assert load_split(out, root=str(tmp_path)) == (tr, te)
    assert find_episodes(str(tmp_path)) == sorted(eps)


def test_random_context_mask_and_history(eps):
    ds = EnduroWindows(eps[:2], context=2, max_context=6, random_context=True, action_history=3, size=8, seed=1)
    assert len(ds) == 10 + 11  # windows start at t=0 in random mode
    ep = fmt.read_episode(eps[0])
    lens = set()
    for i in range(len(ds)):
        it = ds[i]
        assert it["past"].shape == (6, 3, 8, 8) and it["mask"].shape == (6,) and it["action_history"].shape == (3,)
        L = int(it["mask"].sum())
        lens.add(L)
        assert it["mask"][6 - L:].all() and not it["mask"][:6 - L].any()
        assert float(it["past"][:6 - L].abs().sum()) == 0.0
        e, t = ds.locate(i)
        assert L <= t + 1 and 1 <= L <= 6
        assert int(it["action_history"][-1]) == int(it["action"])
    assert len(lens) > 2
    assert ds[3]["mask"].tolist() == ds[3]["mask"].tolist() and (ds[5]["mask"] == ds[5]["mask"]).all()
    a, b = ds[7]["mask"].clone(), ds[7]["mask"]
    assert (a == b).all()
    ds.set_epoch(1)
    assert any((EnduroWindows(eps[:2], 2, 8, max_context=6, random_context=True, seed=1)[i]["mask"] != ds[i]["mask"]).any()
               for i in range(len(ds)))
    # history before the episode start is padded with 0, in-episode entries equal the real actions
    h = ds[0]  # t=0
    assert h["action_history"].tolist() == [0, 0, int(ep["actions"][0])]
    fixed = EnduroWindows(eps[:1], context=4, max_context=4, size=8)
    assert fixed[0]["mask"].all() and fixed[0]["past"].shape == (4, 3, 8, 8)
    padded = EnduroWindows(eps[:1], context=4, max_context=8, size=8)
    assert padded[0]["past"].shape == (8, 3, 8, 8) and int(padded[0]["mask"].sum()) == 4


def test_split_dedupes_and_stratifies(tmp_path):
    root = str(tmp_path)
    paths = []
    for pol, n in (("alpha", 12), ("beta", 6), ("gamma", 2)):
        for i in range(n):
            paths.append(make_ep(root, f"{pol}-s{i}-{i:03d}", seed=i + 100 * ("alpha beta gamma".split().index(pol) + 1), policy=pol))
    ep = fmt.read_episode(paths[0])
    dup = os.path.join(root, "alpha", "alpha-s99-099.npz")
    fmt.write_episode(dup, ep["frames"], ep["actions"], ep["rewards"], ep["stages"], False, True, "alpha-s99-099",
                      "alpha", 99, ep["settings"])
    paths.append(dup)
    rep = split_report(paths, 0.1, 0)
    assert rep["n_duplicates_dropped"] == 1 and rep["duplicates_dropped"][0][0] == dup
    assert rep["n_train"] + rep["n_test"] == 20
    assert all(rep["test_per_policy"][p] >= 1 for p in ("alpha", "beta", "gamma"))
    assert rep["warnings"] and rep["ok"]
    tr, te = split_episodes(paths, 0.1, 0)
    assert dup not in tr + te
