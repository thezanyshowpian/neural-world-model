"""Staged data checks (cheap level) on a few tiny fake episodes."""
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
from src.data import format as fmt
from src.data import record as rec
from src.data.policies.rl.yuvraj import checks
from test_hybrid_policy import FakeEnv


class Cycle:
    name = "cycle"

    def reset(self, seed=0):
        self.k = seed

    def act(self, obs, info):
        self.k += 1
        return self.k % 9


def make_folder(tmp_path, n=6, steps=60, seeds=None):
    for i in range(n):
        seed = seeds[i] if seeds else i
        p = Cycle()
        rec.record_episode(p, seed, str(tmp_path), track="t", env=FakeEnv(steps), index=i)
    return str(tmp_path)


def test_episode_stats_fields(tmp_path):
    make_folder(tmp_path, 1, 60)
    import glob
    s = checks.episode_stats(glob.glob(str(tmp_path / "*" / "*.npz"))[0])
    assert s["steps"] == 60 and sum(s["actions"]) == 60 and len(s["x_hist"]) == 16
    json.dumps(s)


def test_cheap_reports_every_check_and_caches(tmp_path):
    data, out = tmp_path / "d", tmp_path / "o"
    out.mkdir()
    make_folder(data, 6, 60)
    r = checks.cheap(str(data), str(out))
    assert r["episodes"] == 6 and r["checks"]["1 integrity"] and r["checks"]["5 no duplicates"]
    assert {"6 train/test split", "diversity: routes differ"} <= set(r["checks"])
    assert (out / "episode_stats.json").exists()
    assert checks.cheap(str(data), str(out))["episodes"] == 6      # second call reads the cache
    assert "h of play" in checks.summary(r)


def test_duplicates_and_broken_files_are_found(tmp_path):
    data, out = tmp_path / "d", tmp_path / "o"
    out.mkdir()
    make_folder(data, 3, 60, seeds=[5, 5, 6])                      # same seed twice = identical episode
    (data / "cycle" / "bad.npz").write_bytes(b"not an episode")
    r = checks.cheap(str(data), str(out))
    assert not r["checks"]["5 no duplicates"] and not r["checks"]["1 integrity"] and r["broken"]


def test_folder_without_valid_episodes_is_an_error(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "bad.npz").write_bytes(b"nope")
    with pytest.raises(RuntimeError):
        checks.cheap(str(tmp_path), str(tmp_path / "out"))
