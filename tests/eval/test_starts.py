import json

import numpy as np
import pytest

from src.eval import starts as st

CTX, HOR, BLOCK = 2, 10, 20


def stages_arr(T=100):
    return (np.arange(T + 1) // BLOCK % 5).astype(int)


def manifest(tmp_path, n=8, extra=None, version="t"):
    eps = [dict(track="v4" if i % 2 else "hybrid", path=f"ep{i}.npz", content_hash=st.sha1_str(f"ep{i}"), split="test") for i in range(n)]
    eps.append(dict(track="v4", path="tr.npz", content_hash="f" * 40, split="train"))
    for e in (extra or []):
        eps.append(e)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(dict(version=version, episodes=eps)))
    return str(p)


def sel(p, **kw):
    return st.select_starts(p, n_per_stage=kw.pop("n_per_stage", 6), ctx=CTX, horizon=HOR, stages_fn=lambda path: stages_arr(), **kw)


def test_six_per_stage_distinct_valid(tmp_path):
    d = sel(manifest(tmp_path))
    s = d["starts"]
    assert len(s) == 30 and d["manifest_version"] == "t" and len(d["manifest_sha1"]) == 40
    for g in range(5):
        sg = [x for x in s if x["stage"] == g]
        assert len(sg) == 6 and len({x["content_hash"] for x in sg}) == 6
        for x in sg:
            assert stages_arr()[x["t0"]] == g and x["t0"] >= CTX and x["t0"] + HOR <= x["T"]
    assert all(x["path"] != "tr.npz" for x in s)
    assert st.spread(d)["per_stage"]["fog"] == 6


def test_deterministic_and_stable_under_extra_episode(tmp_path):
    a = sel(manifest(tmp_path))
    assert a == sel(manifest(tmp_path))
    extra = [dict(track="v4", path="new.npz", content_hash="ab" * 20, split="test")]
    b = sel(manifest(tmp_path, extra=extra, version="t2"))
    for g in range(5):
        ia = {x["id"] for x in a["starts"] if x["stage"] == g}
        ib = {x["id"] for x in b["starts"] if x["stage"] == g}
        assert len(ib - ia) <= 1 and len(ia - ib) <= 1
    ta = {x["id"]: x["t0"] for x in a["starts"]}
    assert all(ta[x["id"]] == x["t0"] for x in b["starts"] if x["id"] in ta)       # same episode+stage -> same t0


def test_fails_loudly_when_a_stage_lacks_episodes(tmp_path):
    with pytest.raises(ValueError, match="candidate episodes"):
        sel(manifest(tmp_path, n=5))


def test_horizon_window_excludes_late_t(tmp_path):
    # stage 4 occupies t in 80..100 only; with horizon 30 and T=100 nothing fits -> loud failure
    with pytest.raises(ValueError):
        st.select_starts(manifest(tmp_path), 6, CTX, 30, stages_fn=lambda p: stages_arr())


def test_reads_stages_from_npz_without_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("NWM_DATA_ROOT", str(tmp_path))
    for i in range(8):
        np.savez_compressed(tmp_path / f"ep{i}.npz", stages=stages_arr(), frames=np.zeros((101, 2, 2, 3), np.uint8))
    d = st.select_starts(manifest(tmp_path), 6, CTX, HOR)
    assert len(d["starts"]) == 30
