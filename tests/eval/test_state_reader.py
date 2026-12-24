import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.eval import reader_data as rd
from src.eval import state_reader as sr

MAIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def make_pack(tmp, n_ep=6, per=24, seed=0):
    """Synthetic pack: speed and x are encoded in the picture so a net can learn them."""
    rs = np.random.RandomState(seed)
    N = n_ep * per
    ep = np.repeat(np.arange(n_ep, dtype=np.int32), per)
    speed = rs.randint(0, 60, N).astype(np.uint8)
    px = rs.uniform(60, 100, N).astype(np.float32)
    stage = rs.randint(0, 5, N).astype(np.uint8)
    grid = rs.rand(N, 12) < 0.3
    fr = np.zeros((N, 64, 64, 3), np.uint8)
    for i in range(N):
        fr[i, :, :, 0] = int(speed[i] * 4)
        c = int((px[i] - 60) / 40 * 56)
        fr[i, 20:40, c:c + 8, 1] = 255
        fr[i, :, :, 2] = stage[i] * 50
    os.makedirs(tmp, exist_ok=True)
    np.save(os.path.join(tmp, "train_frames.npy"), fr)
    np.save(os.path.join(tmp, "train_prev.npy"), np.roll(fr, 1, 0))
    np.savez(os.path.join(tmp, "train_meta.npz"), ep=ep, t=np.arange(N, dtype=np.int32), stage=stage, speed=speed, player_x=px, grid=grid)
    json.dump(dict(role="train", n=N, n_episodes=n_ep, manifest_version="test", manifest_sha1="0"), open(os.path.join(tmp, "train_info.json"), "w"))
    return rd.Pack("train", tmp)


def test_bootstrap_by_episode(tmp_path):
    pk = make_pack(str(tmp_path))
    eps = rd.bootstrap_episodes(pk.n_episodes, 3)
    assert len(eps) == pk.n_episodes and all(0 <= e < pk.n_episodes for e in eps)
    assert rd.bootstrap_episodes(pk.n_episodes, 3) == eps
    sub = [1, 1, 4]
    rng = np.random.RandomState(0)
    rows = rd.sample_rows(rng, pk.ranges, sub, 200)
    assert set(np.unique(pk.meta["ep"][rows])) <= {1, 4}
    assert len(pk.subset_rows(sub)) == 3 * 24            # duplicates kept (multiset)


def test_augment_dtype_range_pair():
    g = torch.linspace(0.2, 0.8, 64)
    x = (g[None, None, :, None] * g[None, None, None, :]).repeat(4, 3, 1, 1) + 0.1
    p = x.clone()
    a, b = rd.augment(x, p)
    assert a.dtype == x.dtype and a.shape == x.shape and b.shape == x.shape
    assert 0 <= float(a.min()) and float(a.max()) <= 1
    assert float((a - b).abs().mean()) < 0.03            # identical input pair stays near-identical (same params, independent noise)
    assert float((a - x).abs().mean()) < 0.1             # mild
    a1, none = rd.augment(x)
    assert none is None and a1.shape == x.shape


def test_net_shapes_and_params():
    for ch in (3, 6):
        net = sr.make_net(ch)
        o = net(torch.rand(2, ch, 64, 64))
        assert o["feat"].shape == (2, 128) and o["grid"].shape == (2, 12) and o["stage"].shape == (2, 5)
        assert o["speed"].shape == (2,) and o["x"].shape == (2,)
    assert 0.2e6 < sum(p.numel() for p in sr.make_net(3).parameters()) < 1.2e6


@pytest.mark.parametrize("two", [False, True])
def test_train_smoke_and_ensemble(tmp_path, two):
    pk = make_pack(str(tmp_path / "pk"))
    eps = rd.bootstrap_episodes(pk.n_episodes, 0)
    ck = tmp_path / "ck"
    ck.mkdir()
    res = sr.train_reader(pk, eps, 0, two, steps=20, batch=32, device="cpu", out_path=str(ck / "reader_0.pt"), log=None, log_every=5)
    h = [x["loss"] for x in res["log"]]
    assert h[-1] < h[0]
    sr.train_reader(pk, eps, 1, two, steps=2, batch=32, device="cpu", out_path=str(ck / "reader_1.pt"), log=None, log_every=1)
    ens = sr.ReaderEnsemble(str(ck), "cpu")
    assert ens.two_frame is two
    f = np.asarray(pk.frames[:10])
    out = ens.raw_predict(f, np.asarray(pk.prev[:10]) if two else None, batch=4)
    assert out["speed"].shape == (2, 10) and out["speed"].dtype == np.float32
    assert out["x"].shape == (2, 10)
    assert out["stage_logits"].shape == (2, 10, 5) and out["grid_logits"].shape == (2, 10, 12) and out["feat"].shape == (2, 10, 128)
    assert all(v.dtype == np.float32 for v in out.values())
    if two:
        with pytest.raises(ValueError):
            ens.raw_predict(f)


@pytest.mark.skipif(not (os.path.isdir(os.path.join(MAIN, "data")) and os.path.exists(os.path.join(MAIN, "runs/m3/reader/m1_final.snapshot.json"))),
                    reason="needs data/ and runs/m3")
def test_pack_round_trip(tmp_path, monkeypatch):
    import glob
    from src.data import format as fmt
    monkeypatch.setenv("NWM_DATA_ROOT", os.path.join(MAIN, "data"))
    monkeypatch.setenv("NWM_RUNS_ROOT", os.path.join(MAIN, "runs"))
    files = sorted(glob.glob(os.path.join(MAIN, "runs/m3/reader/labels/train/*.npz")))
    if not files:
        pytest.skip("no labels yet")
    name = os.path.basename(files[0])
    ep = next(e for e in rd.role_episodes("train") if e["name"] == name)
    info = rd.pack("train", labels_dir=os.path.dirname(files[0]), out_dir=str(tmp_path), episodes=[ep], log=None)
    pk = rd.Pack("train", str(tmp_path))
    lab = np.load(files[0], allow_pickle=False)
    raw = fmt.read_episode(os.path.join(MAIN, "data", ep["path"]))
    t = lab["t"]
    assert len(pk) == len(t) == info["n"]
    assert np.array_equal(pk.frames[:], raw["frames"][t])
    assert np.array_equal(pk.prev[:], raw["frames"][np.maximum(t - 1, 0)])
    assert np.array_equal(pk.meta["speed"], lab["speed"]) and np.array_equal(pk.meta["grid"], lab["car_grid"])
