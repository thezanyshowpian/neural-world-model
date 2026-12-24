import numpy as np
import pytest

from src.eval import key_detective as kd


def toy_pairs(n, seed=0):
    """Blob at a random place; the next frame shifts it by the key's lateral (x) and longitudinal (y) factor."""
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, 9, n)
    ab = np.zeros((n, 64, 64, 6), np.uint8)
    for i, k in enumerate(keys):
        x, y = rng.integers(16, 40, 2)
        dx, dy = (kd.LAT_OF[k] - 1) * 6, (kd.LON_OF[k] - 1) * 6
        ab[i, y:y + 6, x:x + 6, :3] = 255
        ab[i, y + dy:y + dy + 6, x + dx:x + dx + 6, 3:] = 255
    return dict(ab=ab, keys=keys.astype(np.int64), stage=np.zeros(n, np.int64), speed=np.full(n, 10, np.uint8), ep=np.zeros(n, np.int32))


def test_group_tables_match_action_grid():
    assert sorted(zip(kd.LAT_OF, kd.LON_OF)) == sorted((a, b) for a in range(3) for b in range(3))   # the 9 actions are the 3x3 grid


def test_trains_on_toy_mapping(tmp_path):
    tr, va = toy_pairs(1500, 0), toy_pairs(300, 1)
    det = kd.train("unused", str(tmp_path), seed=0, minutes=5, max_steps=160, batch=64, width=8, eval_every=80, device="cpu",
                   train_data=tr, val_data=va, verbose=False)
    te = toy_pairs(300, 2)
    probs = det.predict(te["ab"][..., :3], te["ab"][..., 3:])
    assert probs.shape == (300, 9) and np.allclose(probs.sum(1), 1, atol=1e-4)
    assert kd.accuracy_report(probs, te["keys"])["acc9"] > 0.5            # chance 0.11
    det2 = kd.KeyDetective.load(str(tmp_path), "cpu")                      # round trip
    assert np.allclose(det2.predict(te["ab"][:20, ..., :3], te["ab"][:20, ..., 3:]), probs[:20], atol=1e-5)
    assert det2.meta["steps"] == 160


def test_accuracy_report_shapes():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 9, 400)
    probs = np.eye(9)[keys]
    probs[:100] = np.eye(9)[(keys[:100] + 1) % 9]
    rep = kd.accuracy_report(probs, keys, rng.integers(0, 5, 400), rng.integers(0, 80, 400), rng.random(400) < 0.2)
    assert np.array(rep["confusion9"]).shape == (9, 9) and np.array(rep["confusion9"]).sum() == 400
    assert np.array(rep["confusion_lateral"]).shape == (3, 3) and np.array(rep["confusion_longitudinal"]).shape == (3, 3)
    assert 0.7 < rep["acc9"] < 0.8 and rep["lateral"] >= rep["acc9"] and rep["longitudinal"] >= rep["acc9"]
    assert set(rep["per_stage"]) <= set(kd.STAGE_NAMES) and "per_speed_bucket" in rep and set(rep["per_locked"]) == {"locked", "free"}


class Oracle:
    """Reads the key from pixel [0,0,0] of the LATER frame of the pair."""
    def predict(self, a, b):
        return np.eye(9)[b[:, 0, 0, 0].astype(int)]


def test_rollout_pair_alignment_and_windows():
    n = 900
    keys = (np.arange(n) * 5) % 9
    gen = np.zeros((n, 64, 64, 3), np.uint8)
    gen[:, 0, 0, 0] = keys                       # gen[i] was produced by keys[i]; the pair (gen[i-1], gen[i]) is labelled keys[i]
    r = kd.evaluate_rollout(Oracle(), gen, keys)
    assert set(r) == set(kd.WINDOWS) and all(v["acc9"] == 1.0 for v in r.values())
    assert r["0-1s"]["n"] == 14 and r["14-15s"]["n"] == 15 and r["overall"]["n"] == 899      # first frame has no pair without a start
    r2 = kd.evaluate_rollout(Oracle(), gen, keys, start_frame=np.zeros((64, 64, 3), np.uint8))
    assert r2["0-1s"]["n"] == 15 and r2["overall"]["n"] == 900
    shifted = kd.evaluate_rollout(Oracle(), gen, np.roll(keys, 1))
    assert shifted["overall"]["acc9"] < 0.5
    assert kd.evaluate_rollout(Oracle(), gen, keys, window=(100, 110))["100-110"]["n"] == 10


def toy_triples(n, seed=0):
    """3-frame toy: frame t-1 is the blob, t = blob moved by the PREVIOUS key (distractor), t+1 = t moved by the key at t."""
    d = toy_pairs(n, seed)
    ab = d["ab"]
    out = np.concatenate([ab[..., :3], ab[..., :3], ab[..., 3:]], axis=-1)   # (t-1 = t, t, t+1)
    d["ab"] = out
    return d


def test_three_frame_variant_trains_loads_and_predicts(tmp_path):
    tr, va = toy_triples(1500, 0), toy_triples(300, 1)
    det = kd.train("unused", str(tmp_path), seed=0, minutes=5, max_steps=160, batch=64, width=8, eval_every=80, device="cpu",
                   train_data=tr, val_data=va, verbose=False, n_frames=3)
    te = toy_triples(300, 2)
    ab = te["ab"]
    probs = det.predict(ab[..., 3:6], ab[..., 6:], frames_tm1=ab[..., :3])
    assert probs.shape == (300, 9) and kd.accuracy_report(probs, te["keys"])["acc9"] > 0.5
    det2 = kd.KeyDetective.load(str(tmp_path), "cpu")
    assert det2.n_frames == 3 and np.allclose(det2.predict(ab[:10, ..., 3:6], ab[:10, ..., 6:], frames_tm1=ab[:10, ..., :3]), probs[:10], atol=1e-5)
    with pytest.raises(ValueError):
        det2.predict(ab[:2, ..., 3:6], ab[:2, ..., 6:])                 # needs frames_tm1


class Oracle3:
    """3-frame oracle: reads the key from pixel [0,0,0] of the LAST frame of the triple (the frame t+1)."""
    n_frames = 3

    def predict(self, a, b, frames_tm1=None):
        assert frames_tm1 is not None and frames_tm1.shape == a.shape
        return np.eye(9)[b[:, 0, 0, 0].astype(int)]


def test_rollout_triple_alignment():
    n = 900
    keys = (np.arange(n) * 5) % 9
    gen = np.zeros((n, 64, 64, 3), np.uint8)
    gen[:, 0, 0, 0] = keys
    gen[:, 0, 1, 0] = np.arange(n) % 251                                  # frame id, to check which frames form a triple

    class Ids:
        n_frames = 3
        seen = []

        def predict(self, a, b, frames_tm1=None):
            Ids.seen = (frames_tm1[:, 0, 1, 0].astype(int), a[:, 0, 1, 0].astype(int), b[:, 0, 1, 0].astype(int))
            return np.eye(9)[b[:, 0, 0, 0].astype(int)]
    r = kd.evaluate_rollout(Ids(), gen, keys)
    m, c, nx = Ids.seen
    assert np.all((c - m) % 251 == 1) and np.all((nx - c) % 251 == 1) and m[0] == 0       # triple (gen[i-1], gen[i], gen[i+1]), first is (gen0, gen1, gen2)
    assert r["overall"]["acc9"] == 1.0 and r["overall"]["n"] == 898 and r["0-1s"]["n"] == 13     # steps 2.. (keys[i+1] for i >= 1)
    r2 = kd.evaluate_rollout(Oracle3(), gen, keys, start_frame=np.zeros((64, 64, 3), np.uint8))
    assert r2["overall"]["n"] == 899 and r2["overall"]["acc9"] == 1.0     # first triple (start, gen0, gen1) -> keys[1]
    assert kd.evaluate_rollout(Oracle3(), gen, np.roll(keys, 1))["overall"]["acc9"] < 0.5


def test_old_config_without_n_frames_loads_as_two_frames(tmp_path):
    import json
    tr, va = toy_pairs(300, 0), toy_pairs(100, 1)
    kd.train("unused", str(tmp_path), minutes=5, max_steps=10, batch=32, width=8, eval_every=10, device="cpu", train_data=tr, val_data=va, verbose=False)
    cfg = json.load(open(tmp_path / "config.json"))
    cfg.pop("n_frames")
    json.dump(cfg, open(tmp_path / "config.json", "w"))
    assert kd.KeyDetective.load(str(tmp_path), "cpu").n_frames == 2


@pytest.mark.skipif(not __import__("os").path.exists("runs/m3/detective/model.pt") and not __import__("os").environ.get("NWM_RUNS_ROOT"),
                    reason="no trained detective")
def test_trained_detective_ceiling_if_available():
    import os
    d = os.path.join(os.environ.get("NWM_RUNS_ROOT", "runs"), "m3", "detective")
    man = os.path.join(os.environ.get("NWM_RUNS_ROOT", "runs"), "m3", "reader", "m1_final.live.json")
    if not (os.path.exists(os.path.join(d, "model.pt")) and os.path.exists(man) and os.environ.get("NWM_DATA_ROOT")):
        pytest.skip("no detective or data")
    rep = kd.ceiling_report(kd.KeyDetective.load(d), man, every=60, max_episodes=4)
    assert rep["n"] > 100 and rep["acc9"] > 0.3
