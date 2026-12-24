import json
import os

import numpy as np
import pytest

from src.eval import harness as H
from src.eval import harness_report as R
from src.eval import truth as T
from tests.eval.synth_frames import make_frame

N_T = 200


def fake_truth():
    f = make_frame()
    return dict(frames=np.stack([f] * (N_T + 1)), actions=(np.arange(N_T) % 9).astype(np.int64), speed=np.full(N_T + 1, 20, np.uint8),
                player_x=np.full(N_T + 1, 30.0, np.float32), stage=np.zeros(N_T + 1, np.uint8), car_grid=np.zeros((N_T + 1, 12), bool))


class CopyLast:
    def __init__(self, ctx=4):
        self.context_len, self.seen, self.begun, self.seed = ctx, [], None, None

    def begin(self, path, t0):
        self.begun = (path, t0)

    def reset(self, seed):
        self.seed = seed

    def step(self, past, action, n_denoise_steps=1):
        self.seen.append((past.shape[0], action, n_denoise_steps))
        return past[-1].copy()


class FakeEnsemble:
    two_frame = False

    def raw_predict(self, frames, prev=None):
        return dict(n=len(frames))


class FakeCalib:
    def apply(self, raw):
        n = raw["n"]
        return dict(speed_mean=np.full(n, 20.0), speed_lo=np.full(n, 15.0), speed_hi=np.full(n, 25.0), x_mean=np.full(n, 30.0),
                    x_lo=np.full(n, 25.0), x_hi=np.full(n, 35.0), stage_pred=np.zeros(n, int), grid_state=np.zeros((n, 12), np.int8),
                    unfam=np.zeros(n), unfam_flag=np.zeros(n, bool))


def fake_lp(gen, true, batch=256):
    return (np.abs(gen.astype(float) - true.astype(float)).mean((1, 2, 3)) / 255).astype(np.float32)


@pytest.fixture(autouse=True)
def patch_truth(monkeypatch):
    tr = fake_truth()
    monkeypatch.setattr(T, "load_truth", lambda p, cache=True: tr)
    return tr


def starts(k=2):
    return [dict(id=f"s0_{i}", stage=0, path=f"e{i}.npz", t0=20 + 10 * i, content_hash=f"h{i}", T=N_T, track="v4") for i in range(k)]


def test_time_to_break_edges():
    f = [False, True, True, False, True, True, True, False]
    assert H.time_to_break(f, 1) == 1
    assert H.time_to_break(f, 2) == 1
    assert H.time_to_break(f, 3) == 4
    assert H.time_to_break(f, 4) == -1                       # no run of 4: censored
    assert H.time_to_break([True, True], 5) == -1           # series shorter than N
    assert H.time_to_break([True] * 10, 10) == 0
    assert H.time_to_break([False] * 10, 1) == -1
    assert H.time_to_break([], 1) == -1
    assert H.time_to_break([False, False, True], 1) == 2
    with pytest.raises(ValueError):
        H.time_to_break([True], 0)


def test_rollout_buffer_length_shape_begin(patch_truth):
    m = CopyLast(ctx=4)
    st = starts(1)[0]
    ro = H.rollout(m, st, n_steps=10, seed=7)
    assert ro["gen"].shape == (10, 64, 64, 3) and ro["gen"].dtype == np.uint8 and ro["first_true_index"] == st["t0"] + 1
    assert m.begun == (st["path"], st["t0"]) and m.seed == 7
    assert [s[0] for s in m.seen] == [4] * 10 and [s[1] for s in m.seen] == list(patch_truth["actions"][20:30])
    assert np.array_equal(ro["keys"], patch_truth["actions"][20:30])
    # early start: fewer real frames than context_len
    m2 = CopyLast(ctx=8)
    H.rollout(m2, dict(id="x", path="p", t0=2), n_steps=3)
    assert [s[0] for s in m2.seen] == [3, 4, 5]
    # custom keys and n_denoise pass through
    m3 = CopyLast()
    H.rollout(m3, st, n_steps=3, keys=[8, 7, 6], n_denoise=5)
    assert m3.seen == [(4, 8, 5), (4, 7, 5), (4, 6, 5)]
    with pytest.raises(ValueError):
        H.rollout(CopyLast(), dict(id="x", path="p", t0=N_T - 2), n_steps=10)    # not enough keys


def test_rollout_validates_frames_and_no_model_without_begin(patch_truth):
    class Bad:
        context_len = 2
        def reset(self, s): pass
        def step(self, p, a, n=1): return np.zeros((64, 64, 3), np.float32)
    with pytest.raises(ValueError, match="uint8"):
        H.rollout(Bad(), starts(1)[0], n_steps=2)

    class NoBegin(Bad):
        def step(self, p, a, n=1): return p[-1]
    H.rollout(NoBegin(), starts(1)[0], n_steps=2)          # maybe_begin is a no-op


def test_rollout_never_sees_future_real_frames(patch_truth):
    seen_max = []

    class Spy(CopyLast):
        def step(self, past, action, n):
            seen_max.append(past.shape)
            return np.full((64, 64, 3), 7, np.uint8)
    m = Spy(ctx=3)
    ro = H.rollout(m, starts(1)[0], n_steps=6)
    assert (ro["gen"] == 7).all()


def run_eval(tmp_path, name="m", n_steps=60, seed_base=0):
    return H.evaluate(CopyLast(), name, starts(2), str(tmp_path), seed_base=seed_base, ensemble=FakeEnsemble(), calib=FakeCalib(),
                      n_steps=n_steps, lp=fake_lp, keep_frames=15, verbose=False)


def test_end_to_end_and_determinism_and_report(tmp_path):
    info = run_eval(tmp_path, "a")
    run_eval(tmp_path, "b")
    fa = sorted(os.listdir(tmp_path / "a" / "records"))
    assert fa == ["s0_0.npz", "s0_1.npz"] and info["n_frames"] == 120
    za, zb = np.load(tmp_path / "a" / "records" / "s0_0.npz"), np.load(tmp_path / "b" / "records" / "s0_0.npz")
    assert set(za.files) == set(zb.files)
    for k in za.files:
        if za[k].dtype.kind in "fiub":
            assert np.array_equal(za[k], zb[k], equal_nan=True), k
    for k in ("verdict", "level", "wrong_reader", "wrong_pixel", "psnr", "lpips", "step", "seed", "keys", "kept_idx", "kept_gen",
              "px_sprite_applicable", "rd_grid_state", "px_edge_dx_per_row", "hud_value", "true_speed"):
        assert k in za.files, k
    assert za["seed"] == 0 and np.load(tmp_path / "a" / "records" / "s0_1.npz")["seed"] == 1
    assert list(za["kept_idx"]) == sorted(set(list(range(30)) + list(range(30, 60)) + [0, 15, 30, 45]))
    assert za["kept_gen"].shape[0] == len(za["kept_idx"])
    assert (za["verdict"] == 0).all()                       # copy of a still truth frame agrees with everything
    S = R.summarize(str(tmp_path), "a")
    assert S["n_starts"] == 2 and S["time_to_break"]["1"]["survive_share"] == 1.0 and S["unknown_share"] == 0.0
    assert os.path.exists(tmp_path / "a" / "report.md") and json.load(open(tmp_path / "a" / "report.json"))["model"] == "a"
    assert len(S["survival"]["t"]) == len(S["survival"]["curves"]["30"])
    C = R.compare([str(tmp_path / "a"), (str(tmp_path), "b")])
    assert C["models"] == ["a", "b"] and "| a |" in C["markdown"]
    # M3-5a: headline N = 15, sensitivity table over 1/8/15/30
    assert H.HEADLINE_N == R.HEADLINE == 15 and S["headline_N"] == 15 and S["headline"]["N"] == 15
    assert S["Ns"] == [1, 8, 15, 30] and C["headline_N"] == 15
    md = open(tmp_path / "a" / "report.md").read()
    assert "headline, N = 15" in md and "## Sensitivity to N" in md and "15 (headline)" in md
    assert "N=15 median" in C["markdown"] and "Sensitivity to N" in C["markdown"]
    S8 = R.summarize(str(tmp_path), "a", Ns=(1, 8), headline=8, write=False)       # the code keeps N a parameter
    assert S8["headline_N"] == 8 and S8["Ns"] == [1, 8]
    assert H.time_to_break([True] * 15 + [False]) == 0 and H.time_to_break([True] * 14 + [False] * 5) == -1   # default N = 15


def test_seed_changes_records_seed_only(tmp_path):
    run_eval(tmp_path, "a", seed_base=0)
    run_eval(tmp_path, "c", seed_base=5)
    assert int(np.load(tmp_path / "c" / "records" / "s0_0.npz")["seed"]) == 5


def test_broken_model_detected_by_report(tmp_path, patch_truth):
    class Glitch(CopyLast):
        def reset(self, seed):
            self.seen = []

        def step(self, past, action, n):
            f = past[-1].copy()
            if len(self.seen) >= 30:
                f[:] = 200
            self.seen.append(1)
            return f
    H.evaluate(Glitch(), "g", starts(2), str(tmp_path), ensemble=FakeEnsemble(), calib=FakeCalib(), n_steps=60, lp=fake_lp, verbose=False)
    S = R.summarize(str(tmp_path), "g")
    assert all(s["ttb"]["8"] == 30 for s in S["starts"])
    assert S["time_to_break"]["8"]["survive_share"] == 0.0 and S["time_to_break"]["8"]["median_censored"] == 30


def test_truth_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv("NWM_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("NWM_RUNS_ROOT", str(tmp_path / "runs"))
    os.makedirs(tmp_path / "data" / "x")
    (tmp_path / "data" / "x" / "e.npz").write_bytes(b"abc")
    calls = []

    def fake_compute(p):
        calls.append(p)
        d = fake_truth()
        d.update(ram_speed=d["speed"], src_sha1=np.str_(T._file_sha1(str(tmp_path / "data" / "x" / "e.npz"))),
                 cache_version=np.int32(T.CACHE_VERSION))
        return d
    monkeypatch.setattr(T, "compute_truth", fake_compute)
    a = T.load_truth("x/e.npz")
    b = T.load_truth("x/e.npz")
    assert len(calls) == 1 and np.array_equal(a["frames"], b["frames"]) and b["car_grid"].shape == (N_T + 1, 12)
    (tmp_path / "data" / "x" / "e.npz").write_bytes(b"changed")           # source changed: cache invalid
    T.load_truth("x/e.npz")
    assert len(calls) == 2
