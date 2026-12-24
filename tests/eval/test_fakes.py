"""Tests for src/eval/fakes.py. Data tests skip without data (set NWM_DATA_ROOT)."""
import os

import numpy as np
import pytest

from src.eval import fakes
from src.eval import state_labels as sl
from src.eval.world_model import WorldModel, maybe_begin

EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
T0 = 300
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), EP)), reason="data missing")


def test_registry_and_perm():
    assert len(fakes.FAKES) == 17
    assert sorted(fakes.WRONG_KEY_PERM) == list(range(9)) and all(fakes.WRONG_KEY_PERM[i] != i for i in range(9))
    for n in fakes.FAKES:
        m = fakes.make(n)
        assert isinstance(m, WorldModel) and m.context_len == 4
    with pytest.raises(KeyError):
        fakes.make("nope")


def test_glitch_schedule():
    for seed in range(6):
        g = fakes.make("glitch"); g.reset(seed)
        assert g.glitch_step == 100 + (seed * 37) % 700 and g.glitch_len == 40
        assert g.kind == fakes.GLITCH_KINDS[seed % 3]
    assert fakes.make("glitch_short").glitch_len == 5
    d = fakes.make("drift")
    assert d.drift_schedule(0) == 0 and d.drift_schedule(900) == 6.0 and d.drift_schedule(450) == 3.0


def test_copy_last_and_untrained_net_bit_identical_and_params():
    past = np.random.default_rng(0).integers(0, 255, (4, 64, 64, 3), dtype=np.uint8)
    assert np.array_equal(fakes.make("copy_last").step(past, 3), past[-1])
    outs = []
    for _ in range(2):
        m = fakes.make("untrained_net"); m.reset(5)
        p, o = past.copy(), []
        for a in (0, 2, 5, 8):
            o.append(m.step(p, a, 1)); p = np.concatenate([p[1:], o[-1][None]])
        outs.append(np.stack(o))
    assert outs[0].dtype == np.uint8 and outs[0].shape == (4, 64, 64, 3)
    assert np.array_equal(outs[0], outs[1])                                         # same model twice: bit-identical
    m2 = fakes.make("untrained_net"); m2.reset(6)
    assert not np.array_equal(m2.step(past, 0), outs[0][0])                         # other seed, other net
    assert 50_000 < m.n_params() < 300_000
    assert m.step(past[:1], 1).shape == (64, 64, 3)                                 # k < context_len works


def test_real_fake_needs_begin():
    with pytest.raises(RuntimeError):
        fakes.make("real_game").step(np.zeros((1, 64, 64, 3), np.uint8), 0)


@needs_data
def test_all_fakes_shape_dtype_determinism_and_known_answers():
    n = 100
    base = fakes.smoke("real_game", EP, T0, n)
    assert np.array_equal(base["frames"], base["stored"])                           # perfect model == stored frames
    for name in fakes.FAKES:
        a = fakes.smoke(name, EP, T0, 20, seed=3)
        b = fakes.smoke(name, EP, T0, 20, seed=3)
        assert a["frames"].dtype == np.uint8 and a["frames"].shape == (21, 64, 64, 3), name
        assert np.array_equal(a["frames"], b["frames"]), name
    wk = fakes.smoke("wrong_keys", EP, T0, n)
    assert not np.array_equal(wk["frames"][1:], base["frames"][1:])
    cl = fakes.smoke("copy_last", EP, T0, n)
    assert np.array_equal(cl["frames"][5], cl["frames"][0])
    for k in (1, 4, 15):
        lg = fakes.smoke(f"lag_{k}", EP, T0, n)
        # output at call i (real frame T0+i+1) is real frame T0+i+1-k ; frames[j] is the output of call j-1
        from src.data import format as fmt
        stored = fmt.read_episode(sl.resolve(EP))["frames"]
        assert np.array_equal(lg["frames"][1:], stored[T0 + 1 - k:T0 + 1 - k + n]), k
    for lvl in (1, 2, 3):
        assert not np.array_equal(fakes.smoke(f"noise_{lvl}", EP, T0, 3)["frames"][1:], base["frames"][1:4])
        assert not np.array_equal(fakes.smoke(f"blur_{lvl}", EP, T0, 3)["frames"][1:], base["frames"][1:4])


@needs_data
def test_glitch_and_drift_windows():
    seed = 2                                                                       # glitch_step = 100 + 74 = 174, kind scramble_hud
    g = fakes.make("glitch"); g.reset(seed)
    gs, gl = g.glitch_step, g.glitch_len
    n = gs + gl + 5
    base = fakes.smoke("real_game", EP, 100, n)["frames"][1:]
    out = fakes.smoke("glitch", EP, 100, n, seed=seed)["frames"][1:]
    diff = np.array([not np.array_equal(a, b) for a, b in zip(out, base)])
    assert not diff[:gs].any() and not diff[gs + gl:].any() and diff[gs:gs + gl].any()
    dr = fakes.smoke("drift", EP, 100, 30)["frames"][1:]
    bs = fakes.smoke("real_game", EP, 100, 30)["frames"][1:]
    assert np.abs(dr.astype(int) - bs).max() < 40                                  # tiny shift early on
    dr2 = fakes.make("drift"); dr2.reset(0)
    big = dr2.post(bs[0], 900)
    assert np.array_equal(big[:, 6:], bs[0][:, :-6])                               # 6 px integer shift at i=900


@needs_data
def test_splice_same_stage_and_keys_ignored():
    from src.data import format as fmt
    ep = fmt.read_episode(sl.resolve(EP))
    s = fakes.make("splice"); s.reset(1)
    maybe_begin(s, EP, T0)
    assert s.other != EP and s.stage == int(ep["stages"][T0])
    o = fmt.read_episode(sl.resolve(s.other))
    assert int(o["stages"][s.start]) == s.stage
    a = [s.step(ep["frames"][:1], 0) for _ in range(5)]
    s2 = fakes.make("splice"); s2.reset(1); maybe_begin(s2, EP, T0)
    b = [s2.step(ep["frames"][:1], 7) for _ in range(5)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert np.array_equal(a[0], o["frames"][s.start + 1])
