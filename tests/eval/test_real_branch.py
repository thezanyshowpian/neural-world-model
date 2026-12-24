"""RealBranch tests. Data tests skip without data (set NWM_DATA_ROOT)."""
import os

import numpy as np
import pytest

from src.eval import state_labels as sl

EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9000-000.npz"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(sl.data_root(), EP)), reason="data missing")


@needs_data
def test_restore_replays_stored_frames_100pct_and_branches_diverge():
    from src.data import format as fmt
    from src.eval.real_branch import RealBranch
    ep = fmt.read_episode(sl.resolve(EP))
    t0, n = 300, 200
    keys = ep["actions"][t0:t0 + n]
    with RealBranch(EP, t0) as rb:
        r1 = rb.run(keys)
        assert r1["frames"].shape == (n + 1, 64, 64, 3) and r1["frames"].dtype == np.uint8
        assert np.array_equal(r1["frames"], ep["frames"][t0:t0 + n + 1])          # 100 % of the stored frames
        assert np.array_equal(r1["speed"], ep["ram_speed"][t0:t0 + n + 1])
        assert np.array_equal(r1["stage"], ep["stages"][t0:t0 + n + 1])
        other = np.random.default_rng(0).integers(0, 9, n)
        r2 = rb.run(other)                                                         # a different branch from the same start
        assert not np.array_equal(r2["frames"][1:], r1["frames"][1:])
        assert np.array_equal(r2["frames"][0], r1["frames"][0])
        r3 = rb.run(keys)                                                          # and back: restore is exact
        assert np.array_equal(r3["frames"], r1["frames"]) and np.array_equal(r3["ram"], r1["ram"])


@needs_data
def test_labels_native_and_streaming():
    from src.eval.real_branch import RealBranch
    with RealBranch(EP, 50) as rb:
        r = rb.run([2, 2, 0], labels=True, native=True)
        assert r["car_grid"].shape == (4, 12) and r["car_grid"].dtype == bool
        assert r["native_obs"].shape == (4, 210, 160, 3) and r["player_x"].shape == (4,)
        f0, _, _ = rb.restore()
        assert np.array_equal(f0, r["frames"][0])
        assert np.array_equal(rb.step(2)[0], r["frames"][1])


@needs_data
def test_bad_t0():
    from src.eval.real_branch import RealBranch
    with pytest.raises(ValueError):
        RealBranch(EP, 10 ** 7)
