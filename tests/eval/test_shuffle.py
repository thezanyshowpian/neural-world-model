import json
import os

import numpy as np
import pytest

from src.eval import shuffle_test as sh


def test_shuffle_keys_deterministic_permutation():
    K = np.random.default_rng(0).integers(0, 9, 900)
    a, b = sh.shuffle_keys(K, "s0:0"), sh.shuffle_keys(K, "s0:0")
    assert np.array_equal(a, b) and np.array_equal(np.sort(a), np.sort(K)) and not np.array_equal(a, K)
    assert not np.array_equal(a, sh.shuffle_keys(K, "s1:0")) and not np.array_equal(a, sh.shuffle_keys(K, "s0:1"))
    assert np.array_equal(sh.shuffle_keys(np.zeros(5, int), "x"), np.zeros(5, int))     # all-equal keys cannot differ; no hang


def test_obeys_index_and_aggregate():
    assert sh.obeys_index(1.0, 1.0) == 0.5 and sh.obeys_index(1.0, 0.0) == 1.0 and np.isnan(sh.obeys_index(0.0, 0.0))
    n = sh.N_STEPS

    def rec(kk, ss, sk, ks):
        r = {}
        for name, v in (("KK", kk), ("SS", ss), ("SK", sk), ("KS", ks)):
            for m in sh.METRICS:
                r[f"{name}_{m}"] = np.full(n, v, np.float32)
            r[f"ttb8_{name}"] = np.int32(-1)
        for k in ("div_model_lpips", "div_model_psnr", "div_real_lpips", "div_real_psnr"):
            r[k] = np.full(n, 0.1, np.float32)
        return r
    agg = sh.aggregate([rec(0.1, 0.1, 0.3, 0.3), rec(0.1, 0.1, 0.3, 0.3)])
    assert agg["n_starts"] == 2 and abs(agg["obeys"]["overall"]["lpips"] - 0.75) < 1e-6
    h = sh.headline_obeys(agg)
    assert set(h) == set(agg["obeys"]) and h["overall"]["headline_speed_err"] == agg["obeys"]["overall"]["speed_err"]
    assert h["overall"]["secondary_wrong"] == agg["obeys"]["overall"]["wrong"]
    assert len(agg["per_second"]["SK"]["wrong"]) == 60 and agg["ttb8"]["KK"]["censored"] == 2


DATA = os.environ.get("NWM_DATA_ROOT")
RUNS = os.environ.get("NWM_RUNS_ROOT")
needs = pytest.mark.skipif(not (DATA and RUNS and os.path.exists(os.path.join(RUNS or "", "m3", "reader", "ckpt"))),
                           reason="needs NWM_DATA_ROOT/NWM_RUNS_ROOT with the reader checkpoint")


@needs
def test_fakes_on_real_starts(tmp_path):
    from src.eval import fakes
    starts = json.load(open("project/specs/m3_starts.json"))["starts"][:2]
    agg = {}
    for name in ("real_game", "copy_last", "wrong_keys"):
        m = fakes.make(name)
        agg[name] = sh.run_shuffle(m, str(tmp_path), starts, name, n_steps=150, verbose=False)
        m.close()
    rg, cl, wk = (agg[k]["obeys"]["overall"]["lpips"] for k in ("real_game", "copy_last", "wrong_keys"))
    assert agg["real_game"]["combos"]["KK"]["overall"]["lpips"] < 1e-6 and agg["real_game"]["combos"]["SS"]["overall"]["lpips"] < 1e-6
    assert rg > 0.99                                   # the perfect model follows the shuffled keys exactly
    assert 0.3 < cl < 0.7                              # ignores the keys: about half-way
    assert abs(wk - rg) > 0.01 and agg["wrong_keys"]["combos"]["SS"]["overall"]["lpips"] > 0.001   # wrong key map: not the ruler
    assert agg["real_game"]["divergence"]["overall"]["model_lpips"] == pytest.approx(agg["real_game"]["divergence"]["overall"]["real_lpips"], abs=1e-5)
    assert agg["copy_last"]["divergence"]["overall"]["model_lpips"] < 1e-6
