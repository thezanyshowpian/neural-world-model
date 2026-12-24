import numpy as np
import pytest

from src.eval import picture_distance as pd

rng = np.random.default_rng(0)
A = rng.integers(0, 256, (6, 64, 64, 3), dtype=np.uint8)
B = rng.integers(0, 256, (6, 64, 64, 3), dtype=np.uint8)


def test_psnr():
    p = pd.psnr(A, A)
    assert p.dtype == np.float32 and p.shape == (6,) and np.all(p == 100.0)
    c = np.clip(A.astype(int) + 10, 0, 255).astype(np.uint8)
    assert np.all(pd.psnr(A, B) < 20) and np.all(pd.psnr(A, c) > 20)
    one = A.copy(); one[:, 0, 0, 0] ^= 255
    assert np.all(pd.psnr(A, one) < 100)


def _devices():
    import torch
    d = ["cpu"]
    if torch.backends.mps.is_available():
        d.append("mps")
    return d


@pytest.mark.parametrize("dev", ["cpu", "mps"])
def test_lpips(dev):
    if dev not in _devices():
        pytest.skip("no " + dev)
    lp = pd.Lpips(dev)
    z = lp(A, A, batch=4)
    assert z.shape == (6,) and np.all(np.abs(z) < 1e-5)
    r = lp(A, B)
    assert np.all(r > 0.05)
    d = pd.distance(A, B, lp)
    assert set(d) == {"psnr", "lpips"} and np.allclose(d["lpips"], r, atol=1e-4)


def test_cpu_mps_agree():
    if "mps" not in _devices():
        pytest.skip("no mps")
    assert np.allclose(pd.Lpips("cpu")(A, B), pd.Lpips("mps")(A, B), atol=1e-3)
