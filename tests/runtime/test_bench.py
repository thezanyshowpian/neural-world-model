import torch
import pytest

from src.runtime.bench.unet import SIZES, count_flops, count_params, make_inputs, make_model
from src.runtime.bench import run as bench


@pytest.mark.parametrize("size", list(SIZES))
def test_shapes_params_flops(size):
    m = make_model(size).eval()
    inp = make_inputs(1)
    with torch.no_grad():
        out = m(*inp)
    assert out.shape == (1, 3, 64, 64)
    assert torch.isfinite(out).all()
    p = count_params(m) / 1e6
    target = SIZES[size].target_params_m
    assert abs(p - target) / target <= 0.25, (size, p)
    assert count_flops(m, inp) > 0


def test_flops_scale_with_size():
    f = [count_flops(make_model(s).eval(), make_inputs(1)) for s in SIZES]
    assert f == sorted(f)


def test_tiny_timing_run_and_outputs(tmp_path):
    out = tmp_path / "b.json"
    res = bench.main(["--device", "cpu", "--sizes", "xs", "--dtypes", "fp32", "--iters", "3",
                      "--warmup", "1", "--out", str(out)])
    r = res["results"][0]
    assert r["median_ms"] > 0 and "error" not in r
    assert abs(r["fps"]["2"] - 1000 / (2 * r["median_ms"])) < 1e-6
    assert out.exists() and out.with_suffix(".csv").exists()


def test_error_recorded_not_raised():
    res = bench.run("cpu", ["xs"], ["fp16"], 1, 0)  # may or may not work on CPU; must not raise
    assert "size" in res["results"][0]
