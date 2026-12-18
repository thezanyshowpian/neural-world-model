import json

import numpy as np
import torch

from src.runtime.bench import step_bench, tune
from src.runtime.optim.variants import VariantUnavailable, build


def test_karras_schedule():
    s = step_bench.karras_sigmas(4)
    assert s[0] == 80.0 and abs(s[3] - 0.002) < 1e-9 and s[4] == 0.0
    assert all(a > b for a, b in zip(s, s[1:]))
    assert step_bench.karras_sigmas(1) == [80.0, 0.0]


def test_preconditioning_unit_variance():
    for s in (0.002, 1.0, 80.0):
        p = step_bench.precondition(s)
        assert abs(p["c_in"] ** 2 * (s * s + 0.25) - 1) < 1e-9
        assert abs(p["c_skip"] * (s * s + 0.25) - 0.25) < 1e-9
        assert abs(p["c_out"] ** 2 * (s * s + 0.25) - (s * 0.5) ** 2) < 1e-9


def test_frame_finite_uint8_and_context_update():
    built = build("xs", "cpu", "fp32", "eager")
    loop = step_bench.FrameLoop(built, 2)
    before = loop.frames.clone()
    with torch.inference_mode():
        img = loop.frame(3)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    assert torch.isfinite(loop.last).all()
    assert torch.equal(loop.frames[:3], before[1:])  # rolled
    assert not torch.equal(loop.frames[3], before[3])


def test_time_frames_breakdown():
    built = build("xs", "cpu", "fp32", "eager")
    r = step_bench.time_frames(built, 2, iters=3, warmup=1)
    assert r["median_ms"] > 0 and abs(r["fps"] - 1000 / r["median_ms"]) < 1e-6
    b = r["breakdown_ms"]
    assert b["forward"] > 0 and b["readback"] >= 0 and b["breakdown_total_ms"] >= b["forward"]


def test_step_bench_cli_outputs(tmp_path):
    out = tmp_path / "s.json"
    res = step_bench.main(["--device", "cpu", "--sizes", "xs", "--dtypes", "fp32", "--variants", "eager",
                           "--steps", "1", "--iters", "3", "--warmup", "1", "--out", str(out)])
    assert "error" not in res["results"][0]
    assert out.exists() and out.with_suffix(".csv").exists()
    assert json.load(open(out))["env"]["torch"]


def test_tune_eager_and_unavailable_variant(tmp_path):
    out = tmp_path / "t.json"
    res = tune.main(["--device", "cpu", "--sizes", "xs", "--dtypes", "fp32", "--variants", "eager", "no_such_variant",
                     "--iters", "3", "--warmup", "1", "--full-step", "--steps", "1", "--out", str(out)])
    ok, bad = res["results"]
    assert ok["median_ms"] > 0 and ok["compile_s"] >= ok["build_s"] > 0 and ok["full_step"]["1"]["fps"] > 0
    assert "skipped" in bad or "error" in bad  # recorded, not raised
    assert out.with_suffix(".csv").exists()


def test_tune_records_fake_variant_errors(monkeypatch):
    def fake_build(size, device, dtype="fp32", variant="eager"):
        if variant == "unsup":
            raise VariantUnavailable("nope")
        if variant == "boom":
            raise RuntimeError("kaboom")
        return build(size, device, dtype, "eager")
    monkeypatch.setattr(tune, "build", fake_build)
    res = tune.run("cpu", ["xs"], ["fp32"], ["eager", "unsup", "boom"], 2, 1)
    r = {x["variant"]: x for x in res["results"]}
    assert "median_ms" in r["eager"] and r["unsup"]["skipped"] == "nope" and "kaboom" in r["boom"]["error"]
