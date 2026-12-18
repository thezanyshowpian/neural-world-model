import os

import pytest
import torch

from src.runtime.optim import variants as V

SIZE = "xs"


def _ref():
    b = V.build(SIZE, "cpu", "fp32", "eager")
    with torch.inference_mode():
        return b.fn(*b.make_inputs()).clone()


@pytest.mark.parametrize("variant", ["channels_last", "merged_ada", "attn_manual", "merged_ada+attn_manual",
                                     "merged_ada+channels_last", "attn_manual+channels_last"])
def test_fp32_variants_match_eager(variant):
    b = V.build(SIZE, "cpu", "fp32", variant)
    with torch.inference_mode():
        out = b.fn(*b.make_inputs())
    assert out.shape == (1, 3, 64, 64)
    assert torch.allclose(out, _ref(), atol=1e-4, rtol=1e-4)


def test_autocast_cpu_close():
    b = V.build(SIZE, "cpu", "fp32", "autocast")
    with torch.inference_mode():
        out = b.fn(*b.make_inputs())
    assert torch.allclose(out.float(), _ref(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("variant", ["eager", "gn_fp32", "merged_ada+attn_manual"])
def test_fp16_variants_close(variant):
    b = V.build(SIZE, "cpu", "fp16", variant)
    with torch.inference_mode():
        out = b.fn(*b.make_inputs())
    assert b.dtype == torch.float16
    assert torch.allclose(out.float(), _ref(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("variant", ["cudnn_benchmark", "compile_default", "compile_ro", "compile_ma", "cudagraph",
                                     "tf32", "channels_last+cudagraph"])
def test_device_only_variants_unavailable_on_cpu(variant):
    with pytest.raises(V.VariantUnavailable):
        V.build(SIZE, "cpu", "fp32", variant)


@pytest.mark.parametrize("variant,dtype", [("nonsense", "fp32"), ("", "fp32"), ("eager+channels_last", "fp32"),
                                           ("compile_default+compile_ro", "fp32"), ("autocast", "fp16"),
                                           ("gn_fp32", "fp32"), ("merged_ada+merged_ada", "fp32")])
def test_bad_combos_unavailable(variant, dtype):
    with pytest.raises(V.VariantUnavailable):
        V.build(SIZE, "cpu", dtype, variant)


def test_channels_last_inputs_and_globals_reset():
    b = V.build(SIZE, "cpu", "fp32", "channels_last")
    x = b.make_inputs()[0]
    assert x.is_contiguous(memory_format=torch.channels_last)
    assert torch.get_float32_matmul_precision() == "highest"


def test_merged_ada_reduces_linear_calls():
    calls = {"n": 0}
    b = V.build(SIZE, "cpu", "fp32", "merged_ada")
    b0 = V.build(SIZE, "cpu", "fp32", "eager")
    for m in (b.model, ):
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
    with torch.inference_mode():
        b.fn(*b.make_inputs())
    n_merged = calls["n"]
    calls["n"] = 0
    for mod in b0.model.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
    with torch.inference_mode():
        b0.fn(*b0.make_inputs())
    assert n_merged < calls["n"]


def test_probe_cli_tiny(tmp_path):
    from src.runtime.optim import fp16_probe as P
    out = tmp_path / "p.json"
    res = P.main(["--device", "cpu", "--sizes", "xs", "--iters", "2", "--warmup", "1", "--only", "ablate", "modes", "casts",
                  "--out", str(out)])
    assert out.exists() and "ablate" in res["sizes"]["xs"]


def test_time_limit_helper():
    import time
    with pytest.raises(V.VariantUnavailable):
        with V._time_limit(0.2):
            time.sleep(2)
    with V._time_limit(0):
        pass
    with V._time_limit(5):
        pass


def test_variants_contract_strings():
    assert all(isinstance(v, str) for v in V.VARIANTS.values())
    assert set(V.SUPPORTED_DEVICES) == set(V.VARIANTS)


@pytest.mark.skipif(not torch.backends.mps.is_available() or not os.environ.get("RUN_MPS_TESTS"),
                    reason="set RUN_MPS_TESTS=1 to run on MPS")
def test_mps_variants_match_eager():
    ref = V.build(SIZE, "mps", "fp32", "eager")
    with torch.inference_mode():
        r = ref.fn(*ref.make_inputs()).cpu()
    for v in ("channels_last", "merged_ada", "attn_manual"):
        b = V.build(SIZE, "mps", "fp32", v)
        with torch.inference_mode():
            assert torch.allclose(b.fn(*b.make_inputs()).cpu(), r, atol=1e-4, rtol=1e-4), v
