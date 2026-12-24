import numpy as np
import pytest
import torch

from src.eval import adapters
from src.eval.adapters.yuvraj_m2 import YuvrajM2
from src.eval.world_model import WorldModel
from src.model.yuvraj import diffusion as dfn


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    torch.manual_seed(0)
    edm = dfn.EDM("xs")
    p = tmp_path_factory.mktemp("ck") / "tiny_ema.pt"
    torch.save({"ema": edm.state_dict(), "size": "xs", "step": 7,
                "args": {"groups": "hybrid,explorer", "size": "xs"}}, p)
    return str(p)


def frames(k, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (k, 64, 64, 3), dtype=np.uint8)


def test_protocol_config_and_shapes(ckpt):
    m = YuvrajM2.load(ckpt, device="cpu")
    assert isinstance(m, WorldModel) and m.context_len == 4
    assert m.config["size"] == "xs" and m.config["step"] == 7 and m.training_groups == ["hybrid", "explorer"]
    out = m.step(frames(4), 3, 2)
    assert out.dtype == np.uint8 and out.shape == (64, 64, 3)


def test_deterministic_and_seed_dependent(ckpt):
    m = YuvrajM2.load(ckpt, device="cpu")
    p = frames(4)
    def roll(seed):
        m.reset(seed)
        return [m.step(p, a, 2) for a in (0, 1, 2)]
    a, b, c = roll(5), roll(5), roll(6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])
    assert not np.array_equal(a[0], a[1])           # generator persists across steps within a rollout


def test_short_context_pads_left_with_oldest(ckpt):
    m = YuvrajM2.load(ckpt, device="cpu")
    p = frames(2)
    padded = np.concatenate([np.repeat(p[:1], 2, 0), p], 0)
    m.reset(1); a = m.step(p, 0, 2)
    m.reset(1); b = m.step(padded, 0, 2)
    assert np.array_equal(a, b)
    m.reset(1); c = m.step(np.concatenate([frames(3, 9), padded], 0), 0, 2)      # k > 4 uses the last 4 only
    assert np.array_equal(c, b)


def test_context_tensor_matches_yuvraj_pipeline(ckpt):
    from src.model.yuvraj.windows import to_tensors
    m = YuvrajM2.load(ckpt, device="cpu")
    p = frames(4)
    ref = to_tensors(p[None], np.array([0]), p[:1][None], "cpu")[0]       # his (B,12,H,W)
    assert torch.equal(m._context(p), ref)


def test_bad_input_and_resolve(ckpt):
    m = YuvrajM2.load(ckpt, device="cpu")
    with pytest.raises(ValueError):
        m.step(frames(4), 9, 1)
    with pytest.raises(ValueError):
        m.step(frames(4).astype(np.float32), 0, 1)
    r = adapters.resolve(f"yuvraj_m2:{ckpt}")
    assert isinstance(r, YuvrajM2)
    with pytest.raises(KeyError):
        adapters.resolve("nope")
