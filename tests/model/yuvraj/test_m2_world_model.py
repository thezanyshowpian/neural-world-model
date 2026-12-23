"""The WorldModel interface used by the team's scoring: load from a checkpoint with config.json beside it, step on uint8 frames."""
import json

import numpy as np
import pytest

from src.model.yuvraj import train
from src.model.yuvraj.world_model import WorldModel
from tests.model.yuvraj.test_m2_model import make_cache


@pytest.fixture(scope="module")
def run8(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wm")
    cache, out = make_cache(tmp, "c"), str(tmp / "run")
    train.main(["--cache", cache, "--test-cache", cache, "--out", out, "--size", "xs", "--steps", "4", "--batch", "4", "--save-every", "2",
                "--eval-every", "4", "--ctx", "8", "--ctx-noise", "0.3", "--data-version", "unit-test"])
    return out


def test_training_writes_config_json_beside_the_checkpoint(run8):
    cfg = json.load(open(run8 + "/config.json"))
    assert cfg["context_len"] == 8 and cfg["ctx_noise"] == 0.3 and cfg["data_version"] == "unit-test" and cfg["train_steps"] == 4
    assert cfg["size"] == "xs" and cfg["checkpoint"] == "ema.pt"


def test_load_context_len_and_step_shapes(run8):
    wm = WorldModel.load(run8 + "/ema.pt", device="cpu")
    assert wm.context_len == 8 and wm.config["data_version"] == "unit-test"
    frames = np.random.default_rng(0).integers(0, 256, (8, 64, 64, 3), dtype=np.uint8)
    for k in (1, 3, 8, 11):                                    # fewer frames are padded, more are cut to the last 8
        out = wm.step(frames[:1].repeat(k, 0) if k > 8 else frames[:k], 2, n_denoise_steps=2)
        assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_same_seed_same_frame_and_folder_path_works(run8):
    frames = np.random.default_rng(1).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    a = WorldModel.load(run8, device="cpu", seed=5).step(frames, 3, 2)
    b = WorldModel.load(run8 + "/ema.pt", device="cpu", seed=5).step(frames, 3, 2)
    assert np.array_equal(a, b)


def test_bad_input_is_refused(run8):
    wm = WorldModel.load(run8, device="cpu")
    ok = np.zeros((4, 64, 64, 3), np.uint8)
    for bad in (ok.astype(np.float32), ok[:, :32], np.zeros((0, 64, 64, 3), np.uint8)):
        with pytest.raises(ValueError):
            wm.step(bad, 0)
    with pytest.raises(ValueError):
        wm.step(ok, 9)
