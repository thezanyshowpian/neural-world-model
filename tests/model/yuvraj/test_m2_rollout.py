"""Own-rollout training: windows with extra real frames in front, the model replaying its own last steps, and the trainer option.
Small CPU models, no ROM needed."""
import json

import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj import evaluate, train, windows
from tests.model.yuvraj.test_m2_model import make_cache


def test_deep_windows_have_extra_real_frames_and_stay_inside_one_episode(tmp_path):
    cache = make_cache(tmp_path, T=30)
    w = windows.Windows(cache, context=4)
    rng = np.random.default_rng(0)
    frames, acts, target = w.batch_deep(rng, 64, 3, "cpu")
    assert frames.shape == (64, 7, 3, 64, 64) and acts.shape == (64, 4) and target.shape == (64, 3, 64, 64)
    assert len(w._deep[3]) == 5 * (30 - 3 - 3)                 # t must leave K-1+R frames in front of it inside its episode
    for k in range(64):
        eps = {int(round((frames[k, j, 0, 0, 0].item() + 1) * 127.5)) for j in range(7)} | {int(round((target[k, 0, 0, 0].item() + 1) * 127.5))}
        assert len(eps) == 1                                   # all seven frames and the target come from one episode


def test_rollout_context_ends_in_the_models_own_frames_and_keeps_the_shape():
    edm = dfn.EDM("xs", 4, 0.3).eval()
    frames = torch.rand(3, 4 + 2, 3, 64, 64).mul(2).sub(1)
    acts = torch.tensor([[1, 2, 3]] * 3)
    ctx = dfn.rollout_context(edm, frames, acts, steps=1)
    assert ctx.shape == (3, 12, 64, 64) and torch.isfinite(ctx).all() and ctx.abs().max() <= 1
    assert torch.equal(ctx[:, :6], frames[:, 2:4].reshape(3, 6, 64, 64))          # the older real frames are kept
    assert not torch.equal(ctx[:, 6:], frames[:, 4:6].reshape(3, 6, 64, 64))      # the newest two are generated, not the real ones
    assert not ctx.requires_grad                                                  # no gradient through the generated frames


def test_training_with_own_rollouts(tmp_path):
    cache = make_cache(tmp_path, "roll")
    out = str(tmp_path / "run")
    train.main(["--cache", cache, "--test-cache", cache, "--out", out, "--size", "xs", "--steps", "8", "--batch", "4",
                "--save-every", "4", "--eval-every", "8", "--ctx-noise", "0.3",
                "--rollout-frac", "0.5", "--rollout-max", "2", "--rollout-start", "2"])
    cfg = json.load(open(out + "/config.json"))
    assert cfg["rollout_frac"] == 0.5 and cfg["rollout_max"] == 2 and cfg["rollout_start"] == 2 and cfg["train_steps"] == 8
    edm = evaluate.load_ema(out + "/ema.pt", "cpu")
    assert edm.ctx_noise == 0.3 and edm.ctx_frames == 4
