"""M2 sweep options: longer context, context noise, long-rollout coherence numbers. Small CPU models, no ROM needed."""
import numpy as np
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj import evaluate, train, windows
from tests.model.yuvraj.test_m2_model import make_cache


def test_longer_context_windows_start_later_and_stay_inside_episodes(tmp_path):
    cache = make_cache(tmp_path, T=30)
    w4, w8 = windows.Windows(cache, context=4), windows.Windows(cache, context=8)
    assert len(w4) == 5 * (30 - 3) and len(w8) == 5 * (30 - 7)
    past, act, target = w8.gather(w8.index[:40])
    assert past.shape == (40, 8, 64, 64, 3)
    for k in range(40):
        eps = {int(p[0, 0, 0]) for p in past[k]} | {int(target[k][0, 0, 0])}
        assert len(eps) == 1                                   # all eight past frames and the target come from one episode
        assert past[k][-1][0, 0, 1] + 1 == target[k][0, 0, 1]  # the target is the frame right after the last past frame


def test_model_builds_for_any_context_and_noise():
    for ctx_frames, noise in ((4, 0.0), (8, 0.0), (4, 0.3), (8, 0.3)):
        edm = dfn.EDM("xs", ctx_frames, noise).eval()
        ctx = torch.rand(2, 3 * ctx_frames, 64, 64).mul(2).sub(1)
        y = dfn.sample(edm, ctx, torch.tensor([1, 2]), 2, torch.Generator().manual_seed(0))
        assert y.shape == (2, 3, 64, 64)
        loss = edm.loss(y, ctx, torch.tensor([1, 2]))
        assert torch.isfinite(loss)


def test_context_noise_plane_is_zero_at_sampling_and_noise_is_applied_in_training():
    edm = dfn.EDM("xs", 4, 0.5)
    ctx = torch.zeros(6, 12, 64, 64)
    assert edm._ctx(ctx).shape[1] == 13 and edm._ctx(ctx)[:, -1].abs().sum() == 0      # clean at sampling
    seen = []
    orig = edm.net.forward
    edm.net.forward = lambda x, c, a, s: (seen.append(c.clone()), orig(x, c, a, s))[1]
    edm.loss(torch.zeros(6, 3, 64, 64), ctx, torch.zeros(6, dtype=torch.long))
    c = seen[0]
    assert c.shape[1] == 13 and c[:, :12].abs().max() > 0 and c[:, -1].max() <= 1      # noisy frames, level plane in [0, 1]


def test_smooth_and_coherence_seconds():
    x = np.array([[30.0] * 30 + [10.0] * 30, [30.0] * 60])
    s = evaluate.smooth(x, 15)
    assert s.shape == x.shape and abs(s[0, 0] - 30) < 1e-9 and abs(s[0, -1] - 10) < 1e-9 and abs(s[1, -1] - 30) < 1e-9
    below = s < 22
    coherent = np.where(below.any(1), below.argmax(1), 60)
    assert 30 <= coherent[0] <= 40 and coherent[1] == 60       # the drop is found a few steps after it happens; never-dropping = horizon


def test_training_and_loading_a_longer_context_model(tmp_path):
    cache = make_cache(tmp_path, "c8")
    out = str(tmp_path / "run8")
    train.main(["--cache", cache, "--test-cache", cache, "--out", out, "--size", "xs", "--steps", "6", "--batch", "4",
                "--save-every", "3", "--eval-every", "6", "--ctx", "8", "--ctx-noise", "0.3"])
    edm = evaluate.load_ema(out + "/ema.pt", "cpu")
    assert edm.ctx_frames == 8 and edm.ctx_noise == 0.3
    wins = windows.Windows(cache, context=8)
    r = evaluate.rollouts(edm, wins, episodes=1, starts=(10,), horizon=12, steps=1, seed=0, device="cpu")
    assert r["horizon"] == 12 and "coherence" in r and r["coherence"]["median_seconds"] >= 0
