"""M2 baseline: preconditioning, sampler, data cache, training loop with resume. Small CPU models, no ROM needed."""
import json

import numpy as np
import pytest
import torch

from src.model.yuvraj import diffusion as dfn
from src.model.yuvraj import evaluate, train, windows


def fake_episode(path, ep_id, T=30, seed=0):
    frames = np.full((T + 1, 64, 64, 3), ep_id, np.uint8)
    frames[:, 0, 0, 1] = np.arange(T + 1)                  # pixel (0,0,1) = frame number inside the episode
    np.savez_compressed(path, frames=frames, actions=(np.arange(T) % 9).astype(np.int8), seed=seed)
    return str(path)


def make_cache(tmp_path, name="c", n_hybrid=3, n_explorer=2, T=30):
    items = [("hybrid", fake_episode(tmp_path / f"h{i}.npz", 10 + i, T)) for i in range(n_hybrid)]
    items += [("explorer", fake_episode(tmp_path / f"e{i}.npz", 100 + i, T)) for i in range(n_explorer)]
    windows.build_cache(items, str(tmp_path / name))
    return str(tmp_path / name)


def test_preconditioning_identities():
    sigma = torch.tensor([0.002, 0.3, 1.0, 5.0, 80.0])
    c_skip, c_out, c_in = dfn.EDM.scalings(sigma)
    assert torch.allclose(c_in ** 2 * (sigma ** 2 + dfn.SIGMA_DATA ** 2), torch.ones(5))
    assert torch.allclose(c_skip * (sigma ** 2 + dfn.SIGMA_DATA ** 2), torch.full((5,), dfn.SIGMA_DATA ** 2))
    assert torch.all(c_skip[:-1] >= c_skip[1:])             # clean input at low noise, network output at high noise


def test_sigmas_decrease_and_end_at_zero():
    s = dfn.karras_sigmas(5)
    assert len(s) == 6 and s[-1] == 0 and torch.all(s[:-1] > s[1:]) and abs(s[0].item() - dfn.SIGMA_MAX) < 1e-4


def test_sampler_shape_range_and_determinism():
    edm = dfn.EDM("xs").eval()
    ctx, act = torch.randn(2, 12, 64, 64).clamp(-1, 1), torch.tensor([1, 3])
    a = dfn.sample(edm, ctx, act, 3, torch.Generator().manual_seed(1))
    b = dfn.sample(edm, ctx, act, 3, torch.Generator().manual_seed(1))
    assert a.shape == (2, 3, 64, 64) and a.min() >= -1 and a.max() <= 1 and torch.equal(a, b)


def test_loss_falls_when_the_next_frame_can_be_read_from_the_context():
    torch.manual_seed(0)
    edm = dfn.EDM("xs")
    opt = torch.optim.AdamW(edm.parameters(), lr=1e-3)
    ctx = torch.rand(8, 12, 64, 64).mul(2).sub(1)
    y, act = ctx[:, -3:].clone(), torch.arange(8) % 9           # the "next frame" is the last past frame
    first = np.mean([edm.loss(y, ctx, act).item() for _ in range(10)])
    for _ in range(150):
        opt.zero_grad(); edm.loss(y, ctx, act).backward(); opt.step()
    assert np.mean([edm.loss(y, ctx, act).item() for _ in range(10)]) < 0.85 * first


def test_windows_never_cross_episodes_and_match_the_loader_convention(tmp_path):
    cache = make_cache(tmp_path)
    w = windows.Windows(cache)
    T = 30
    assert len(w) == 5 * (T - 3)                             # t = 3..T-1 in each of 5 episodes
    past, act, target = w.gather(w.index)
    ids = past[:, :, 0, 0, 0]                                # episode id of every past frame
    assert (ids == ids[:, :1]).all() and (target[:, 0, 0, 0] == ids[:, 0]).all()
    t = past[:, :, 0, 0, 1].astype(int)
    assert (np.diff(t, axis=1) == 1).all() and (target[:, 0, 0, 1].astype(int) == t[:, -1] + 1).all()   # oldest first, target next
    assert (act == t[:, -1] % 9).all()                       # the action stored at the last past frame
    assert len(windows.Windows(cache, ["explorer"])) == 2 * (T - 3) and len(windows.Windows(cache, ["hybrid"])) == 3 * (T - 3)


def test_batch_tensors(tmp_path):
    w = windows.Windows(make_cache(tmp_path))
    ctx, act, tgt = w.batch(np.random.default_rng(0), 6, "cpu")
    assert ctx.shape == (6, 12, 64, 64) and tgt.shape == (6, 3, 64, 64) and act.dtype == torch.int64
    assert -1 <= ctx.min() and ctx.max() <= 1


def test_training_resumes_and_keeps_the_log(tmp_path):
    cache, out = make_cache(tmp_path, "train"), str(tmp_path / "run")
    test_cache = make_cache(tmp_path, "test", 2, 0)
    args = ["--cache", cache, "--test-cache", test_cache, "--out", out, "--size", "xs", "--batch", "4", "--save-every", "3",
            "--eval-every", "1000", "--groups", "hybrid"]
    train.main(args + ["--steps", "6"])
    first = torch.load(f"{out}/latest.pt", weights_only=False)["step"]
    train.main(args + ["--steps", "9"])
    ck = torch.load(f"{out}/latest.pt", weights_only=False)
    assert first == 6 and ck["step"] == 9 and ck["size"] == "xs"
    ema = evaluate.load_ema(f"{out}/ema.pt", "cpu")
    assert ema.denoise(torch.zeros(1, 3, 64, 64), torch.tensor([1.0]), torch.zeros(1, 12, 64, 64), torch.tensor([1])).shape == (1, 3, 64, 64)
    ev = [json.loads(l) for l in open(f"{out}/log.jsonl") if '"eval"' in l]
    assert [e["step"] for e in ev] == [6, 9]


def test_lr_schedule():
    assert train.lr_at(0, 1000, 1e-4) < 1e-5 and abs(train.lr_at(200, 1000, 1e-4) - 1e-4) < 1e-9
    assert abs(train.lr_at(1000, 1000, 1e-4) - 1e-5) < 1e-9


def test_sprite_finder_reads_the_car_column():
    f = np.zeros((64, 64, 3), np.uint8)
    f[:] = (20, 90, 20)
    f[44:48, 30:36] = (200, 50, 50)
    x, bottom = evaluate.sprite(f)
    assert abs(x - 32.5) <= 1.0 and bottom == 47
    assert np.isnan(evaluate.sprite(np.full((64, 64, 3), 20, np.uint8))[0])
