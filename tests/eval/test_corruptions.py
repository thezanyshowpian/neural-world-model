import numpy as np
import pytest

from src.eval import corruptions as co
from src.eval import pixel_rules as pr
from tests.eval.synth_frames import make_frame


def frames():
    return np.stack([make_frame(stage_row=r, sprite_x=x, seed=i) for i, (r, x) in enumerate(
        [(0, 28), (3, 32), (4, 36), (6, 30), (9, 34), (11, 32)])])


def test_registry_dtype_determinism_and_no_input_mutation():
    f = frames(); f0 = f.copy()
    assert set(co.INTENDED_RULE) <= set(co.CORRUPTIONS)
    for name, fn in co.CORRUPTIONS.items():
        a, b = fn(f, seed=3), fn(f, seed=3)
        assert a.dtype == np.uint8 and a.shape == f.shape, name
        assert (a == b).all(), name
        assert (a != f).any(), name
        assert (f == f0).all(), name
        assert fn(f[0]).shape == (64, 64, 3)                                   # single frame accepted


def test_seeded_corruptions_differ_by_seed():
    f = frames()
    assert (co.scramble_hud(f, seed=1) != co.scramble_hud(f, seed=2)).any()
    assert (co.noise(f, 2, seed=1) != co.noise(f, 2, seed=2)).any()


def test_intended_rule_catches():
    f = frames()
    for name, rule in co.INTENDED_RULE.items():
        r = pr.check(co.CORRUPTIONS[name](f), f)
        assert not r[rule + "_agree"].any(), (name, rule)
    # other rules stay quiet for the sprite / hud / edge corruptions
    r = pr.check(co.erase_sprite(f), f)
    assert r["hud_agree"].all() and r["palette_agree"].all()
    assert pr.check(co.scramble_hud(f), f)["sprite_agree"].all()
    assert pr.check(co.shift_edges(f), f)["palette_agree"].all()


def test_swap_palette_targets_and_sprite_kept():
    f = frames()
    out = co.swap_palette(f, to_stage=3)
    r = pr.check(out, f)
    assert (r["stage_gen"] == 3).all()
    car = (f == (190, 190, 190)).all(-1)
    assert (out[car] == f[car]).all()                           # the car pixels themselves keep their colour (the sprite rule may still see a new ground)
    assert r["hud_agree"].all()


def test_shift_sprite_moves_by_dx():
    f = frames()
    r = pr.check(co.shift_sprite(f, dx=3), f)
    assert np.allclose(r["sprite_x_gen"] - r["sprite_x_true"], 3, atol=0.6)
    r = pr.check(co.shift_sprite(f, dx=-3), f)
    assert np.allclose(r["sprite_x_gen"] - r["sprite_x_true"], -3, atol=0.6)


def test_blur_and_noise_levels_monotone():
    f = frames().astype(float)
    for fn in (co.blur, co.noise):
        errs = [np.abs(fn(f.astype(np.uint8), lvl).astype(float) - f).mean() for lvl in (1, 2, 3)]
        assert errs[0] < errs[1] < errs[2], (fn.__name__, errs)
    assert len(co.BLUR_SIGMA) == len(co.NOISE_SIGMA) == 3


def test_bad_input():
    with pytest.raises(ValueError):
        co.noise(np.zeros((2, 32, 32, 3), np.uint8))
    with pytest.raises(ValueError):
        co.noise(np.zeros((2, 64, 64, 3), np.float32))
