import json
import os

import numpy as np
import pytest

from src.eval import pixel_rules as pr
from tests.eval.synth_frames import make_frame

MAIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def batch(**kw):
    return np.stack([make_frame(stage_row=r, **kw) for r in (0, 3, 4, 6, 9, 11)])


def test_api_keys_and_identity():
    f = batch()
    r = pr.check(f, f)
    for k in pr.RULES:
        for suf in ("value", "applicable", "agree"):
            assert f"{k}_{suf}" in r and len(r[f"{k}_{suf}"]) == len(f)
        assert r[k + "_agree"].all()
    assert r["sprite_value"].dtype == np.float32 and r["edges_value"].dtype == np.float32
    assert r["sprite_applicable"].all() and r["edges_applicable"].all() and r["palette_applicable"].all()
    assert (r["stage_gen"] == pr.PALETTE_TABLE[[0, 3, 4, 6, 9, 11], 6]).all()
    assert (r["sprite_bottom_row_true"] == 46).all() and np.allclose(r["sprite_x_true"], 32, atol=0.6)


def test_single_frame_accepted():
    f = make_frame()
    assert pr.check(f, f)["sprite_agree"].shape == (1,)
    with pytest.raises(ValueError):
        pr.check(np.zeros((2, 64, 64, 3), np.uint8), np.zeros((3, 64, 64, 3), np.uint8))


def test_sprite_rule():
    t = batch()
    assert not pr.check(batch(sprite_x=36), t)["sprite_agree"].any()        # 4 px off
    assert pr.check(batch(sprite_x=33), t)["sprite_agree"].all()            # 1 px within the 1.0 tolerance
    assert not pr.check(batch(bottom=44), t)["sprite_agree"].any()          # 2 rows off
    assert pr.check(batch(bottom=45), t)["sprite_agree"].all()              # 1 row within tol
    gone = batch(); gone[:, 38:49, 20:45] = gone[:, 38:49, 5:6]
    r = pr.check(gone, t)
    assert not r["sprite_agree"].any() and not r["sprite_present_gen"].any()
    # not applicable when TRUE has no sprite (crash frames): agree=True
    r2 = pr.check(t, gone)
    assert not r2["sprite_applicable"].any() and r2["sprite_agree"].all() and np.isnan(r2["sprite_value"]).all()
    # tolerance is a parameter
    assert pr.check(batch(sprite_x=36), t, tol=dict(sprite_dx=5.0))["sprite_agree"].all()


def test_coloured_opponent_does_not_move_player():
    t = batch()
    g = t.copy()
    g[:, 44:48, 44:49] = (200, 40, 200)                                      # magenta car beside the player
    r = pr.check(g, t)
    assert r["sprite_agree"].all()


def test_edges_rule():
    t = batch()
    r = pr.check(batch(edge_off=4), t)
    assert not r["edges_agree"].any() and np.all(r["edges_value"] > 3)
    assert pr.check(batch(edge_off=1), t)["edges_agree"].all()
    g = t.copy(); g[:, 22:40, 6:62] = g[:, 22:40, 5:6]                       # no lines at all
    r = pr.check(g, t)
    assert not r["edges_agree"].any() and (r["edge_missing"] >= 2).all()
    r = pr.check(t, g)                                                      # TRUE has no edge -> n/a
    assert not r["edges_applicable"].any() and r["edges_agree"].all()


def test_palette_rule():
    t = batch()
    g = np.stack([make_frame(stage_row=r) for r in (3, 0, 9, 11, 0, 4)])
    r = pr.check(g, t)
    assert not r["palette_agree"].any() and (r["stage_gen"] != r["stage_true"]).all()
    g2 = t.copy(); g2[:, 3, 32] = np.clip(g2[:, 3, 32].astype(int) + 8, 0, 255)
    assert pr.check(g2, t)["palette_agree"].all()
    # a small colour error never changes the stage; a big one is flagged by distance
    g3 = t.copy(); g3[:, 32:37, 4:9] = np.clip(g3[:, 32:37, 4:9].astype(int) + 40, 0, 255)   # the whole ground sample patch
    assert not pr.check(g3, t)["palette_agree"].any()
    g4 = t.copy(); g4[:, 34, 6] = np.clip(g4[:, 34, 6].astype(int) + 40, 0, 255)             # one noisy pixel: patch mean ignores it
    assert pr.check(g4, t)["palette_agree"].all()


def test_stage_table_is_consistent():
    tab = pr.PALETTE_TABLE
    keys = {tuple(r[:6]) for r in tab}
    assert len(keys) == len(tab)                                             # no duplicate colour combos
    assert set(tab[:, 6]) == {0, 1, 2, 3, 4}


def test_hud_rule():
    t = batch()
    g = t.copy(); g[:, 49:58, 20:44] = 0
    r = pr.check(g, t)
    assert not r["hud_agree"].any() and (r["hud_value"] > pr.TOL["hud"]).all()
    g = t.copy(); g[:, 60, 30] = 255                                         # outside the digit box: ignored
    assert pr.check(g, t)["hud_agree"].all()


def test_speed():
    import time
    f = np.repeat(batch(), 100, 0)
    pr.check(f[:10], f[:10])
    t0 = time.time(); pr.check(f, f); dt = (time.time() - t0) / len(f) * 1000
    assert dt < 2.0, dt                                                      # target 0.2 ms; loose bound for loaded CI CPUs


def _real_train_frames():
    root = os.environ.get("NWM_DATA_ROOT", MAIN + "/data")
    man = os.environ.get("NWM_MANIFEST", MAIN + "/runs/m3/reader/m1_final.live.json")
    if not (os.path.exists(man) and os.path.isdir(root)):
        pytest.skip("no data / manifest")
    from src.data import format as fmt
    eps = [e for e in json.load(open(man))["episodes"] if e["split"] == "train"]    # never test-split episodes
    p = os.path.join(root, eps[0]["path"])
    if not os.path.exists(p):
        pytest.skip("episode file missing")
    ep = fmt.read_episode(p)
    return ep["frames"][::40], ep["stages"][::40]


def test_real_frames_identity_and_stage():
    f, s = _real_train_frames()
    r = pr.check(f, f)
    for k in pr.RULES:
        assert r[k + "_agree"].all()
    assert (r["stage_true"] == s).mean() >= 0.999
    assert r["sprite_present_true"].all()


def test_state_preserving_softness_is_ignored_and_state_errors_caught():
    """M3-5a option A on synthetic frames: blur sigma 1.0 / noise 10 do not fire sprite, edges, palette; targeted errors do."""
    from src.eval import corruptions as co
    t = batch()
    # synthetic frames: 1 px road lines (blur_2 leaves ~0.2 of their contrast) and a bare black border next to the ground patch,
    # so blur is only checked on the sprite here; real frames are measured on val (internal notes)
    for g, rules in ((co.blur(t, 2), ("sprite",)), (co.noise(t, 2, seed=1), ("sprite", "edges", "palette"))):
        r = pr.check(g, t)
        for k in rules:
            assert r[k + "_agree"].all(), k
    assert not pr.check(co.shift_sprite(t, 3), t)["sprite_agree"].any()
    assert not pr.check(co.erase_sprite(t), t)["sprite_agree"].any()
    assert not pr.check(co.shift_edges(t, 3), t)["edges_agree"].any()
    assert not pr.check(co.swap_palette(t), t)["palette_agree"].any()
    assert pr.TOL["hud"] == 20.0 and pr.TOL["sprite_dx"] == 1.0
