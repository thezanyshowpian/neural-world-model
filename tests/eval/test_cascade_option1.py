import numpy as np

from src.eval import cascade as cs
from tests.eval.test_cascade import make

OLD = dict(combine="reader_first", reader_wrong_rule="any", cells_tol=0)


def run(r, t, p, d, cfg=None):
    return cs.cascade(r, t, p, d, cfg)


def test_defaults_are_option1():
    c = cs.CascadeCfg()
    assert (c.combine, c.reader_wrong_rule, c.cells_tol) == ("reader_or_pixel", "stage_or_two_quantities", 1)
    assert c.hud_in_verdict is False


def test_hud_is_report_only_by_default():
    r, t, p, d = make(3)
    for k in ("sprite", "edges", "palette"):
        p[f"{k}_applicable"][:] = True
    p["hud_applicable"][:] = True; p["hud_agree"][:] = False
    p["hud_applicable"][2] = False                                # frame 2: hud not applicable
    o = run(r, t, p, d)
    assert not o["wrong_pixel"].any() and list(o["verdict"]) == [0, 0, 0]       # hud disagreement is not wrong ...
    assert list(o["hud_flag"]) == [True, True, False] and list(o["hud_applicable"]) == [True, True, False]  # ... but recorded
    o = run(r, t, p, d, dict(hud_in_verdict=True))                # old behaviour stays reachable
    assert list(o["wrong_pixel"]) == [True, True, False]
    # unfamiliar frames: the three required rules agreeing is enough for ok (hud not required)
    r["unfam_flag"][:] = True
    for k in ("hud",):
        p[f"{k}_applicable"][:] = False
    o = run(r, t, p, d)
    assert list(o["verdict"]) == [0, 0, 0] and list(o["level"]) == [1, 1, 1]


def test_reader_wrong_branch_and_lenient_rule():
    r, t, p, d = make(4)
    r["stage_pred"][0] = 3                                       # stage wrong -> wrong
    r["speed_hi"][1] = 10.0                                      # one quantity only -> lenient: ok
    r["speed_hi"][2] = 10.0; r["x_lo"][2] = 31.0                 # two quantities -> wrong
    r["grid_state"][3, 0] = 1                                    # one cell off, cells_tol=1 -> ok
    o = run(r, t, p, d)
    assert list(o["verdict"]) == [1, 0, 1, 0]
    assert list(o["level"]) == [0, 0, 0, 0]
    assert list(o["wrong_reader"]) == [1, 0, 1, 0] and not o["wrong_pixel"].any()


def test_pixel_wrong_overrides_reader_ok():
    r, t, p, d = make(2)
    p["edges_applicable"][:] = True
    p["edges_agree"][1] = False
    o = run(r, t, p, d)
    assert list(o["verdict"]) == [0, 1] and list(o["level"]) == [0, 1]
    assert list(o["wrong_pixel"]) == [0, 1] and list(o["wrong_reader"]) == [0, 0]
    assert run(r, t, p, d, OLD)["verdict"][1] == 0               # reader_first: reader ok decides


def test_both_signals_kept_when_both_wrong():
    r, t, p, d = make(1)
    r["stage_pred"][0] = 2
    p["edges_applicable"][:] = True; p["edges_agree"][:] = False
    o = run(r, t, p, d)
    assert o["verdict"][0] == 1 and o["level"][0] == 0 and o["wrong_reader"][0] and o["wrong_pixel"][0]


def test_unfamiliar_frame_pixel_decides_and_all_ok():
    r, t, p, d = make(3)
    r["unfam_flag"][:] = True
    r["stage_pred"][:] = 4                                       # reader would say wrong but is not confident
    for k in cs.RULES:
        p[f"{k}_applicable"][:2] = True
    p["sprite_agree"][1] = False
    o = run(r, t, p, d)
    assert list(o["verdict"]) == [0, 1, 2] and list(o["level"]) == [1, 1, 3]
    assert not o["wrong_reader"].any()


def test_distance_and_unknown_branches():
    r, t, p, d = make(4)
    r["unfam_flag"][:] = True
    d["lpips"][:] = [0.3, 0.1, 0.02, 0.1]
    d["psnr"][:] = [23.0, 12.0, 30.0, 23.0]
    o = run(r, t, p, d)
    assert list(o["verdict"]) == [1, 1, 0, 2] and list(o["level"]) == [2, 2, 2, 3]


def test_reader_first_reproduces_old_cascade():
    r, t, p, d = make(5)
    r["speed_hi"][1] = 10.0
    r["grid_state"][2, :3] = 1
    r["unfam_flag"][3] = True
    p["palette_applicable"][3] = True; p["palette_agree"][3] = False
    o = run(r, t, p, d, OLD)
    assert list(o["verdict"]) == [0, 1, 1, 1, 0] and list(o["level"]) == [0, 0, 0, 1, 0]


def test_bad_combine_rejected():
    r, t, p, d = make(1)
    try:
        run(r, t, p, d, dict(combine="nope"))
    except ValueError:
        return
    raise AssertionError


def test_raw_columns_present():
    o = run(*make(2))
    for k in ("verdict", "level", "wrong_reader", "wrong_pixel", "familiar", "unfam", "psnr", "lpips", "reader_wrong", "speed_ok",
              "sprite_value", "edges_agree", "reader_speed_lo", "n_cells_disagree"):
        assert k in o
