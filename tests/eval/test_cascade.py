import json

import numpy as np

from src.eval import cascade as cs


def make(n, **kw):
    """n frames, everything agreeing with truth, familiar, pixel rules not applicable, distance unknown-ish."""
    g = np.zeros((n, 12), bool)
    true = dict(speed=np.full(n, 20.0), player_x=np.full(n, 30.0), stage=np.zeros(n, int), grid=g)
    reader = dict(speed_mean=np.full(n, 20.0), speed_lo=np.full(n, 15.0), speed_hi=np.full(n, 25.0),
                  x_mean=np.full(n, 30.0), x_lo=np.full(n, 25.0), x_hi=np.full(n, 35.0), stage_pred=np.zeros(n, int),
                  grid_state=np.zeros((n, 12), np.int8), unfam=np.zeros(n), unfam_flag=np.zeros(n, bool))
    pixel = {}
    for r in cs.RULES:
        pixel[f"{r}_value"] = np.zeros(n, np.float32)
        pixel[f"{r}_applicable"] = np.zeros(n, bool)
        pixel[f"{r}_agree"] = np.ones(n, bool)
    dist = dict(psnr=np.full(n, 23.0, np.float32), lpips=np.full(n, 0.1, np.float32))
    return reader, true, pixel, dist


def test_reader_ok_and_wrong_each_quantity():
    r, t, p, d = make(5)
    r["speed_hi"][1] = 10.0                      # speed true outside
    r["x_lo"][2] = 31.0                          # x outside
    r["stage_pred"][3] = 2                       # stage wrong
    r["grid_state"][4, :3] = 1                   # 3 cells disagree (true empty)
    r["grid_state"][4, 5] = 2                    # can't tell is fine
    o = cs.cascade(r, t, p, d, dict(combine="reader_first", reader_wrong_rule="any", cells_tol=0))
    assert list(o["verdict"]) == [0, 1, 1, 1, 1] and np.all(o["level"] == 0)
    assert list(o["speed_ok"]) == [1, 0, 1, 1, 1] and list(o["x_ok"]) == [1, 1, 0, 1, 1]
    assert list(o["stage_ok"]) == [1, 1, 1, 0, 1] and list(o["n_cells_disagree"]) == [0, 0, 0, 0, 3]


def test_wrong_rules():
    r, t, p, d = make(4)
    r["speed_hi"][0] = 10.0                                   # one quantity
    r["speed_hi"][1] = 10.0; r["x_lo"][1] = 31.0              # two quantities
    r["stage_pred"][2] = 1                                    # stage only
    ag = cs.reader_agreement(r, t)
    assert list(cs.reader_wrong(ag, "any")) == [1, 1, 1, 0]
    assert list(cs.reader_wrong(ag, "stage_or_two_quantities")) == [0, 1, 1, 0]
    assert list(cs.reader_wrong(ag, "two_quantities")) == [0, 1, 0, 0]
    assert list(cs.reader_wrong(ag, "stage_only")) == [0, 0, 1, 0]
    o = cs.cascade(r, t, p, d, dict(reader_wrong_rule="stage_only"))
    assert list(o["verdict"]) == [0, 0, 1, 0]
    try:
        cs.reader_wrong(ag, "nope")
        assert False
    except ValueError:
        pass


def test_unfamiliar_falls_to_pixel_then_distance():
    r, t, p, d = make(6)
    r["unfam_flag"][:] = True
    r["stage_pred"][:] = 3                                     # reader would say wrong, but is ignored
    # 0: pixel wrong (one applicable rule disagrees); 1: all four applicable+agree -> ok;
    # 2: only 3 applicable -> pass to distance (lpips high -> wrong); 3: distance ok; 4: distance unknown; 5: psnr low -> wrong
    p["edges_applicable"][0] = True; p["edges_agree"][0] = False
    for k in cs.RULES:
        p[f"{k}_applicable"][1] = True
    for k in cs.RULES[:3]:
        p[f"{k}_applicable"][2] = True
    d["lpips"][:] = [0.1, 0.1, 0.3, 0.02, 0.1, 0.1]
    d["psnr"][:] = [23, 23, 23, 30, 23, 10]
    o = cs.cascade(r, t, p, d, dict(hud_in_verdict=True))     # M3-5a: legacy four-rule behaviour (hud report-only is the default)
    assert list(o["verdict"]) == [1, 0, 1, 0, 2, 1]
    assert list(o["level"]) == [1, 1, 2, 2, 3, 2]
    s = cs.summary(o)
    assert abs(s["decided_pixel"] - 2 / 6) < 1e-9 and abs(s["unknown"] - 1 / 6) < 1e-9 and s["decided_reader"] == 0


def test_missing_rule_keys_and_cfg_cutoffs():
    r, t, p, d = make(2)
    r["unfam_flag"][:] = True
    o = cs.cascade(r, t, {}, d, dict(lpips_hi=0.09))
    assert list(o["verdict"]) == [1, 1] and list(o["level"]) == [2, 2]


def test_completeness_and_records_json():
    r, t, p, d = make(3)
    o = cs.cascade(r, t, p, d)
    need = {"verdict", "level", "familiar", "unfam", "psnr", "lpips", "speed_ok", "x_ok", "stage_ok", "n_cells_disagree"}
    need |= {f"{k}_{s}" for k in cs.RULES for s in ("value", "applicable", "agree")}
    assert need <= set(o) and all(len(v) == 3 for v in o.values())
    assert o["verdict"].dtype == np.int8 and o["level"].dtype == np.int8
    recs = cs.records(o)
    assert len(recs) == 3
    json.dumps(recs)


def test_run_cascade_with_fakes(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("src.eval.pixel_rules")
    def check(gen, true, *a):
        n = len(gen)
        return {f"{r}_{s}": (np.zeros(n) if s == "value" else np.ones(n, bool)) for r in cs.RULES for s in ("value", "applicable", "agree")}
    fake.check = check
    monkeypatch.setitem(sys.modules, "src.eval.pixel_rules", fake)
    import src.eval
    monkeypatch.setattr(src.eval, "pixel_rules", fake, raising=False)
    r, t, p, d = make(2)
    class Ens:
        two_frame = False
        def raw_predict(self, x): return {}
    class Cal:
        def apply(self, raw): return r
    from src.eval import picture_distance as pdm
    monkeypatch.setattr(pdm, "distance", lambda g, tr, lp=None, batch=256: d)
    gen = np.zeros((2, 64, 64, 3), np.uint8)
    o = cs.run_cascade(gen, gen, t, Ens(), Cal())
    assert list(o["verdict"]) == [0, 0]
