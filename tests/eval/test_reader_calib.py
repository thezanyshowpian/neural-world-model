"""Tests for src/eval/reader_calib.py and reader_report.py on synthetic raw dicts (CPU, tiny)."""
import os

import numpy as np
import pytest

from src.eval import reader_calib as rc
from src.eval import reader_report as rr

R, F = 3, 16


def synth(n, seed, shift=0.0, stage_p=None):
    """Synthetic ensemble output with stage-dependent noise (night/fog noisier) and informative features."""
    rng = np.random.default_rng(seed)
    stage = rng.choice(5, n, p=stage_p)
    noise = np.array([1.0, 1.5, 2.0, 4.0, 6.0])[stage]
    speed = rng.uniform(0, 60, n)
    x = rng.uniform(20, 140, n)
    grid = rng.random((n, 12)) < np.linspace(0.1, 0.5, 12)
    sp_pred = speed[None] + rng.normal(0, 1, (R, n)) * noise
    x_pred = x[None] + rng.normal(0, 1, (R, n)) * noise * 0.5
    lg = np.full((R, n, 5), -2.0)
    lg[:, np.arange(n), stage] = 2.0
    lg += rng.normal(0, 1.5, lg.shape)
    gl = np.where(grid, 1.0, -1.0)[None] * 1.2 + rng.normal(0, 1.5, (R, n, 12))
    base = rng.normal(0, 1, (R, n, F))
    feat = base + 3.0 * np.eye(5, F)[stage][None] + shift
    raw = dict(speed=sp_pred.astype(np.float32), x=x_pred.astype(np.float32), stage_logits=lg.astype(np.float32),
               grid_logits=gl.astype(np.float32), feat=feat.astype(np.float32))
    lab = dict(speed=speed, player_x=x, stage=stage, grid=grid)
    return raw, lab


@pytest.fixture(scope="module")
def fitted():
    rc_raw, rc_lab = synth(40000, 0)
    tr_raw, tr_lab = synth(4000, 1)
    cal = rc.fit(rc_raw, rc_lab, tr_raw["feat"], tr_lab)
    return cal


def test_conformal_quantile_level():
    s = np.arange(1, 100)                       # n=99, alpha .1 -> k=ceil(100*.9)=90
    assert rc.conf_quantile(s, 0.1) == 90
    assert rc.conf_quantile(np.arange(5), 0.1) == float("inf")


def test_interval_coverage_per_stage(fitted):
    raw, lab = synth(30000, 5)
    o = fitted.apply(raw, stage=lab["stage"])   # true-stage lookup = what the calibration guarantees
    for s in range(5):
        m = lab["stage"] == s
        for y, lo, hi in (("speed", "speed_lo", "speed_hi"), ("player_x", "x_lo", "x_hi")):
            cov = ((lab[y][m] >= o[lo][m]) & (lab[y][m] <= o[hi][m])).mean()
            assert abs(cov - 0.9) < 0.02, (s, y, cov)
        cov = o["stage_set"][m][:, :][np.arange(m.sum()), lab["stage"][m]].mean()
        assert abs(cov - 0.9) < 0.025, (s, cov)
    # widths grow with the noise
    w = [fitted.a["q_speed"][s] for s in range(5)]
    assert w[0] < w[3] < w[4]


def test_grid_set_semantics(fitted):
    raw, lab = synth(6000, 6)
    o = fitted.apply(raw, stage=lab["stage"])
    gs, st = o["grid_set"], o["grid_state"]
    assert gs.shape == (6000, 12, 2) and st.shape == (6000, 12)
    assert ((st == 0) == (gs[..., 0] & ~gs[..., 1])).all()
    assert ((st == 1) == (~gs[..., 0] & gs[..., 1])).all()
    assert ((st == 2) == (gs[..., 0] == gs[..., 1])).all()
    cov = np.take_along_axis(gs, lab["grid"][..., None].astype(int), -1)[..., 0].mean()
    assert abs(cov - 0.9) < 0.02, cov
    # confident cells give singleton sets, and a cell with p ~ .5 cannot be a confident singleton
    p = o["grid_p"]
    assert (st[p > 0.98] != 0).all()
    assert (st[p < 0.02] != 1).all()


def test_grid_fallback_for_rare_cells():
    raw, lab = synth(3000, 7)
    lab["grid"][:, 11] = False                  # a never-occupied cell -> < 30 positives everywhere
    cal = rc.fit(raw, lab, raw["feat"], lab)
    assert any(c == 11 for _, c, _, _ in cal.meta["grid_fallback"])
    assert all(cal.a["q_grid"][s, 11] == cal.meta["q_grid_stage_pooled"][s] for s in range(5))


def test_mahalanobis_separates_shift_and_cutoff(fitted):
    raw, lab = synth(6000, 8)
    o = fitted.apply(raw)
    under = (~o["unfam_flag"]).mean()
    assert 0.985 < under <= 1.0                  # fresh real-like data stays under the 99th percentile cutoff (+- sampling)
    raw2, _ = synth(2000, 9, shift=2.0)
    assert fitted.apply(raw2)["unfam_flag"].mean() > 0.95
    rng = np.random.default_rng(0)
    raw3, _ = synth(2000, 10)
    raw3["feat"] = rng.normal(0, 3, raw3["feat"].shape).astype(np.float32)
    assert fitted.apply(raw3)["unfam_flag"].mean() > 0.95


def test_cutoff_is_99th_percentile_of_calib():
    raw, lab = synth(5000, 11)
    tr, trl = synth(3000, 12)
    cal = rc.fit(raw, lab, tr["feat"], trl)
    pred = rc.ensemble_mean(raw)["stage_pred"]
    u = rc.maha_scores(raw["feat"], pred, cal.a["mu"], cal.a["prec"])
    for s in range(5):
        k = pred == s
        if k.sum() >= rc.MIN_UNFAM_N:
            assert np.isclose(cal.a["cutoff"][s], np.percentile(u[k], 99))
            assert abs((u[k] > cal.a["cutoff"][s]).mean() - 0.01) < 0.01
    assert np.isclose(cal.meta["unfam_cutoff_pooled"], np.percentile(u, 99))


def test_save_load_roundtrip(fitted, tmp_path):
    fitted.save(str(tmp_path), extra_meta=dict(manifest=dict(version="x")))
    c2 = rc.Calib.load(str(tmp_path))
    raw, _ = synth(200, 13)
    a, b = fitted.apply(raw), c2.apply(raw)
    for k in ("speed_lo", "x_hi", "unfam", "grid_state", "stage_set"):
        assert np.allclose(a[k], b[k])
    assert c2.meta["manifest"]["version"] == "x"


class FakeEns:
    """Maps frame content to a deterministic synthetic raw dict (tiny, CPU)."""
    two_frame = False

    def raw_predict(self, frames, prev=None, batch=512):
        n = len(frames)
        seed = int(np.asarray(frames[:1]).sum()) % 1000
        raw, _ = synth(n, seed)
        return raw


def test_report_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("NWM_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(rr, "other_game_frames", lambda n, seed=0: (np.zeros((0, 64, 64, 3), np.uint8), {}, {"Pong": "no rom"}))
    rng = np.random.default_rng(0)

    def role(n, seed):
        _, lab = synth(n, seed)
        return (rng.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8), None, lab)

    data = dict(train=role(300, 1), calib=role(400, 2), test=role(300, 3))
    res = rr.make_report("unused", str(tmp_path / "rep"), data=data, ensemble=FakeEns(), calib_dir=str(tmp_path / "cal"),
                         ood_n=40, copy_md=str(tmp_path / "tables.md"), time_devices=("given",))
    assert set(res["per_group"]) == {"all", *rr.STAGES}
    assert res["per_group"]["all"]["n"] == 300
    assert "other_ale_games" in res["off_distribution"] and "Pong" in res["off_distribution"]["other_ale_games"]["games_failed"]
    assert os.path.exists(tmp_path / "rep" / "report.json") and os.path.exists(tmp_path / "tables.md")
    assert os.path.exists(tmp_path / "cal" / "calib.npz")
    assert "stage-set cov" in (tmp_path / "tables.md").read_text()


# ---- v2 (ticket p4-m3-1b-3) ----------------------------------------------------------------------
def synth_rare(n, seed):
    """Imbalanced grid: cell c is occupied with prob 0.03 (rare) .. 0.5, so one shared q is dominated by the empty class."""
    raw, lab = synth(n, seed)
    rng = np.random.default_rng(seed + 100)
    grid = rng.random((n, 12)) < np.linspace(0.03, 0.5, 12)
    raw["grid_logits"] = (np.where(grid, 1.0, -1.0)[None] * 1.0 + rng.normal(0, 1.5, (R, n, 12))).astype(np.float32)
    lab["grid"] = grid
    return raw, lab


def test_mondrian_per_label_coverage_on_imbalanced_data():
    craw, clab = synth_rare(60000, 20)
    tr, trl = synth(3000, 21)
    cal2 = rc.fit(craw, clab, tr["feat"], trl, calib_version="v2")
    raw, lab = synth_rare(40000, 22)
    for cal, mondrian in ((cal2, True),):
        o = cal.apply(raw, stage=lab["stage"])
        g = lab["grid"]
        cov = np.take_along_axis(o["grid_set"], g[..., None].astype(int), -1)[..., 0]
        pos, neg = cov[g].mean(), cov[~g].mean()
        if mondrian:
            assert abs(pos - 0.9) < 0.02 and abs(neg - 0.9) < 0.02, (pos, neg)
    assert cal2.meta["calib_version"] == "v2"
    # stage in v2 is a one-hot top answer
    o = cal2.apply(raw)
    assert (o["stage_set"].sum(-1) == 1).all() and o["stage_set"][np.arange(len(o["stage_pred"])), o["stage_pred"]].all()


def test_mondrian_pooling_fallback_and_roundtrip(tmp_path):
    raw, lab = synth_rare(4000, 23)
    lab["grid"][:, 11] = False                       # never occupied: (s, 11, present) must pool inside the stage
    tr, trl = synth(500, 24)
    cal = rc.fit(raw, lab, tr["feat"], trl, calib_version="v2")
    pooled = cal.meta["grid_mondrian_pooled"]
    assert any(s == 0 and c == 11 and y == 1 for s, c, y, _, _ in pooled)
    for s in range(5):
        k = lab["stage"] == s
        sel = lab["grid"][k]
        sc = np.where(lab["grid"], 1 - rc.ensemble_mean(raw)["grid_p"], rc.ensemble_mean(raw)["grid_p"])[k]
        q_pool = rc.conf_quantile(sc[sel], 0.1)      # all present entries of that stage, over the cells
        assert np.isclose(cal.a["q_grid_lab"][s, 11, 1], q_pool)
        assert cal.meta["n_grid_label_counts"][s][11][1] == 0
    # cells with enough data are NOT pooled
    assert not any(c == 5 and y == 0 for _, c, y, _, _ in pooled)
    cal.save(str(tmp_path))
    c2 = rc.Calib.load(str(tmp_path))
    assert np.array_equal(cal.apply(raw)["grid_state"], c2.apply(raw)["grid_state"])


def test_v1_flag_reproduces_previous_behaviour():
    raw, lab = synth(3000, 25)
    tr, trl = synth(500, 26)
    a = rc.fit(raw, lab, tr["feat"], trl)                              # default
    b = rc.fit(raw, lab, tr["feat"], trl, calib_version="v1")
    assert "q_grid_lab" not in a.a and set(a.a) == set(b.a)
    for k in a.a:
        assert np.array_equal(a.a[k], b.a[k])
    o = a.apply(raw)
    assert o["stage_set"].shape == (3000, 5) and (o["stage_set"].sum(-1) != 1).any()     # a real conformal set, not one-hot
    # v1 grid rule: one q per (stage, cell) shared by both labels
    pg = o["grid_p"]
    q = a.a["q_grid"][o["stage_used"]]
    assert np.array_equal(o["grid_set"][..., 1], (1 - pg) <= q) and np.array_equal(o["grid_set"][..., 0], pg <= q)


def test_bootstrap_interval_sanity():
    rng = np.random.default_rng(0)
    E, per = 40, 30
    ep = np.repeat(np.arange(E), per)
    ep_rate = rng.uniform(0.5, 0.9, E)                      # episode-level heterogeneity
    num = (rng.random(E * per) < ep_rate[ep]).astype(float)
    den = np.ones(E * per)
    r = rr.episode_bootstrap_share(num, den, ep, 1000, seed=1)
    assert r["lo"] < r["point"] < r["hi"] and np.isclose(r["point"], num.mean())
    # clustered resampling is wider than the naive iid binomial interval
    naive = 1.96 * np.sqrt(num.mean() * (1 - num.mean()) / len(num))
    assert (r["hi"] - r["lo"]) / 2 > naive
    # all-ones -> degenerate interval; deterministic by seed
    r1 = rr.episode_bootstrap_share(den, den, ep, 200)
    assert r1["lo"] == r1["hi"] == 1.0
    assert rr.episode_bootstrap_share(num, den, ep, 300, seed=3) == rr.episode_bootstrap_share(num, den, ep, 300, seed=3)
    # denominators differ per frame (present cells): ratio of sums
    d2 = rng.integers(1, 5, E * per).astype(float)
    n2 = d2 * 0.5
    assert np.isclose(rr.episode_bootstrap_share(n2, d2, ep, 100)["point"], 0.5)


def test_pass_rule():
    ok = lambda p, lo, hi: dict(point=p, lo=lo, hi=hi)
    assert rr.cell_pass("speed_cov", ok(0.89, 0.85, 0.93))                 # in band
    assert rr.cell_pass("speed_cov", ok(0.93, 0.89, 0.97))                 # outside band, interval contains 90
    assert not rr.cell_pass("speed_cov", ok(0.93, 0.925, 0.97))
    assert rr.cell_pass("unfam_under", ok(0.995, 0.99, 1.0))
    assert rr.cell_pass("unfam_under", ok(0.985, 0.97, 0.995))
    assert not rr.cell_pass("unfam_under", ok(0.985, 0.97, 0.9899))
    assert rr.cell_pass("cant_tell", ok(0.5, 0, 1)) is None


def test_report_v2_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("NWM_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(rr, "other_game_frames", lambda n, seed=0: (np.zeros((0, 64, 64, 3), np.uint8), {}, {}))
    rng = np.random.default_rng(0)

    def role(n, seed, eps=0):
        _, lab = synth(n, seed)
        if eps:
            lab["ep"] = np.repeat(np.arange(eps), n // eps)[:n]
        return (rng.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8), None, lab)

    data = dict(train=role(300, 1), calib=role(400, 2), calib5=role(900, 4), test=role(300, 3, eps=10))
    res = rr.make_report("unused", str(tmp_path / "rep"), data=data, ensemble=FakeEns(), calib_dir=str(tmp_path / "cal"),
                         ood_n=40, copy_md=str(tmp_path / "t2.md"), time_devices=(), calib_version="v2", with_v1=True,
                         boot_reps=50, v1_calib_dir=str(tmp_path / "cal1"))
    assert res["calib_version"] == "v2" and res["calib_role"] == "calib5" and res["calib_meta"]["n_calib"] == 900
    assert res["v1"]["calib_meta"]["n_calib"] == 400 and res["v1"]["calib_meta"]["calib_version"] == "v1"
    for r in (res, res["v1"]):
        assert set(r["bootstrap"]["cells"]) == {"all", *rr.STAGES} and r["pass_rule"]["verdict"] in ("PASS", "FAIL")
        assert 0 <= r["bootstrap"]["cells"]["all"]["grid_present"]["point"] <= 1
    assert "pass / fail per cell" in (tmp_path / "t2.md").read_text()
    assert os.path.exists(tmp_path / "cal1" / "calib.npz")
