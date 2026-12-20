import numpy as np
import pytest

from src.data import format as fmt
from src.data import record
from src.data.policies.scripted.adnan import knobs as K
from src.data.policies.scripted.adnan import tune as T

KN = dict(s=0.9, C=50, L=35, G=8, A=0.8, B=0.1, H=3, D=0.6, M=2, W=0.8, R=3)


@pytest.fixture(autouse=True)
def _hermetic_tuned_file(tmp_path, monkeypatch):
    """Never read the real tuned_ranges.json (AdnanExpert.reset / search_space load it when no ranges are given)."""
    monkeypatch.setattr(K, "TUNED_FILE", str(tmp_path / "no_tuned_ranges.json"))


SPEC = T.K.load_ranges("/nonexistent/spec_only.json")  # hermetic: spec ranges, never the tuned file

def metrics(**kw):
    m = dict(passes=100.0, crashes=5.0, shares=[1 / 9] * 9, speed=45.0, xoff=10.0, day2=0.0)
    m.update(kw)
    return m


def test_objective_clean():
    # brakes at 10 % (>= goal 4 %): bonus 40; passes 100 < 200: no day-2 bonus
    v, pen = T.objective_value("weaver", metrics(shares=[0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05]))
    assert v == pytest.approx(140.0) and sum(pen.values()) == 0


def test_crash_bands_and_penalties():
    assert [T.crash_band(p) for p in ("racer", "cautious", "novice", "weaver", "lanehugger", "wildcard")] == \
        [(5, 12), (0, 6), (6, 12), (3, 8), (3, 8), (3, 8)]
    crash = lambda p, c: T.objective_value(p, metrics(crashes=c))[1]["crash"]
    assert crash("racer", 4) == pytest.approx(20) and crash("racer", 5) == 0 and crash("racer", 12) == 0
    assert crash("racer", 14) == pytest.approx(40)
    assert crash("cautious", 0) == 0 and crash("cautious", 7) == pytest.approx(20)
    assert crash("novice", 5) == pytest.approx(20) and crash("novice", 12) == 0 and crash("novice", 13) == pytest.approx(20)
    for p in ("weaver", "lanehugger", "wildcard"):
        assert crash(p, 2) == pytest.approx(20) and crash(p, 3) == 0 and crash(p, 8) == 0 and crash(p, 10) == pytest.approx(40)


def test_share_floors():
    base = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    def low(**over):
        sh = list(base)
        for k, v in over.items():
            sh[int(k[1:])] = v
        return T.objective_value("novice", metrics(shares=sh))[1]["share_low"]
    assert low(a4=0.03) == 0 and low(a5=0.03) == 0 and low(a6=0.03) == 0     # 3 % is enough for each brake
    assert low(a4=0.0) == pytest.approx(600 * 0.03)                           # action 4 now has a 3 % floor (was 5 %)
    assert low(a5=0.02) == pytest.approx(600 * 0.01) and low(a6=0.02) == pytest.approx(600 * 0.01)
    assert low(a0=0.04) == pytest.approx(600 * 0.01) and low(a7=0.04) == pytest.approx(600 * 0.01)   # others keep 5 %
    sh = [0.5, 0.0, 0.1, 0.1, 0.1, 0.02, 0.02, 0.08, 0.08]
    pen = T.objective_value("novice", metrics(shares=sh))[1]
    assert pen["share_high"] == pytest.approx(600 * 0.15)
    assert pen["share_low"] == pytest.approx(600 * (0.05 + 0.01 + 0.01))


def test_brake_goal_bonus():
    sh = lambda b: [0.1, 0.1, 0.1, 0.1, b, b, b, 0.1, 0.1]
    assert T.W_BRAKE_GOAL == 40.0
    assert T.brake_bonus(dict(shares=sh(0.04))) == pytest.approx(40.0)
    assert T.brake_bonus(dict(shares=sh(0.10))) == pytest.approx(40.0)         # nothing beyond 4 %
    assert T.brake_bonus(dict(shares=sh(0.02))) == pytest.approx(20.0)
    assert T.brake_bonus(dict(shares=sh(0.0))) == 0.0
    mixed = [0.1] * 4 + [0.04, 0.02, 0.0] + [0.1] * 2
    assert T.brake_bonus(dict(shares=mixed)) == pytest.approx(40 * (1 + 0.5 + 0) / 3)
    v, _ = T.objective_value("weaver", metrics(shares=sh(0.04)))
    v0, _ = T.objective_value("weaver", metrics(shares=sh(0.03)))
    assert v - v0 == pytest.approx(10.0)


def test_day2_bonus_threshold():
    assert T.objective_value("weaver", metrics(passes=199.0))[0] - T.objective_value("weaver", metrics(passes=199.0, day2=1.0))[0] == 0
    lo = T.objective_value("weaver", metrics(passes=199.9))[0]
    hi = T.objective_value("weaver", metrics(passes=200.0))[0]
    assert hi - lo == pytest.approx(30.0 + 0.1)
    assert T.objective_value("weaver", metrics(passes=250.0, day2=0.0))[0] == T.objective_value("weaver", metrics(passes=250.0, day2=1.0))[0]


def test_signature_penalties():
    assert T.objective_value("racer", metrics(speed=30))[1]["signature"] == 150
    assert T.objective_value("racer", metrics(speed=40))[1]["signature"] == 0
    assert T.objective_value("lanehugger", metrics(xoff=3))[1]["signature"] == 150
    assert T.objective_value("lanehugger", metrics(xoff=5.5))[1]["signature"] == 0
    assert T.objective_value("novice", metrics(speed=1, xoff=0))[1]["signature"] == 0
    assert T.objective_value("cautious", metrics(shares=[0.2, 0.2, .2, .2, 0.0, 0.0, 0.0, .1, .1]))[1]["signature"] == 150
    assert T.objective_value("weaver", metrics(shares=[.3, .1, .1, .1, .1, .1, .1, .05, .05]))[1]["signature"] == 150


def test_search_space_and_suggest():
    import optuna
    space = T.search_space("lanehugger", SPEC)
    st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=1))
    got = []
    st.optimize(lambda t: got.append(T.suggest_knobs(t, space, T.FIXED_B_SIGN["lanehugger"])) or 0.0, n_trials=5)
    assert T.LANEHUGGER_B_SIGN == 1.0
    for t, k in zip(st.trials, got):
        assert 0.6 <= t.params["B"] <= 0.8 and "B_sign" not in t.params and k["B"] == t.params["B"]
    sp = T.search_space("racer", SPEC)
    st = optuna.create_study()
    seen = []
    st.optimize(lambda t: seen.append(T.suggest_knobs(t, sp)) or 0.0, n_trials=20)
    assert any(k["B"] < 0 for k in seen) and all(-0.3 <= k["B"] <= 0.3 for k in seen)
    assert all(isinstance(k["H"], int) and 2 <= k["H"] <= 4 for k in seen)
    assert T.stable_seed("racer") == T.stable_seed("racer") != T.stable_seed("novice")
    assert T.trial_seeds(2) == [1200, 1201, 1202]


def test_parity_with_record_episode(tmp_path):
    m = T.evaluate("racer", KN, [3, 4, 5], max_steps=200)
    path = record.record_episode(T.AdnanExpert(personality="racer", knobs=KN), 3, str(tmp_path), max_steps=200)
    ep = fmt.read_episode(path)
    assert m["actions"][0] == [int(a) for a in ep["actions"]] and len(m["actions"][0]) == 200
    assert m["episodes"][0]["passes"] == int((ep["rewards"] == 1).sum())
    m2 = T.evaluate("racer", KN, [3, 4, 5], max_steps=200)  # deterministic
    assert m2["actions"] == m["actions"] and m2["passes"] == m["passes"]


def test_prune_cb_called_once():
    calls = []
    T.evaluate("racer", KN, [1, 2, 3], max_steps=T.PRUNE_STEP + 5, prune_cb=lambda s, v: calls.append((s, v)))
    assert len(calls) == 1 and calls[0][0] == T.PRUNE_STEP


def fake_eval(personality, knobs, seeds, max_steps=3600, prune_cb=None):
    c = knobs["C"]
    return metrics(passes=float(c), crashes=4.0, shares=[1 / 9] * 9, speed=c, xoff=10.0, steps_per_s=1.0,
                   episodes=[dict(passes=float(c) + j) for j in range(len(seeds))])


def test_study_resumable_and_report(tmp_path):
    d = str(tmp_path)
    st = T.run("racer", trials=12, directory=d, ev=fake_eval, warm_from=None, ranges=SPEC)
    assert len(st.trials) == 12
    st = T.run("racer", trials=3, directory=d, ev=fake_eval, warm_from=None, ranges=SPEC)
    assert len(st.trials) == 15
    assert [t.number for t in st.trials] == list(range(15))
    lines = []
    T.report(("racer",), d, out=lines.append, tag="iter2", ranges=SPEC)
    text = "\n".join(lines)
    assert "importances" in text and "pareto" in text and "good-trial region" in text
    region, _ = T.good_region(st, T.search_space("racer", SPEC))
    lo, hi = T.search_space("racer", SPEC)["C"]
    assert lo <= region["C"][0] <= region["C"][1] <= max(hi, K.FULL_RANGES["C"][1])
    out = tmp_path / "tuned.json"
    T.write_ranges(("racer",), d, str(out), ranges=SPEC)
    got = K.load_ranges(str(out))
    assert set(got["racer"]) >= set(K.KNOB_NAMES)
    assert (tmp_path / "study_racer_iter2.db").exists() and not (tmp_path / "study_racer.db").exists()


def make_old_db(path, name, personality="racer", n=8, sign_lh=None):
    """Synthetic iter-1 db: n completed trials, value = C, params inside / outside the box."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name=name, storage=f"sqlite:///{path}", direction="maximize")
    sp = T.search_space(personality, SPEC)
    for i in range(n):
        d = {nm: optuna.distributions.FloatDistribution(lo, hi) for nm, (lo, hi) in sp.items() if lo < hi and nm not in K.INT_KNOBS}
        d.update({nm: optuna.distributions.IntDistribution(int(lo), int(hi)) for nm, (lo, hi) in sp.items() if lo < hi and nm in K.INT_KNOBS})
        params = {nm: (int(round(sp[nm][1])) if nm in K.INT_KNOBS else float(sp[nm][1])) for nm in d}
        params["C"] = sp["C"][0] + (sp["C"][1] - sp["C"][0]) * i / max(n - 1, 1)
        if sign_lh is not None:
            params["B_sign"] = sign_lh[i]
            d["B_sign"] = optuna.distributions.CategoricalDistribution([-1.0, 1.0])
        st.add_trial(optuna.trial.create_trial(params=params, distributions=d, value=float(i)))
    return st


def test_db_tag_isolation(tmp_path):
    d = str(tmp_path)
    make_old_db(str(tmp_path / "study_racer.db"), "adnan_racer", n=6)          # legacy iter-1 db
    st = T.run("racer", trials=2, directory=d, ev=fake_eval, warm_from=None, ranges=SPEC)   # iter2
    assert len(st.trials) == 2 and st.study_name == "adnan_racer_iter2"
    assert T.db_path("racer", d, "iter2").endswith("study_racer_iter2.db")
    assert len(T.load_study("racer", d, "iter2").trials) == 2
    old = T.load_study("racer", d, "iter1")                                    # legacy name is found with --tag iter1
    assert len(old.trials) == 6 and old.study_name == "adnan_racer"
    lines = []
    T.report(("racer",), d, out=lines.append, tag="iter1", ranges=SPEC)
    assert "[iter1]: 6 trials" in "\n".join(lines) and "best #5: value=5.0" in "\n".join(lines)   # stored values, not recomputed
    assert T.load_study("racer", str(tmp_path / "nothing"), "iter2") is None


def test_enqueue_from_synthetic_db(tmp_path):
    old = str(tmp_path / "old.db")
    make_old_db(old, "whatever", n=8)
    d = str(tmp_path / "new")
    seen = []
    def ev(personality, knobs, seeds, max_steps=3600, prune_cb=None):
        seen.append(knobs)
        return fake_eval(personality, knobs, seeds)
    st = T.run("racer", trials=7, directory=d, ev=ev, warm_from=old, ranges=SPEC)
    sp = T.search_space("racer", SPEC)
    top5 = [sp["C"][0] + (sp["C"][1] - sp["C"][0]) * i / 7 for i in (7, 6, 5, 4, 3)]
    assert [t.params["C"] for t in st.trials[:5]] == pytest.approx(top5)
    assert st.trials[5].params["C"] not in top5
    # a second run on the same study does not enqueue again
    st = T.run("racer", trials=1, directory=d, ev=ev, warm_from=old, ranges=SPEC)
    assert len(st.trials) == 8


def test_warm_params_clip_and_skip():
    import types
    sp = T.search_space("racer", SPEC)
    trial = lambda **p: types.SimpleNamespace(params=p)
    full = dict(s=0.9, C=60, L=30, G=8, A=0.9, B=0.1, H=3, D=0.5, M=1, W=0.85, R=3)
    p = T.warm_params(trial(**{**full, "C": 99.0, "H": 9}), sp)
    assert p["C"] == sp["C"][1] and p["H"] == sp["H"][1] and isinstance(p["H"], int)
    assert T.warm_params(trial(**{k: v for k, v in full.items() if k != "G"}), sp) is None
    lh = T.search_space("lanehugger", SPEC)
    lhp = dict(s=0.8, C=45, L=40, G=12, A=0.4, B=0.7, H=6, D=0.5, M=3, W=0.7, R=3)
    assert T.warm_params(trial(**lhp, B_sign=1.0), lh, 1.0)["B"] == 0.7
    assert T.warm_params(trial(**lhp, B_sign=-1.0), lh, 1.0) is None
    assert "B_sign" not in T.warm_params(trial(**lhp, B_sign=1.0), lh, 1.0)


def fake_make_env():
    class Env:
        def __init__(self):
            self.n = 0

        def reset(self, seed=None):
            self.n = 0
            return np.zeros((210, 160, 3), np.uint8), {"ram": np.zeros(128, np.uint8)}

        def step(self, a):
            self.n += 1
            return np.zeros((210, 160, 3), np.uint8), float(self.n % 40 == 0), self.n >= 120, False, {"ram": np.zeros(128, np.uint8)}

        def close(self):
            pass
    return Env()


def test_reeval_fake_env_and_write_ranges_out(tmp_path, monkeypatch):
    import functools, json
    d = str(tmp_path)
    T.run("racer", trials=6, directory=d, ev=fake_eval, warm_from=None, ranges=SPEC)
    ev = functools.partial(T.evaluate, make_env=fake_make_env, ranges=SPEC)
    lines = []
    data = T.reeval("racer", d, "iter2", top=3, n_seeds=2, ev=ev, ranges=SPEC, out=lines.append)
    assert len(data["rows"]) == 3 and all(len(r["seeds"]) == 2 for r in data["rows"])
    assert data["rows"][0]["seeds"] == [50000, 50001] and data["rows"][2]["seeds"] == [50200, 50201]
    r = data["rows"][0]
    assert r["passes_median"] == 3 and r["crashes_median"] == 0 and r["steps_per_s"] > 0
    want = T.objective_value("racer", dict(passes=r["passes_median"], crashes=r["crashes_median"], shares=r["shares"],
                                           speed=r["speed"], xoff=r["xoff"], day2=r["day2"]))[0]
    assert r["objective"] == pytest.approx(want)   # recomputed with objective_value
    assert (tmp_path / "reeval_racer_iter2.json").exists() and json.load(open(tmp_path / "reeval_racer_iter2.json"))["rows"]
    assert len(lines) >= 5
    # ranges from reeval: inside the search box, >= 3 trials kept
    sp = T.search_space("racer", SPEC)
    reg, kept = T.reeval_ranges(data, sp)
    assert len(kept) == 3
    for n, (a, b) in reg.items():
        assert sp[n][0] <= a <= b <= sp[n][1]
    # write-ranges --out leaves knobs.TUNED_FILE untouched
    fake_tuned = tmp_path / "tuned_default.json"
    monkeypatch.setattr(K, "TUNED_FILE", str(fake_tuned))
    out = tmp_path / "elsewhere.json"
    T.write_ranges(("racer",), d, str(out), from_reeval=True, ranges=SPEC)
    assert out.exists() and not fake_tuned.exists()
    assert set(json.load(open(out))["ranges"]["racer"]) == set(K.KNOB_NAMES)
    T.main(["write-ranges", "--personality", "racer", "--dir", d, "--out", str(tmp_path / "o2.json")])
    assert (tmp_path / "o2.json").exists() and not fake_tuned.exists()
    T.main(["write-ranges", "--personality", "racer", "--dir", d])        # default out -> knobs.TUNED_FILE (here the monkeypatched one)
    assert fake_tuned.exists()


def test_reeval_ranges_rule():
    sp = {"C": (36.0, 62.0), "H": (2, 8), "B": (0.0, 0.8)}
    def row(t, obj, c, h=4, b=0.1):
        return dict(trial=t, objective=obj, knobs=dict(C=c, H=h, B=b))
    rows = [row(0, 100, 50), row(1, 90, 54), row(2, 86, 40), row(3, 84, 60), row(4, -50, 36)]
    reg, kept = T.reeval_ranges(dict(rows=rows), sp)
    assert kept == [0, 1, 2]                                   # within 15 % of 100 is >= 85
    assert reg["C"] == pytest.approx((40 - 1.4, 54 + 1.4))     # widened 10 % of width 14
    rows = [row(0, 100, 50), row(1, 10, 54, b=-0.3), row(2, 5, 40), row(3, 1, 60)]
    reg, kept = T.reeval_ranges(dict(rows=rows), sp)
    assert kept == [0, 1, 2]                                   # < 3 close -> the 3 best
    assert reg["B"][0] >= 0 and reg["B"][1] <= 0.8 and reg["C"][1] <= 62
    neg = [row(0, -100, 50), row(1, -110, 45), row(2, -300, 40)]   # negative objectives: threshold best - 15 % |best|
    assert T.reeval_ranges(dict(rows=neg), sp)[1] == [0, 1, 2]     # fewer than 3 close -> 3 best


def test_knobs_from_params_sign():
    sp = T.search_space("lanehugger", SPEC)
    p = dict(s=0.8, C=45, L=40, G=12, A=0.4, B=0.7, H=6, D=0.5, M=3, W=0.7, R=3)
    assert T.knobs_from_params(p, sp, 1.0)["B"] == 0.7
    assert T.knobs_from_params({**p, "B_sign": -1.0}, sp, 1.0)["B"] == -0.7     # legacy iter-1 params
    assert isinstance(T.knobs_from_params(p, sp, 1.0)["H"], int)
