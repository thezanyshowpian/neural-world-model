"""Noisy explorer (Yuvraj): situations, policy, report. Needs no ROM and no trained network."""
import glob
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
from src.data import format as fmt
from src.data import record as rec
from src.data.policies.explorer.yuvraj import policy, report, situations as sit


def frame(t=0):
    o = np.zeros((210, 160, 3), np.uint8)
    o[:] = (50, 100, 50)
    o[:100] = (100, 150, 200)
    o[150, (t * 3) % 150:(t * 3) % 150 + 8] = 255
    return o


def ram(t=0, speed=None):
    r = np.zeros(128, np.uint8)
    r[22], r[46], r[49] = (30 + t % 20) if speed is None else speed, (t * 5) % 256, 255
    return r


class FakeEnv:
    class action_space:
        n = 9

    def __init__(self, n=80):
        self.n, self.ale = n, self

    def getRAM(self):
        return ram(self.t)

    def reset(self, seed=None):
        self.t = 0
        return frame(0), {}

    def step(self, a):
        self.t += 1
        return frame(self.t), float(a == 1), self.t >= self.n, False, {}

    def close(self):
        pass


def make(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return policy.make()


def drive(p, seed, steps=600):
    p.reset(seed)
    return [p.act(frame(t), {"ram": ram(t)}) for t in range(steps)]


def test_box_index_and_names_are_unique():
    names = {sit.box_name(i) for i in range(sit.N_BOX)}
    assert len(names) == sit.N_BOX == 135 and sit.N_CELL == 1215
    assert sit.box_index((4, 2, 2, 2)) == sit.N_BOX - 1 and sit.box_index((0, 0, 0, 0)) == 0


def test_box_parts_from_ram():
    p, speed, px = sit.box_parts(frame(), ram(0, speed=45))
    assert speed == 45 and p[1] == 2 and p[2] == 1 and p[3] == 0      # fast, centred (offset 0), no car in the RAM slots


def test_tracker_counts_each_run_once():
    tr = sit.Tracker()
    p = (0, 0, 1, 0)
    for _ in range(25):                                   # 25 steps at speed 6 = one standing-still run
        tr.update(p, 6, 0)
    tr.update(p, 40, 1)
    for _ in range(12):
        tr.update(p, 6, 0)
    assert tr.rare["standing_still"] == 2 and sum(tr.cells) == 38 and tr.cells[sit.box_index(p) * 9 + 0] == 37
    tr2 = sit.Tracker()
    for _ in range(5):
        tr2.update((0, 2, 1, 0), 40, 4)                   # brake held at speed 40, no car: one brake-at-speed run
    assert tr2.rare["brake_at_speed"] == 1


@pytest.mark.parametrize("env", [{"YE_KIND": "pure", "YE_STYLE": "drunk"}, {"YE_KIND": "pure", "YE_STYLE": "brake"},
                                 {"YE_KIND": "pure", "YE_STYLE": "mixed"}])
def test_pure_styles_use_every_key_and_hold_them(monkeypatch, env):
    acts = drive(make(monkeypatch, **env), 3, 3000)
    assert set(acts) == set(range(9))
    changes = sum(a != b for a, b in zip(acts, acts[1:]))
    assert changes < len(acts) / 2                        # keys are held, not flickering


def test_pure_is_deterministic_and_varies_with_seed(monkeypatch):
    p = make(monkeypatch, YE_KIND="pure")
    a, b, c = drive(p, 5), drive(p, 5), drive(p, 6)
    assert a == b and a != c


def test_need_table_shifts_the_keys(monkeypatch, tmp_path):
    need = {"key_need": [0, -1, 0, 0, 1, 1, 1, -1, -1], "cell_need": [0.0] * sit.N_CELL, "rare_need": {}}
    f = tmp_path / "t.json"
    f.write_text(json.dumps(need))
    base = np.bincount(drive(make(monkeypatch, YE_KIND="pure", YE_STYLE="mixed"), 1, 4000), minlength=9)
    steered = np.bincount(drive(make(monkeypatch, YE_KIND="pure", YE_STYLE="mixed", YE_TARGET_FILE=str(f)), 1, 4000), minlength=9)
    assert steered[[4, 5, 6]].sum() > base[[4, 5, 6]].sum() and steered[[1, 7, 8]].sum() < base[[1, 7, 8]].sum()


def test_anchored_follows_the_driver_most_of_the_time(monkeypatch):
    p = make(monkeypatch, YE_KIND="anchored", YE_LEAD="expert", YE_EPS="0.1")
    acts = drive(p, 2, 800)
    assert set(acts) <= set(range(9)) and p.bursts[0] > 0
    assert p.describe()["anchor"]["lead"] == "expert"


def test_record_round_trip_keeps_live_counters(monkeypatch, tmp_path):
    p = make(monkeypatch, YE_KIND="pure", YE_GROUP="t")
    path = rec.record_episode(p, 4, str(tmp_path), track="explorer_yuvraj", env=FakeEnv(80))
    style = json.loads(str(np.load(path)["settings"]))["extra"]["policy_style"]
    assert sum(style["cells"]) == 80 and set(style["rare"]) == set(sit.RARE) and style["kind"] == "pure"


def test_report_reads_cells_and_writes_the_target_table(monkeypatch, tmp_path):
    data = tmp_path / "d"
    for i in range(3):
        rec.record_episode(make(monkeypatch, YE_KIND="pure", YE_GROUP="t"), i, str(data), track="x", env=FakeEnv(80), index=i)
    r = report.cheap(str(data), str(tmp_path / "out"), baselines=[])
    assert r["episodes"] == 3 and abs(sum(r["key_pct"]) - 100) < 1e-6 and r["kinds"]["pure"] == 3
    t = json.load(open(tmp_path / "out" / "target.json"))
    assert len(t["key_need"]) == 9 and len(t["cell_need"]) == sit.N_CELL and set(t["rare_need"]) == set(report.RARE_ALL)
    assert not r["checks"]["2 hours >= 3.8"]            # three tiny episodes are far from 4 hours
