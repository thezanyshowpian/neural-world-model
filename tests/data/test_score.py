import numpy as np
import pytest

from src.data import format as fmt
from src.data.events import detect_events, detect_events_pixels, ram_player_x, runs
from src.data.score import HEADER, collect, drop_threshold, main, report, row, score_folder
from src.data.sensitivity import TinyNet, action_sensitivity, n_params


def make_ep(folder, name, T=40, stage_plan=(0,), seed=0, size=64, ram=None, policy="pol"):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, (T + 1, size, size, 3), dtype=np.uint8)
    st = np.zeros(T + 1, np.int8)
    for s, c in zip(stage_plan, np.array_split(np.arange(T + 1), len(stage_plan))):
        st[c] = s
    acts = rng.integers(0, 9, T)
    rew = np.zeros(T)
    rew[[5, 9]] = 1
    rew[12] = -1
    p = f"{folder}/{policy}/{name}.npz"
    kw = dict(ram_speed=ram[0], ram_player_x=ram[1]) if ram is not None else {}
    fmt.write_episode(p, frames, acts, rew, st, False, True, name, policy, seed, fmt.default_settings(size=size), **kw)
    return p


@pytest.fixture
def folder(tmp_path):
    for i in range(5):
        make_ep(str(tmp_path), f"pol-s{i}-{i:03d}", stage_plan=[(0, 1), (0, 2), (3,), (0, 4), (0,)][i], seed=i)
    return str(tmp_path)


def test_runs():
    assert runs([0, 1, 1, 1, 0, 1, 1], 3) == [(1, 4)]
    assert runs([1, 1, 1], 3) == [(0, 3)] and runs([], 1) == []


def test_events_synthetic():
    T = 40
    a = np.zeros(T, np.int64)
    a[3:7] = 4      # brake x4 -> 1 event
    a[10:12] = 4    # too short
    a[20:25] = 7    # right steer
    a[30:34] = 3    # left steer
    r = np.zeros(T)
    r[[1, 2]] = 1
    r[8] = -1
    frames = np.zeros((T + 1, 64, 64, 3), np.uint8)
    ev = detect_events(dict(actions=a, rewards=r, frames=frames))
    assert ev["overtakes"]["idx"] == [1, 2] and ev["passed"]["count"] == 1
    assert ev["braking"]["idx"] == [3] and ev["swerving"]["idx"] == [20, 30]
    assert ev["crashes"]["count"] == 0


def test_crash_detector_on_synthetic_sprite():
    T = 30
    frames = np.zeros((T + 1, 64, 64, 3), np.uint8)
    frames[..., :, :] = (0, 80, 0)
    for t in range(T + 1):
        bottom = 44 if t < 15 else 47   # sprite drops from fast to crawling at frame 15
        frames[t, bottom - 2:bottom + 1, 30:33] = 255
    ev = detect_events(dict(actions=np.ones(T, int), rewards=np.zeros(T), frames=frames))
    assert ev["crashes"]["count"] == 1 and abs(ev["crashes"]["idx"][0] - 14) <= 1
    brake = np.ones(T, int)
    brake[10:15] = 4
    assert detect_events(dict(actions=brake, rewards=np.zeros(T), frames=frames))["crashes"]["count"] == 0


def test_model_size():
    assert 80_000 < n_params(TinyNet()) < 120_000


def test_sensitivity_tiny_and_deterministic(folder):
    from src.data.loader import find_episodes
    ps = find_episodes(folder)
    a = action_sensitivity(ps, steps=3, n_eval=64, max_train_eps=2, max_test_eps=1)
    b = action_sensitivity(ps, steps=3, n_eval=64, max_train_eps=2, max_test_eps=1)
    assert set(a) >= {"psnr_true", "psnr_shuffled", "drop_db", "steps", "seconds"}
    assert a["psnr_true"] == b["psnr_true"] and a["drop_db"] == b["drop_db"] and a["steps"] == 3


def test_score_cli_and_missing_stage(folder, tmp_path, capsys):
    out = str(tmp_path / "board.md")
    main([folder, "--quick", "--steps", "3", "--name", "t", "--out", out, "--device", "cpu"])
    txt = capsys.readouterr().out
    for k in ("[1]", "[2]", "[3]", "[4]", "[5]", "[6]"):
        assert k in txt
    md = open(out).read()
    assert md.startswith(HEADER.split("\n")[0]) and "| t |" in md
    r = collect(__import__("src.data.loader", fromlist=["x"]).find_episodes(folder))
    assert r["stage_pct"].shape == (5,) and r["frames"] == 5 * 40
    assert r["events"]["overtakes"] == 10 and r["events"]["passed"] == 5


def test_single_episode_folder(tmp_path):
    make_ep(str(tmp_path), "pol-s0-000", T=30)
    r = score_folder(str(tmp_path), quick=True, steps=2)
    assert "[6]" in report(r) and row(r).count("|") == 14


def test_missing_stages_handled(tmp_path):
    for i in range(3):
        make_ep(str(tmp_path), f"pol-s{i}-{i:03d}", seed=i)  # day only
    r = score_folder(str(tmp_path), quick=True, steps=2)
    txt = report(r)
    assert txt.count("MISSING") == 4 and r["split"]["stages_present"] == ["day"]


def test_ram_events_preferred_when_present():
    T = 40
    speed = np.full(T + 1, 50, np.uint8)
    speed[10:] = 6                       # one crash at step 9 (drop 44)
    speed[20:26] = [6, 8, 10, 12, 14, 16]  # recover
    speed[30:] = [40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20]  # slow decel >= 3 steps = braking from step 30
    x = np.zeros(T + 1, np.int8)
    x[15:20] = [-1, -2, -3, -4, -5]      # moves right (x = -int8): net +4.. over 4 steps
    ep = dict(actions=np.ones(T, int), rewards=np.zeros(T), frames=np.zeros((T + 1, 64, 64, 3), np.uint8),
              ram_speed=speed, ram_player_x=x.view(np.uint8))
    ev = detect_events(ep)
    assert ev["crashes"]["idx"] == [9] and ev["crashes"]["source"] == "ram"
    assert ev["braking"]["source"] == "ram" and ev["braking"]["idx"] == [30]
    assert ev["swerving"]["source"] == "ram" and ev["swerving"]["count"] >= 1
    px = detect_events_pixels(ep)
    assert px["crashes"]["source"] == "pixels" and px["swerving"]["source"] == "actions" and px["swerving"]["count"] == 0
    assert list(ram_player_x(np.array([255, 1], np.uint8))) == [1, -1]


def test_duplicates_counted_once_and_threshold(tmp_path):
    p = make_ep(str(tmp_path), "pol-s0-000", seed=0)
    ep = fmt.read_episode(p)
    fmt.write_episode(str(tmp_path / "pol" / "pol-s1-001.npz"), ep["frames"], ep["actions"], ep["rewards"], ep["stages"],
                      False, True, "pol-s1-001", "pol", 1, ep["settings"])
    make_ep(str(tmp_path), "pol-s2-002", seed=2)
    r = collect(__import__("src.data.loader", fromlist=["x"]).find_episodes(str(tmp_path)))
    assert r["n_files"] == 3 and r["n_episodes"] == 2 and r["n_duplicates"] == 1 and r["frames"] == 80
    assert drop_threshold(True) >= 0.5


def test_brake_action_target_is_3_percent():
    from src.data import score
    assert [score.action_target(i) for i in range(9)] == [5.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 5.0, 5.0]
