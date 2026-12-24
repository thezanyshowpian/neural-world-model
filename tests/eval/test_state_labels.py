"""Tests for src/eval/state_labels.py. Synthetic tests are pure numpy; replay tests skip when data/ or the manifest is missing
(set NWM_DATA_ROOT to point at a data/ dir, e.g. the main checkout's)."""
import json
import os

import numpy as np
import pytest

from src.eval import state_labels as sl

VAL_EP = "adnan/scripted_v4/adnan_expert/adnan_expert-s9005-005.npz"


def _data_ok():
    root = sl.data_root()
    return os.path.exists(os.path.join(root, "splits", "m1_final.json")) and os.path.exists(os.path.join(root, VAL_EP))


needs_data = pytest.mark.skipif(not _data_ok(), reason="data/ or manifest missing")


def day_frame():
    f = np.zeros((210, 160, 3), np.uint8)
    f[:] = (0, 68, 0)                                       # ground colour everywhere (incl. x=8)
    f[52:154, 40:42] = (142, 142, 142)                      # left edge line
    f[52:154, 120:122] = (142, 142, 142)                    # right edge line
    return f


def test_blue_car_found_and_grey_line_excluded():
    f = day_frame()
    f[100:106, 80:90] = (66, 72, 200)
    b = sl.find_blobs(f, px=85.0)
    assert len(b) == 1
    assert (b[0]["x0"], b[0]["x1"], b[0]["y0"], b[0]["y1"]) == (80, 89, 100, 105)


def test_night_pink_pair_merged_and_edge_lines_excluded():
    f = np.zeros((210, 160, 3), np.uint8)
    f[52:154, 30:32] = (192, 192, 192)
    f[90:92, 70:71] = (184, 70, 162)
    f[90:92, 74:75] = (184, 70, 162)                        # lights 3 px apart
    b = sl.find_blobs(f, px=85.0)
    assert len(b) == 1 and b[0]["x0"] == 70 and b[0]["x1"] == 74 and b[0]["y0"] == 90


def test_player_sprite_and_hud_and_sky_excluded():
    f = day_frame()
    f[136:150, 80:90] = (192, 192, 192)                     # grey sprite
    f[140:142, 82:84] = (184, 70, 162)                      # even coloured pixels inside the sprite box are masked
    f[160:170, 20:60] = (200, 72, 72)                       # HUD rows
    f[10:20, 20:60] = (66, 72, 200)                         # sky
    assert sl.find_blobs(f, px=85.0) == []


def test_ground_colour_and_bands():
    f = day_frame()
    f[60:70, 20:150] = (20, 60, 0)                          # stripe of another ground colour at x=8 too
    f[60:70, :8] = (20, 60, 0)
    assert sl.find_blobs(f, px=85.0) == []
    assert [sl.band_of(d) for d in (1, 20, 21, 40, 41, 80, 81, 120, 121, 0)] == [0, 0, 1, 1, 2, 2, 3, 3, None, None]


def test_third_uses_road_edges():
    f = day_frame()
    left, right = sl.road_edges(f, px=85.0)
    assert left[100] == 40 and right[100] == 121
    assert sl.third_of(45, left, right, 100, 85.0)[0] == 0
    assert sl.third_of(80, left, right, 100, 85.0)[0] == 1
    assert sl.third_of(115, left, right, 100, 85.0)[0] == 2
    left[100] = right[100] = np.nan
    assert sl.third_of(80, left, right, 100, 85.0)[1] == "interp"
    assert sl.third_of(80, left * np.nan, right * np.nan, 100, 85.0)[1] == "player_fallback"


def test_label_frame_assignment_one_to_one():
    f = day_frame()
    f[100:106, 80:90] = (66, 72, 200)
    ram = np.zeros(128, np.uint8)
    ram[46] = 0
    # find a RAM slot byte/b59 combination whose cars_from_ram y lands near the blob: slot 2, b59=0 -> y = 150 - int(ybase)
    from src.data.policies.scripted.adnan import perception as per
    ram[per.SLOT0 + 2] = 150
    cars = per.cars_from_ram(ram)
    assert len(cars) == 1
    y = cars[0][1]
    f[:] = day_frame()
    top = int(round(y + sl.row_offset(y)))
    f[top:top + 6, 80:90] = (66, 72, 200)
    grid, cs, _ = sl.label_frame(f, ram, 0)
    assert cs[0]["confirmed"] and cs[0]["blob"][2] == top
    assert grid.sum() == 1 and grid.shape == (12,) and grid.dtype == bool
    # second RAM slot, no second blob -> rejected, never confirmed on the same blob
    ram[per.SLOT0 + 3] = 150
    grid, cs, _ = sl.label_frame(f, ram, 0)
    assert sum(c["confirmed"] for c in cs) <= 1
    assert all(c["reason"] for c in cs if not c["confirmed"])


@needs_data
def test_replay_equals_stored_and_grid_shapes():
    lab1 = sl.labels_for_episode(VAL_EP, every=1, max_steps=300)       # replay_iter asserts RAM + frames at every step
    assert lab1["t"].tolist() == list(range(301))
    assert lab1["car_grid"].shape == (301, 12) and lab1["car_grid"].dtype == bool
    lab7 = sl.labels_for_episode(VAL_EP, every=7, max_steps=300)
    assert lab7["t"].tolist() == list(range(0, 301, 7))
    from src.data import format as fmt
    ep = fmt.read_episode(sl.resolve(VAL_EP))
    for lab in (lab1, lab7):
        t = lab["t"]
        assert np.array_equal(lab["speed"], ep["ram_speed"][t])
        assert np.array_equal(lab["stage"], ep["stages"][t].astype(np.uint8))
        assert np.all(np.abs(lab["player_x"] - (85.09 - 0.571 * ep["ram_player_x"][t].astype(np.int8))) < 1e-3)
    assert np.array_equal(lab7["car_grid"], lab1["car_grid"][::7])
    assert len(lab1["cars"]) == 301


@needs_data
def test_hand_checked_frame_t180():
    """t=180 of s9005-005 (day): 3 RAM cars; blobs near x~70 (rows 118-125), ~95 (rows 100-105), ~105 (rows 77-79)."""
    lab = sl.labels_for_episode(VAL_EP, every=180, max_steps=180)
    assert lab["t"].tolist() == [0, 180]
    cs = lab["cars"][1]
    assert [c["slot"] for c in cs] == [1, 2, 4] and all(c["confirmed"] for c in cs)
    exp = {1: (70, 118, 125), 2: (95, 100, 105), 4: (105, 77, 79)}
    for c in cs:
        cx, ya, yb = exp[c["slot"]]
        assert abs(c["cx"] - cx) <= 6 and ya <= c["blob"][2] and c["blob"][3] <= yb
    # d = 143 - RAM y = 22, 39, 66 -> bands 1, 1, 2. Thirds checked against the picture (road edges at the blob rows:
    # slot1 u=0.25 left, slot2 u=0.52 centre; slot4 sits at u=0.30 of the road, right on the left/centre boundary -> accept either).
    assert [c["band"] for c in cs] == [1, 1, 2]
    assert [c["third"] for c in cs[:2]] == [0, 1]
    assert cs[2]["third"] in (0, 1)
    g = lab["car_grid"][1].astype(int).reshape(4, 3)
    assert g[1, 0] == 1 and g[1, 1] == 1 and g[2, cs[2]["third"]] == 1 and g.sum() == 3
