"""live_manifest(): the M3 stages fall back to the shipped team split when the
local runs/m3/reader/m1_final.live.json is absent (as in the Kaggle scoring kit)."""
import os

from src.eval.reader_calib import live_manifest


def test_falls_back_to_team_split(tmp_path, monkeypatch):
    monkeypatch.setenv("NWM_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("NWM_DATA_ROOT", str(tmp_path / "data"))
    assert live_manifest() == os.path.join(str(tmp_path / "data"), "splits", "m1_final.json")


def test_prefers_live_copy_when_present(tmp_path, monkeypatch):
    live = tmp_path / "runs" / "m3" / "reader" / "m1_final.live.json"
    live.parent.mkdir(parents=True)
    live.write_text("{}")
    monkeypatch.setenv("NWM_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("NWM_DATA_ROOT", str(tmp_path / "data"))
    assert live_manifest() == str(live)
