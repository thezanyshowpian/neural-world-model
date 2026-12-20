"""Smoke test for the internal task policy prototypes: 1 short episode per game."""
import numpy as np
import pytest

pytest.importorskip("ale_py")

from src.p1.policies.enduro import stage_label  # noqa: E402
from src.p1.policies.metrics import ahash8, phash16  # noqa: E402
from src.p1.policies.run import run_episode  # noqa: E402


@pytest.mark.parametrize("game,policy", [("riverraid", "scripted"), ("enduro", "scripted"), ("atlantis", "fire_rotation"),
                                         ("riverraid", "random_persist")])
def test_short_episode(game, policy):
    ep = run_episode((game, policy, 0, 60, 0))
    assert 1 <= ep["steps"] <= 60
    assert ep["n_ph16"] >= 1 and ep["n_ah8"] >= 1
    assert sum(ep["acts"].values()) == ep["steps"]


def test_metrics_and_stage_label():
    f = np.zeros((210, 160, 3), np.uint8)
    g = f.copy()
    g[:100] = 255
    assert phash16(f) != phash16(g) and len(ahash8(f)) == 8
    assert stage_label(((74, 74, 74), (0, 0, 0))) == "night"
    assert stage_label(((74, 74, 74), (74, 74, 74))) == "fog"
    assert stage_label(((45, 50, 184), (236, 236, 236))) == "snow"
