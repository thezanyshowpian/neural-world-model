"""Synthetic Enduro-like 64x64 frames for the pixel-rule / corruption tests (no data needed)."""
import numpy as np

from src.eval import pixel_rules as pr


def make_frame(stage_row: int = 0, sprite_x: int = 32, bottom: int = 46, edge_off: int = 0, seed: int = 0) -> np.ndarray:
    """stage_row indexes pr.PALETTE_TABLE (sky, ground). Road: two 1-px grey lines from the apex (col 32,row 22) outward."""
    t = pr.PALETTE_TABLE[stage_row]
    f = np.zeros((64, 64, 3), np.uint8)
    f[:22] = t[:3]
    f[22:48] = t[3:6]
    f[:, :4] = 0
    for r in range(24, 48):
        half = (r - 22) * 0.9
        for sgn in (-1, 1):
            c = int(round(32 + sgn * half)) + edge_off
            if 6 <= c < 62:
                f[r, c] = np.clip(t[3:6].astype(int) + 90, 0, 255)
    f[bottom - 5:bottom + 1, sprite_x - 2:sprite_x + 3] = (190, 190, 190)       # grey car 5 wide, 6 tall
    f[48:] = 0
    rng = np.random.default_rng(seed)
    f[49:58, 16:48] = (150, 30, 30)
    f[49:58, 20:44] = rng.integers(0, 255, (9, 24, 3), dtype=np.uint8)           # "digits"
    return f
