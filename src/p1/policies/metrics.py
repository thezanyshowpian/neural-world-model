"""State-coverage metrics.

phash16: perceptual hash of a frame = 16x16 grayscale block-mean downsample of the 210x160 frame
(cropped to the 208x160 playfield+HUD, 13x10 blocks), then quantised to 8 levels (value>>5);
the hash is the bytes of that 16x16 array. Coverage = number of distinct hashes in an episode
set (and across episodes: union). ahash8: coarser 64-bit average hash of the 8x8 version
(bit = block > mean). The 16x16 hash is deliberately fine (scrolling makes many states);
the 8x8 average hash is the coarse "distinct scene layouts" number.
"""
from __future__ import annotations

import numpy as np


def gray16(obs: np.ndarray) -> np.ndarray:
    g = obs[:208].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return g.reshape(16, 13, 16, 10).mean((1, 3))


def phash16(obs: np.ndarray) -> bytes:
    return (gray16(obs).astype(np.uint8) >> 5).tobytes()


def ahash8(obs: np.ndarray) -> bytes:
    g = gray16(obs).reshape(8, 2, 8, 2).mean((1, 3))
    return np.packbits(g > g.mean()).tobytes()
