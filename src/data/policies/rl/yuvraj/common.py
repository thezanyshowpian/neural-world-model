"""Observation used by BOTH training and recording (must stay identical)."""
import numpy as np
from PIL import Image


def gray84(native: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(native).convert("L").resize((84, 84), Image.BILINEAR), dtype=np.uint8)
