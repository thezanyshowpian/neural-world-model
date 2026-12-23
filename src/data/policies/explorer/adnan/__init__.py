"""Adnan explorer policies (crawler, wanderer, expert-anchored) and the recording driver."""
from .anchored import Anchored  # noqa: F401
from .balance import Balance, TrackBalance, YUVRAJ_REF, hold_len  # noqa: F401
from .styles import Held  # noqa: F401


def make_policy(kind, key_bias=None):
    """Pilot parameters (internal notes: anchA, crawler, wander)."""
    if kind == "anchored":
        return Anchored(eps=(0.10, 0.45), target=0.115, hi=40, cap=0.25, aimed=0.5, key_bias=key_bias)
    if kind == "crawler":
        return Held("crawler", target=0.115, hi=40, cap=0.2, vcap=(14, 40), vfloor=6, key_bias=key_bias)
    if kind == "wanderer":
        return Held("wanderer", stall_n=40, target=0.115, hi=40, cap=0.2, key_bias=key_bias)
    raise ValueError(f"unknown kind {kind!r}")
