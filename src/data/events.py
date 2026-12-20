"""Event detectors on one stored episode (no RAM). Definitions and validation: project/specs/dataset.md section 6.

detect_events(ep) -> {"overtakes"|"passed"|"crashes"|"braking"|"swerving": {"count": int, "idx": [step indices], "source": str}}
Step index t = the agent step whose action produced frames[t+1] (event start for runs).
Source "ram" is used for crash/brake/swerve when the episode carries `ram_speed` / `ram_player_x` (spec section 3); otherwise
"pixels" (crash: player sprite cue) or "actions" (brake, swerve: held keys). overtakes/passed always come from "reward".
"""
from __future__ import annotations

import numpy as np

BRAKE_ACTIONS = (4, 5, 6)
RIGHT_ACTIONS = (2, 5, 7)
LEFT_ACTIONS = (3, 6, 8)
BRAKE_MIN_STEPS = 3     # k: brake held >= 3 steps (0.2 s)
SWERVE_MIN_STEPS = 3    # same-direction steering held >= 3 steps (0.2 s)
CRASH_MIN_GAP = 6       # steps between two distinct crashes
SPRITE_ROWS = (40, 49)  # stored-frame rows where the player car sprite lives (64x64)
CRASH_DROP = 15          # RAM: speed falls >= 15 in one step (every such fall lands on speed 6)
BRAKE_RAM_MIN_STEPS = 3  # RAM: speed keeps falling for >= 3 steps (1-step gaps closed, speed > 6, not a crash)
SWERVE_RAM_UNITS = 4     # RAM: player x moves >= 4 units net over 4 steps (1 unit = 0.5 native px, so >= 2 px)
SWERVE_RAM_WINDOW = 4
SLOW_ROW, FAST_ROW = 47, 45  # sprite bottom row: 47 ~ speed 6 (crawl); 46 ~ speed 10-25; <= 45 ~ speed > 35


def runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, end) of maximal True runs of length >= min_len."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return [(int(s), int(e)) for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if e - s >= min_len]


def player_bottom_row(frames: np.ndarray) -> np.ndarray:
    """Bottom row of the player car sprite per frame (-1 if not found). The sprite sits lower on screen the slower the
    car goes (row 45 fast ... 47 crawling), which makes it a speed proxy readable from pixels."""
    r0, r1 = SPRITE_ROWS
    f = frames[:, r0:r1].astype(np.int16)
    bg = f[:, :, 5:6]  # ground colour left of the road
    m = np.abs(f - bg).sum(-1) > 50
    m[:, :, :12] = False
    m[:, :, 56:] = False
    m3 = m[:, :, :-2] & m[:, :, 1:-1] & m[:, :, 2:]  # horizontal run >= 3 px removes thin road lines
    anyr = m3.any(2)
    out = np.full(len(f), -1, np.int64)
    for r in range(r1 - r0 - 1, -1, -1):
        sel = (out == -1) & anyr[:, r]
        out[sel] = r + r0
    return out


def detect_crashes(frames: np.ndarray, actions: np.ndarray) -> list[int]:
    """Crash = the car abruptly falls from fast (sprite bottom row <= 45) to crawling (>= 47) within 2 frames, stays
    crawling >= 3 frames, with no brake action in the 3 steps before."""
    b = player_bottom_row(frames)
    T = len(actions)
    brake = np.isin(actions, BRAKE_ACTIONS)
    out: list[int] = []
    for i in range(2, T + 1):  # frame index i (step i-1 produced it)
        if b[i] < SLOW_ROW or b[i - 2:i].min() < 0 or b[i - 2:i].min() > FAST_ROW:
            continue
        if (b[i:i + 3] < SLOW_ROW).any() or (b[i - 2:i] < 0).any():
            continue
        if brake[max(0, i - 4):i].any():
            continue
        t = i - 1
        if not out or t - out[-1] >= CRASH_MIN_GAP:
            out.append(t)
    return out


def ram_player_x(raw: np.ndarray) -> np.ndarray:
    """RAM byte 46 is a signed offset (int8 view) that moves LEFT as it grows: x = -int8(byte), increasing = rightwards.
    1 unit = about 0.5 native px (slope fit against the native sprite position, corr 0.8 over 4 episodes)."""
    return -raw.astype(np.uint8).view(np.int8).astype(np.int64)


def ram_crashes(speed: np.ndarray) -> list[int]:
    """Speed falls >= CRASH_DROP in one step. A fall on the FINAL step of the series is excluded: it is the RAM reset at the
    end of an episode (speed -> 0; 29 of the 269 iter-1 'crashes', internal task probe), not a collision."""
    d = np.diff(speed.astype(np.int64))
    idx = [int(i) for i in np.nonzero(d <= -CRASH_DROP)[0]]
    return [i for i in idx if i != len(d) - 1]


def ram_braking(speed: np.ndarray) -> list[int]:
    s = speed.astype(np.int64)
    d = np.diff(s)
    dec = (d < 0) & (d > -CRASH_DROP) & (s[:-1] > 6)
    closed = dec.copy()
    closed[1:-1] |= dec[:-2] & dec[2:]
    return [a for a, b in runs(closed, BRAKE_RAM_MIN_STEPS)]


def ram_swerving(raw_x: np.ndarray) -> list[int]:
    x = ram_player_x(raw_x)
    dx = np.diff(x)
    dx[np.abs(dx) > 12] = 0   # wrap-around / glitches
    disp = np.convolve(dx, np.ones(SWERVE_RAM_WINDOW), "valid")
    out = []
    for sign in (1, -1):
        out += [a for a, b in runs(sign * disp >= SWERVE_RAM_UNITS, 1)]
    return sorted(out)


def detect_events(ep: dict) -> dict:
    a = np.asarray(ep["actions"]).astype(int)
    r = np.asarray(ep["rewards"])
    src = {}
    if "ram_speed" in ep:
        crashes, braking = ram_crashes(ep["ram_speed"]), ram_braking(ep["ram_speed"])
        src["crashes"] = src["braking"] = "ram"
    else:
        crashes = detect_crashes(ep["frames"], a)
        braking = [s for s, e in runs(np.isin(a, BRAKE_ACTIONS), BRAKE_MIN_STEPS)]
        src["crashes"], src["braking"] = "pixels", "actions"
    if "ram_player_x" in ep:
        swerving, src["swerving"] = ram_swerving(ep["ram_player_x"]), "ram"
    else:
        swerving = sorted(s for s, e in (runs(np.isin(a, RIGHT_ACTIONS), SWERVE_MIN_STEPS)
                                         + runs(np.isin(a, LEFT_ACTIONS), SWERVE_MIN_STEPS)))
        src["swerving"] = "actions"
    ev = {
        "overtakes": [int(i) for i in np.nonzero(r > 0)[0]],       # +1 per car passed
        "passed": [int(i) for i in np.nonzero(r < 0)[0]],          # -1: a car passed the player
        "crashes": crashes, "braking": braking, "swerving": swerving,
    }
    return {k: dict(count=len(v), idx=v, source=src.get(k, "reward")) for k, v in ev.items()}


def detect_events_pixels(ep: dict) -> dict:
    """Same as detect_events but ignoring any RAM arrays (used to validate the RAM-free fallback)."""
    return detect_events({k: v for k, v in ep.items() if not k.startswith("ram_")})
