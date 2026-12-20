"""Episode file format (version 1). See project/specs/dataset.md. Single source of truth for
constants, resizing, stage mapping and read/write/validate of one-episode .npz files."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

VERSION = 2  # 2 = version 1 + optional RAM arrays; readers accept 1 and 2
SUPPORTED_VERSIONS = (1, 2)
OPTIONAL_RAM_KEYS = ("ram_speed", "ram_player_x")  # (T+1,) uint8 each, only when recorded with ALE RAM access
ENV_ID = "ALE/Enduro-v5"
FRAMESKIP = 4
REPEAT_ACTION_PROB = 0.0
N_ACTIONS = 9
ACTION_NAMES = ["NOOP", "FIRE", "RIGHT", "LEFT", "DOWN", "DOWNRIGHT", "DOWNLEFT", "RIGHTFIRE", "LEFTFIRE"]
SIZE = 64
STAGE_NAMES = ["day", "snow", "dusk", "night", "fog"]
STEPS_PER_SECOND = 15.0  # 60 fps / frameskip 4


def stage_code(native_obs: np.ndarray) -> int:
    """Stage code of a NATIVE 210x160x3 frame ('dusk/dawn' -> dusk)."""
    from src.p1.policies.enduro import stage_label, stage_palette
    lab = stage_label(stage_palette(native_obs))
    return STAGE_NAMES.index("dusk" if lab == "dusk/dawn" else lab)


def resize_frame(native_obs: np.ndarray, size: int = SIZE) -> np.ndarray:
    """210x160x3 uint8 -> size x size x 3 uint8 with PIL BILINEAR (antialiased)."""
    from PIL import Image
    return np.asarray(Image.fromarray(native_obs).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def default_settings(size: int = SIZE, max_steps: int | None = None, track: str = "", extra: dict | None = None) -> dict:
    return dict(env_id=ENV_ID, frameskip=FRAMESKIP, repeat_action_probability=REPEAT_ACTION_PROB, size=size,
                resize="PIL.BILINEAR", n_actions=N_ACTIONS, stage_names=STAGE_NAMES, max_steps=max_steps,
                track=track, extra=extra or {})


def write_episode(path: str, frames, actions, rewards, stages, terminated: bool, truncated: bool,
                  episode_id: str, policy: str, seed: int, settings: dict,
                  ram_speed=None, ram_player_x=None) -> None:
    ep = dict(frames=np.asarray(frames, np.uint8), actions=np.asarray(actions, np.int8),
              rewards=np.asarray(rewards, np.float32), stages=np.asarray(stages, np.int8),
              terminated=np.bool_(terminated), truncated=np.bool_(truncated), episode_id=np.str_(episode_id),
              policy=np.str_(policy), seed=np.int64(seed), version=np.int32(VERSION),
              settings=np.str_(json.dumps(settings)))
    if ram_speed is not None:
        ep["ram_speed"] = np.asarray(ram_speed, np.uint8)
    if ram_player_x is not None:
        ep["ram_player_x"] = np.asarray(ram_player_x, np.uint8)
    validate_arrays(ep)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **ep)
    os.replace(tmp, path)


def read_episode(path: str) -> dict:
    """Load one episode into a dict (settings parsed to dict, scalars to python types)."""
    with np.load(path, allow_pickle=False) as z:
        ep = {k: z[k] for k in z.files}
    validate_arrays(ep)
    ep["settings"] = json.loads(str(ep["settings"]))
    for k in ("episode_id", "policy"):
        ep[k] = str(ep[k])
    for k in ("seed", "version"):
        ep[k] = int(ep[k])
    for k in ("terminated", "truncated"):
        ep[k] = bool(ep[k])
    return ep


def validate_arrays(ep: dict) -> None:
    """Raise ValueError if the episode does not match the spec."""
    T = len(ep["actions"])
    f = ep["frames"]
    if f.dtype != np.uint8 or f.ndim != 4 or f.shape[0] != T + 1 or f.shape[3] != 3 or f.shape[1] != f.shape[2]:
        raise ValueError(f"frames must be uint8 (T+1,S,S,3) with T={T}, got {f.dtype} {f.shape}")
    if len(ep["rewards"]) != T or len(ep["stages"]) != T + 1:
        raise ValueError("rewards must have length T and stages length T+1")
    if T and (int(ep["actions"].min()) < 0 or int(ep["actions"].max()) >= N_ACTIONS):
        raise ValueError("actions out of range 0..8")
    if len(ep["stages"]) and (int(ep["stages"].min()) < 0 or int(ep["stages"].max()) >= len(STAGE_NAMES)):
        raise ValueError("stage code out of range")
    if int(ep["version"]) not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported version {int(ep['version'])}")
    for k in OPTIONAL_RAM_KEYS:
        if k in ep and (ep[k].dtype != np.uint8 or ep[k].shape != (T + 1,)):
            raise ValueError(f"{k} must be uint8 (T+1,)")


def content_hash(ep: dict) -> str:
    """sha1 of actions + frames: identical hash = duplicate episode (Enduro is deterministic)."""
    import hashlib
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(ep["actions"]).tobytes())
    h.update(np.ascontiguousarray(ep["frames"]).tobytes())
    return h.hexdigest()


def episode_id(policy: str, seed: int, index: int) -> str:
    return f"{policy}-s{seed}-{index:03d}"
