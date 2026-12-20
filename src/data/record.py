"""Record Enduro episodes from any policy (or the keyboard) into the .npz format of
project/specs/dataset.md. Writing, resizing and stage codes all come from src/data/format.py."""
from __future__ import annotations

import argparse
import importlib
import os
import json
import re
import sys
import time

import numpy as np

from src.data import format as fmt

# Keyboard -> action (pygame key names). Chords are listed explicitly; no key = NOOP.
PLAY_KEYS = {  # action index -> tuple of pygame key names held together
    1: ("SPACE",), 2: ("RIGHT",), 3: ("LEFT",), 4: ("DOWN",), 5: ("DOWN", "RIGHT"), 6: ("DOWN", "LEFT"),
    7: ("SPACE", "RIGHT"), 8: ("SPACE", "LEFT"),
}


# RAM bytes stored per frame when recording through ALE (human --play has none).
RAM_SPEED = 22     # speed byte
RAM_PLAYER_X = 46  # player x offset from road centre, signed int8 stored as uint8 (project/scratch/p1-003):
#                    screen_x = 85.09 - 0.571 * int8(ram[46]); corr 0.997 with the player car's pixel x,
#                    99.8% of frames within 2 px (EnduroScripted.player_x itself is traffic-polluted: 87% within 3 px)


def read_ram(env):
    """(speed, player_x) bytes of the current emulator state, or None if the env has no ALE RAM (fakes)."""
    ale = getattr(getattr(env, "unwrapped", env), "ale", None)
    if ale is None:
        return None
    ram = ale.getRAM()
    return int(ram[RAM_SPEED]), int(ram[RAM_PLAYER_X])


def ale_ram(env):
    """Copy of the full 128-byte emulator RAM (uint8), or None if the env has no ALE (fakes)."""
    ale = getattr(getattr(env, "unwrapped", env), "ale", None)
    if ale is None:
        return None
    return np.array(ale.getRAM(), dtype=np.uint8, copy=True)


def make_env(verbose: bool = False):
    """Env exactly as spec section 1."""
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    env = gym.make(fmt.ENV_ID, full_action_space=False, frameskip=fmt.FRAMESKIP,
                   repeat_action_probability=fmt.REPEAT_ACTION_PROB)
    assert env.action_space.n == fmt.N_ACTIONS, f"expected 9 actions, got {env.action_space.n}"
    if verbose:
        print("env kwargs:", env.spec.kwargs, "| actions:", env.unwrapped.get_action_meanings())
    return env


# ---------------------------------------------------------------- policy resolution
def sanitize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_.-]", "", name.lower().replace(" ", "_")) or "policy"


def resolve_policy(spec):
    """Policy instance | callable (obs, info)->action | 'random' | 'random_persist4' | 'enduro_scripted'
    | 'module:Class' / 'module:factory' (instantiated with no args) -> object with reset(seed), act(obs, info), name."""
    if isinstance(spec, str):
        from src.p1.policies import base
        m = re.fullmatch(r"random(?:_persist(\d+(?:\.\d+)?))?", spec)
        if m:
            pol = base.RandomPersist(fmt.N_ACTIONS, float(m.group(1) or 1))
            pol.name = "random" if m.group(1) is None else f"random_persist{m.group(1)}"
            return pol
        if spec == "enduro_scripted":
            from src.p1.policies.enduro import EnduroScripted
            return EnduroScripted()
        if ":" not in spec:
            raise ValueError(f"unknown policy {spec!r}; use random, random_persist4, enduro_scripted or module:Class")
        mod, attr = spec.split(":", 1)
        spec = getattr(importlib.import_module(mod), attr)()
    if hasattr(spec, "act") and hasattr(spec, "reset"):
        return spec
    if callable(spec):
        fn = spec

        class _Fn:
            name = getattr(fn, "__name__", "callable")

            def reset(self, seed=0):
                pass

            def act(self, obs, info):
                return fn(obs, info)
        return _Fn()
    raise TypeError(f"cannot use {spec!r} as a policy")


def policy_name(pol) -> str:
    return sanitize_name(getattr(pol, "name", None) or type(pol).__name__)


# ---------------------------------------------------------------- shared episode assembly
class EpisodeBuilder:
    """Collects one episode from NATIVE frames; used by both policy mode and --play."""

    def __init__(self, native_obs: np.ndarray, size: int = fmt.SIZE, ram=None):
        self.size, self.actions, self.rewards = size, [], []
        self.frames, self.stages, self.ram = [], [], []
        self._push(native_obs, ram)

    def _push(self, native_obs, ram=None):
        if ram is not None:
            self.ram.append(ram)
        self.frames.append(fmt.resize_frame(native_obs, self.size))
        self.stages.append(fmt.stage_code(native_obs))

    def add(self, action: int, native_obs: np.ndarray, reward: float, ram=None) -> None:
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self._push(native_obs, ram)

    def __len__(self):
        return len(self.actions)

    def save(self, out_dir, policy, seed, index, terminated, truncated, track="", max_steps=None, extra=None):
        eid = fmt.episode_id(policy, seed, index)
        path = os.path.join(out_dir, policy, eid + ".npz")
        if os.path.exists(path):
            raise FileExistsError(path)
        settings = fmt.default_settings(self.size, max_steps, track, extra)
        ram = {}
        if self.ram:
            r = np.array(self.ram, np.uint8)
            ram = dict(ram_speed=r[:, 0], ram_player_x=r[:, 1])
        fmt.write_episode(path, np.stack(self.frames), np.array(self.actions, np.int8),
                          np.array(self.rewards, np.float32), np.array(self.stages, np.int8),
                          terminated, truncated, eid, policy, seed, settings, **ram)
        check_duplicate(path)
        return path

    def summary(self):
        hist = np.bincount(self.stages, minlength=len(fmt.STAGE_NAMES))
        return dict(steps=len(self), reward=float(sum(self.rewards)),
                    stages={n: int(c) for n, c in zip(fmt.STAGE_NAMES, hist) if c})


def check_duplicate(path: str) -> bool:
    """Warn on stderr if another episode in the same folder has identical actions+frames (never fails).
    Hashes are cached in <folder>/.hashes.json (rebuilt from the .npz files if a name is missing)."""
    d = os.path.dirname(path)
    cache_path = os.path.join(d, ".hashes.json")
    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    cache = {k: v for k, v in cache.items() if os.path.exists(os.path.join(d, k))}
    for f in os.listdir(d):
        if f.endswith(".npz") and not f.endswith(".tmp.npz") and f not in cache:
            cache[f] = fmt.content_hash(fmt.read_episode(os.path.join(d, f)))
    me = os.path.basename(path)
    same = [k for k, v in cache.items() if v == cache[me] and k != me]
    if same:
        print(f"WARNING: {me} duplicates {same} (identical actions+frames; Enduro is deterministic, "
              f"vary the policy by its seed)", file=sys.stderr, flush=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    return bool(same)


def next_index(out_dir: str, policy: str) -> int:
    """First free running index in <out_dir>/<policy>/ (max existing NNN + 1)."""
    d = os.path.join(out_dir, policy)
    if not os.path.isdir(d):
        return 0
    idx = [int(m.group(1)) for f in os.listdir(d) if (m := re.search(r"-(\d+)\.npz$", f))]
    return max(idx) + 1 if idx else 0


# ---------------------------------------------------------------- policy mode
def record_episode(policy, seed, out_dir, track="", max_steps=None, size=fmt.SIZE, index=0, extra=None,
                   env=None, return_summary=False, ram=True):
    """Run one episode with env seed `seed`; write <out_dir>/<policy>/<id>.npz; return its path.
    `env` may be injected (tests); otherwise a real ALE Enduro env is made and closed."""
    pol = resolve_policy(policy)
    name = policy_name(pol)
    own_env = env is None
    env = make_env() if own_env else env
    try:
        pol.reset(seed)
        ep_extra = dict(extra) if extra else {}
        if hasattr(pol, "describe"):
            ep_extra["policy_style"] = pol.describe()
        needs_ram = bool(getattr(pol, "needs_ram", False))

        def pol_info(info):
            if not needs_ram:
                return info
            r = ale_ram(env)
            return info if r is None else {**info, "ram": r}
        obs, info = env.reset(seed=seed)
        get_ram = (lambda: read_ram(env)) if ram else (lambda: None)
        ep = EpisodeBuilder(obs, size, get_ram())
        terminated = truncated = False
        while not (terminated or truncated):
            if max_steps is not None and len(ep) >= max_steps:
                truncated = True
                break
            a = int(pol.act(obs, pol_info(info)))
            obs, r, terminated, truncated, info = env.step(a)
            ep.add(a, obs, r, get_ram())
        path = ep.save(out_dir, name, seed, index, terminated, truncated, track, max_steps, ep_extra or extra)
    finally:
        if own_env:
            env.close()
    return (path, ep.summary()) if return_summary else path


def record(policy, episodes, seed, out, max_steps=None, size=fmt.SIZE, track="", extra=None, env=None, verbose=False,
           ram=True):
    """Episode i uses env seed seed+i and the next free index in <out>/<policy>/. Returns the paths."""
    pol = resolve_policy(policy)
    start = next_index(out, policy_name(pol))
    paths = []
    for i in range(episodes):
        t0 = time.time()
        path, s = record_episode(pol, seed + i, out, track, max_steps, size, start + i, extra, env, return_summary=True, ram=ram)
        paths.append(path)
        if verbose:
            print(f"{os.path.basename(path)}: seed={seed + i} policy_seed={seed + i} steps={s['steps']} reward={s['reward']:g} "
                  f"stages={s['stages']} {time.time() - t0:.1f}s", flush=True)
    return paths


# ---------------------------------------------------------------- keyboard mode
def play_keys_to_action():
    import pygame
    return {tuple(sorted(getattr(pygame, "K_" + k) for k in keys)): a for a, keys in PLAY_KEYS.items()}


class PlayRecorder:
    """gymnasium.utils.play callback -> episodes. One file per episode (reset starts a new one)."""

    def __init__(self, out, seed=0, track="", max_steps=None, size=fmt.SIZE, name="human"):
        self.out, self.seed, self.track, self.max_steps, self.size, self.name = out, seed, track, max_steps, size, name
        self.ep, self.index, self.paths = None, next_index(out, name), []

    def __call__(self, obs_t, obs_tp1, action, rew, terminated, truncated, info):
        if isinstance(obs_t, tuple):  # gymnasium play passes env.reset()'s (obs, info) after a reset
            obs_t = obs_t[0]
        if self.ep is None:
            self.ep = EpisodeBuilder(obs_t, self.size)
        self.ep.add(action, obs_tp1, rew)
        if self.max_steps is not None and len(self.ep) >= self.max_steps:
            truncated = True
        if terminated or truncated:
            self.flush(terminated, truncated)

    def flush(self, terminated=False, truncated=True):
        if self.ep is not None and len(self.ep):
            self.paths.append(self.ep.save(self.out, self.name, self.seed, self.index, terminated, truncated,
                                           self.track, self.max_steps))
            print(f"saved {self.paths[-1]} {self.ep.summary()}", flush=True)
            self.index += 1
        self.ep = None


def play_record(out, seed=0, track="", max_steps=None, size=fmt.SIZE):
    from gymnasium.utils.play import play
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    env = gym.make(fmt.ENV_ID, full_action_space=False, frameskip=fmt.FRAMESKIP,
                   repeat_action_probability=fmt.REPEAT_ACTION_PROB, render_mode="rgb_array")
    rec = PlayRecorder(out, seed, track, max_steps, size)
    try:
        play(env, keys_to_action=play_keys_to_action(), noop=0, fps=15, callback=rec, seed=seed)
    finally:
        rec.flush()  # window closed mid-episode: keep it as a truncated episode
    return rec.paths


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default="random", help="random | random_persist4 | enduro_scripted | module:Class")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", required=True, help="folder that already contains the track, e.g. data/adnan")
    ap.add_argument("--size", type=int, default=fmt.SIZE)
    ap.add_argument("--track", default="")
    ap.add_argument("--no-ram", action="store_true", help="do not store ram_speed / ram_player_x")
    ap.add_argument("--play", action="store_true", help="keyboard mode (needs pygame and a display)")
    a = ap.parse_args(argv)
    if a.play:
        play_record(a.out, a.seed, a.track, a.max_steps, a.size)
        return
    make_env(verbose=True).close()
    record(a.policy, a.episodes, a.seed, a.out, a.max_steps, a.size, a.track, verbose=True, ram=not a.no_ram)


if __name__ == "__main__":
    main()
