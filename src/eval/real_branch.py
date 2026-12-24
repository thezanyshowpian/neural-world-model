"""The real game as ground truth for branching (M3 harness, ticket p4-m3-3b; design proposals/2026-12-23-m3-harness.md D3).

RealBranch(episode_path, t0): replays a stored episode to step t0 (asserting equality with the stored 64x64 frames and RAM
speed/player_x at EVERY step, exactly as state_labels.replay_iter), snapshots the emulator with
`ale.cloneState(include_rng=True)`, and then `run(keys)` restores the snapshot and plays ANY key sequence from t0, so many
sequences can branch from one start.

Restore call that restores exactly:   snap = ale.cloneState(include_rng=True);  ...;  ale.restoreState(snap)
(cloneState(include_rng=False) also reproduces Enduro in the tests, but the RNG variant is the safe one.)
NOTE: ale.getScreenRGB() right after restoreState is STALE (it is not part of the state), so the start frame / RAM at t0 are
stored at snapshot time, never re-read; every later frame is the observation of env.step, as in replay_iter.

run(keys, labels=False, native=False) -> dict
    frames   uint8 (L+1,64,64,3)  frame t0 and the L frames after each key
    ram      uint8 (L+1,128)      full emulator RAM at each of those frames
    speed    uint8 (L+1,)         RAM byte 22
    player_x float32 (L+1,)       perception.player_x(ram), native px
    stage    uint8 (L+1,)         format.stage_code(native obs)
    car_grid bool (L+1,12)        state_labels.label_frame (only if labels=True)
    native_obs uint8 (L+1,210,160,3)  (only if native=True)
    n_valid  int                  L+1 normally; smaller if the game ended early (the rest repeats the last frame)
Streaming use (fakes): `restore()` -> (frame64, native, ram) of t0, then `step(key)` -> (frame64, native, ram).
Nothing is cached on disk. Data root: NWM_DATA_ROOT (state_labels.resolve).
"""
from __future__ import annotations

import numpy as np

from src.data import format as fmt, record
from src.eval import state_labels as sl


class RealBranch:
    def __init__(self, episode_path: str, t0: int):
        self.episode_path = episode_path
        self.t0 = int(t0)
        ep = fmt.read_episode(sl.resolve(episode_path))
        if not 0 <= self.t0 <= len(ep["actions"]):
            raise ValueError(f"t0={t0} outside episode of {len(ep['actions'])} steps")
        self.ep = ep
        self.env = record.make_env()
        self.ale = self.env.unwrapped.ale
        self._closed = False
        try:
            obs, _ = self.env.reset(seed=int(ep["seed"]))
            for t in range(self.t0 + 1):
                ram = record.ale_ram(self.env)
                if "ram_speed" in ep:
                    assert int(ram[22]) == int(ep["ram_speed"][t]), f"replay speed mismatch at t={t}"
                    assert int(ram[46]) == int(ep["ram_player_x"][t]), f"replay player_x mismatch at t={t}"
                assert np.array_equal(fmt.resize_frame(obs), ep["frames"][t]), f"replay frame mismatch at t={t}"
                if t < self.t0:
                    obs, _, term, trunc, _ = self.env.step(int(ep["actions"][t]))
            self._obs0, self._ram0 = obs.copy(), ram
            self._snap = self.ale.cloneState(include_rng=True)
        except BaseException:
            self.close()
            raise
        self._ended = False

    # ------------------------------------------------------------ streaming
    def restore(self):
        """Back to the snapshot at t0 -> (frame64, native_obs, ram) of frame t0."""
        self.ale.restoreState(self._snap)
        self._ended = False
        return fmt.resize_frame(self._obs0), self._obs0, self._ram0

    def step(self, key: int):
        """Play one key -> (frame64, native_obs, ram) of the next frame. If the game has ended the last frame repeats."""
        if self._ended:
            return self._last
        obs, _, term, trunc, _ = self.env.step(int(key))
        ram = record.ale_ram(self.env)
        self._last = (fmt.resize_frame(obs), obs, ram)
        self._ended = bool(term or trunc)
        return self._last

    # ------------------------------------------------------------ batch
    def run(self, keys, labels: bool = False, native: bool = False) -> dict:
        from src.data.policies.scripted.adnan import perception as per
        keys = [int(k) for k in np.asarray(keys).reshape(-1)]
        L = len(keys)
        f64, obs, ram = self.restore()
        self._last = (f64, obs, ram)
        out_f, out_o, out_r = [f64], [obs], [ram]
        n_valid = L + 1
        for i, k in enumerate(keys):
            if self._ended and n_valid == L + 1:
                n_valid = i + 1
            f64, obs, ram = self.step(k)
            out_f.append(f64)
            out_o.append(obs)
            out_r.append(ram)
        ram_a = np.stack(out_r)
        stage = np.array([fmt.stage_code(o) for o in out_o], np.uint8)
        res = dict(frames=np.stack(out_f), ram=ram_a, speed=ram_a[:, 22].copy(),
                   player_x=np.array([per.player_x(r) for r in ram_a], np.float32), stage=stage, n_valid=n_valid)
        if labels:
            res["car_grid"] = np.stack([sl.label_frame(o, r, int(s), f)[0]
                                        for o, r, s, f in zip(out_o, ram_a, stage, res["frames"])]).reshape(L + 1, sl.N_CELLS)
        if native:
            res["native_obs"] = np.stack(out_o)
        return res

    def stored_frames(self, a: int, b: int) -> np.ndarray:
        return self.ep["frames"][a:b]

    def stored_actions(self, n: int) -> np.ndarray:
        return np.asarray(self.ep["actions"][self.t0:self.t0 + n])

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.env.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
