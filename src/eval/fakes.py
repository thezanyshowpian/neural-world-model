"""The ten D4 fake models of the M3 harness self-tests (ticket p4-m3-3b; proposals/2026-12-23-m3-harness.md D4).

All follow the WorldModel Protocol of src/eval/world_model.py: `context_len` (default 4), `reset(seed)`,
`step(past_frames, action, n_denoise_steps=1) -> uint8 (64,64,3)`, deterministic given the seed. Fakes that need the real game
or stored frames also have `begin(episode_path, t0)` (called via maybe_begin); they step the REAL game with the ACTIONS THE
HARNESS PASSES and ignore `past_frames`. Call order is reset(seed) and begin(...) in either order; begin restarts the rollout.
The k-th call of step after begin returns frame t0+k (k = 1, 2, ...); `i` below counts steps since begin, i = 0 at the first call.

make(name, **kw) builds a fake, FAKES[name] = (factory, one-line doc with the parameters).
  real_game     the ruler's perfect model (real game with the passed keys)
  copy_last     returns past[-1] (no begin needed)
  noise_1/2/3   real game + gaussian noise sigma 4/10/20 of 255, seeded per frame (seed*100003 + i)
  blur_1/2/3    real game + gaussian blur sigma 0.6/1.0/1.6 px
  wrong_keys    real game, but the key is mapped through WRONG_KEY_PERM first (a derangement of the 9 actions)
  lag_1/4/15    real game, outputs the frame k steps older; the initial buffer is the stored real frames before t0
  glitch        real game; frames i in [glitch_step, glitch_step + glitch_len) are corrupted with corruptions.py;
                glitch_step = 100 + (seed*37) % 700, glitch_len = 40, kind = (erase_sprite, swap_palette, scramble_hud)[seed % 3]
                (exposed as .glitch_step .glitch_len .kind); glitch_short = glitch_len 5.
  drift         real game shifted right by d(i) = 6*i/900 px (linear interpolation, edge colour fill), .drift_schedule(i)
  splice        ignores the keys; plays stored frames of ANOTHER test episode (manifest) in the SAME stage as the start frame
  untrained_net small seeded random U-Net (~100-300k params), input last context_len frames + action embedding; also the
                "same model twice" check: two rollouts with the same seed are bit-identical
  same_model_twice (harness-level): run `untrained_net` twice with one seed and require identical outputs; nothing extra here.
"""
from __future__ import annotations

import json
import time

import numpy as np

from src.data import format as fmt
from src.eval import corruptions as co
from src.eval import state_labels as sl
from src.eval.real_branch import RealBranch

# fixed derangement of the 9 actions [NOOP,FIRE,RIGHT,LEFT,DOWN,DOWNRIGHT,DOWNLEFT,RIGHTFIRE,LEFTFIRE]:
# NOOP->FIRE->DOWN->NOOP cycle (coast -> accelerate -> brake -> coast), RIGHT<->LEFT, DOWNRIGHT<->DOWNLEFT, RIGHTFIRE<->LEFTFIRE
WRONG_KEY_PERM = (1, 4, 3, 2, 0, 6, 5, 8, 7)
GLITCH_KINDS = ("erase_sprite", "swap_palette", "scramble_hud")
DRIFT_PX = 6.0
DRIFT_STEPS = 900


class Fake:
    """Base: context_len, seed, reset. Subclasses implement step."""
    needs_begin = False

    def __init__(self, context_len: int = 4, seed: int = 0):
        self.context_len = int(context_len)
        self.seed = int(seed)
        self.name = type(self).__name__

    def reset(self, seed: int) -> None:
        self.seed = int(seed)

    def step(self, past_frames, action, n_denoise_steps: int = 1) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class CopyLast(Fake):
    def step(self, past_frames, action, n_denoise_steps=1):
        return np.array(past_frames[-1], dtype=np.uint8, copy=True)


class _Real(Fake):
    """Steps the real game from t0 with the passed keys; subclasses post-process in `post(frame, native, i)`."""
    needs_begin = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.rb = None
        self._key = None
        self.i = 0

    def begin(self, episode_path: str, t0: int) -> None:
        if self.rb is None or (self._key != (episode_path, int(t0))):
            self.close()
            self.rb = RealBranch(episode_path, t0)
            self._key = (episode_path, int(t0))
        self.t0 = int(t0)
        self.i = 0
        self.rb.restore()
        self.on_begin()

    def on_begin(self) -> None:
        pass

    def key(self, action: int) -> int:
        return int(action)

    def post(self, frame: np.ndarray, i: int) -> np.ndarray:
        return frame

    def step(self, past_frames, action, n_denoise_steps=1):
        if self.rb is None:
            raise RuntimeError(f"{self.name}: call begin(episode_path, t0) before step")
        f64, _, _ = self.rb.step(self.key(action))
        out = self.post(f64, self.i)
        self.i += 1
        return np.ascontiguousarray(out, dtype=np.uint8)

    def close(self) -> None:
        if self.rb is not None:
            self.rb.close()
            self.rb = None
            self._key = None


class RealGame(_Real):
    pass


class Noise(_Real):
    def __init__(self, level: int, **kw):
        super().__init__(**kw)
        self.level = level

    def post(self, frame, i):
        return co.noise(frame, self.level, seed=self.seed * 100003 + i)


class Blur(_Real):
    def __init__(self, level: int, **kw):
        super().__init__(**kw)
        self.level = level

    def post(self, frame, i):
        return co.blur(frame, self.level)


class WrongKeys(_Real):
    def key(self, action):
        return WRONG_KEY_PERM[int(action)]


class Lag(_Real):
    def __init__(self, k: int, **kw):
        super().__init__(**kw)
        self.k = int(k)

    def on_begin(self):
        a = max(self.t0 - self.k + 1, 0)
        h = [f for f in self.rb.stored_frames(a, self.t0 + 1)]   # stored real frames up to t0 (t0 last)
        self.hist = [h[0]] * (self.k - len(h)) + h               # pad with frame 0 if t0 < k - 1

    def post(self, frame, i):
        self.hist.append(frame.copy())
        out = self.hist[-1 - self.k]
        del self.hist[:-self.k - 1]
        return out       # i-th call: real frame t0+i+1, output t0+i+1-k


class Glitch(_Real):
    def __init__(self, glitch_len: int = 40, **kw):
        super().__init__(**kw)
        self.glitch_len = int(glitch_len)

    @property
    def glitch_step(self) -> int:
        return 100 + (self.seed * 37) % 700

    @property
    def kind(self) -> str:
        return GLITCH_KINDS[self.seed % 3]

    def post(self, frame, i):
        if self.glitch_step <= i < self.glitch_step + self.glitch_len:
            return co.CORRUPTIONS[self.kind](frame, seed=self.seed * 100003 + i)
        return frame


class Drift(_Real):
    @staticmethod
    def drift_schedule(i: int) -> float:
        return DRIFT_PX * i / DRIFT_STEPS

    def post(self, frame, i):
        d = self.drift_schedule(i)
        if d == 0:
            return frame
        x = np.clip(np.arange(64) - d, 0, 63)       # output col c shows source col c - d (shift right by d)
        x0 = np.floor(x).astype(int)
        x1 = np.minimum(x0 + 1, 63)
        w = (x - x0)[None, :, None]
        f = frame.astype(np.float32)
        out = f[:, x0] * (1 - w) + f[:, x1] * w
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class Splice(Fake):
    """Stored frames of another test episode in the same stage as the start (played back whatever the keys are)."""
    needs_begin = True
    MIN_REMAIN = 900

    def __init__(self, manifest: str | None = None, **kw):
        super().__init__(**kw)
        self.manifest = manifest
        self.frames = None

    def _paths(self):
        import os
        man = self.manifest or os.path.join(sl.data_root(), "splits", "m1_final.json")
        return sorted(e["path"] for e in json.load(open(man))["episodes"] if e["split"] == "test")

    def begin(self, episode_path: str, t0: int) -> None:
        ep = fmt.read_episode(sl.resolve(episode_path))
        stage = int(ep["stages"][int(t0)])
        paths = [p for p in self._paths() if p != episode_path]
        rng = np.random.default_rng((self.seed, int(t0), stage))
        for j in rng.permutation(len(paths)):
            other = fmt.read_episode(sl.resolve(paths[j]))
            st = np.asarray(other["stages"])
            idx = np.nonzero(st == stage)[0]
            if len(idx):
                ok = idx[idx <= len(st) - 1 - self.MIN_REMAIN]
                pool = ok if len(ok) else idx
                self.other, self.start = paths[j], int(pool[rng.integers(len(pool))])
                self.frames = other["frames"]
                self.stage = stage
                self.i = 0
                return
        raise RuntimeError(f"splice: no other test episode has stage {stage}")

    def step(self, past_frames, action, n_denoise_steps=1):
        if self.frames is None:
            raise RuntimeError("splice: call begin(episode_path, t0) before step")
        self.i += 1
        return np.array(self.frames[min(self.start + self.i, len(self.frames) - 1)], dtype=np.uint8, copy=True)


class UntrainedNet(Fake):
    """Seeded random conv U-Net (CPU). Input: last context_len frames (replicated at the start) + action embedding."""
    def __init__(self, width: int = 16, **kw):
        super().__init__(**kw)
        self.width = width
        self.net = None
        self.reset(self.seed)

    def reset(self, seed: int) -> None:
        import torch
        self.seed = int(seed)
        w, c_in = self.width, 3 * self.context_len
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb = nn.Embedding(9, 8)
                s.e1 = nn.Conv2d(c_in + 8, w, 3, padding=1)
                s.e2 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
                s.e3 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
                s.m = nn.Conv2d(4 * w, 4 * w, 3, padding=1)
                s.d3 = nn.ConvTranspose2d(4 * w, 2 * w, 4, stride=2, padding=1)
                s.d2 = nn.ConvTranspose2d(4 * w, w, 4, stride=2, padding=1)
                s.out = nn.Conv2d(2 * w, 3, 3, padding=1)

            def forward(s, x, a):
                import torch.nn.functional as F
                e = s.emb(a)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
                h1 = F.silu(s.e1(torch.cat([x, e], 1)))
                h2 = F.silu(s.e2(h1))
                h3 = F.silu(s.e3(h2))
                h3 = F.silu(s.m(h3))
                u2 = F.silu(s.d3(h3))
                u1 = F.silu(s.d2(torch.cat([u2, h2], 1)))
                return torch.sigmoid(s.out(torch.cat([u1, h1], 1)))

        with torch.random.fork_rng():               # layer init draws from the global generator; leave it untouched
            torch.manual_seed(self.seed)
            self.net = Net().eval()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def step(self, past_frames, action, n_denoise_steps=1):
        import torch
        pf = np.asarray(past_frames, np.uint8)[-self.context_len:]
        if len(pf) < self.context_len:
            pf = np.concatenate([np.repeat(pf[:1], self.context_len - len(pf), 0), pf])
        x = torch.from_numpy(pf).permute(0, 3, 1, 2).reshape(1, -1, 64, 64).float() / 255.0
        with torch.no_grad():
            y = self.net(x, torch.tensor([int(action)]))
        return np.clip(np.rint(y[0].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)


def _mk(cls, **fixed):
    return lambda **kw: cls(**{**fixed, **kw})


FAKES = {
    "real_game": (_mk(RealGame), "real game with the passed keys (perfect model)"),
    "copy_last": (_mk(CopyLast), "returns past[-1]"),
    **{f"noise_{l}": (_mk(Noise, level=l), f"real game + gaussian noise sigma {s}/255 seeded per frame")
       for l, s in zip((1, 2, 3), (4, 10, 20))},
    **{f"blur_{l}": (_mk(Blur, level=l), f"real game + gaussian blur sigma {s}") for l, s in zip((1, 2, 3), (0.6, 1.0, 1.6))},
    "wrong_keys": (_mk(WrongKeys), f"real game, key mapped through WRONG_KEY_PERM={WRONG_KEY_PERM}"),
    **{f"lag_{k}": (_mk(Lag, k=k), f"real game, output {k} steps old") for k in (1, 4, 15)},
    "glitch": (_mk(Glitch), "real game, 40-frame glitch at 100+(seed*37)%700, kind by seed%3; param glitch_len"),
    "glitch_short": (_mk(Glitch, glitch_len=5), "as glitch with glitch_len=5"),
    "drift": (_mk(Drift), "real game shifted right by 6*i/900 px"),
    "splice": (_mk(Splice), "stored frames of another test episode in the same stage, keys ignored"),
    "untrained_net": (_mk(UntrainedNet), "seeded random U-Net; params width=16, context_len=4"),
}


def make(name: str, **kw) -> Fake:
    if name.startswith("yuvraj_m2:"):                       # real model through the adapter (M3-5)
        from src.eval import adapters
        m = adapters.resolve(name)
        m.name = name.split(":", 1)[1].split("/")[-1].replace(".pt", "")
        return m
    if name not in FAKES:
        raise KeyError(f"unknown fake {name!r}; have {sorted(FAKES)}")
    f = FAKES[name][0](**kw)
    f.name = name
    return f


def smoke(name: str, episode_path: str, t0: int, n: int, seed: int = 0, **kw) -> dict:
    """Run fake `name` for n steps from (episode, t0) with the stored keys. -> dict(frames (n+1,64,64,3) incl. start,
    actions, ms_per_step, begin_s, stored (n+1 stored frames from t0))."""
    from src.eval.world_model import maybe_begin
    ep = fmt.read_episode(sl.resolve(episode_path))
    m = make(name, **kw)
    m.reset(seed)
    t = time.time()
    maybe_begin(m, episode_path, t0)
    begin_s = time.time() - t
    acts = np.asarray(ep["actions"][t0:t0 + n])
    past = [ep["frames"][t0 - j] for j in range(min(m.context_len, t0 + 1) - 1, -1, -1)]
    out = [past[-1]]
    t = time.time()
    for a in acts:
        out.append(m.step(np.stack(past[-m.context_len:]), int(a), 1))
        past.append(out[-1])
    dt = (time.time() - t) / max(len(acts), 1) * 1000
    m.close()
    return dict(frames=np.stack(out), actions=acts, ms_per_step=dt, begin_s=begin_s, stored=ep["frames"][t0:t0 + len(acts) + 1])
