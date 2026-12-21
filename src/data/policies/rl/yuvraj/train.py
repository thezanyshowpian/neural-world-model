"""PPO on Enduro with the recorder's settings (frameskip 4, last frame, no sticky actions)."""
import argparse, os, shutil, time
import numpy as np
import torch
import gymnasium as gym
import ale_py
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor

from src.data.policies.rl.yuvraj.common import gray84


class Gray(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.cars = 0.0
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.cars = 0.0
        return gray84(obs)[:, :, None], info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.cars += r
        speed = int(self.env.unwrapped.ale.getRAM()[22])      # small bonus so the agent finds "accelerate" early
        info = {**info, "cars": self.cars}
        return gray84(obs)[:, :, None], float(np.sign(r)) + 0.02 * min(speed, 64) / 64, term, trunc, info


def make():
    gym.register_envs(ale_py)
    return Gray(gym.make("ALE/Enduro-v5", full_action_space=False, frameskip=4, repeat_action_probability=0.0))


class Checkpoints(BaseCallback):
    def __init__(self, out, early, mid, hours):
        super().__init__()
        self.out, self.marks, self.deadline = out, {"early": early, "mid": mid}, time.time() + 3600 * hours
        self.saved = 0
        self.printed, self.t0, self.n0 = 0, time.time(), None

    def _on_step(self):
        return time.time() < self.deadline

    def _on_rollout_end(self):
        n = self.model.num_timesteps
        for name, at in self.marks.items():
            path = os.path.join(self.out, name + ".sb3")
            if n >= at and not os.path.exists(path):
                self.model.save(path)
        if n - self.saved >= 200_000:
            self.model.save(os.path.join(self.out, "latest.sb3"))
            self.saved = n
        if self.n0 is None:
            self.n0, self.t0 = n, time.time()
        elif n - self.printed >= 200_000 or (self.printed == 0 and n - self.n0 >= 20_000):
            self.printed = n
            rate = (n - self.n0) / max(time.time() - self.t0, 1e-9)
            eta = min((self.model._total_timesteps - n) / max(rate, 1) / 3600, max(self.deadline - time.time(), 0) / 3600)
            eps = self.model.ep_info_buffer
            score = f"{np.mean([e['cars'] for e in eps]):.1f}" if eps else "n/a"
            print(f"steps {n:,} | {rate:.0f} steps/s | stops in about {eta:.1f} h | net cars per episode {score}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--early", type=int, default=500_000)
    ap.add_argument("--mid", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--init", default=None, help="start from this network (the imitation of the expert)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    env = VecFrameStack(VecMonitor(SubprocVecEnv([make] * a.envs), info_keywords=("cars",)), 4)
    latest = os.path.join(a.out, "latest.sb3")
    if os.path.exists(latest):
        model = PPO.load(latest, env=env, device=a.device)
        print("resuming from", model.num_timesteps, "steps")
    elif a.init:
        # smaller learning rate and entropy than from scratch, so fine-tuning does not destroy the imitation
        model = PPO.load(a.init, env=env, device=a.device, n_steps=128, batch_size=256, n_epochs=4, learning_rate=1e-4,
                         clip_range=0.1, ent_coef=a.ent, vf_coef=0.5, seed=a.seed)
        print("fine-tuning from", a.init)
    else:
        model = PPO("CnnPolicy", env, device=a.device, n_steps=128, batch_size=256, n_epochs=4,
                    learning_rate=2.5e-4, clip_range=0.1, ent_coef=a.ent, vf_coef=0.5, seed=a.seed, verbose=0)
    left = a.steps - model.num_timesteps
    if left > 0:
        model.learn(left, callback=Checkpoints(a.out, a.early, a.mid, a.hours), reset_num_timesteps=False)
        model.save(latest)
    shutil.copy(latest, os.path.join(a.out, "strong.sb3"))
    print("done at", model.num_timesteps, "steps")
    env.close()
