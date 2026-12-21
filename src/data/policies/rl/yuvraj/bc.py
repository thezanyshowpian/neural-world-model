"""Combine the expert with PPO: the PPO network first learns to imitate the expert (with DAgger), then PPO improves it."""
import argparse, os, time
from multiprocessing import get_context
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src.data.record import make_env, ale_ram
from src.data.policies.rl.yuvraj.common import gray84
from src.data.policies.rl.yuvraj.teacher import best_expert
from src.data.policies.rl.yuvraj.train import make


def demo(job):
    """One episode. The expert labels every frame; who drives: the expert with a few random bursts, or the student."""
    seed, student, max_steps = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    net = PPO.load(student, device="cpu").policy if student else None
    env, teacher = make_env(), best_expert(seed)
    obs, _ = env.reset(seed=seed)
    frames, labels, rewards = [], [], []
    stack, burst, left, done = np.zeros((4, 84, 84), np.uint8), 0, 0, False
    while not done and len(labels) < max_steps:
        g = gray84(obs)
        label = teacher.act(obs, {"ram": ale_ram(env)})
        stack = np.concatenate([stack[1:], g[None]])
        if net is None:
            if left == 0 and rng.random() < 0.01:
                burst, left = int(rng.integers(9)), int(rng.integers(2, 10))
            a = burst if left > 0 else label
            left = max(left - 1, 0)
        else:
            with torch.no_grad():
                p = net.get_distribution(torch.as_tensor(stack[None])).distribution.probs[0].numpy().astype(float)
            a = int(rng.choice(9, p=p / p.sum()))
        obs, r, term, trunc, _ = env.step(a)
        frames.append(g); labels.append(label)
        rewards.append(float(np.sign(r)) + 0.02 * min(int(ale_ram(env)[22]), 64) / 64)    # same as train.py
        done = term or trunc
    env.close()
    ret, acc = np.zeros(len(rewards), np.float32), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + 0.99 * acc
        ret[t] = acc
    return np.stack(frames), np.array(labels, np.int64), ret


def fit(model, data, epochs, device):
    frames = np.concatenate([d[0] for d in data])
    labels = torch.from_numpy(np.concatenate([d[1] for d in data]))
    returns = torch.from_numpy(np.concatenate([d[2] for d in data]))
    # index of the 4 frames of each sample; -1 means "before the episode start" (zeros, as in training and recording)
    idx, off = [], 0
    for d in data:
        n = len(d[1])
        w = np.arange(n)[:, None] + np.arange(-3, 1)[None]
        idx.append(np.where(w < 0, -1, w + off)); off += n
    idx = np.concatenate(idx)
    frames = np.concatenate([frames, np.zeros((1, 84, 84), np.uint8)])          # last one is the zero frame
    pol = model.policy
    pol.set_training_mode(True)
    opt = torch.optim.Adam(pol.parameters(), lr=5e-4)
    for ep in range(epochs):
        order, correct, n = np.random.permutation(len(idx)), 0, 0
        for s in range(0, len(order) - 255, 256):
            b = order[s:s + 256]
            x = torch.from_numpy(frames[idx[b]]).to(device)
            y = labels[b].to(device)
            values, logp, _ = pol.evaluate_actions(x, y)
            loss = -logp.mean() + 0.1 * F.smooth_l1_loss(values.flatten(), returns[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            if ep == epochs - 1:
                with torch.no_grad():
                    correct += int((pol.get_distribution(x).distribution.probs.argmax(1) == y).sum()); n += len(b)
    pol.set_training_mode(False)
    return correct / max(n, 1), len(idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=48, help="episodes per round")
    ap.add_argument("--rounds", type=int, default=3, help="first round expert drives, later rounds the student (DAgger)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=6656)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "bc.sb3")
    env = VecFrameStack(DummyVecEnv([make]), 4)
    model = PPO("CnnPolicy", env, device=dev, seed=a.seed)
    data, student, t0 = [], None, time.time()
    for r in range(a.rounds):
        jobs = [(200_000 + 10_000 * a.seed + 1000 * r + i, student, a.max_steps) for i in range(a.episodes)]
        with get_context("spawn").Pool(a.workers) as pool:
            data += pool.map(demo, jobs)
        acc, n = fit(model, data, a.epochs, dev)
        model.save(out)
        student = out
        print(f"imitation round {r + 1}/{a.rounds}: {n:,} frames, matches the expert on {100 * acc:.0f}% of steps, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
