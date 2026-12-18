import sys, time, json
import numpy as np
import gymnasium as gym
import ale_py
from PIL import Image

gym.register_envs(ale_py)
OUT = "/Users/mdadnankhalid/Documents/Competitions/Winter Projects/neural-world-model/project/scratch/ale-checks"
GAMES = {"riverraid": "ALE/Riverraid-v5", "enduro": "ALE/Enduro-v5", "atlantis": "ALE/Atlantis-v5"}
CAP = 27000
N_FLICK = 2000
N_EP = 5

def isolated(seq):
    # seq: (T,H,W) grayscale int16. pixel changes at t vs both neighbours that agree with each other
    a, b, c = seq[:-2], seq[1:-1], seq[2:]
    m = (b != a) & (b != c) & (a == c)
    return m.reshape(m.shape[0], -1).sum(1)  # per-frame count, index t -> frame t+1

def run(name, env_id):
    res = {"game": name}
    # 1. action set + obs shape
    env = gym.make(env_id)
    res["n_actions"] = env.action_space.n
    res["action_meanings"] = env.unwrapped.get_action_meanings()
    obs, _ = env.reset(seed=0)
    res["obs_shape"] = list(obs.shape)
    env.close()

    # 2. flicker: frameskip=1, sticky=0, random play, raw RGB frames
    env = gym.make(env_id, frameskip=1, repeat_action_probability=0.0)
    rng = np.random.default_rng(0)
    env.reset(seed=1)
    frames = []
    for _ in range(N_FLICK):
        f = env.step(int(rng.integers(env.action_space.n)))
        frames.append(f[0])
        if f[2] or f[3]:
            env.reset()
    env.close()
    rgb = np.stack(frames).astype(np.int16)
    gray = rgb.sum(-1) // 3
    iso = isolated(gray)                 # raw, per-frame counts
    # max-pool of consecutive raw frames (standard 2-frame max), then same metric
    mp = np.maximum(gray[:-1], gray[1:])
    iso_mp = isolated(mp)
    res["flicker"] = {
        "frames": int(len(frames)),
        "raw_frac_frames_with_isolated_px_ge5": float((iso >= 5).mean()),
        "raw_mean_isolated_px": float(iso.mean()),
        "maxpool2_frac_frames_with_isolated_px_ge5": float((iso_mp >= 5).mean()),
        "maxpool2_mean_isolated_px": float(iso_mp.mean()),
        "raw_frac_frames_with_isolated_px_ge1": float((iso >= 1).mean()),
        "maxpool2_frac_frames_with_isolated_px_ge1": float((iso_mp >= 1).mean()),
    }
    Image.fromarray(frames[500].astype(np.uint8)).save(f"{OUT}/{name}.png")

    # 3. random-play survival, v5 defaults, cap 27000 agent steps
    eps = []
    for e in range(N_EP):
        env = gym.make(env_id)
        env.reset(seed=100 + e)
        steps, ret, hit_cap, t0 = 0, 0.0, False, time.time()
        lives = None
        while True:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            steps += 1; ret += r; lives = info.get("lives", lives)
            if term or trunc:
                break
            if steps >= CAP:
                hit_cap = True
                break
        wall = time.time() - t0
        eps.append({"steps": steps, "raw_frames": steps * 4, "game_seconds_60hz": steps * 4 / 60,
                    "score": ret, "terminated_or_truncated_by_game": not hit_cap,
                    "hit_cap": hit_cap, "lives_last": lives, "wall_s": round(wall, 2)})
        if e == 0:
            # save a mid-episode frame (after some random play) from the v5 env
            pass
        env.close()
    res["survival"] = eps
    s = [x["steps"] for x in eps]
    res["survival_summary"] = {"mean_steps": float(np.mean(s)), "min": min(s), "max": max(s),
                               "mean_game_seconds_60hz": float(np.mean(s)) * 4 / 60,
                               "cap_hit_any": any(x["hit_cap"] for x in eps),
                               "mean_score": float(np.mean([x["score"] for x in eps]))}
    return res

if __name__ == "__main__":
    name = sys.argv[1]
    t = time.time()
    r = run(name, GAMES[name])
    r["script_wall_s"] = round(time.time() - t, 1)
    with open(f"{OUT}/{name}.json", "w") as fh:
        json.dump(r, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: v for k, v in r.items() if k != "action_meanings"}, indent=1, default=lambda o: o.item()))
    print("ACTIONS:", r["action_meanings"])
