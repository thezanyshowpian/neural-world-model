import numpy as np, gymnasium as gym, ale_py
gym.register_envs(ale_py)
env = gym.make("ALE/Riverraid-v5", obs_type="rgb", render_mode=None)
print("action_space", env.action_space)
obs, info = env.reset(seed=0)
print("obs", obs.shape, obs.dtype)
ale = env.unwrapped.ale
print("ram size", len(ale.getRAM()))
rng = np.random.default_rng(0)
rows = []
done = False; t = 0
while not done and t < 1500:
    a = int(rng.integers(env.action_space.n))
    obs, r, term, trunc, info = env.step(a)
    rows.append(ale.getRAM().copy())
    t += 1
    done = term or trunc
R = np.array(rows)
out = "/Users/mdadnankhalid/Documents/Competitions/Winter Projects/neural-world-model/project/scratch/scout-riverraid/ram_trace.npy"
np.save(out, R)
print("steps", t, "lives", info.get("lives"), "terminated", term)
for idx in [50, 51, 55, 56, 117]:
    col = R[:, idx]
    print(idx, "min", col.min(), "max", col.max(), "first10", col[:10].tolist(), "unique", len(np.unique(col)))
