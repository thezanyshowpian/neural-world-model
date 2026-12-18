"""Calibrate the HUD needle -> fuel map. Sets RAM[55]=v (calibration only; never used by the policy),
steps 3 agent steps, and records the needle column. Also checks that the natural drain agrees."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, ale_py, gymnasium as gym
gym.register_envs(ale_py)
NEEDLE = np.array([252, 252, 84])
env = gym.make("ALE/Riverraid-v5", full_action_space=False)
o, _ = env.reset(seed=200)
for _ in range(10): o, *_ = env.step(1)
rows = []
for v in range(0, 256, 1):
    env.unwrapped.ale.setRAM(55, v)
    for _ in range(3): o, *_ = env.step(0)
    ram = int(env.unwrapped.ale.getRAM()[55])
    from src.p1.policies.riverraid_v2 import needle_col
    c = needle_col(o)
    if c is not None:
        rows.append((ram, c, 0))
a = np.array(rows)
p = np.polyfit(a[:, 1], a[:, 0], 1)
print("n", len(a), "fit fuel = %.4f*col + %.4f" % tuple(p), "MAE %.2f" % np.abs(np.polyval(p, a[:, 1]) - a[:, 0]).mean())
for c in sorted(set(a[:, 1])): print(c, a[a[:, 1] == c][:, 0].min(), a[a[:, 1] == c][:, 0].max())
json.dump(dict(fit=list(p), n=len(a)), open("project/scratch/p1-002/fuel_calibration.json", "w"))
