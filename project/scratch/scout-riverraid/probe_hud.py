import numpy as np, gymnasium as gym, ale_py
from PIL import Image
gym.register_envs(ale_py)
OUT = "/Users/mdadnankhalid/Documents/Competitions/Winter Projects/neural-world-model/project/scratch/scout-riverraid/"
env = gym.make("ALE/Riverraid-v5", obs_type="rgb")
ale = env.unwrapped.ale
env.reset(seed=1)
obs_list, fuel, xs, ram_sets = [], [], [], []
# NOOP only (no fire, no move) for a fixed span; fuel drains monotonically
rng = np.random.default_rng(0)
for t in range(1500):
    a = int(rng.integers(18))
    obs, r, term, trunc, info = env.step(a)
    ram = ale.getRAM()
    obs_list.append(obs.copy())
    fuel.append(int(ram[55]))
    xs.append(int(ram[51]))
    if term or trunc:
        break
F = np.array(fuel, dtype=np.float32)
# keep only the monotone-decreasing segment before the first refuel jump
up = np.where(np.diff(F) > 0)[0]
end = up[0] + 1 if len(up) else len(F)
O = np.array(obs_list[:end]).astype(np.float32)
F = F[:end]
print("frames", len(O), "fuel range", F.min(), F.max(), "unique fuel", len(np.unique(F)))
# correlation of each pixel channel with fuel
Om = O - O.mean(0)
Fm = F - F.mean()
cov = (Om * Fm[:, None, None, None]).mean(0)
sd = np.sqrt((Om ** 2).mean(0)) * np.sqrt((Fm ** 2).mean()) + 1e-6
corr = (cov / sd).mean(-1)  # average across RGB
idx = np.dstack(np.unravel_index(np.argsort(-np.abs(corr).ravel())[:30], corr.shape))[0]
print("top |corr| pixels (row, col, corr):")
for rr, cc in idx:
    print(int(rr), int(cc), round(float(corr[rr, cc]), 3))
rows = idx[:, 0]; cols = idx[:, 1]
print("row range of top-30:", rows.min(), rows.max(), "col range:", cols.min(), cols.max())
Image.fromarray(O[0].astype(np.uint8)).resize((640, 840), Image.NEAREST).save(OUT + "frame0_x4.png")
np.save(OUT + "hud_corr.npy", corr)
print("fuel first/last", F[0], F[-1])
