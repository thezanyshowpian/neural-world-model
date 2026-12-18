import numpy as np, gymnasium as gym, ale_py
gym.register_envs(ale_py)
env = gym.make("ALE/Riverraid-v5", obs_type="rgb")
ale = env.unwrapped.ale
env.reset(seed=1)
rng = np.random.default_rng(0)
frames, fuel = [], []
for t in range(1500):
    a = int(rng.integers(18))
    obs, r, term, trunc, info = env.step(a)
    frames.append(obs.copy()); fuel.append(int(ale.getRAM()[55]))
    if term or trunc:
        break
F = np.array(fuel)
up = np.where(np.diff(F) > 0)[0]
end = up[0] + 1 if len(up) else len(F)
F = F[:end]; frames = frames[:end]
rows = slice(160, 200); cols = slice(55, 115)

def yellow(i):
    crop = frames[i][rows, cols].astype(int)
    yel = (crop[..., 0] > 150) & (crop[..., 1] > 150) & (crop[..., 2] < 120)
    ys, xs = np.nonzero(yel)
    return xs + cols.start, ys + rows.start

med_col = []
for i in range(len(frames)):
    xs, ys = yellow(i)
    med_col.append(float(np.median(xs)) if len(xs) else np.nan)
med_col = np.array(med_col)
print("frames", len(frames), "fuel first/last", F[0], F[-1])
print("fuel, median yellow col (every 25 frames):")
for i in range(0, len(frames), 25):
    print(int(F[i]), med_col[i])
ok = ~np.isnan(med_col)
print("corr(fuel, yellow median col) =", round(float(np.corrcoef(F[ok], med_col[ok])[0, 1]), 3), "n=", int(ok.sum()))
xs, ys = yellow(0)
print("yellow pixels at frame 0 (col,row) unique cols:", sorted(set(xs.tolist())), "rows:", sorted(set(ys.tolist())))
