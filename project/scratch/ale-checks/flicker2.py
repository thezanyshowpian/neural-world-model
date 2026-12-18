# Stricter flicker metric: an isolated-change pixel (differs from t-1 and t+1, equal to each other)
# counts only if >=6 such pixels fall inside one 4x4 window (sprite-sized cluster, not 1-px noise).
import numpy as np, gymnasium as gym, ale_py, json
gym.register_envs(ale_py)
ids = {"riverraid": "ALE/Riverraid-v5", "enduro": "ALE/Enduro-v5", "atlantis": "ALE/Atlantis-v5"}
out = {}
for name, eid in ids.items():
    env = gym.make(eid, frameskip=1, repeat_action_probability=0.0)
    rng = np.random.default_rng(0); env.reset(seed=1); fr = []
    for _ in range(2000):
        o = env.step(int(rng.integers(env.action_space.n)))
        fr.append(o[0])
        if o[2] or o[3]: env.reset()
    env.close()
    g = np.stack(fr).astype(np.int16).sum(-1) // 3
    def metric(seq):
        a, b, c = seq[:-2], seq[1:-1], seq[2:]
        m = ((b != a) & (b != c) & (a == c)).astype(np.float32)
        pad = np.pad(m, ((0,0),(0,3),(0,3)))
        dense = sum(pad[:, i:i+m.shape[1], j:j+m.shape[2]] for i in range(4) for j in range(4))  # 4x4 window count
        return float(((dense.reshape(len(m), -1).max(1)) >= 6).mean())
    out[name] = {"raw_frac_frames_cluster": metric(g),
                 "maxpool2_frac_frames_cluster": metric(np.maximum(g[:-1], g[1:]))}
    print(name, out[name], flush=True)
json.dump(out, open("/Users/mdadnankhalid/Documents/Competitions/Winter Projects/neural-world-model/project/scratch/ale-checks/flicker2.json", "w"), indent=1)
