"""Param search for RiverRaidV2 on TUNING seeds (100-103+), never the eval seeds 0-7.
usage: python project/scratch/p1-002/tune.py '<json list of param dicts>' [seeds_start n_seeds max_steps]"""
import sys, json, os
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool
import numpy as np


def ep(a):
    params, seed, maxs = a
    import ale_py, gymnasium as gym
    gym.register_envs(ale_py)
    from src.p1.policies import RiverRaidV2
    env = gym.make("ALE/Riverraid-v5", full_action_space=False)
    o, info = env.reset(seed=seed)
    pol = RiverRaidV2(**params); pol.reset(seed)
    br, lives, deaths = 0, 4, []
    for t in range(maxs):
        o, r, te, tr, info = env.step(pol.act(o, info))
        if r >= 500: br += 1
        l = info.get("lives", lives)
        if l < lives:
            deaths.append((t, int(env.unwrapped.ale.getRAM()[55])))
            lives = l
        if te or tr: break
    return br, t + 1, deaths


if __name__ == "__main__":
    plist = json.loads(sys.argv[1])
    s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    ms = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    with Pool(6) as pool:
        for p in plist:
            res = pool.map(ep, [(p, s0 + i, ms) for i in range(n)])
            line = dict(params=p, bridges=[r[0] for r in res], steps=[r[1] for r in res],
                        mean_br=float(np.mean([r[0] for r in res])), deaths=[r[2] for r in res])
            print(json.dumps(line), flush=True)
            open("project/scratch/p1-002/tuning_log.jsonl", "a").write(json.dumps(dict(line, seeds=[s0, n, ms])) + "\n")
