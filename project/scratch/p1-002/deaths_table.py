"""Per-episode event table (bridges, deaths with cause/fuel) for RiverRaidV2 params.
usage: python project/scratch/p1-002/deaths_table.py '<params json>' first_seed n_seeds"""
import sys, os, json
sys.path.insert(0, os.getcwd())
from multiprocessing import Pool


def f(a):
    P, seed = a
    import ale_py, gymnasium as gym
    from collections import deque
    from src.p1.policies import RiverRaidV2, death_cause
    gym.register_envs(ale_py)
    env = gym.make("ALE/Riverraid-v5", full_action_space=False)
    o, _ = env.reset(seed=seed); pol = RiverRaidV2(**P)
    fb = deque(maxlen=120); fuel = []; pl = 4; out = []; br = 0
    for t in range(2000):
        o, r, te, tr, i = env.step(pol.act(o, {})); fb.append(o.copy()); fuel.append(int(env.unwrapped.ale.getRAM()[55]))
        if r >= 500: br += 1; out.append((t, "BRIDGE"))
        if i["lives"] < pl: out.append((t, death_cause(list(fb), fuel)["cause"], br, fuel[-1])); pl = i["lives"]
        if te or tr: break
    return seed, t + 1, out


if __name__ == "__main__":
    P = json.loads(sys.argv[1]); s0, n = int(sys.argv[2]), int(sys.argv[3])
    with Pool(6) as p:
        for s, T, o in p.map(f, [(P, s) for s in range(s0, s0 + n)]): print(s, T, o)
