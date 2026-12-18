"""Random search over RiverRaidV2 parameters on tuning seeds 100-105 (eval seeds are 0-7).
usage: python project/scratch/p1-002/tune_random.py N rng_seed [first_seed n_seeds max_steps]"""
import sys, os, json
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from multiprocessing import Pool
from tune import ep

SPACE = dict(
    hw=[4, 5, 6, 7], look=[60, 80, 110, 140], path_min=[0, 10, 30, 60], refuel_thr=[100, 140, 170, 200, 230],
    depot_w=[1.5, 3.0, 6.0], depot_slow=[0, 90, 130], slow_d=[0, 40, 70], centre_w=[0.2, 0.5, 1.0],
    lam=[0.5, 1.0, 2.0], dead=[2, 3, 5], hw_near=[8, 10, 12], near_rows=[20, 30, 40],
    plan_steps=[0, 30, 40], lat=[1, 2], plan_margin=[0, 3, 6])

if __name__ == "__main__":
    n, rs = int(sys.argv[1]), int(sys.argv[2])
    s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    ns = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    ms = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    rng = np.random.default_rng(rs)
    with Pool(6) as pool:
        for i in range(n):
            p = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
            res = pool.map(ep, [(p, s0 + j, ms) for j in range(ns)])
            br = [r[0] for r in res]; st = [r[1] for r in res]
            line = dict(params=p, bridges=br, steps=st, mean_br=float(np.mean(br)),
                        frac900=float(np.mean([x >= 900 for x in st])), seeds=[s0, ns, ms], search_seed=rs)
            print(json.dumps(line), flush=True)
            open("project/scratch/p1-002/tuning_log.jsonl", "a").write(json.dumps(line) + "\n")
