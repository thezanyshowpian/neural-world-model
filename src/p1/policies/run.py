"""Runner. Example:
  .venv/bin/python -m src.p1.policies.run --game riverraid --policy scripted --episodes 5 --max-steps 5000
Env: gym.make('ALE/<Game>-v5') defaults (frameskip 4, sticky 0.25), full_action_space=False.
One agent step = 4 raw frames = 1/15 s at 60 fps (seconds = steps*4/60).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from .metrics import ahash8, phash16

GAMES = {"riverraid": "ALE/Riverraid-v5", "enduro": "ALE/Enduro-v5", "atlantis": "ALE/Atlantis-v5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "project", "scratch", "p1-001")


def make_policy(game: str, name: str, n_actions: int):
    from . import AtlantisFireRotation, EnduroScripted, RandomPersist, RiverRaidScripted
    if name == "random":
        return RandomPersist(n_actions, 1)
    if name == "random_persist":
        return RandomPersist(n_actions, 4)
    if name == "scripted":
        return {"riverraid": RiverRaidScripted, "enduro": EnduroScripted, "atlantis": AtlantisFireRotation}[game]()
    if name == "scripted_fuel" and game == "riverraid":
        from .riverraid import RiverRaidScripted as R
        return R(chase_fuel=True)
    if name == "scripted_fast" and game == "riverraid":
        from .riverraid import RiverRaidScripted as R
        return R(fast=True)
    if name == "scripted_wander" and game == "enduro":
        return EnduroScripted(wander=0.02)
    if name == "fire_rotation" and game == "atlantis":
        return AtlantisFireRotation()
    raise ValueError(f"unknown policy {name} for {game}")


def run_episode(args):
    game, pol_name, seed, max_steps, keep_frames = args
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    from .enduro import stage_palette
    from .riverraid import fuel_gauge
    env = gym.make(GAMES[game], full_action_space=False)
    n_act = env.action_space.n
    pol = make_policy(game, pol_name, n_act)
    obs, info = env.reset(seed=seed)
    pol.reset(seed)
    ph16, ah8 = set(), set()
    acts = Counter()
    rewards = Counter()
    score, steps, big = 0.0, 0, []
    lives_tr, fuel_tr, pal_first, strip = [], [], {}, []
    pal_count = Counter()
    ended = "cap"
    for t in range(max_steps):
        a = pol.act(obs, info)
        obs, r, te, tr, info = env.step(a)
        steps += 1
        acts[a] += 1
        score += r
        if r:
            rewards[int(r)] += 1
        if r >= 500 and game == "riverraid":
            big.append(t)
        ph16.add(phash16(obs))
        ah8.add(ahash8(obs))
        if t % 50 == 0:
            lives_tr.append((t, int(info.get("lives", -1))))
            if game == "riverraid":
                fuel_tr.append((t, fuel_gauge(obs)))
        if game == "enduro":
            p = stage_palette(obs)
            pal_count[p] += 1
            if p not in pal_first:
                pal_first[p] = (t, obs.copy())
        if keep_frames and t % keep_frames == 0:
            strip.append(obs.copy())
        if te or tr:
            ended = "terminated" if te else "truncated"
            break
    env.close()
    return dict(seed=seed, steps=steps, score=score, ended=ended, ph16=ph16, ah8=ah8,
                acts=dict(acts), rewards=dict(rewards), bridge_steps=big, lives=lives_tr,
                fuel=fuel_tr, pal_count=dict(pal_count), pal_first=pal_first, strip=strip,
                n_actions=n_act, n_ph16=len(ph16), n_ah8=len(ah8))


def summarize(game, pol_name, eps, max_steps):
    st = np.array([e["steps"] for e in eps])
    sc = np.array([e["score"] for e in eps])
    acts = np.zeros(eps[0]["n_actions"])
    for e in eps:
        for k, v in e["acts"].items():
            acts[int(k)] += v
    p = acts / acts.sum()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum() / np.log2(len(p)))
    s = dict(game=game, policy=pol_name, episodes=len(eps), max_steps=max_steps,
             steps_mean=float(st.mean()), steps_min=int(st.min()), steps_max=int(st.max()),
             sec_mean=float(st.mean() * 4 / 60), sec_min=float(st.min() * 4 / 60), sec_max=float(st.max() * 4 / 60),
             hit_cap=int(sum(e["ended"] == "cap" for e in eps)),
             score_mean=float(sc.mean()), score_min=float(sc.min()), score_max=float(sc.max()),
             ph16_per_ep_mean=float(np.mean([e["n_ph16"] for e in eps])),
             ph16_union=len(set().union(*[e["ph16"] for e in eps])),
             ah8_per_ep_mean=float(np.mean([e["n_ah8"] for e in eps])),
             ah8_union=len(set().union(*[e["ah8"] for e in eps])),
             action_entropy_norm=ent, actions_used=int((acts > 0).sum()), n_actions=len(acts),
             per_episode=[dict(seed=e["seed"], steps=e["steps"], score=e["score"], ended=e["ended"],
                               n_ph16=e["n_ph16"], n_ah8=e["n_ah8"]) for e in eps])
    if game == "riverraid":
        s["bridges_per_ep"] = [len(e["bridge_steps"]) for e in eps]
        s["bridge_steps"] = [e["bridge_steps"] for e in eps]
        s["lives_trace"] = [e["lives"] for e in eps]
        s["fuel_needle_trace"] = [e["fuel"] for e in eps]
        s["reward_counts"] = [e["rewards"] for e in eps]
    if game == "enduro":
        tot = Counter()
        first = {}
        for e in eps:
            for k, v in e["pal_count"].items():
                tot[k] += v
        s["palettes"] = [dict(sky=list(k[0]), ground=list(k[1]), steps_total=v) for k, v in tot.most_common()]
        s["palette_per_ep"] = [[dict(sky=list(k[0]), ground=list(k[1]), steps=v) for k, v in e["pal_count"].items()] for e in eps]
    return s


def save_strip(path, frames, n=8):
    from PIL import Image
    if not frames:
        return
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    Image.fromarray(np.concatenate([frames[i] for i in idx], 1)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=list(GAMES))
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=os.path.normpath(OUT))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    keep = max(a.max_steps // 40, 1)
    jobs = [(a.game, a.policy, a.seed + i, a.max_steps, keep if i == 0 else 0) for i in range(a.episodes)]
    with Pool(min(a.workers, a.episodes)) as pool:
        eps = pool.map(run_episode, jobs)
    s = summarize(a.game, a.policy, eps, a.max_steps)
    s["wall_s"] = time.time() - t0
    tag = f"{a.game}_{a.policy}"
    json.dump(s, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    save_strip(os.path.join(a.out, tag + "_strip.png"), eps[0]["strip"])
    if a.game == "enduro":
        from PIL import Image
        from .enduro import stage_label
        seen = {}
        for e in eps:
            for k, (t, fr) in e["pal_first"].items():
                if k not in seen or t < seen[k][0]:
                    seen[k] = (t, fr)
        order = sorted(seen.items(), key=lambda kv: kv[1][0])[:20]
        if order:
            fr = [f[:, :, :] for _, (_, f) in order]
            fr += [np.zeros_like(fr[0])] * (-len(fr) % 5)
            rows = [np.concatenate(fr[i:i + 5], 1) for i in range(0, len(fr), 5)]
            Image.fromarray(np.concatenate(rows, 0)).save(
                os.path.join(a.out, tag + "_palettes_first_seen.png"))
            s["palette_first_seen_steps"] = [dict(sky=list(k[0]), ground=list(k[1]), step=t, stage=stage_label(k)) for k, (t, _) in order]
            json.dump(s, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print({k: v for k, v in s.items() if not isinstance(v, (list, dict))})
    if a.game == "riverraid":
        print("bridges/ep", s["bridges_per_ep"])


if __name__ == "__main__":
    main()
