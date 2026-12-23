"""Situation features for the noisy explorer, shared by the live policy and the offline measures (one definition).

A "situation box" is four coarse facts about one frame: stage (5) x speed (3) x lateral position (3) x nearest car (3) = 135.
A "cell" is a box plus the key pressed there: 135 x 9 = 1215 cells. Every key in every situation = every reachable cell filled.
Everything comes from the emulator RAM and the stage pixels, so it is exact and cheap; replaying a stored episode (the game is
deterministic given seed and keys) gives the same numbers as the live policy saw."""
from __future__ import annotations

import numpy as np

from src.data import format as fmt
from src.data.policies.scripted.adnan import perception as per

N_ACT = fmt.N_ACTIONS
BRAKES = (4, 5, 6)
STEER = (2, 3, 5, 6, 7, 8)
SPEED_EDGES = (20, 40)          # speed byte (6 = crawl, ~60 = top speed): low < 20 <= mid < 40 <= high
EDGE_PX = (76.0, 94.0)          # player centre x in px (RAM formula): left edge < 76, right edge > 94, else centre; the car
#                                 can only reach about 71..100 at all (measured: it stops against the road side)
NEAR_DY = 40                    # a car in our lane within 40 px ahead is "near"
CORRIDOR_PX = 28                # "our lane" = within 28 px sideways
MAX_AHEAD = 120
N_BOX = len(fmt.STAGE_NAMES) * 3 * 3 * 3
N_CELL = N_BOX * N_ACT
STILL_SPEED, STILL_STEPS = 10, 10          # standing still: speed under 10 for 10+ steps
EDGE_STEPS = 8                             # at the road edge for 8+ steps
FAST_BRAKE_SPEED, FAST_BRAKE_STEPS = 30, 3 # a brake key held 3+ steps while at speed 30+
STEER_NOCAR_STEPS = 3                      # a steering key held 3+ steps with no car ahead in the lane
RARE = ("standing_still", "road_edge", "brake_at_speed", "steer_no_car")


def box_parts(obs, ram):
    """(stage 0..4, speed bucket 0..2, lateral 0..2, nearest car 0 none / 1 far / 2 near), speed, player x px."""
    lab = per.stage_of(obs)
    stage = fmt.STAGE_NAMES.index("dusk" if lab == "dusk/dawn" else lab)
    speed = int(ram[22])
    sb = int(speed >= SPEED_EDGES[0]) + int(speed >= SPEED_EDGES[1])
    px = per.player_x(ram)
    lb = 0 if px < EDGE_PX[0] else 2 if px > EDGE_PX[1] else 1
    ahead = [per.PLAYER_Y - y for _, y, x in per.cars_from_ram(ram)
             if 0 < per.PLAYER_Y - y <= MAX_AHEAD and abs(x + 4 - px) <= CORRIDOR_PX]
    cb = 0 if not ahead else 2 if min(ahead) <= NEAR_DY else 1
    return (stage, sb, lb, cb), speed, px


def box_index(p):
    s, sb, lb, cb = p
    return ((s * 3 + sb) * 3 + lb) * 3 + cb


def box_name(i):
    cb, i = i % 3, i // 3
    lb, i = i % 3, i // 3
    sb, s = i % 3, i // 3
    return (f"{fmt.STAGE_NAMES[s]}/{('slow', 'mid', 'fast')[sb]}/{('left edge', 'centre', 'right edge')[lb]}/"
            f"{('no car', 'far car', 'near car')[cb]}")


class Tracker:
    """Counts cells and the rare situations while an episode runs (live) or is replayed (offline)."""
    LIMITS = {"standing_still": STILL_STEPS, "road_edge": EDGE_STEPS, "brake_at_speed": FAST_BRAKE_STEPS,
              "steer_no_car": STEER_NOCAR_STEPS}

    def __init__(self):
        self.cells = [0] * N_CELL      # a plain list: the recorder saves the policy's describe() dict AFTER the episode, so
        #                                the policy hands out these same objects and they fill up while the episode runs
        self.run = dict.fromkeys(RARE, 0)
        self.rare = dict.fromkeys(RARE, 0)
        self.steps = 0

    def update(self, p, speed, action):
        self.steps += 1
        self.cells[box_index(p) * N_ACT + action] += 1
        now = {"standing_still": speed < STILL_SPEED, "road_edge": p[2] != 1,
               "brake_at_speed": action in BRAKES and speed >= FAST_BRAKE_SPEED,
               "steer_no_car": action in STEER and p[3] == 0}
        for k, on in now.items():
            self.run[k] = self.run[k] + 1 if on else 0
            if self.run[k] == self.LIMITS[k]:
                self.rare[k] += 1

    def summary(self):
        return {"cells": list(self.cells), "rare": dict(self.rare), "steps": self.steps}


def replay(path):
    """Replay a stored episode (same seed, same keys) and return a Tracker. Also checks the replay matches the file."""
    from src.data import record
    ep = fmt.read_episode(path)
    env = record.make_env()
    try:
        obs, _ = env.reset(seed=int(ep["seed"]))
        tr, off = Tracker(), 0
        for t, a in enumerate(ep["actions"].astype(int)):
            ram = record.ale_ram(env)
            p, speed, _ = box_parts(obs, ram)
            off += int("ram_speed" in ep and speed != int(ep["ram_speed"][t]))
            tr.update(p, speed, int(a))
            obs, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                break
    finally:
        env.close()
    from src.data.events import detect_events
    ev = detect_events(ep)
    out = tr.summary()
    out["mismatch"] = off
    out["events"] = {k: int(ev[k]["count"]) for k in ("overtakes", "passed", "crashes", "braking", "swerving")}
    return out


def _replay_safe(path):
    try:
        return replay(path)
    except Exception as e:          # one bad file must not stop a baseline run
        return {"error": f"{path}: {e}"}


def baseline(paths, workers=4):
    """Boxes and rare-situation rates of existing (expert) episodes -> small dict, saved as the novelty baseline."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        rs = pool.map(_replay_safe, list(paths))
    good = [r for r in rs if "cells" in r]
    cells = np.sum([r["cells"] for r in good], 0)
    steps = sum(r["steps"] for r in good)
    hours = steps / fmt.STEPS_PER_SECOND / 3600
    return {"episodes": len(good), "hours": hours, "steps": steps, "cells": cells.tolist(),
            "rare_per_hour": {k: sum(r["rare"][k] for r in good) / hours for k in RARE},
            "events_per_hour": {k: sum(r["events"][k] for r in good) / hours for k in good[0]["events"]},
            "mismatch_steps": sum(r["mismatch"] for r in good), "errors": [r["error"] for r in rs if "error" in r][:5]}


if __name__ == "__main__":
    import argparse, glob, json, os
    ap = argparse.ArgumentParser(description="Make the novelty baseline (boxes and rare-situation rates) from existing episodes.")
    ap.add_argument("data", help="folder of episodes (any depth)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1, help="use every n-th episode")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(a.data, "**", "*.npz"), recursive=True) if not p.endswith(".tmp.npz"))[::a.every]
    r = baseline(paths, a.workers)
    json.dump(r, open(a.out, "w"))
    print(f"{r['episodes']} episodes, {r['hours']:.2f} h, replay mismatches {r['mismatch_steps']}, rates/h:",
          {k: round(v) for k, v in {**r['rare_per_hour'], **r['events_per_hour']}.items()}, r["errors"])
