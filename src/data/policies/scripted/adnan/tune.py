"""Optuna tuner for AdnanExpert (ticket p1-007; iteration 2: p1-009; spec: project/proposals/2026-12-20-scripted-expert-iter2.md,
section USER DECISIONS 2, 3, 4, 6).

One study per personality (TPE, multivariate, median pruner, sqlite, resumable). Studies are named by a --tag (default "iter2"):
db = <dir>/study_<personality>_<tag>.db, study name adnan_<personality>_<tag>. An iter2 db never loads iter-1 trials. Iter-1 dbs
(study_<p>.db, legacy name, or study_<p>_iter1.db) are read with --tag iter1 by `report`; stored objective values are never recomputed.
  python -m src.data.policies.scripted.adnan.tune run --personality racer --minutes 30 [--tag iter2] [--warm-from DB]
  python -m src.data.policies.scripted.adnan.tune report [--personality P] [--tag T] [--from-reeval]
  python -m src.data.policies.scripted.adnan.tune reeval --personality P [--top 5] [--seeds 10]   (writes <dir>/reeval_<P>_<tag>.json)
  python -m src.data.policies.scripted.adnan.tune write-ranges [--personality P] [--from-reeval] [--out PATH]   (default out: knobs.TUNED_FILE)

Trial = one knob setting run on 3 fresh env seeds (1000+100*trial+j) in lockstep; objective (maximise) =
median passes + day-2 bonus (W_DAY2_BONUS if median passes >= DAY2_PASSES) + brake-goal bonus - penalties (see `objective_value`).
reeval = the top trials re-run on 10 fresh seeds REEVAL_SEED0 + 100*rank + j (outside the 1000+100*trial family).

B: |B| range (lo, hi) with lo == 0 is searched signed in [-hi, hi]. LaneHugger (lo > 0) searches the magnitude [lo, hi] only; the sign
is the constant LANEHUGGER_B_SIGN = +1.0 (no categorical B_sign). Choice: in the iter-1 lanehugger db (786 trials, 159 complete) all of
the 12 best completed trials had B_sign = +1 (best value -82.2, mean -137 over 141 trials; the 18 B_sign = -1 trials: best -140.0, mean -213), so
+1 is fixed.
Per-sign numbers (iter-1 db, completed trials): B_sign=+1: 141 trials, median |xoff| 4.28 px, max 5.68, 0 meet the signature
(|mean x offset| >= 8 px), best value -82.2; B_sign=-1: 18 trials, median xoff 2.58, max 4.66, 0 meet it, best value -140.0.
The signature criterion therefore could not discriminate the sign: it was never reached with either sign (best values are all
dominated by the 150 signature penalty), so +1 rests on the objective alone (+1 explored far more and won). Reaching 8 px looks
like a policy / B-range problem, not a sign problem.
Fixed knobs (lo == hi) are not searched.
On resume the sampler seed is base_seed + n_existing_trials so the random start-up draws are not replayed. A fresh study is
warm-started with the top 5 completed iter-1 trials (enqueue_trial; params clipped into the current search space).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np

from src.data import events
from src.data import format as fmt
from src.data import record
from src.data.policies.scripted.adnan import knobs as K
from src.data.policies.scripted.adnan.policy import AdnanExpert

PERSONALITY_NAMES = ("racer", "cautious", "weaver", "lanehugger", "novice", "wildcard")
CRASH_BANDS = {"racer": (5, 12), "cautious": (0, 6), "novice": (6, 12)}   # iter 2 (decision 4); iter 1: 3-10 / 1-6 / 5-12; iter 3 final: Cautious has no lower limit (user, 2026-12-20)
DEFAULT_BAND = (3, 8)                                                  # weaver, lanehugger, wildcard
DAY_STEPS = 3328
PRUNE_STEP = 1000
PX_PER_RAM_UNIT = 0.571     # record.py: screen_x = 85.09 - 0.571 * int8(ram[46])
BRAKE_ACTIONS = (4, 5, 6)
SHARE_MIN, SHARE_MIN_BRAKE, SHARE_MAX = 0.05, 0.03, 0.35   # iter 2: hard 3 % floor for each of 4/5/6, 5 % for the rest, 35 % cap
LANEHUGGER_SIG_PX = 5.0       # iter-3 D6 (was 8; iter-2 max seen 5.7, median 4.3)
W_CRASH = 20.0                 # per crash outside the band, on the median crashes over seeds
W_SHARE, W_SIGNATURE = 600.0, 150.0
W_DAY2_BONUS, DAY2_PASSES = 30.0, 200      # +30 when the median passes reach 200 (iter 1: 100 * day2_fraction)
W_BRAKE_GOAL, BRAKE_GOAL = 40.0, 0.04      # soft goal: up to +40 for brake shares (4, 5, 6) rising to 4 % each, nothing beyond
LANEHUGGER_B_SIGN = 1.0
FIXED_B_SIGN = {"lanehugger": LANEHUGGER_B_SIGN}
DEFAULT_DIR = os.path.join("runs", "m1-2")
DEFAULT_TAG = "iter2"
TOP_FRACTION = 0.2
WARM_TOP = 5
REEVAL_SEED0 = 50000          # reeval seeds = REEVAL_SEED0 + 100 * rank + j
REEVAL_NEAR, REEVAL_WIDEN, REEVAL_MIN_KEEP = 0.15, 0.10, 3


# ---------------------------------------------------------------- evaluator
def _sanitize(x):
    return x.item() if isinstance(x, np.generic) else x


def evaluate(personality, knobs, seeds, max_steps=3600, prune_cb=None, ranges=None, make_env=None):
    """Run one AdnanExpert(personality, knobs) per seed on its own real env, stepping all envs in lockstep (one step each
    per round), RAM injected into info exactly as record.record_episode does. No frames are stored.
    prune_cb(step, value) is called once when step == PRUNE_STEP with the intermediate objective (median passes so far *
    3328/1000); it may raise (optuna.TrialPruned) to abort. Returns a metrics dict (medians over seeds) plus per-episode
    data under "episodes" and the taken actions under "actions"."""
    seeds = [int(s) for s in seeds]
    make_env = make_env or record.make_env
    envs, pols, obs, infos = [], [], [], []
    try:
        for s in seeds:
            env = make_env()
            envs.append(env)
            pol = AdnanExpert(personality=personality, knobs=knobs, ranges=ranges)
            pol.reset(s)
            pols.append(pol)
            o, i = env.reset(seed=s)
            obs.append(o)
            infos.append(i)
        n = len(seeds)
        done = [False] * n
        actions = [[] for _ in range(n)]
        passes = [0] * n
        speeds = [[_ram_byte(e, 22)] for e in envs]
        xs = [[_ram_byte(e, 46)] for e in envs]
        t0 = time.time()
        step = 0
        while not all(done) and step < max_steps:
            for j in range(n):
                if done[j]:
                    continue
                r = record.ale_ram(envs[j])
                a = int(pols[j].act(obs[j], infos[j] if r is None else {**infos[j], "ram": r}))
                obs[j], rew, term, trunc, infos[j] = envs[j].step(a)
                actions[j].append(a)
                passes[j] += int(rew == 1)
                speeds[j].append(_ram_byte(envs[j], 22))
                xs[j].append(_ram_byte(envs[j], 46))
                if term or trunc:
                    done[j] = True
            step += 1
            if prune_cb is not None and step == PRUNE_STEP:
                prune_cb(step, float(np.median(passes)) * DAY_STEPS / PRUNE_STEP)
        wall = time.time() - t0
    finally:
        for e in envs:
            e.close()
    eps = []
    for j in range(n):
        a = np.array(actions[j], int)
        sp = np.array(speeds[j], np.int64)
        x = events.ram_player_x(np.array(xs[j], np.uint8)).astype(float)
        eps.append(dict(seed=seeds[j], steps=len(a), passes=passes[j], crashes=len(events.ram_crashes(sp)),
                        shares=(np.bincount(a, minlength=fmt.N_ACTIONS) / max(len(a), 1)).tolist(),
                        speed=float(sp.mean()), xoff=float(x.mean() * PX_PER_RAM_UNIT), day2=len(a) > DAY_STEPS))
    total = sum(e["steps"] for e in eps)
    return dict(passes=float(np.median([e["passes"] for e in eps])),
                crashes=float(np.median([e["crashes"] for e in eps])),
                shares=np.median([e["shares"] for e in eps], axis=0).tolist(),
                speed=float(np.median([e["speed"] for e in eps])),
                xoff=float(np.median([abs(e["xoff"]) for e in eps])),
                day2=float(np.mean([e["day2"] for e in eps])),
                steps=total, wall=wall, steps_per_s=total / max(wall, 1e-9),
                episodes=eps, actions=actions)


def _ram_byte(env, i):
    r = record.ale_ram(env)
    return 0 if r is None else int(r[i])


# ---------------------------------------------------------------- objective
def crash_band(personality):
    return CRASH_BANDS.get(personality, DEFAULT_BAND)


def signature_violated(personality, m):
    sh = m["shares"]
    if personality == "racer":
        return m["speed"] < 38
    if personality == "cautious":
        return sh[4] + sh[5] + sh[6] < 0.08
    if personality == "weaver":   # pure steer (2, 3) + steer-fire (7, 8)
        return sh[2] + sh[3] + sh[7] + sh[8] < 0.35
    if personality == "lanehugger":
        return abs(m["xoff"]) < LANEHUGGER_SIG_PX
    return False


def brake_bonus(m):
    """+W_BRAKE_GOAL * mean over actions 4, 5, 6 of min(share, BRAKE_GOAL) / BRAKE_GOAL (0 .. 40)."""
    return W_BRAKE_GOAL * sum(min(m["shares"][a], BRAKE_GOAL) for a in BRAKE_ACTIONS) / BRAKE_GOAL / len(BRAKE_ACTIONS)


def day2_bonus(m):
    return W_DAY2_BONUS if m["passes"] >= DAY2_PASSES else 0.0


def objective_value(personality, m):
    """(value, penalties dict) from a metrics dict with passes, crashes, shares, speed, xoff. value = passes + day2_bonus +
    brake_bonus - sum(penalties). m["day2"] (fraction of seeds past day 1) is only reported, not used."""
    lo, hi = crash_band(personality)
    c = m["crashes"]
    p_crash = W_CRASH * (max(0.0, lo - c) + max(0.0, c - hi))
    p_low = p_high = 0.0
    for a, s in enumerate(m["shares"]):
        floor = SHARE_MIN_BRAKE if a in BRAKE_ACTIONS else SHARE_MIN
        p_low += W_SHARE * max(0.0, floor - s)
        p_high += W_SHARE * max(0.0, s - SHARE_MAX)
    p_sig = W_SIGNATURE if signature_violated(personality, m) else 0.0
    pen = dict(crash=p_crash, share_low=p_low, share_high=p_high, signature=p_sig)
    return m["passes"] + day2_bonus(m) + brake_bonus(m) - sum(pen.values()), pen


# ---------------------------------------------------------------- search space
def stable_seed(personality):
    return zlib.crc32(personality.encode()) % (2 ** 31)


def search_space(personality, ranges=None):
    """{knob: (lo, hi)} of the personality (magnitude for B)."""
    r = (ranges or K.load_ranges())[personality]
    return {n: tuple(r.get(n, K.FULL_RANGES[n])) for n in K.KNOB_NAMES}


def suggest_knobs(trial, space, b_sign=None):
    """Draw a knob dict. B: signed in [-hi, hi] when lo <= 0 and b_sign is None; with lo > 0 the magnitude [lo, hi] times
    b_sign (a constant, e.g. LANEHUGGER_B_SIGN), or times a categorical "B_sign" when b_sign is None (legacy iter-1 behaviour)."""
    k = {}
    for n, (lo, hi) in space.items():
        if n == "B":
            if hi <= 0 or lo == hi:
                k[n] = float(lo) * (1.0 if b_sign is None else b_sign)
            elif b_sign is not None:
                k[n] = trial.suggest_float("B", max(lo, 0.0), hi) * b_sign
            elif lo <= 0:
                k[n] = trial.suggest_float("B", -hi, hi)
            else:
                k[n] = trial.suggest_float("B", lo, hi) * trial.suggest_categorical("B_sign", [-1.0, 1.0])
        elif lo == hi:
            k[n] = int(lo) if n in K.INT_KNOBS else float(lo)
        elif n in K.INT_KNOBS:
            k[n] = trial.suggest_int(n, int(round(lo)), int(round(hi)))
        else:
            k[n] = trial.suggest_float(n, lo, hi)
    return k


def knobs_from_params(params, space, b_sign=None):
    """Knob dict from an Optuna params dict (as suggest_knobs would have drawn it); fixed knobs from the space."""
    k = {}
    for n, (lo, hi) in space.items():
        if n == "B":
            if n in params:
                k[n] = float(params[n]) * float(params.get("B_sign", 1.0 if b_sign is None else b_sign))
            else:
                k[n] = float(lo) * (1.0 if b_sign is None else b_sign)
        elif n in params:
            k[n] = int(round(params[n])) if n in K.INT_KNOBS else float(params[n])
        else:
            k[n] = int(lo) if n in K.INT_KNOBS else float(lo)
    return k


def trial_seeds(number):
    return [1000 + 100 * number + j for j in range(3)]


def make_objective(personality, space, ev=evaluate):
    import optuna
    b_sign = FIXED_B_SIGN.get(personality)

    def objective(trial):
        knobs = suggest_knobs(trial, space, b_sign)

        def prune_cb(step, value):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        m = ev(personality, knobs, trial_seeds(trial.number), 3600, prune_cb)
        value, pen = objective_value(personality, m)
        for key in ("passes", "crashes", "shares", "speed", "xoff", "day2", "steps_per_s"):
            trial.set_user_attr(key, _sanitize(m[key]))
        trial.set_user_attr("min_share", float(min(m["shares"])))
        trial.set_user_attr("penalties", pen)
        trial.set_user_attr("bonuses", dict(day2=day2_bonus(m), brake=brake_bonus(m)))
        return value
    return objective


def study_name(personality, tag=DEFAULT_TAG):
    return f"adnan_{personality}_{tag}"


def db_path(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG):
    """<dir>/study_<p>_<tag>.db; for tag "iter1" the legacy iter-1 name study_<p>.db when the tagged file does not exist."""
    path = os.path.abspath(os.path.join(directory, f"study_{personality}_{tag}.db"))
    legacy = os.path.abspath(os.path.join(directory, f"study_{personality}.db"))
    if tag == "iter1" and not os.path.exists(path) and os.path.exists(legacy):
        return legacy
    return path


def make_study(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG):
    import optuna
    os.makedirs(directory, exist_ok=True)
    storage = f"sqlite:///{db_path(personality, directory, tag)}"
    name = study_name(personality, tag)
    try:
        n_old = len(optuna.load_study(study_name=name, storage=storage).trials)
    except KeyError:
        n_old = 0
    sampler = optuna.samplers.TPESampler(seed=stable_seed(personality) + n_old, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0)
    return optuna.create_study(study_name=name, storage=storage, sampler=sampler, pruner=pruner,
                               direction="maximize", load_if_exists=True)


def default_warm_db(personality, directory=DEFAULT_DIR):
    for name in (f"study_{personality}_iter1.db", f"study_{personality}.db"):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


def warm_params(trial, space, b_sign=None):
    """Params dict of an old trial mapped into the current search space (clipped), or None if it does not map
    (a searched knob missing, or a B whose sign differs from the fixed b_sign)."""
    p, out = trial.params, {}
    for n, (lo, hi) in space.items():
        if n == "B":
            if hi <= 0 or lo == hi:
                continue
            if b_sign is not None:
                if p.get("B") is None:
                    return None
                sign = float(p.get("B_sign", 1.0 if p["B"] >= 0 else -1.0))
                if sign != b_sign:
                    return None
                out[n] = min(max(abs(float(p["B"])), max(lo, 0.0)), hi)
            elif lo <= 0:
                if p.get("B") is None:
                    return None
                out[n] = min(max(float(p["B"]) * float(p.get("B_sign", 1.0)), -hi), hi)
            else:
                if p.get("B") is None:
                    return None
                out[n] = min(max(abs(float(p["B"])), lo), hi)
                out["B_sign"] = float(p["B_sign"]) if "B_sign" in p else (1.0 if float(p["B"]) >= 0 else -1.0)
            continue
        if lo == hi:
            continue
        if n not in p:
            return None
        v = min(max(float(p[n]), lo), hi)
        out[n] = min(max(int(round(v)), int(round(lo))), int(round(hi))) if n in K.INT_KNOBS else v
    return out


def warm_start(study, personality, warm_db, space, top=WARM_TOP):
    """Enqueue the top `top` completed trials (by stored objective) of the study in `warm_db` (an iter-1 db) into a
    FRESH `study` (no trials yet). Returns the number enqueued."""
    import optuna
    if warm_db is None or not os.path.exists(warm_db) or study.trials:
        return 0
    old = load_study_file(warm_db)
    if old is None:
        return 0
    b_sign = FIXED_B_SIGN.get(personality)
    n = 0
    for t in sorted(completed(old), key=lambda t: -t.value):
        if n >= top:
            break
        params = warm_params(t, space, b_sign)
        if params is None:
            continue
        study.enqueue_trial(params, skip_if_exists=True)
        n += 1
    return n


def run(personality, minutes=None, trials=None, directory=DEFAULT_DIR, ev=evaluate, tag=DEFAULT_TAG, warm_from="auto",
        ranges=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = make_study(personality, directory, tag)
    space = search_space(personality, ranges)
    if warm_from == "auto":
        warm_from = default_warm_db(personality)
    if warm_from:
        n = warm_start(study, personality, warm_from, space)
        print(f"{personality} [{tag}]: warm-started {n} trials from {warm_from}", flush=True)
    else:
        print(f"{personality} [{tag}]: no warm start (no iter-1 db found / disabled)", flush=True)
    study.optimize(make_objective(personality, space, ev), n_trials=trials,
                   timeout=None if minutes is None else minutes * 60.0, n_jobs=1)
    return study


# ---------------------------------------------------------------- analysis
def load_study_file(path):
    """The (single) study of a sqlite file, or None if the file does not exist / holds no study."""
    import optuna
    if not os.path.exists(path):
        return None
    storage = f"sqlite:///{os.path.abspath(path)}"
    names = optuna.get_all_study_names(storage)
    return optuna.load_study(study_name=names[0], storage=storage) if names else None


def load_study(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG):
    return load_study_file(db_path(personality, directory, tag))


def completed(study):
    import optuna
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def pareto_front(study):
    """Non-dominated completed trials for (passes, min action share), both maximised."""
    pts = [(t, t.user_attrs.get("passes", 0.0), t.user_attrs.get("min_share", 0.0)) for t in completed(study)]
    out = [t for t, p, s in pts if not any(p2 >= p and s2 >= s and (p2 > p or s2 > s) for _, p2, s2 in pts)]
    return sorted(out, key=lambda t: -t.user_attrs.get("passes", 0.0))


def knob_values(trial, space):
    """{knob: value} of a trial; B as magnitude |B|; fixed knobs from the space."""
    p = trial.params
    out = {}
    for n, (lo, hi) in space.items():
        v = p.get(n, lo)
        out[n] = abs(v) if n == "B" else v
    return out


def good_region(study, space, top_fraction=TOP_FRACTION):
    """Per knob the [10th, 90th] percentile over the top 20% of completed trials, clipped to the search range; widened
    +-25% of the range width (still within FULL_RANGES) on a side where a top-trial value touches the edge.
    Returns ({knob: (lo, hi)}, [notes about widening])."""
    done = sorted(completed(study), key=lambda t: -t.value)
    top = done[:max(1, int(np.ceil(top_fraction * len(done))))]
    region, notes = {}, []
    for n, (lo, hi) in space.items():
        vals = np.array([knob_values(t, space)[n] for t in top], float)
        a, b = np.percentile(vals, 10), np.percentile(vals, 90)
        a, b = max(a, lo), min(b, hi)
        w = hi - lo
        full_lo, full_hi = K.FULL_RANGES[n]
        if w > 0:
            tol = 0.02 * w
            if vals.min() <= lo + tol and lo > full_lo:
                a = max(full_lo, lo - 0.25 * w)
                notes.append(f"{n}: top trials touch the lower edge {lo:g}; widened to {a:g}")
            if vals.max() >= hi - tol and hi < full_hi:
                b = min(full_hi, hi + 0.25 * w)
                notes.append(f"{n}: top trials touch the upper edge {hi:g}; widened to {b:g}")
        if n in K.INT_KNOBS:
            a, b = int(np.floor(a)), int(np.ceil(b))
        region[n] = (float(a) if n not in K.INT_KNOBS else a, float(b) if n not in K.INT_KNOBS else b)
    return region, notes


def importances(study):
    import optuna
    try:
        return optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    except Exception as e:  # too few completed trials or no varying params
        return f"unavailable ({type(e).__name__}: {e})"


def report(personalities=PERSONALITY_NAMES, directory=DEFAULT_DIR, out=print, tag=DEFAULT_TAG, from_reeval=False,
           ranges=None):
    """Per personality: best trial, importances, Pareto front, good region of the study (stored objective values are used as
    they are; iter-1 dbs via tag="iter1"). With from_reeval the ranges derived from the reeval json are printed too."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for p in personalities:
        st = load_study(p, directory, tag)
        if st is None:
            continue
        done, space = completed(st), search_space(p, ranges)
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in st.trials)
        out(f"=== {p} [{tag}]: {len(st.trials)} trials, {len(done)} complete, {pruned} pruned")
        if not done:
            continue
        sps = [t.user_attrs["steps_per_s"] for t in done if "steps_per_s" in t.user_attrs]
        if sps:
            out(f"steps/s per trial (3 envs in lockstep): mean {np.mean(sps):.0f}, min {np.min(sps):.0f}, max {np.max(sps):.0f}")
        b = st.best_trial
        out(f"best #{b.number}: value={b.value:.1f} passes={b.user_attrs.get('passes')} crashes={b.user_attrs.get('crashes')} "
            f"min_share={b.user_attrs.get('min_share', 0):.3f} penalties={b.user_attrs.get('penalties')}")
        out("  params: " + ", ".join(f"{k}={v:.3g}" for k, v in b.params.items()))
        imp = importances(st)
        out("importances (fANOVA): " + (imp if isinstance(imp, str) else ", ".join(f"{k}={v:.2f}" for k, v in imp.items())))
        out("pareto front (passes, min share):")
        for t in pareto_front(st):
            out(f"  #{t.number}: passes={t.user_attrs.get('passes')} min_share={t.user_attrs.get('min_share', 0):.3f} value={t.value:.1f}")
        region, notes = good_region(st, space)
        out("good-trial region (top 20%, p10-p90): " + ", ".join(f"{k}=[{a:.3g}, {b:.3g}]" for k, (a, b) in region.items()))
        for nt in notes:
            out("  edge: " + nt)
        if from_reeval:
            data = load_reeval(p, directory, tag)
            if data is None:
                out("  (no reeval file)")
            else:
                reg, kept = reeval_ranges(data, space)
                out(f"ranges from reeval ({len(kept)} trials kept: {kept}): " + ", ".join(f"{k}=[{a:.3g}, {b:.3g}]" for k, (a, b) in reg.items()))


# ---------------------------------------------------------------- reeval
def reeval_path(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG):
    return os.path.join(directory, f"reeval_{personality}_{tag}.json")


def reeval_seeds(rank, n=10):
    return [REEVAL_SEED0 + 100 * rank + j for j in range(n)]


def reeval(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG, top=5, n_seeds=10, ev=evaluate, ranges=None, out=print):
    """Re-evaluate the top `top` completed trials (by stored objective) of the study on n_seeds fresh seeds each
    (REEVAL_SEED0 + 100*rank + j, lockstep like the trial evaluator); write reeval_<p>_<tag>.json and print a table."""
    st = load_study(personality, directory, tag)
    if st is None or not completed(st):
        raise SystemExit(f"no completed trials for {personality} [{tag}] in {directory}")
    space, b_sign = search_space(personality, ranges), FIXED_B_SIGN.get(personality)
    rows = []
    for rank, t in enumerate(sorted(completed(st), key=lambda t: -t.value)[:top]):
        knobs = knobs_from_params(t.params, space, b_sign)
        seeds = reeval_seeds(rank, n_seeds)
        m = ev(personality, knobs, seeds, 3600, None)
        value, pen = objective_value(personality, m)
        eps = [e["passes"] for e in m["episodes"]] if m.get("episodes") else [m["passes"]]
        rows.append(dict(rank=rank, trial=t.number, stored_value=t.value, seeds=seeds, knobs=knobs, params=dict(t.params),
                         xoff=float(m['xoff']),
                         passes_median=float(m["passes"]), passes_p10=float(np.percentile(eps, 10)),
                         crashes_median=float(m["crashes"]), shares=[float(x) for x in m["shares"]],
                         speed=float(m["speed"]), day2=float(m["day2"]), steps_per_s=float(m.get("steps_per_s", 0.0)),
                         objective=float(value), penalties=pen,
                         bonuses=dict(day2=day2_bonus(m), brake=brake_bonus(m))))
    data = dict(personality=personality, tag=tag, n_seeds=n_seeds, rows=rows)
    os.makedirs(directory, exist_ok=True)
    path = reeval_path(personality, directory, tag)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    out(f"{personality} [{tag}] reeval, {n_seeds} fresh seeds per trial ({path})")
    out("rank trial stored  objective  passes_med passes_p10 crashes_med  speed  day2  min_share  steps/s")
    for r in rows:
        out(f"{r['rank']:4d} {r['trial']:5d} {r['stored_value']:7.1f} {r['objective']:10.1f} {r['passes_median']:10.1f} "
            f"{r['passes_p10']:10.1f} {r['crashes_median']:11.1f} {r['speed']:6.1f} {r['day2']:5.2f} {min(r['shares']):10.3f} "
            f"{r['steps_per_s']:8.0f}")
    return data


def load_reeval(personality, directory=DEFAULT_DIR, tag=DEFAULT_TAG):
    path = reeval_path(personality, directory, tag)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def reeval_ranges(data, space):
    """Per knob [min, max] over the re-evaluated trials whose recomputed objective is within 15 % (of |best|) of the best one
    (at least 3 kept, else the 3 best), widened by 10 % of the width on each side, clipped to the search box `space`.
    B is the magnitude |B|. Returns ({knob: (lo, hi)}, [kept trial numbers])."""
    rows = sorted(data["rows"], key=lambda r: -r["objective"])
    best = rows[0]["objective"]
    kept = [r for r in rows if r["objective"] >= best - REEVAL_NEAR * abs(best)]
    if len(kept) < REEVAL_MIN_KEEP:
        kept = rows[:REEVAL_MIN_KEEP]
    region = {}
    for n, (lo, hi) in space.items():
        vals = [abs(r["knobs"][n]) if n == "B" else r["knobs"][n] for r in kept]
        a, b = min(vals), max(vals)
        w = b - a
        a, b = max(lo, a - REEVAL_WIDEN * w), min(hi, b + REEVAL_WIDEN * w)
        if n in K.INT_KNOBS:
            a, b = int(np.floor(a)), int(np.ceil(b))
            a, b = max(a, int(np.ceil(lo))), min(b, int(np.floor(hi)))
        region[n] = (a, b) if n in K.INT_KNOBS else (float(a), float(b))
    return region, [r["trial"] for r in kept]


def write_ranges(personalities=PERSONALITY_NAMES, directory=DEFAULT_DIR, path=None, tag=DEFAULT_TAG, from_reeval=False,
                 ranges=None):
    """Write {"ranges", "mix", "meta"} to `path` (default knobs.TUNED_FILE). mix is kept from the existing target file (or
    knobs.load_mix() if it does not exist)."""
    path = path or K.TUNED_FILE
    out_ranges, meta = {}, {}
    for p in personalities:
        st = load_study(p, directory, tag)
        if st is None or not completed(st):
            continue
        space = search_space(p, ranges)
        if from_reeval:
            data = load_reeval(p, directory, tag)
            if data is None:
                continue
            region, kept = reeval_ranges(data, space)
            notes = [f"from reeval of trials {kept}"]
        else:
            region, notes = good_region(st, space)
        out_ranges[p] = {k: list(v) for k, v in region.items()}
        meta[p] = dict(n_trials=len(st.trials), n_complete=len(completed(st)), best_value=st.best_value, tag=tag,
                       source="reeval" if from_reeval else "good_region", widened=notes)
    mix = K.load_mix(path if os.path.exists(path) else None)  # read BEFORE the file is truncated
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"ranges": out_ranges, "mix": mix, "meta": meta}, f, indent=1)
    os.replace(tmp, path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.data.policies.scripted.adnan.tune")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "write-ranges", "reeval"):
        sp = sub.add_parser(name)
        sp.add_argument("--personality", choices=PERSONALITY_NAMES, required=(name in ("run", "reeval")))
        sp.add_argument("--dir", default=DEFAULT_DIR, help="folder of the sqlite studies")
        sp.add_argument("--tag", default=DEFAULT_TAG, help="study tag: db = <dir>/study_<personality>_<tag>.db (iter1 = old studies)")
        if name == "run":
            sp.add_argument("--minutes", type=float, default=None)
            sp.add_argument("--trials", type=int, default=None)
            sp.add_argument("--warm-from", default="auto", help="iter-1 sqlite file to enqueue the top 5 trials from "
                            "(default: runs/m1-2/study_<p>_iter1.db, else study_<p>.db; 'none' disables)")
        if name == "reeval":
            sp.add_argument("--top", type=int, default=5)
            sp.add_argument("--seeds", type=int, default=10)
        if name in ("report", "write-ranges"):
            sp.add_argument("--from-reeval", action="store_true", help="ranges from reeval_<p>_<tag>.json")
        if name == "write-ranges":
            sp.add_argument("--out", default="default", help="target json (default: knobs.TUNED_FILE)")
    a = ap.parse_args(argv)
    ps = (a.personality,) if a.personality else PERSONALITY_NAMES
    if a.cmd == "run":
        if a.minutes is None and a.trials is None:
            ap.error("give --minutes and/or --trials")
        st = run(a.personality, a.minutes, a.trials, a.dir, tag=a.tag, warm_from=None if a.warm_from == "none" else a.warm_from)
        print(f"{a.personality}: {len(st.trials)} trials in {a.dir} [{a.tag}]")
    elif a.cmd == "reeval":
        reeval(a.personality, a.dir, a.tag, a.top, a.seeds)
    elif a.cmd == "report":
        report(ps, a.dir, tag=a.tag, from_reeval=a.from_reeval)
    else:
        print("wrote", write_ranges(ps, a.dir, None if a.out == "default" else a.out, a.tag, a.from_reeval))


if __name__ == "__main__":
    main()
