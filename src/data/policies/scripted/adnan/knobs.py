"""Knob definitions of Adnan's scripted Enduro expert (spec: project/proposals/2026-12-20-scripted-expert.md,
section USER DECISIONS D3-D5). This file is the shared INTERFACE of the policy and the tuner; edit by ticket only.

Ranges: PERSONALITIES (starting ranges from the user decision). After tuning, `tuned_ranges.json` (next to this file,
written by tune.py) overrides them: {"<personality>": {"<knob>": [lo, hi], ...}, ...}; `load_ranges()` merges it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

import numpy as np

KNOB_NAMES = ("s", "C", "L", "G", "A", "B", "H", "D", "M", "W", "R")
# s skill, C cruise speed target, L look-ahead rows, G lateral gap px, A aggression (overtake vs follow),
# B lane bias (+-, fraction of half road width; sign drawn per seed), H steer hold steps, D FIRE tap duty,
# M brake overshoot margin, W night/fog speed factor, R crash-recovery steps.
FULL_RANGES = dict(s=(0.5, 1.0), C=(36, 62), L=(25, 60), G=(6, 20), A=(0.0, 1.0), B=(0.0, 0.8),
                   H=(2, 8), D=(0.3, 0.8), M=(0, 8), W=(0.55, 0.9), R=(2, 4))
INT_KNOBS = ("H", "R")  # drawn as ints (others float); B is |B|, the sign is drawn separately

PERSONALITIES = {
    "racer":      dict(s=(0.8, 1.0), C=(55, 62), L=(25, 40), G=(6, 10), A=(0.8, 1.0), B=(0.0, 0.3), H=(2, 4), M=(0, 3), W=(0.8, 0.9)),
    "cautious":   dict(s=(0.7, 1.0), C=(36, 45), L=(45, 60), G=(14, 20), A=(0.0, 0.3), B=(0.0, 0.3), H=(4, 8), M=(4, 8), W=(0.55, 0.7)),
    "weaver":     dict(s=(0.6, 0.9), C=(45, 58), L=(30, 45), G=(8, 14), A=(0.6, 0.9), B=(0.0, 0.5), H=(2, 3), M=(2, 6), W=(0.7, 0.85)),
    "lanehugger": dict(s=(0.7, 0.9), C=(42, 52), L=(35, 50), G=(10, 16), A=(0.3, 0.6), B=(0.6, 0.8), H=(5, 8), M=(2, 5), W=(0.65, 0.8)),
    "novice":     dict(s=(0.5, 0.65), C=(36, 55), L=(25, 45), G=(8, 20), A=(0.0, 1.0), B=(0.0, 0.8), H=(2, 8), M=(0, 8), W=(0.6, 0.9)),
}
for _p in PERSONALITIES.values():  # D (FIRE duty) and R are not personality-specific: full range
    _p.setdefault("D", FULL_RANGES["D"])
    _p.setdefault("R", FULL_RANGES["R"])
PERSONALITIES["wildcard"] = dict(FULL_RANGES)
MIX = dict(racer=0.25, cautious=0.20, weaver=0.15, lanehugger=0.10, novice=0.10, wildcard=0.20)
TUNED_FILE = os.path.join(os.path.dirname(__file__), "tuned_ranges.json")


def load_ranges(path: str | None = None) -> dict:
    """PERSONALITIES overlaid with the tuned file {"ranges": {personality: {knob: [lo, hi]}}, "mix": {...}, ...} if it exists.
    Returns {personality: {knob: (lo, hi)}} (fresh copy)."""
    out = {p: {k: tuple(v) for k, v in r.items()} for p, r in PERSONALITIES.items()}
    path = path or TUNED_FILE
    if os.path.exists(path):
        with open(path) as f:
            for p, r in json.load(f).get("ranges", {}).items():
                out.setdefault(p, {}).update({k: tuple(v) for k, v in r.items()})
    return out


def load_mix(path: str | None = None) -> dict:
    path = path or TUNED_FILE
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f).get("mix")
            if m:
                return dict(m)
    return dict(MIX)


def personality_for_seed(seed: int, mix: dict | None = None) -> str:
    """Deterministic personality of a policy seed, following the mix weights."""
    mix = mix or load_mix()
    names = sorted(mix)
    w = np.array([mix[n] for n in names], float)
    rng = np.random.default_rng([seed, 1])
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def draw_knobs(personality: str, seed: int, ranges: dict | None = None) -> dict:
    """One knob dict {name: value, ..., "B": signed} drawn uniformly in the personality ranges, deterministic per seed."""
    r = (ranges or load_ranges())[personality]
    rng = np.random.default_rng([seed, 2])
    k = {}
    for n in KNOB_NAMES:
        lo, hi = r.get(n, FULL_RANGES[n])
        k[n] = int(rng.integers(round(lo), round(hi) + 1)) if n in INT_KNOBS else float(rng.uniform(lo, hi))
    k["B"] *= float(rng.choice([-1.0, 1.0]))
    return k


def clip_knobs(k: dict) -> dict:
    """Clip a knob dict into FULL_RANGES (B symmetric); H and R rounded to ints. Used by tuner and policy drift."""
    out = {}
    for n in KNOB_NAMES:
        lo, hi = FULL_RANGES[n]
        v = float(k[n])
        out[n] = (max(-hi, min(hi, v)) if n == "B" else
                  int(round(max(lo, min(hi, v)))) if n in INT_KNOBS else max(lo, min(hi, v)))
    return out
