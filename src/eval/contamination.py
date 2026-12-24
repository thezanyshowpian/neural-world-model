"""Contamination check: which M3 start points / test episodes a model has SEEN in training.

training_episodes(model_config, split_path, manifest_path) -> set of manifest-relative paths
    model_config: dict with "groups" (list or "hybrid,explorer" string) or "args": {"groups": ...} (YuvrajM2.config).
    The model's training list is split_own_v1.json "train" (paths start with hybrid/ or explorer/), filtered by groups, and
    mapped to the manifest (data/splits/m1_final.json) by EXACT episode file name (names are unique in the manifest;
    hybrid -> yuvraj_ref/..., explorer -> yuvraj_explorer_ref/...). map_split() reports unmatched / ambiguous entries.
filter_starts(starts, train_set, extra_exclude=()) -> (kept, dropped, report)
filter_test_episodes(episodes, train_set, extra_exclude=()) -> (kept, dropped, report)     (episodes: paths or dicts with "path")
Generic: a start/episode is dropped when its path is in train_set or extra_exclude.
CLI (writes the kept starts for a model pair): python -m src.eval.contamination --out src/eval/starts/m3_starts_yuvraj_m2.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os

from src.eval.paths import STARTS_M3
from src.eval.state_labels import ROOT, data_root, resolve

SPLIT_PATH = os.path.join(ROOT, "src", "model", "yuvraj", "split_own_v1.json")
GROUP_DIRS = {"hybrid": "yuvraj_ref", "explorer": "yuvraj_explorer_ref"}      # split prefix -> manifest top dir (checked, not assumed)
LEAKED_FROZEN_TEST = ("yuvraj_ref/yuvraj_long_rl/yuvraj_long_rl-s3000006-006.npz",
                      "yuvraj_explorer_ref/yuvraj_pure_mixed/yuvraj_pure_mixed-s23000000-000.npz")


def _groups(cfg) -> list:
    g = cfg.get("groups", (cfg.get("args") or {}).get("groups", ""))
    return [x for x in (g.split(",") if isinstance(g, str) else list(g)) if x]


def _manifest_by_name(manifest_path: str) -> dict:
    by = collections.defaultdict(list)
    for e in json.load(open(manifest_path))["episodes"]:
        by[os.path.basename(e["path"])].append(e["path"])
    return by


def map_split(paths, manifest_path: str) -> tuple[dict, dict]:
    """split-list path -> manifest path by exact file name. Returns (mapping, problems {unmatched: [...], ambiguous: [...],
    dir_mismatch: [...]}). dir_mismatch = matched name whose top-level dir is not GROUP_DIRS[split prefix]."""
    by = _manifest_by_name(manifest_path)
    mp, bad = {}, {"unmatched": [], "ambiguous": [], "dir_mismatch": []}
    for p in paths:
        c = by.get(os.path.basename(p), [])
        if not c:
            bad["unmatched"].append(p)
        elif len(c) > 1:
            bad["ambiguous"].append(p)
        else:
            mp[p] = c[0]
            if c[0].split("/")[0] != GROUP_DIRS.get(p.split("/")[0]):
                bad["dir_mismatch"].append(p)
    return mp, bad


def training_episodes(model_config: dict, split_path: str = SPLIT_PATH, manifest_path: str | None = None,
                      strict: bool = True) -> set:
    manifest_path = manifest_path or resolve("splits/m1_final.json")
    groups = _groups(model_config)
    split = json.load(open(split_path))
    train = [p for p in split["train"] if p.split("/")[0] in groups]
    mp, bad = map_split(train, manifest_path)
    if strict and any(bad.values()):
        raise ValueError(f"training list does not map cleanly onto the manifest: { {k: v[:3] for k, v in bad.items() if v} }")
    return set(mp.values())


def _path(x):
    return x if isinstance(x, str) else x["path"]


def _filter(items, train_set, extra_exclude):
    train_set, extra = set(train_set), set(extra_exclude)
    kept, dropped = [], []
    for it in items:
        p = _path(it)
        why = [w for w, s in (("trained_on", train_set), ("extra_exclude", extra)) if p in s]
        (dropped if why else kept).append((it, why))
    return [i for i, _ in kept], [(i, w) for i, w in dropped]


def filter_starts(starts, train_set, extra_exclude=()):
    kept, dropped = _filter(starts, train_set, extra_exclude)
    stages = sorted({s.get("stage", -1) for s in starts})
    per = {str(s): {"kept": sum(k.get("stage", -1) == s for k in kept),
                    "dropped": sum(d.get("stage", -1) == s for d, _ in dropped)} for s in stages}
    report = {"n_in": len(starts), "n_kept": len(kept), "n_dropped": len(dropped), "per_stage": per,
              "dropped_episodes": sorted({_path(d) for d, _ in dropped}),
              "dropped": [{"id": d.get("id"), "path": d["path"], "stage": d.get("stage"), "reasons": w} for d, w in dropped]}
    return kept, [d for d, _ in dropped], report


def filter_test_episodes(episodes, train_set, extra_exclude=()):
    kept, dropped = _filter(episodes, train_set, extra_exclude)
    report = {"n_in": len(episodes), "n_kept": len(kept), "n_dropped": len(dropped),
              "dropped_episodes": sorted(_path(d) for d, _ in dropped),
              "reasons": {_path(d): w for d, w in dropped}}
    return kept, [d for d, _ in dropped], report


def apply_to_pair(configs: dict, starts_json: str, manifest_path: str, extra_exclude=LEAKED_FROZEN_TEST,
                  split_path: str = SPLIT_PATH) -> dict:
    """configs {model name: config}. Returns the per-model own check, and the shared kept list (excluding every model's own
    training episodes AND extra_exclude, so all models are scored on identical starts)."""
    from src.eval.starts import sha1_file
    st = json.load(open(starts_json))
    man = json.load(open(manifest_path))
    tests = [e for e in man["episodes"] if e["split"] == st.get("split", "test")]
    own, union = {}, set()
    for name, cfg in configs.items():
        tr = training_episodes(cfg, split_path, manifest_path)
        union |= tr
        _, _, r1 = filter_starts(st["starts"], tr)
        _, _, r2 = filter_test_episodes(tests, tr)
        own[name] = {"groups": _groups(cfg), "n_train_episodes_mapped": len(tr), "starts_own": r1, "test_episodes_own": r2}
    kept, _, r_s = filter_starts(st["starts"], union, extra_exclude)
    _, _, r_e = filter_test_episodes(tests, union, extra_exclude)
    out = {k: v for k, v in st.items() if k != "starts"}
    out.update({"version": st["version"] + "-yuvraj_m2", "source_starts": os.path.basename(starts_json),
                "manifest_sha1": sha1_file(manifest_path), "manifest_path_checked": os.path.relpath(manifest_path, data_root()),
                "models": sorted(configs), "extra_exclude": list(extra_exclude),
                "reason": "starts whose episode is in any listed model's training list, or in extra_exclude (the two frozen-test "
                          "episodes that leaked into Yuvraj's training list), are dropped so every model is scored on the same starts",
                "n_starts": len(kept), "n_test_episodes_kept": r_e["n_kept"], "report_starts": r_s, "report_test_episodes": r_e,
                "per_model_own_check": own, "starts": kept})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", default=STARTS_M3)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--ckpt-dir", default=None, help="dir with A_hybrid_ema.pt and B_hybrid_explorer_ema.pt; default: NWM_RUNS_ROOT/m3/models/yuvraj_m2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    d = a.ckpt_dir or os.path.join(os.environ.get("NWM_RUNS_ROOT", os.path.join(ROOT, "runs")), "m3/models/yuvraj_m2")
    cfgs = {}
    for n in ("A_hybrid", "B_hybrid_explorer"):                  # config only: no weights are built
        ck = torch.load(os.path.join(d, f"{n}_ema.pt"), map_location="cpu", weights_only=True)
        cfgs[n] = {"groups": ck["args"]["groups"], "args": {k: v for k, v in ck["args"].items() if k in ("groups", "size", "steps")}}
    res = apply_to_pair(cfgs, a.starts, a.manifest or resolve("splits/m1_final.json"))
    json.dump(res, open(a.out, "w"), indent=1)
    for n, o in res["per_model_own_check"].items():
        print(f"{n} groups={o['groups']}: mapped {o['n_train_episodes_mapped']} train eps; own check drops "
              f"{o['starts_own']['n_dropped']}/{o['starts_own']['n_in']} starts {o['starts_own']['dropped_episodes']} and "
              f"{o['test_episodes_own']['n_dropped']}/{o['test_episodes_own']['n_in']} test episodes")
    print(f"pair: {res['n_starts']} starts kept, {res['n_test_episodes_kept']} test episodes kept; per stage {res['report_starts']['per_stage']}")


if __name__ == "__main__":
    main()
