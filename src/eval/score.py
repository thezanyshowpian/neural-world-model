"""One-command scoring of a world model with the FINAL M3 metrics (packaging of the M3-5 final settings; no rule or threshold lives here).

    python -m src.eval.score run --model SPEC --name NAME [--starts JSON] [--n-denoise 3] [--stages all|harness,control,shuffle,detective,rules,patterns]
                                 [--exclude-trained JSON] [--start-stride K] [--out runs/m3/score/<name>]
    python -m src.eval.score check [--starts JSON ...] [--data-root D] [--runs-root R]
    python -m src.eval.score pack-artifacts --out DIR [--runs-root R]

SPEC (src/eval/harness.resolve_model): wm:<module.path>:<ClassName>:<ckpt> (calls ClassName.load(ckpt)), yuvraj_m2:<ckpt>, a fake name, or a ckpt path.
Roots: NWM_DATA_ROOT (default <repo>/data) holds the episodes named in the starts file; NWM_RUNS_ROOT (default <repo>/runs) holds the reader
ensemble + calibration and the key detective (m3/reader/{ckpt,calib_v2}, m3/detective_v2); `check` lists what is missing, `pack-artifacts`
builds the zip layout that is unpacked into NWM_RUNS_ROOT. Definitions of the metrics and every threshold: research/metrics.md.

Output tree under <out>: harness/<name>/{records,report.json,report.md}, _root/m3/{control,shuffle,detective_v2/rollouts,rules,patterns}/<name>
(control_summary.summarize_model(name, runs_root=<out>/_root) reads it), timing.json, starts_used.json (only if starts were excluded or
strided), summary.json, report.md. Every stage is resumable (its done file exists -> skipped) and gets a fresh model object.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from src.eval import paths

STAGES = ("harness", "control", "shuffle", "detective", "rules", "patterns")
HEADLINE_N = 15
NS = ("1", "8", "15", "30")
CURVE = ("0", "15", "30", "60")
CALIB_NAME = "calib_v2"
DETECTIVE_DIR = "detective_v2"

READER_FILES = [f"reader_{i}.pt" for i in range(5)]
CALIB_FILES = ["calib.json", "calib.npz"]
DETECTIVE_FILES = ["model.pt", "config.json", "ceiling.json"]
DETECTIVE_PACK_FILES = DETECTIVE_FILES + ["chosen.json"]
REL_READER = os.path.join("m3", "reader", "ckpt")
REL_CALIB = os.path.join("m3", "reader", CALIB_NAME)
REL_DETECTIVE = os.path.join("m3", DETECTIVE_DIR)


# ------------------------------------------------------------------ starts
def _entries(obj) -> list:
    if isinstance(obj, dict):
        if "train" not in obj:
            raise ValueError("--exclude-trained JSON must be a list of episode paths or a dict with a 'train' list")
        obj = obj["train"]
    if not isinstance(obj, list):
        raise ValueError("--exclude-trained JSON must be a list of episode paths or a dict with a 'train' list")
    return [e if isinstance(e, str) else e["path"] for e in obj]


def match_exclusions(starts: list, entries: list) -> tuple:
    """-> (matched start-episode paths, unmatched entries). An entry matches a start episode by exact path or by file basename."""
    paths_ = {s["path"] for s in starts}
    by_base = {}
    for p in paths_:
        by_base.setdefault(os.path.basename(p), set()).add(p)
    matched, unmatched = set(), []
    for e in entries:
        if e in paths_:
            matched.add(e)
        elif os.path.basename(e) in by_base:
            matched |= by_base[os.path.basename(e)]
        else:
            unmatched.append(e)
    return matched, unmatched


def prepare_starts(starts_path: str, out: str, exclude_trained: str | None = None, stride: int = 1) -> dict:
    """Load the starts file, apply exclusion and stride, write <out>/starts_used.json if anything changed.
    -> dict(path (file every stage reads), starts, n, n_excluded, excluded_episodes, unmatched, stride, source, version, per_stage)."""
    from src.eval import contamination
    src = json.load(open(starts_path))
    starts = src["starts"]
    stride = max(1, int(stride))
    matched, unmatched = set(), []
    if exclude_trained:
        matched, unmatched = match_exclusions(starts, _entries(json.load(open(exclude_trained))))
        if unmatched:
            print(f"[starts] {len(unmatched)} --exclude-trained entries match no start episode (ignored): {unmatched[:5]}", flush=True)
        starts, _, _ = contamination.filter_starts(starts, matched)
    n_excluded = len(src["starts"]) - len(starts)
    starts = starts[::stride]
    path = starts_path
    if n_excluded or stride > 1:
        doc = {k: v for k, v in src.items() if k != "starts"}
        doc.update(starts=starts, excluded_episodes=sorted(matched), n_excluded=n_excluded, stride=stride, source=os.path.abspath(starts_path))
        path = os.path.join(out, "starts_used.json")
        os.makedirs(out, exist_ok=True)
        json.dump(doc, open(path, "w"), indent=1)
    per_stage = {}
    for s in starts:
        k = s.get("stage_name", str(s.get("stage")))
        per_stage[k] = per_stage.get(k, 0) + 1
    return dict(path=path, starts=starts, n=len(starts), n_excluded=n_excluded, excluded_episodes=sorted(matched), unmatched=unmatched,
                stride=stride, source=os.path.abspath(starts_path), version=src.get("version"), per_stage=per_stage)


# ------------------------------------------------------------------ stages
def stage_dir(out: str, stage: str, name: str) -> str:
    root = os.path.join(out, "_root", "m3")
    return {"harness": os.path.join(out, "harness", name),
            "control": os.path.join(root, "control", name),
            "shuffle": os.path.join(root, "shuffle", name),
            "detective": os.path.join(root, DETECTIVE_DIR, "rollouts"),
            "rules": os.path.join(root, "rules", name),
            "patterns": os.path.join(root, "patterns", name)}[stage]


def done_file(out: str, stage: str, name: str) -> str:
    d = stage_dir(out, stage, name)
    return os.path.join(d, {"harness": "report.json", "control": "control.json", "shuffle": "summary.json",
                            "detective": f"{name}_detective.json", "rules": "rules.json", "patterns": "patterns.json"}[stage])


def is_done(out: str, stage: str, name: str) -> bool:
    return os.path.exists(done_file(out, stage, name))


def parse_stages(s: str) -> list:
    if s == "all":
        return list(STAGES)
    st = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in st if x not in STAGES]
    if bad or not st:
        raise SystemExit(f"unknown --stages {bad or s!r}; use all or a comma list of {','.join(STAGES)}")
    return [x for x in STAGES if x in st]


def fresh_model(spec: str, name: str):
    from src.eval import harness
    m = harness.resolve_model(spec)
    m.name = name
    return m


def run_stage(stage: str, model, name: str, out: str, starts: dict, n_denoise: int) -> None:
    """The FINAL stage settings (research/metrics.md), unchanged from the M3-5 final run."""
    from src.eval import control as C, control_patterns as CP, control_rules as CR, harness, harness_report, key_detective as KD, shuffle_test as ST
    od, sj = stage_dir(out, stage, name), starts["path"]
    if stage == "harness":
        harness.evaluate(model, name, starts["starts"], os.path.dirname(od), n_denoise=n_denoise, verbose=False)
        harness_report.summarize(os.path.dirname(od), name)
    elif stage == "control":
        C.run_control(model, od, starts_json=sj, n_denoise=n_denoise, verbose=False)
    elif stage == "shuffle":
        ST.run_shuffle(model, os.path.dirname(od), starts=None, name=name, n_denoise=n_denoise, starts_path=sj, verbose=False)
    elif stage == "detective":
        ddir = os.path.join(paths.runs_root(), REL_DETECTIVE)
        ceiling = json.load(open(os.path.join(ddir, "ceiling.json")))["acc9"]
        KD.run_rollout_eval(model, json.load(open(sj))["starts"], od, KD.KeyDetective.load(ddir), ceiling, name=name, n_denoise=n_denoise,
                            verbose=False)
    elif stage == "rules":
        CR.run_rules(model, od, starts_json=sj, control_raw=stage_dir(out, "control", name), n_denoise=n_denoise, verbose=False)
    elif stage == "patterns":
        CP.run_patterns(model, od, starts_json=sj, n_denoise=n_denoise, verbose=False)


def _timing_load(out: str) -> dict:
    p = os.path.join(out, "timing.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _timing_save(out: str, t: dict) -> None:
    os.makedirs(out, exist_ok=True)
    json.dump(t, open(os.path.join(out, "timing.json"), "w"), indent=1)


# ------------------------------------------------------------------ summary
def _clean(x):
    """NaN / inf -> None so summary.json is strict JSON."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return _clean(x.item())
    except ImportError:
        pass
    return x


def _versions() -> dict:
    v = dict(python=sys.version.split()[0])
    try:
        import torch
        v["torch"] = torch.__version__
    except Exception:
        v["torch"] = None
    try:
        v["git_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO_DIR, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        v["git_sha"] = None
    return v


def build_summary(out: str, name: str, spec: str, n_denoise: int, starts: dict | None, timing: dict | None = None) -> dict:
    """Everything from the existing stage outputs; absent parts are None."""
    from src.eval import control_summary as CS
    stages_done = [s for s in STAGES if is_done(out, s, name)]
    H = None
    if "harness" in stages_done:
        H = json.load(open(done_file(out, "harness", name)))
    ttb = None
    if H:
        ttb = {}
        for N in NS:
            r = H["time_to_break"].get(N)
            ttb[N] = None if r is None else dict(median_censored=r["median_censored"], survive_share=r["survive_share"], per_stage=r["per_stage"])
    picture = None
    if H:
        picture = {s: dict(lpips=H["picture_curve"][s]["lpips"], psnr=H["picture_curve"][s]["psnr"]) for s in CURVE if s in H["picture_curve"]}
    cs = CS.summarize_model(name, runs_root=os.path.join(out, "_root"))
    core, rules, pat = cs["core"], cs["rules"], cs["patterns"]
    mn = None
    if core["available"]:
        vals = [v["ratio"] for v in core["slope_lines"].values() if v["n"] >= CS.MIN_COUNTED and v["ratio"] is not None and v["ratio"] == v["ratio"]]
        mn = min(vals) if vals else None
    control = dict(control_pass=cs["control_pass"], parts=cs["parts"], missing=cs["missing"],
                   whatif_agreement=core.get("sign_agreement") if core["available"] else None, min_slope_ratio=mn,
                   slope_bad=core.get("slope_bad") if core["available"] else None,
                   break_share_N15=pat.get("break_share_N15") if pat["available"] else None,
                   stays_on_road=cs["parts"]["stays_on_road"], crash_lock=cs["parts"]["crash_lock"],
                   reaches_edges=cs["parts"]["reaches_edges"], night_fog=cs["parts"]["night_fog"])
    hl = cs["headline"]
    headline = dict(detective_ratio=hl.get("detective_ratio"), detective_ceiling=hl.get("detective_ceiling"), obeys_speed_err=hl.get("obeys_speed_err"))
    st = None
    if starts:
        st = dict(path=starts["path"], source=starts.get("source"), version=starts.get("version"), n=starts["n"], n_excluded=starts["n_excluded"],
                  excluded_episodes=starts["excluded_episodes"], stride=starts["stride"], per_stage=starts["per_stage"])
    elif os.path.exists(os.path.join(out, "summary.json")):       # regenerate without re-reading the start file (e.g. stages=none new)
        st = json.load(open(os.path.join(out, "summary.json"))).get("starts")
    S = dict(model=name, name=name, spec=spec, n_denoise=n_denoise, stages_done=stages_done, starts=st, time_to_break=ttb,
             headline_N=HEADLINE_N, wrong_share=H["wrong_share"] if H else None, unknown_share=H["unknown_share"] if H else None,
             picture=picture, control=control, headline=headline, timing=timing if timing is not None else _timing_load(out), versions=_versions())
    return _clean(S)


def _f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def _b(x):
    return "-" if x is None else ("pass" if x else "FAIL")


def build_report_md(S: dict) -> str:
    L = [f"# Score: {S['name']}", "", f"model spec `{S['spec']}`, n_denoise {S['n_denoise']}, stages done: {', '.join(S['stages_done']) or 'none'}. "
         "Definitions and thresholds: research/metrics.md.", ""]
    st = S["starts"]
    L += ["## Starts used", ""]
    if st:
        L += [f"- file {st.get('path')} (version {st.get('version')}), {st['n']} starts, stride {st['stride']}",
              f"- excluded: {st['n_excluded']} starts from {len(st['excluded_episodes'])} episodes" + (f": {', '.join(st['excluded_episodes'][:10])}" if st["excluded_episodes"] else ""),
              f"- per stage: {st['per_stage']}"]
    else:
        L.append("- (not recorded)")
    L += ["", f"## Time to break (N = {S['headline_N']} is the headline; median censored at run length 900, survive share)", ""]
    t = S["time_to_break"]
    if t:
        stages = list(t[str(S["headline_N"])]["per_stage"]) if t.get(str(S["headline_N"])) else []
        L += ["| N | median | survive | " + " | ".join(f"{s} med/surv" for s in stages) + " |", "|---|---|---|" + "---|" * len(stages)]
        for N in NS:
            r = t.get(N)
            if r:
                cells = " | ".join(f"{_f(r['per_stage'][s]['median_censored'], 0)} / {_f(r['per_stage'][s]['survive_share'], 2)}" for s in stages)
                L.append(f"| {N}{' (headline)' if N == str(S['headline_N']) else ''} | {_f(r['median_censored'], 0)} | {_f(r['survive_share'], 2)} | {cells} |")
    else:
        L.append("(harness stage not done)")
    L += ["", f"Wrong share {_f(S['wrong_share'])}, unknown share {_f(S['unknown_share'])} (mean share of frames).", "",
          "## Picture quality (median over starts of the per-second median; IQR)", ""]
    p = S["picture"]
    if p:
        L += ["| second | LPIPS | PSNR |", "|---|---|---|"]
        for s, c in p.items():
            L.append(f"| {s} | {_f(c['lpips']['median'])} [{_f(c['lpips']['iqr_lo'])}, {_f(c['lpips']['iqr_hi'])}] | "
                     f"{_f(c['psnr']['median'], 1)} [{_f(c['psnr']['iqr_lo'], 1)}, {_f(c['psnr']['iqr_hi'], 1)}] |")
    else:
        L.append("(harness stage not done)")
    c, h = S["control"], S["headline"]
    L += ["", "## Control", "", f"CONTROL PASS: {_b(c['control_pass'])}" + (f" (missing parts: {', '.join(c['missing'])})" if c["missing"] else ""), "",
          "| part | result |", "|---|---|"]
    for k, v in c["parts"].items():
        L.append(f"| {k} | {_b(v)} |")
    L += ["", "| number | value |", "|---|---|", f"| what-if sign agreement (>= 0.8) | {_f(c['whatif_agreement'])} |",
          f"| min slope ratio over counted lines (>= 0.5) | {_f(c['min_slope_ratio'])} |",
          f"| slope lines below 0.5 | {', '.join(c['slope_bad']) if c['slope_bad'] else ('none' if c['slope_bad'] is not None else '-')} |",
          f"| break share N15 (unusual key patterns) | {_f(c['break_share_N15'])} |"]
    L += ["", "## Headline numbers", ""]
    dr, ob = h.get("detective_ratio"), h.get("obeys_speed_err")
    L += ["| window | detective ratio | obeys speed-error |", "|---|---|---|"]
    for w in sorted(set(dr or {}) | set(ob or {}), key=lambda w: (w == "overall", w)):
        L.append(f"| {w} | {_f((dr or {}).get(w), 2)} | {_f((ob or {}).get(w), 2)} |")
    L.append(f"\nDetective ceiling (real test pairs): {_f(h.get('detective_ceiling'))}.")
    L += ["", "## Time per stage (s)", ""]
    for k, v in (S["timing"] or {}).items():
        L.append(f"- {k}: {_f(v.get('seconds') if isinstance(v, dict) else v, 0)}" + (f" (error: {v['error']})" if isinstance(v, dict) and v.get("error") else ""))
    vs = S["versions"]
    L += ["", f"python {vs.get('python')}, torch {vs.get('torch')}, git {vs.get('git_sha')}"]
    return "\n".join(L) + "\n"


def write_outputs(out: str, S: dict) -> None:
    os.makedirs(out, exist_ok=True)
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "report.md"), "w").write(build_report_md(S))


# ------------------------------------------------------------------ run
def cmd_run(a) -> int:
    os.environ.setdefault("NWM_DATA_ROOT", paths.data_root())
    os.environ.setdefault("NWM_RUNS_ROOT", paths.runs_root())
    name, out = a.name, os.path.abspath(a.out or os.path.join("runs", "m3", "score", a.name))
    stages = parse_stages(a.stages)
    if "rules" in stages and "control" not in stages and not is_done(out, "control", name):
        raise SystemExit(f"stage rules needs the control output of this run, which is missing: {done_file(out, 'control', name)}; "
                         f"add control to --stages (rules slices the control branches)")
    starts = prepare_starts(a.starts, out, a.exclude_trained, a.start_stride)
    timing = _timing_load(out)
    failed = []
    for st in stages:
        if is_done(out, st, name):
            print(f"[{name}] {st}: done already", flush=True)
            continue
        t = time.time()
        print(f"[{name}] {st}: start", flush=True)
        model = fresh_model(a.model, name)
        try:
            run_stage(st, model, name, out, starts, a.n_denoise)
            timing[st] = dict(seconds=time.time() - t)
            print(f"[{name}] {st}: ok {time.time() - t:.0f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            timing[st] = dict(seconds=time.time() - t, error=repr(e))
            failed.append(st)
            print(f"[{name}] {st}: FAILED {e!r}", flush=True)
        finally:
            if hasattr(model, "close"):
                model.close()
        _timing_save(out, timing)
    _timing_save(out, timing)
    S = build_summary(out, name, a.model, a.n_denoise, starts, timing)
    write_outputs(out, S)
    print(f"wrote {os.path.join(out, 'summary.json')} and {os.path.join(out, 'report.md')}", flush=True)
    return 1 if failed else 0


# ------------------------------------------------------------------ check
def _item(name, ok, path, detail=""):
    return dict(name=name, ok=bool(ok), path=path, detail=detail)


def _files_item(name, base, files, how="runs"):
    miss = [f for f in files if not os.path.exists(os.path.join(base, f))]
    return _item(name, not miss, base, "" if not miss else f"missing {', '.join(miss)}")


def check(data_root: str | None = None, runs_root: str | None = None, starts=None) -> dict:
    """-> dict(ok, items=[dict(name, ok, path, detail)]). Pure: reads the file system, prints nothing."""
    data_root = data_root or paths.data_root()
    runs_root = runs_root or paths.runs_root()
    starts = [starts] if isinstance(starts, str) else (list(starts) if starts else [paths.STARTS_M3, paths.STARTS_YUVRAJ_M2])
    items = []
    eps = {}
    for sp in starts:
        try:
            for s in json.load(open(sp))["starts"]:
                eps[s["path"]] = 1
        except Exception as e:
            items.append(_item(f"starts file {os.path.basename(sp)}", False, sp, f"cannot read: {e}"))
    missing = [p for p in eps if not os.path.exists(p if os.path.isabs(p) else os.path.join(data_root, p))]
    items.append(_item("data root", bool(eps) and not missing, data_root,
                       f"{len(eps) - len(missing)}/{len(eps)} episodes found" + (f"; {len(missing)} missing, first 5: "
                       + ", ".join(os.path.join(data_root, p) for p in missing[:5]) if missing else "")))
    try:
        import ale_py
        import gymnasium as gym
        gym.register_envs(ale_py)
        env = gym.make("ALE/Enduro-v5")
        env.close()
        items.append(_item("ALE + Enduro ROM", True, os.path.dirname(ale_py.__file__), f"ale_py {getattr(ale_py, '__version__', '?')}"))
    except Exception as e:
        items.append(_item("ALE + Enduro ROM", False, "ale_py (pip)", f"{type(e).__name__}: {str(e)[:200]}; install: pip install ale-py "
                           "(the Enduro ROM ships with ale-py >= 0.9; the real game is the ground truth for control and the fakes)"))
    items.append(_files_item("reader ensemble ckpt", os.path.join(runs_root, REL_READER), READER_FILES))
    items.append(_files_item(f"reader calibration {CALIB_NAME}", os.path.join(runs_root, REL_CALIB), CALIB_FILES))
    items.append(_files_item("key detective v2", os.path.join(runs_root, REL_DETECTIVE), DETECTIVE_FILES))
    try:
        import lpips
        alex = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "alex.pth")
        items.append(_item("lpips + alex.pth", os.path.exists(alex), alex, "the AlexNet backbone is downloaded by torchvision on first use (needs internet once)"
                           if os.path.exists(alex) else "lpips installed but linear weights file missing; reinstall lpips==0.1.4"))
    except Exception as e:
        items.append(_item("lpips + alex.pth", False, "lpips (pip)", f"{type(e).__name__}: {e}; install: pip install lpips==0.1.4"))
    return dict(ok=all(i["ok"] for i in items), items=items, data_root=data_root, runs_root=runs_root)


def cmd_check(a) -> int:
    r = check(a.data_root, a.runs_root, a.starts)
    for i in r["items"]:
        if i["ok"]:
            print(f"OK      {i['name']}: {i['path']}" + (f" ({i['detail']})" if i["detail"] else ""))
        else:
            hint = ("get it from the artifacts pack (python -m src.eval.score pack-artifacts layout; unzip into $NWM_RUNS_ROOT)"
                    if i["path"].startswith(r["runs_root"]) else
                    "see the README for the data download (episodes go under the data root as <data root>/<episode path>)" if i["name"] == "data root"
                    else "install it")
            print(f"MISSING {i['name']}: expected at {i['path']}; {i['detail']}; {hint}")
    print("ALL OK" if r["ok"] else "NOT READY")
    return 0 if r["ok"] else 1


# ------------------------------------------------------------------ pack-artifacts
def pack_artifacts(out: str, runs_root: str | None = None) -> dict:
    runs_root = runs_root or paths.runs_root()
    plan = []
    for rel, files in ((REL_READER, READER_FILES), (REL_CALIB, CALIB_FILES), (REL_DETECTIVE, DETECTIVE_PACK_FILES)):
        for f in files:
            plan.append((os.path.join(runs_root, rel, f), os.path.join(rel, f)))
    missing = [s for s, _ in plan if not os.path.isfile(s)]
    if missing:
        raise SystemExit("cannot pack, source files missing:\n  " + "\n  ".join(missing))
    entries, total = [], 0
    for src, rel in plan:
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        h = hashlib.sha256()
        with open(dst, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        n = os.path.getsize(dst)
        total += n
        entries.append(dict(path=rel.replace(os.sep, "/"), bytes=n, sha256=h.hexdigest()))
    man = dict(files=entries, total_bytes=total, created=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_runs_root=os.path.abspath(runs_root))
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    return man


def cmd_pack(a) -> int:
    man = pack_artifacts(a.out, a.runs_root)
    print(f"packed {len(man['files'])} files, {man['total_bytes'] / 1e6:.1f} MB into {a.out}; unzip the contents into $NWM_RUNS_ROOT")
    return 0


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m src.eval.score")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score a model (resumable per stage)")
    r.add_argument("--model", required=True, help="wm:<module>:<Class>:<ckpt> | yuvraj_m2:<ckpt> | fake name | ckpt path")
    r.add_argument("--name", required=True)
    r.add_argument("--starts", default=paths.STARTS_M3)
    r.add_argument("--n-denoise", type=int, default=3)
    r.add_argument("--stages", default="all", help="all or a comma list of " + ",".join(STAGES))
    r.add_argument("--exclude-trained", default=None, help="JSON list of episode paths, or a dict with a 'train' list")
    r.add_argument("--start-stride", type=int, default=1, help="keep starts[::K]")
    r.add_argument("--out", default=None, help="default runs/m3/score/<name>")
    c = sub.add_parser("check", help="verify data, ROM, reader, detective, lpips; exit 1 if anything is missing")
    c.add_argument("--starts", nargs="*", default=None, help="default: the two packaged start lists")
    c.add_argument("--data-root", default=None)
    c.add_argument("--runs-root", default=None)
    k = sub.add_parser("pack-artifacts", help="copy reader + detective artifacts into the NWM_RUNS_ROOT layout")
    k.add_argument("--out", required=True)
    k.add_argument("--runs-root", default=None)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"run": cmd_run, "check": cmd_check, "pack-artifacts": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
