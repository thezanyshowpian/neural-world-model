"""M3 control summary: ONE table per model from the existing outputs (ticket p4-m3-5c; stage 5 decision 4).

    summarize_model(name, runs_root=None) -> dict      reads (first hit wins, then the phase3 self-test tree)
        control   <root>/m3/control/<name>/control.json        or <root>/m3/phase3/control/<name>/
        shuffle   <root>/m3/shuffle/<name>/summary.json        or <root>/m3/phase3/shuffle/<name>/
        detective <root>/m3/detective_v2/rollouts/<name>_detective.json (NEW detective; preferred), else
                  <root>/m3/detective/rollouts/<name>_detective.json or <root>/m3/phase3/detective/<name>/<name>_detective.json (old)
        rules     <root>/m3/rules/<name>/rules.json            or <root>/m3/phase3/rules/<name>/
        patterns  <root>/m3/patterns/<name>/patterns.json      or <root>/m3/phase3/patterns/<name>/
    compare_table(names, runs_root=None) -> markdown (one row per model)

HEADLINE (reported next to the pass, not part of it): key-detective ratio (acc9 on the model's rollout / ceiling on real test pairs) and the
SPEED-ERROR version of the shuffled-keys obeys index, overall and per window. The wrong-share version saturates once a model is broken, so
it is only listed as secondary.

CORE LINES (decided, stage 5 decision 4): what-if sign agreement >= 0.8 (all pairs and quantities pooled) and, for every (key, quantity)
line with at least 5 counted branches, median slope ratio >= 0.5. RULE CHECKS: stays_on_road (share beyond the real road bounds <= 0.05),
crash lock (model lock inside the real range, prefix variant), night/fog (control sliced by stage). reaches_edges (LEFT reaches the real
left edge, RIGHT the right one) is obedience and belongs to the core.
    control_pass = core lines AND reaches_edges AND stays_on_road AND crash lock AND night/fog.
A part whose output is missing is None; control_pass is then None (not False) and `missing` lists the parts.
Recomputed from the stored numbers (the thresholds below), so outputs written before the split of the edge test work too.
"""
from __future__ import annotations

import json
import os

import numpy as np

SIGN_MIN, SLOPE_MIN, MIN_COUNTED = 0.8, 0.5, 5
PASS_BEYOND = 0.05
WINDOWS = ("0-1s", "14-15s", "29-30s", "59-60s", "overall")
PHASE3 = "phase3"


def _root(runs_root):
    if runs_root:
        return runs_root
    from src.eval import reader_calib as rc
    return rc.runs_root()


def _find(root: str, kind: str, name: str, fname: str):
    for d in (os.path.join(root, "m3", kind, name), os.path.join(root, "m3", PHASE3, kind, name)):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def _load(p):
    return json.load(open(p)) if p else None


def _find_detective(root: str, name: str):
    fn = f"{name}_detective.json"
    for p, ver in ((os.path.join(root, "m3", "detective_v2", "rollouts", fn), "v2"),
                   (os.path.join(root, "m3", "detective", "rollouts", fn), "v1"),
                   (os.path.join(root, "m3", PHASE3, "detective", name, fn), "v1")):
        if os.path.exists(p):
            return p, ver
    return None, None


def _control_part(c: dict | None) -> dict:
    if c is None:
        return dict(available=False)
    g = c["groups"]["all"]
    agree = g["whatif"]["all"]["share_agree"]
    lines = {k: dict(n=int(v["n_slope"]), ratio=v["slope_ratio_median"]) for k, v in g["curves"].items()}
    counted = {k: v for k, v in lines.items() if v["n"] >= MIN_COUNTED and v["ratio"] is not None and np.isfinite(v["ratio"])}
    bad = sorted(k for k, v in counted.items() if v["ratio"] < SLOPE_MIN)
    return dict(available=True, sign_agreement=agree, sign_ok=bool(agree >= SIGN_MIN), slope_lines=lines, n_lines_counted=len(counted),
                slope_bad=bad, slope_ok=bool(len(counted) > 0 and not bad), core_ok=bool(agree >= SIGN_MIN and counted and not bad),
                n_points=c.get("n_points"))


def _rules_part(r: dict | None) -> dict:
    if r is None:
        return dict(available=False)
    out = dict(available=True)
    lk = r.get("locks_prefix", {}).get("flags", {}).get("lock_ok_PROVISIONAL")
    out["crash_lock_ok"] = None if lk is None else bool(lk)
    e = r.get("edges", {}).get("groups", {}).get("all")
    if e and "share_beyond" in e:
        out["share_beyond"] = e["share_beyond"]
        out["stays_on_road_ok"] = e.get("stays_on_road_ok", bool(e["share_beyond"] <= PASS_BEYOND))
        out["reach_left"], out["reach_right"] = bool(e["reach_left"]), bool(e["reach_right"])
        out["reaches_edges_ok"] = e.get("reaches_edges_ok", bool(e["reach_left"] and e["reach_right"]))
    else:
        out["stays_on_road_ok"] = out["reaches_edges_ok"] = None
    nf = r.get("nightfog", {}).get("night_fog_ok_PROVISIONAL")
    out["night_fog_ok"] = None if nf is None else bool(nf)
    return out


def _patterns_part(p: dict | None) -> dict:
    if p is None:
        return dict(available=False)
    per, tot, n = {}, 0.0, 0
    for pat, groups in p["summary"].items():
        a = groups["all"]
        per[pat] = a["break_share_N15"]
        tot += a["break_share_N15"] * a["n_branches"]
        n += a["n_branches"]
    return dict(available=True, break_share_N15=tot / n if n else float("nan"), per_pattern=per, n_branches=n)


def summarize_model(name: str, runs_root: str | None = None) -> dict:
    root = _root(runs_root)
    cp, sp, rp, pp = (_find(root, k, name, f) for k, f in
                      (("control", "control.json"), ("shuffle", "summary.json"), ("rules", "rules.json"), ("patterns", "patterns.json")))
    dp, dver = _find_detective(root, name)
    core, rules, pat = _control_part(_load(cp)), _rules_part(_load(rp)), _patterns_part(_load(pp))
    head = {}
    d = _load(dp)
    if d:
        head["detective_ratio"] = {w: d["windows"][w]["ratio"] for w in WINDOWS}
        head["detective_acc9"] = {w: d["windows"][w]["acc9"] for w in WINDOWS}
        head["detective_ceiling"], head["detective_version"] = d["ceiling"], dver
    s = _load(sp)
    if s:
        head["obeys_speed_err"] = {w: s["obeys"][w]["speed_err"] for w in WINDOWS}
        head["obeys_wrong_secondary"] = {w: s["obeys"][w]["wrong"] for w in WINDOWS}
    parts = dict(core_lines=core.get("core_ok") if core["available"] else None,
                 reaches_edges=rules.get("reaches_edges_ok"), stays_on_road=rules.get("stays_on_road_ok"),
                 crash_lock=rules.get("crash_lock_ok"), night_fog=rules.get("night_fog_ok"))
    missing = [k for k, v in parts.items() if v is None]
    cpass = None if missing else bool(all(parts.values()))
    return dict(model=name, runs_root=root, headline=head, core=core, rules=rules, patterns=pat, parts=parts, missing=missing, control_pass=cpass,
                sources=dict(control=cp, shuffle=sp, detective=dp, rules=rp, patterns=pp))


def _f(x, n=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def _b(x):
    return "-" if x is None else ("pass" if x else "FAIL")


def compare_table(names, runs_root: str | None = None) -> str:
    rows = [summarize_model(n, runs_root) for n in names]
    hdr = ["model", "det ratio (overall; 0-1s/14-15s/29-30s/59-60s)", "obeys speed-err (overall; per window)", "what-if agree (>=0.8)",
           "slope ratio min over counted lines (>=0.5)", "stays_on_road", "crash lock", "reaches_edges", "night/fog", "break share N15 (patterns)",
           "CONTROL PASS"]
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        h, c, ru, p = r["headline"], r["core"], r["rules"], r["patterns"]
        dr = h.get("detective_ratio")
        ob = h.get("obeys_speed_err")
        mn = min((v["ratio"] for v in c["slope_lines"].values() if v["n"] >= MIN_COUNTED and v["ratio"] is not None), default=None) if c["available"] else None
        out.append("| " + " | ".join([
            r["model"],
            f"{_f(dr['overall'])} ({'/'.join(_f(dr[w]) for w in WINDOWS[:4])})" if dr else "-",
            f"{_f(ob['overall'])} ({'/'.join(_f(ob[w]) for w in WINDOWS[:4])})" if ob else "-",
            f"{_f(c.get('sign_agreement'))} {_b(c.get('sign_ok')) if c['available'] else ''}".strip(),
            f"{_f(mn)} {_b(c.get('slope_ok')) if c['available'] else ''}".strip() + (f" bad: {','.join(c['slope_bad'])}" if c.get("slope_bad") else ""),
            f"{_b(ru.get('stays_on_road_ok'))} (beyond {_f(ru.get('share_beyond'), 3)})",
            _b(ru.get("crash_lock_ok")),
            f"{_b(ru.get('reaches_edges_ok'))} (L {ru.get('reach_left')}, R {ru.get('reach_right')})" if ru.get("reaches_edges_ok") is not None else "-",
            _b(ru.get("night_fog_ok")),
            _f(p.get("break_share_N15")),
            _b(r["control_pass"]) + (f" (missing: {','.join(r['missing'])})" if r["missing"] else ""),
        ]) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--out", default=None, help="write the markdown table here")
    a = ap.parse_args(argv)
    t = compare_table(a.names, a.runs_root)
    print(t)
    if a.out:
        open(a.out, "w").write(t)


if __name__ == "__main__":
    main()
