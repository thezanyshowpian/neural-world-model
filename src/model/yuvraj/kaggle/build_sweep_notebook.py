"""Builds enduro_m2_sweep.ipynb from the source files one folder up. Run: python build_sweep_notebook.py
The notebook is self-contained: it embeds those files and writes them into a clone of the repo on Kaggle."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["diffusion.py", "windows.py", "train.py", "evaluate.py"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M2 sweep: seven world-model variants against the same baseline, on the team data and split (2 x T4)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Input: the team dataset `mdadnankhalid/enduro-m1-v1`**.

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It trains seven models, evaluates them and stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt`, then `report/compare.md`.

**Data:** the team's final dataset m1-v1 and its frozen split `data/splits/m1_final.json`: 535 training episodes (37.9 h, all four tracks), the
29 validation episodes for the in-training check, and the 40 frozen test episodes for the final tests. Nothing is trained on a test episode.
**Variants** (all size `m`, same data, same number of steps, same test episodes; see the brief of 2026-12-24):
`base_s0` and `base_s1` (two seeds: how much a single run moves by chance), `noise_lo` / `noise_mid` / `noise_hi` (random noise of std 0.15 / 0.3 / 0.6 on the
past frames in training, a different level for each sample), `ctx8` and `ctx16` (the model sees 8 or 16 past frames instead of 4).
**Tests against the real game (3 Euler steps):** next-frame PSNR with real vs shuffled keys; 60-second rollouts (900 steps) with how long they stay
close to the real game; a probe that holds each of the nine keys in the real game and in the model.""")
code('''
import os, sys, json, glob, shutil, subprocess, zipfile, time, math, random, traceback
from collections import deque

SMOKE = True            # <- set to False for the real run
SMOKE = os.environ.get("YV_SMOKE", "1" if SMOKE else "0") == "1"
WORK = os.environ.get("YV_WORK", "/kaggle/working")
INPUT = os.environ.get("YV_INPUT", "/kaggle/input")
COMMIT = "c44592b"                              # team repo version this was tested against
DATA_VERSION = "m1-v1, train split of m1_final.json"
START = time.time()

SIZE, BATCH, STEPS_MAX, STEPS_MIN = "m", 64, 20_000, 6_000
TRAIN_HOURS = 8.0                               # training budget for all variants together; the whole run is planned to end before Kaggle's 12 h
WORKERS = 2                                     # models trained at the same time (one per GPU; they share the GPU when there is only one)
VARIANTS = {                                    # name -> extra arguments of train.py, in the order they are started
    "base_s0":   ["--seed", "0"],
    "ctx8":      ["--ctx", "8"],
    "noise_mid": ["--ctx-noise", "0.3"],
    "ctx16":     ["--ctx", "16"],
    "noise_lo":  ["--ctx-noise", "0.15"],
    "noise_hi":  ["--ctx-noise", "0.6"],
    "base_s1":   ["--seed", "1"],
}
HORIZON, SAMPLER_STEPS, THRESH_DB = 900, 3, 22.0   # 900 steps = 60 s; "close to the real game" = 1-second-smoothed PSNR at least 22 dB
if SMOKE:
    SIZE, BATCH, STEPS_MAX, STEPS_MIN, TRAIN_HOURS, HORIZON = "xs", 16, 40, 20, 0.05, 30
print("SMOKE =", SMOKE, "| model size", SIZE, "| training budget for all variants:", TRAIN_HOURS, "h | variants:", list(VARIANTS))
''')
code('''
def sh(cmd, **kw):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)

# torch is preinstalled on Kaggle: do NOT install the repo's requirements.txt there
sh([sys.executable, "-m", "pip", "install", "-q", "ale-py==0.12.1", "gymnasium==1.4.0", "pillow"])
REPO = os.path.join(WORK, "repo")
if not os.path.isdir(REPO):
    sh(["git", "clone", "-q", "https://github.com/thezanyshowpian/neural-world-model", REPO])
    sh(["git", "-C", REPO, "checkout", "-q", COMMIT])
sys.path.insert(0, REPO)                          # the notebook runs in /kaggle/working: make the repo's `src` importable
import numpy as np, torch
NGPU = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], "| CPU cores:", os.cpu_count())
if not SMOKE and NGPU < 2:
    print("WARNING: fewer than 2 GPUs; the two models running at the same time share the GPU")
''')
code("FILES = " + json.dumps(files, indent=1) + '''
PKG = os.path.join(REPO, "src/model/yuvraj")
os.makedirs(PKG, exist_ok=True)
for d in (os.path.dirname(PKG), PKG):
    open(os.path.join(d, "__init__.py"), "a").close()
for name, text in FILES.items():
    with open(os.path.join(PKG, name), "w") as f:
        f.write(text)
print("wrote", list(FILES), "to", PKG)
''')
md("## 1. Data: the team split m1_final.json, three memmap caches (train, validation, test)")
code('''
LOGS, REPORT, OUT = (os.path.join(WORK, d) for d in ("logs", "report", "runs"))
TMP = next((d for d in ("/kaggle/temp", "/tmp") if os.path.isdir(d) and os.access(d, os.W_OK)), WORK)
if os.environ.get("YV_TMP"):
    TMP = os.environ["YV_TMP"]
for d in (LOGS, REPORT, OUT, TMP):
    os.makedirs(d, exist_ok=True)
free_gb = shutil.disk_usage(TMP).free / 1e9
print(f"cache disk: {TMP}, {free_gb:.0f} GB free")
ERRORS, NOTES = [], []
def note(text):
    NOTES.append(text); print(text, flush=True)

manifests = glob.glob(INPUT + "/**/m1_final.json", recursive=True)
if not manifests:
    raise SystemExit(f"m1_final.json not found under {INPUT}: add the dataset mdadnankhalid/enduro-m1-v1 as an Input")
MANIFEST = json.load(open(manifests[0]))
DATA_ROOT = os.path.dirname(os.path.dirname(manifests[0]))              # the data folder (paths in the manifest are relative to it)
print("manifest", MANIFEST["version"], "| data root", DATA_ROOT, "| episodes per track and split:", MANIFEST["counts"])

def episodes(*splits):
    return [(e["track"], os.path.join(DATA_ROOT, e["path"]), e["n_steps"]) for e in MANIFEST["episodes"] if e["split"] in splits]

def fit_to_disk(items):
    """Too little disk for all training frames: drop a random part of the non-explorer episodes (the explorer tracks stay whole)."""
    cap = int(0.75 * free_gb * 1e9 / 12288) - 400_000                    # frames that fit (validation and test caches need room too)
    total = sum(n + 1 for _, _, n in items)
    if total <= cap:
        return items
    other = sum(n + 1 for t, _, n in items if not t.startswith("explorer"))
    keep_frac = max(0.1, (cap - (total - other)) / other)
    rng = random.Random(0)
    out = [it for it in items if it[0].startswith("explorer") or rng.random() < keep_frac]
    note(f"WARNING: only {free_gb:.0f} GB free: training on {len(out)} of {len(items)} training episodes ({sum(n + 1 for _, _, n in out) / 54000:.1f} h)")
    return out

train_eps, val_eps, test_eps = episodes("train"), episodes("val", "explorer_val"), episodes("test")
if SMOKE:                                                               # a few episodes of every track
    pick = lambda eps, n: [e for t in sorted({x[0] for x in eps}) for e in [x for x in eps if x[0] == t][:n]]
    train_eps, val_eps, test_eps = pick(train_eps, 3), pick(val_eps, 1), pick(test_eps, 1)
else:
    train_eps = fit_to_disk(train_eps)
for name, eps in (("train", train_eps), ("val", val_eps), ("test", test_eps)):
    missing = [pth for _, pth, _ in eps if not os.path.exists(pth)]
    assert not missing, f"{len(missing)} {name} episodes missing, e.g. {missing[:2]}"
assert not {pth for _, pth, _ in train_eps} & {pth for _, pth, _ in test_eps}, "a test episode is in the training set"

from src.model.yuvraj.windows import build_cache, Windows
t0 = time.time()
TRAIN_CACHE, VAL_CACHE, TEST_CACHE = (os.path.join(TMP, "cache_" + n) for n in ("train", "val", "test"))
for cache, eps in ((TRAIN_CACHE, train_eps), (VAL_CACHE, val_eps), (TEST_CACHE, test_eps)):
    meta = build_cache([(t, pth) for t, pth, _ in eps], cache, workers=4)
    print(os.path.basename(cache), f"{len(eps)} episodes, {meta['frames'] / 54000:.1f} h, tracks {meta['groups']}", flush=True)
print(f"caches built in {time.time() - t0:.0f} s | training windows: {len(Windows(TRAIN_CACHE)):,}")
''')
md("## 2. Train the variants, two at a time (a model that crashes is restarted once and resumes from its checkpoint)")
code('''
def train_cmd(run, steps, hours, extra=()):
    cmd = [sys.executable, "-u", "-m", "src.model.yuvraj.train", "--cache", TRAIN_CACHE, "--test-cache", VAL_CACHE,
           "--out", os.path.join(OUT, run), "--data-version", DATA_VERSION, "--size", SIZE, "--batch", BATCH, "--steps", steps,
           "--hours", hours, "--amp", "--eval-every", max(500, steps // 8), "--save-every", 1000 if not SMOKE else 10, *extra]
    return [str(c) for c in cmd]

def popen(cmd, slot, log_name):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    if NGPU:
        env["CUDA_VISIBLE_DEVICES"] = str(slot % NGPU)
    return subprocess.Popen([str(c) for c in cmd], cwd=REPO, env=env, stdout=open(os.path.join(LOGS, log_name), "a"), stderr=subprocess.STDOUT)

def run_pool(jobs, what, hard_hours, progress=None):
    """jobs: [(name, make(slot) -> Popen)]. WORKERS at a time; the next job starts when a slot frees. A crash is retried once."""
    queue, running, tries = deque(jobs), {}, {}
    deadline, last = time.time() + hard_hours * 3600, 0
    free = list(range(WORKERS))
    makers = dict(jobs)
    while queue or running:
        while queue and free and time.time() < deadline:
            name, make = queue.popleft()
            slot = free.pop(0)
            running[name] = (slot, make(slot)); print(f"{what}: started {name} on slot {slot} ({(time.time() - START) / 3600:.2f} h)", flush=True)
        if not running:
            break
        time.sleep(5 if SMOKE else 30)
        for name in list(running):
            slot, p = running[name]
            rc = p.poll()
            if rc is None:
                if time.time() > deadline:
                    p.kill()
                continue
            del running[name]
            free.append(slot)
            lg = os.path.join(LOGS, f"{what}_{name}.log")
            tail = "".join(open(lg).readlines()[-12:])
            if rc != 0 and tries.get(name, 0) < 1 and time.time() < deadline:
                tries[name] = 1
                print(f"{name} crashed, restarting once:\\n{tail}", flush=True)
                queue.appendleft((name, makers[name]))
            elif rc != 0:
                ERRORS.append(f"{what} {name} exited with {rc}:\\n{tail}")
        if progress and time.time() - last > 900:
            last = time.time()
            progress(list(running))
    for name, (slot, p) in running.items():
        p.kill()

def show_progress(names):
    for run in names:
        lg = os.path.join(OUT, run, "log.jsonl")
        lines = open(lg).readlines() if os.path.exists(lg) else []
        if lines:
            print(run, lines[-1].strip()[:200], flush=True)

def speed_test():
    """200 steps of two baseline models at the same time -> steps per second each, to see how many steps fit in the budget."""
    names = [f"speed_{i}" for i in range(WORKERS)]
    for n in names:
        shutil.rmtree(os.path.join(OUT, n), ignore_errors=True)
    jobs = [(n, lambda slot, n=n: popen(train_cmd(n, 200, 1), slot, f"speed_{n}.log")) for n in names]
    run_pool(jobs, "speed", 0.5)
    speeds = []
    for n in names:
        recs = [json.loads(l) for l in open(os.path.join(OUT, n, "log.jsonl")) if '"it_per_s"' in l]
        speeds.append(recs[-1]["it_per_s"])
        shutil.rmtree(os.path.join(OUT, n), ignore_errors=True)
    return min(speeds)

def train_all():
    global STEPS
    speed = speed_test()
    rounds = math.ceil(len(VARIANTS) / WORKERS)
    round_hours = TRAIN_HOURS / rounds
    STEPS = int(max(STEPS_MIN, min(STEPS_MAX, speed * 3600 * round_hours * 0.92)))
    note(f"speed with {WORKERS} models running: {speed:.2f} steps/s -> {STEPS} steps per variant "
         f"({len(VARIANTS)} variants in {rounds} rounds of {round_hours:.1f} h, batch {BATCH}, size {SIZE})")
    jobs = [(name, lambda slot, name=name, extra=extra: popen(train_cmd(name, STEPS, round_hours * 1.25, extra), slot, f"train_{name}.log"))
            for name, extra in VARIANTS.items()]
    run_pool(jobs, "train", TRAIN_HOURS * 1.3 + 0.5, show_progress)

def stage(name, fn):
    print(f"\\n##### {name}  ({(time.time() - START) / 3600:.2f} h elapsed)", flush=True)
    try:
        fn()
    except Exception:
        ERRORS.append(f"{name}:\\n{traceback.format_exc()}")
        print(ERRORS[-1], flush=True)
        if SMOKE:
            raise

STEPS = 0
stage("train the variants", train_all)
''')
md("## 3. Tests against the real game for every variant, then the comparison")
code('''
def evaluate():
    jobs = []
    for run in VARIANTS:
        ck = os.path.join(OUT, run, "ema.pt")
        if not os.path.exists(ck):
            ERRORS.append(f"no checkpoint for {run}"); continue
        cmd = [sys.executable, "-u", "-m", "src.model.yuvraj.evaluate", "--ckpt", ck, "--test-cache", TEST_CACHE,
               "--out", os.path.join(REPORT, run), "--steps", SAMPLER_STEPS, "--horizon", HORIZON, "--all-keys"] + (["--quick"] if SMOKE else [])
        jobs.append((run, lambda slot, cmd=cmd, run=run: popen(cmd, slot, f"eval_{run}.log")))
    run_pool(jobs, "eval", 3.0)

def compare():
    def at(d, h):
        return f"{d[str(h)]:.1f}" if d and str(h) in d else "-"
    rows = ["| variant | train steps | next-frame PSNR | key response (dB) | rollout PSNR @1 s / @4 s / @10 s | @30 s / @60 s | median seconds close to real (>= %.0f dB) | share still close at 10 s / 30 s / 60 s | sideways RIGHT-LEFT px: real game / model | corr | all-9-keys mean error px |" % THRESH_DB,
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for run in VARIANTS:
        f = os.path.join(REPORT, run, "eval.json")
        if not os.path.exists(f):
            continue
        e = json.load(open(f))
        o, r, p = e["one_step"], e["rollouts"], e["probe"]
        t = r["psnr_true_keys"]
        share = r["coherence"]["share_above_at_seconds"]
        per_key = [abs(v["model_dx"] - v["real_dx"]) for k, v in p.items() if isinstance(v, dict) and "model_dx" in v]
        steps_done = torch.load(os.path.join(OUT, run, "ema.pt"), map_location="cpu", weights_only=False)["step"]
        table[run] = {"steps": steps_done, "one_step": o, "rollout_psnr": t, "coherence": r["coherence"], "probe": p}
        rows.append(f"| {run} | {steps_done} | {o['psnr_true']:.2f} | {o['drop_db']:.2f} | {at(t, 15)} / {at(t, 60)} / {at(t, 150)} | "
                    f"{at(t, 450)} / {at(t, 900)} | {r['coherence']['median_seconds']:.1f} | "
                    f"{share.get('10', float('nan')):.2f} / {share.get('30', float('nan')):.2f} / {share.get('60', float('nan')):.2f} | "
                    f"{p['steer_gap_px']['real']:.1f} / {p['steer_gap_px']['model']:.1f} | {p['dx_correlation']:.2f} | "
                    f"{(sum(per_key) / max(1, len(per_key))):.2f} |")
    text = "\\n".join(rows)
    open(os.path.join(REPORT, "compare.md"), "w").write(text + "\\n")
    json.dump(table, open(os.path.join(REPORT, "compare.json"), "w"), indent=1)
    note("\\n" + text)

stage("tests against the real game", evaluate)
stage("comparison", compare)
''')
md("## 4. Finish")
code('''
if not SMOKE:
    shutil.rmtree(REPO, ignore_errors=True)                    # keep the output small: checkpoints, logs and the report stay
    for run in VARIANTS:                                       # the training state (optimizer) is only needed to resume: drop it
        try:
            os.remove(os.path.join(OUT, run, "latest.pt"))
        except OSError:
            pass
status = ["RUN: " + ("FINISHED WITH ERRORS" if ERRORS else "FINISHED, NO ERRORS"), f"total time: {(time.time() - START) / 3600:.2f} h",
          "", *NOTES, "", *ERRORS]
with open(os.path.join(WORK, "RUN_STATUS.txt"), "w") as f:
    f.write("\\n".join(status) + "\\n")
print("\\n".join(status))
if SMOKE and not ERRORS:
    print("\\nSMOKE TEST OK. The numbers mean nothing here (tiny models, a few steps). Now set SMOKE = False and use Save & Run All.")
''')
NOTEBOOK = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m2_sweep.ipynb").write_text(build())
