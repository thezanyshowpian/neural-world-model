"""Builds enduro_m2_sweep.ipynb from the source files one folder up. Run: python build_sweep_notebook.py
The notebook is self-contained: it embeds those files and writes them into a clone of the repo on Kaggle."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["diffusion.py", "windows.py", "train.py", "evaluate.py", "split_own_v1.json"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M2 sweep: six world-model variants against the same baseline (2 x T4)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Inputs: the private datasets `enduro-m1-yuvraj` and `enduro-m1-explorer-yuvraj`**.

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It trains six models, evaluates them and stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt`, then `report/compare.md`.

**Variants** (all size `m`, same data split `split_own_v1.json`, same number of steps, same test episodes):
`base_s0` and `base_s1` (hybrid data, two seeds: how much a single run moves by chance), `ctx8` (the model sees 8 past frames instead of 4),
`noise` (random noise on the past frames in training), `ctx8_noise` (both), `explorer_s0` (hybrid + explorer data, same seed as `base_s0`).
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
START = time.time()

SIZE, BATCH, STEPS_MAX, STEPS_MIN = "m", 64, 20_000, 10_000
TRAIN_HOURS = 8.5                               # training budget for all variants together; the whole run is planned to end before Kaggle's 12 h
WORKERS = 2                                     # models trained at the same time (one per GPU; they share the GPU when there is only one)
VARIANTS = {                                    # name -> (training groups, extra arguments), in the order they are started
    "base_s0":     ("hybrid", ["--seed", "0"]),
    "ctx8":        ("hybrid", ["--ctx", "8"]),
    "noise":       ("hybrid", ["--ctx-noise", "0.3"]),
    "ctx8_noise":  ("hybrid", ["--ctx", "8", "--ctx-noise", "0.3"]),
    "base_s1":     ("hybrid", ["--seed", "1"]),
    "explorer_s0": ("hybrid,explorer", ["--seed", "0"]),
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
SPLIT = json.loads(FILES["split_own_v1.json"])
print("wrote", list(FILES), "to", PKG, "| split:", len(SPLIT["train"]), "train,", len(SPLIT["test"]), "test episodes")
''')
md("## 1. Data: pick the frozen split's episodes, write two memmap caches (train, test)")
code('''
LOGS, REPORT, OUT = (os.path.join(WORK, d) for d in ("logs", "report", "runs"))
TMP = next((d for d in ("/kaggle/temp", "/tmp") if os.path.isdir(d) and os.access(d, os.W_OK)), WORK)
if os.environ.get("YV_TMP"):
    TMP = os.environ["YV_TMP"]
for d in (LOGS, REPORT, OUT, TMP):
    os.makedirs(d, exist_ok=True)
free_gb = shutil.disk_usage(TMP).free / 1e9
print(f"cache disk: {TMP}, {free_gb:.0f} GB free")

def find_source(group, zip_name):
    """-> ('zip', path) or ('dir', folder) holding the episodes of one dataset."""
    z = glob.glob(INPUT + f"/**/{zip_name}", recursive=True)
    if z:
        return ("zip", z[0])
    d = glob.glob(INPUT + f"/**/{'enduro-m1-yuvraj' if group == 'hybrid' else 'enduro-m1-explorer-yuvraj'}", recursive=True)
    if d:
        return ("dir", d[0])
    raise SystemExit(f"dataset for '{group}' not found under {INPUT}: add it as an Input")

SOURCES = {"hybrid": find_source("hybrid", "data_yuvraj.zip"), "explorer": find_source("explorer", "data_explorer_yuvraj.zip")}
print(SOURCES)

def materialize(names):
    """names look like 'hybrid/yuvraj_explore_rl/x.npz' -> [(group, local path)], extracting from the zip when needed."""
    out, zips = [], {}
    for n in names:
        group, rel = n.split("/", 1)
        kind, src = SOURCES[group]
        if kind == "dir":
            out.append((group, os.path.join(src, rel))); continue
        dest = os.path.join(TMP, "episodes", group, rel)
        if not os.path.exists(dest):
            z = zips.setdefault(group, zipfile.ZipFile(src))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(rel) as fi, open(dest, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        out.append((group, dest))
    return out

def choose_train():
    names = sorted(SPLIT["train"])
    hyb, exp = [n for n in names if n.startswith("hybrid/")], [n for n in names if n.startswith("explorer/")]
    if SMOKE:
        return hyb[:12] + exp[:3], hyb[:12], exp[:3]
    cap = int(0.8 * free_gb * 1e9 / 12288) - 200_000         # frames that fit on disk (the test cache needs room too)
    est = len(hyb) * 4400 + len(exp) * 3330
    if est > cap:                                            # not enough disk: use a random part of the hybrid episodes
        keep = max(10, int((cap - len(exp) * 3330) / 4400))
        random.Random(0).shuffle(hyb)
        hyb = sorted(hyb[:keep])
        print(f"WARNING: only {free_gb:.0f} GB free: training on {len(hyb)} hybrid episodes instead of all")
    return hyb + exp, hyb, exp

from src.model.yuvraj.windows import build_cache, Windows
train_names, hyb_names, exp_names = choose_train()
test_names = sorted(SPLIT["test"])[:3] if SMOKE else sorted(SPLIT["test"])
t0 = time.time()
TRAIN_CACHE, TEST_CACHE = os.path.join(TMP, "cache_train"), os.path.join(TMP, "cache_test")
m = build_cache(materialize(train_names), TRAIN_CACHE, workers=4)
mt = build_cache(materialize(test_names), TEST_CACHE, workers=4)
print(f"train cache: {len(train_names)} episodes, {m['frames'] / 54000:.1f} h | test cache: {len(test_names)} episodes, "
      f"{mt['frames'] / 54000:.1f} h | built in {time.time() - t0:.0f} s")
for g in ("hybrid", "explorer"):
    print(g, "training windows:", len(Windows(TRAIN_CACHE, [g])))
''')
md("## 2. Train the variants, two at a time (a model that crashes is restarted once and resumes from its checkpoint)")
code('''
ERRORS, NOTES = [], []
def note(text):
    NOTES.append(text); print(text, flush=True)

def train_cmd(run, groups, steps, hours, extra=()):
    cmd = [sys.executable, "-u", "-m", "src.model.yuvraj.train", "--cache", TRAIN_CACHE, "--test-cache", TEST_CACHE,
           "--out", os.path.join(OUT, run), "--groups", groups, "--size", SIZE, "--batch", BATCH, "--steps", steps,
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
    jobs = [(n, lambda slot, n=n: popen(train_cmd(n, "hybrid", 200, 1), slot, f"speed_{n}.log")) for n in names]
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
    jobs = [(name, lambda slot, name=name, g=g, extra=extra: popen(train_cmd(name, g, STEPS, round_hours * 1.25, extra), slot, f"train_{name}.log"))
            for name, (g, extra) in VARIANTS.items()]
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
