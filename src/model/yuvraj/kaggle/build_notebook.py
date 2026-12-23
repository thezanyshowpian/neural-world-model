"""Builds enduro_m2_baseline.ipynb from the source files one folder up. Run: python build_notebook.py
The notebook is self-contained: it embeds those files and writes them into a clone of the repo on Kaggle."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["diffusion.py", "windows.py", "train.py", "evaluate.py", "split_own_v1.json"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M2: baseline diffusion world model, with and without the explorer data (2 x T4)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Inputs: the private datasets `enduro-m1-yuvraj` and `enduro-m1-explorer-yuvraj`**.

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It trains, evaluates and stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt`, then `report/compare.md` and the two `rollout.gif` files.

**Two models, one per GPU, same settings and the same frozen test set (`split_own_v1.json`):**
`A_hybrid` trains on the 24 h hybrid data only; `B_hybrid_explorer` also uses the 4.9 h explorer data.
**Model:** DIAMOND-style U-Net (`src/runtime/bench/unet.py`, size `m`) with EDM preconditioning, 3 Euler steps, last 4 frames + key as input.
**Tests against the real game:** next-frame PSNR with real vs shuffled keys, 150-step rollouts, and a key probe (hold one key in the real
game and in the model, compare how far the car moves).""")
code('''
import os, sys, json, glob, shutil, subprocess, zipfile, time, math, random, traceback

SMOKE = True            # <- set to False for the real run
SMOKE = os.environ.get("YV_SMOKE", "1" if SMOKE else "0") == "1"
WORK = os.environ.get("YV_WORK", "/kaggle/working")
INPUT = os.environ.get("YV_INPUT", "/kaggle/input")
COMMIT = "c44592b"                              # team repo version this was tested against
START = time.time()

SIZE, BATCH, STEPS_MAX, STEPS_MIN = "m", 64, 60_000, 20_000
TRAIN_HOURS, MAX_HOURS = 7.0, 10.5              # training budget per model; the whole run is planned to end before Kaggle's 12 h
RUNS = {"A_hybrid": "hybrid", "B_hybrid_explorer": "hybrid,explorer"}
SAMPLER_STEPS = (3, 10)                         # Euler steps used in the final tests
if SMOKE:
    SIZE, BATCH, STEPS_MAX, STEPS_MIN, TRAIN_HOURS = "xs", 16, 60, 40, 0.05
print("SMOKE =", SMOKE, "| model size", SIZE, "| training budget per model:", TRAIN_HOURS, "h")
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
    print("WARNING: fewer than 2 GPUs; both models will share the GPU and run slower")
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
        return hyb[:6] + exp[:2], hyb[:6], exp[:2]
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
md("## 2. Train both models at the same time, one per GPU (resumes by itself if restarted)")
code('''
ERRORS, NOTES = [], []
def note(text):
    NOTES.append(text); print(text, flush=True)

def train_cmd(run, groups, steps, hours, extra=()):
    cmd = [sys.executable, "-u", "-m", "src.model.yuvraj.train", "--cache", TRAIN_CACHE, "--test-cache", TEST_CACHE,
           "--out", os.path.join(OUT, run), "--groups", groups, "--size", SIZE, "--batch", BATCH, "--steps", steps,
           "--hours", hours, "--amp", "--eval-every", max(500, steps // 12), "--save-every", 1000 if not SMOKE else 20, *extra]
    return [str(c) for c in cmd]

def launch(run, groups, steps, hours, i, tag="train"):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    if NGPU:
        env["CUDA_VISIBLE_DEVICES"] = str(i % NGPU)
    log = open(os.path.join(LOGS, f"{tag}_{run}.log"), "a")
    return subprocess.Popen(train_cmd(run, groups, steps, hours), cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)

def wait_all(procs, what, hard_hours):
    """procs: {run: (Popen, restart_fn)}. A crashed run is restarted once (it resumes from its checkpoint)."""
    retried, deadline, last = set(), time.time() + hard_hours * 3600, 0
    while procs:
        time.sleep(5 if SMOKE else 30)
        for run in list(procs):
            p, restart = procs[run]
            code_ = p.poll()
            if code_ is None:
                if time.time() > deadline:
                    p.kill()
                continue
            del procs[run]
            tail = "".join(open(os.path.join(LOGS, f"{what}_{run}.log")).readlines()[-12:])
            if code_ != 0 and run not in retried and time.time() < deadline:
                retried.add(run)
                print(f"{run} crashed, restarting once:\\n{tail}", flush=True)
                procs[run] = (restart(), restart)
            elif code_ != 0:
                ERRORS.append(f"{what} {run} exited with {code_}:\\n{tail}")
        if what == "train" and time.time() - last > 900:
            last = time.time()
            for run in RUNS:
                lg = os.path.join(OUT, run, "log.jsonl")
                lines = open(lg).readlines() if os.path.exists(lg) else []
                if lines:
                    print(run, lines[-1].strip()[:200], flush=True)

def speed_test():
    """150 steps per model, at the same time, to see how many steps fit in the budget."""
    speeds = []
    procs = {}
    for i, (run, groups) in enumerate(RUNS.items()):
        shutil.rmtree(os.path.join(OUT, "speed_" + run), ignore_errors=True)
        cmd = lambda run=run, groups=groups: train_cmd("speed_" + run, groups, 200, 1)
        env = dict(os.environ, OMP_NUM_THREADS="2")
        if NGPU:
            env["CUDA_VISIBLE_DEVICES"] = str(i % NGPU)
        log = open(os.path.join(LOGS, f"speed_{run}.log"), "a")
        mk = lambda cmd=cmd, env=env, log=log: subprocess.Popen(cmd(), cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        procs[run] = (mk(), mk)
    wait_all(procs, "speed", 0.5)
    for run in RUNS:
        recs = [json.loads(l) for l in open(os.path.join(OUT, "speed_" + run, "log.jsonl")) if '"it_per_s"' in l]
        speeds.append(recs[-1]["it_per_s"])
        shutil.rmtree(os.path.join(OUT, "speed_" + run), ignore_errors=True)
    return min(speeds)

def train_all():
    speed = speed_test()
    steps = int(max(STEPS_MIN, min(STEPS_MAX, speed * 3600 * TRAIN_HOURS * 0.92)))
    note(f"speed with both models running: {speed:.1f} steps/s -> {steps} steps each (budget {TRAIN_HOURS} h, batch {BATCH}, size {SIZE})")
    procs = {}
    for i, (run, groups) in enumerate(RUNS.items()):
        mk = lambda run=run, groups=groups, i=i: launch(run, groups, steps, TRAIN_HOURS + 0.25, i)
        procs[run] = (mk(), mk)
    wait_all(procs, "train", TRAIN_HOURS + 1.0)

def stage(name, fn):
    print(f"\\n##### {name}  ({(time.time() - START) / 3600:.2f} h elapsed)", flush=True)
    try:
        fn()
    except Exception:
        ERRORS.append(f"{name}:\\n{traceback.format_exc()}")
        print(ERRORS[-1], flush=True)
        if SMOKE:
            raise

stage("train both models", train_all)
''')
md("## 3. Tests against the real game, both models, then the comparison")
code('''
def evaluate():
    for run in RUNS:
        ck = os.path.join(OUT, run, "ema.pt")
        if not os.path.exists(ck):
            ERRORS.append(f"no checkpoint for {run}"); continue
        for steps in SAMPLER_STEPS:
            out = os.path.join(REPORT, f"{run}_euler{steps}")
            env = dict(os.environ, OMP_NUM_THREADS="2")
            sh([sys.executable, "-u", "-m", "src.model.yuvraj.evaluate", "--ckpt", ck, "--test-cache", TEST_CACHE, "--out", out,
                "--steps", steps] + (["--quick"] if SMOKE else []), cwd=REPO, env=env, timeout=3 * 3600)

def compare():
    rows = ["| model | Euler steps | train steps | next-frame PSNR (real keys) | shuffled keys | drop dB | rollout PSNR@15 true/shuffled | @60 true/shuffled | car sideways move, RIGHT minus LEFT (px): real game / model | corr |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for run in RUNS:
        steps_done = torch.load(os.path.join(OUT, run, "ema.pt"), map_location="cpu", weights_only=False)["step"]
        for s in SAMPLER_STEPS:
            f = os.path.join(REPORT, f"{run}_euler{s}", "eval.json")
            if not os.path.exists(f):
                continue
            e = json.load(open(f))
            o, r, p = e["one_step"], e["rollouts"], e["probe"]
            h = lambda k: k if k in r["psnr_true_keys"] else max(r["psnr_true_keys"], key=int)
            rows.append(f"| {run} | {s} | {steps_done} | {o['psnr_true']:.2f} | {o['psnr_shuffled']:.2f} | {o['drop_db']:.2f} | "
                        f"{r['psnr_true_keys'][h('15')]:.1f} / {r['psnr_shuffled_keys'][h('15')]:.1f} | "
                        f"{r['psnr_true_keys'][h('60')]:.1f} / {r['psnr_shuffled_keys'][h('60')]:.1f} | "
                        f"{p['steer_gap_px']['real']:.1f} / {p['steer_gap_px']['model']:.1f} | {p['dx_correlation']:.2f} |")
    text = "\\n".join(rows)
    open(os.path.join(REPORT, "compare.md"), "w").write(text + "\\n")
    note("\\n" + text)

stage("tests against the real game", evaluate)
stage("comparison", compare)
''')
md("## 4. Finish")
code('''
if not SMOKE:
    shutil.rmtree(REPO, ignore_errors=True)                    # keep the output small: checkpoints, logs and the report stay
status = ["RUN: " + ("FINISHED WITH ERRORS" if ERRORS else "FINISHED, NO ERRORS"), f"total time: {(time.time() - START) / 3600:.2f} h",
          "", *NOTES, "", *ERRORS]
with open(os.path.join(WORK, "RUN_STATUS.txt"), "w") as f:
    f.write("\\n".join(status) + "\\n")
print("\\n".join(status))
if SMOKE and not ERRORS:
    print("\\nSMOKE TEST OK. The numbers mean nothing here (60 steps). Now set SMOKE = False and use Save & Run All.")
''')
NOTEBOOK = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m2_baseline.ipynb").write_text(build())
