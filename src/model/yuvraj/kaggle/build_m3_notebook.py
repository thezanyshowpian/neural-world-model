"""Builds enduro_m3_score.ipynb: scores the M2 sweep models with the team's M3 harness on Kaggle (2 x T4).
Run: python build_m3_notebook.py. The notebook embeds the model code (diffusion, windows, evaluate, world_model) and writes it into a clone of
the team repo, so it works from any folder."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["diffusion.py", "windows.py", "evaluate.py", "world_model.py"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M3 scoring of the M2 sweep models (2 x T4)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Inputs: the datasets `mdadnankhalid/enduro-m1-v1` (test episodes), `mdadnankhalid/enduro-m3-scoring-kit`
and `bhattyuvraj22/enduro-m2-sweep-models`**.

1. **Test:** leave `SMOKE = True` and run all cells (2 models, 2 starts each). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt`, then `report/m3_compare.md` (one row per model) and `runs/m3/score/<model>/report.md`.

What runs: the team's M3 harness (`src/eval`, pinned commit): 30 fixed 60-second starts from the frozen test episodes, recorded keys replayed, every generated frame checked
against the true game (time until the game state breaks; N = 15 frames in a row). Stage 1 (harness) runs for every model, two at a time (one per GPU). Stage 2 (the full control
score: does the model obey the keys) runs in priority order while there is time left before Kaggle's 12-hour limit; models without enough time are listed as skipped.""")
code('''
import os, sys, json, glob, shutil, subprocess, time, traceback
from collections import deque

SMOKE = True            # <- set to False for the real run
SMOKE = os.environ.get("YV_SMOKE", "1" if SMOKE else "0") == "1"
WORK = os.environ.get("YV_WORK", "/kaggle/working")
INPUT = os.environ.get("YV_INPUT", "/kaggle/input")
COMMIT = "f17b131"                              # team repo version with src/eval (PR #16)
START = time.time()

MODELS = ["base_s0", "noise_mid", "base_s1", "noise_lo", "noise_hi", "ctx16", "ctx8"]   # priority order (control score goes down this list)
N_DENOISE = 3                                   # denoising steps, as in the M2 baseline score
WORKERS = 2                                     # scoring processes at the same time (one per GPU)
HARD_HOURS = 11.2                               # nothing may start that cannot finish before this; Kaggle stops a run at 12 h
CONTROL_EST_H = 3.0                             # first guess for one full control score on a T4 (Adnan's README estimate); replaced by the measured time
STRIDE = 1                                      # 1 = all 30 starts (a strided control score is never quoted)
if SMOKE:
    MODELS, STRIDE, HARD_HOURS, CONTROL_EST_H = ["base_s0", "noise_mid"], 15, 0.5, 0.2
print("SMOKE =", SMOKE, "| models:", MODELS, "| starts stride", STRIDE)
''')
code('''
def sh(cmd, **kw):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)

sh([sys.executable, "-m", "pip", "install", "-q", "ale-py==0.12.1", "gymnasium==1.4.0", "pillow", "lpips==0.1.4"])
REPO = os.path.join(WORK, "repo")
if not os.path.isdir(REPO):
    sh(["git", "clone", "-q", "https://github.com/thezanyshowpian/neural-world-model", REPO])
    sh(["git", "-C", REPO, "checkout", "-q", COMMIT])
import torch
NGPU = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], "| CPU cores:", os.cpu_count())
''')
code("FILES = " + json.dumps(files, indent=1) + '''
PKG = os.path.join(REPO, "src/model/yuvraj")
os.makedirs(PKG, exist_ok=True)
for d in (os.path.join(REPO, "src/model"), PKG):
    open(os.path.join(d, "__init__.py"), "a").close()
for name, text in FILES.items():
    with open(os.path.join(PKG, name), "w") as f:
        f.write(text)
print("wrote", list(FILES), "to", PKG)

# the three inputs
manifest = glob.glob(INPUT + "/**/m1_final.json", recursive=True)
kit_sums = glob.glob(INPUT + "/**/SHA1SUMS.txt", recursive=True)
ckpts = glob.glob(INPUT + "/**/base_s0_ema.pt", recursive=True)
assert manifest and kit_sums and ckpts, f"missing an input under {INPUT}: need enduro-m1-v1, enduro-m3-scoring-kit, enduro-m2-sweep-models ({manifest[:1]}, {kit_sums[:1]}, {ckpts[:1]})"
DATA_ROOT = os.path.dirname(os.path.dirname(manifest[0]))
MODELS_DIR = os.path.dirname(ckpts[0])
RUNS_ROOT = os.path.join(WORK, "runs")
shutil.copytree(os.path.dirname(kit_sums[0]), RUNS_ROOT, dirs_exist_ok=True)          # the kit is read-only on Kaggle: scores are written next to a copy
print("data", DATA_ROOT, "| models", MODELS_DIR, "| runs root", RUNS_ROOT)

# the `rules` stage reads m3/reader/m1_final.live.json, which the scoring kit does not contain: it is the team split manifest (paths relative to the data root)
live = os.path.join(RUNS_ROOT, "m3", "reader", "m1_final.live.json")
if not os.path.exists(live):
    shutil.copy(manifest[0], live)
    print("copied the split manifest to", live, "(missing from the scoring kit)")

ENV = dict(os.environ, NWM_DATA_ROOT=DATA_ROOT, NWM_RUNS_ROOT=RUNS_ROOT, PYTHONPATH=REPO, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
LOGS, REPORT = os.path.join(WORK, "logs"), os.path.join(WORK, "report")
os.makedirs(LOGS, exist_ok=True); os.makedirs(REPORT, exist_ok=True)
for m in MODELS:
    assert os.path.exists(os.path.join(MODELS_DIR, f"{m}_ema.pt")) and os.path.exists(os.path.join(MODELS_DIR, f"{m}_config.json")), f"{m}: checkpoint or config.json missing in {MODELS_DIR}"
r = subprocess.run([sys.executable, "-m", "src.eval.score", "check"], cwd=REPO, env=ENV, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-600:])
assert "ALL OK" in r.stdout, "the M3 setup check did not pass: see above"
''')
md("## 1. Scoring: harness for every model, then the control score in priority order")
code('''
ERRORS, NOTES = [], []
def note(text):
    NOTES.append(text); print(text, flush=True)

def spec(m):
    return f"wm:src.model.yuvraj.world_model:WorldModel:{os.path.join(MODELS_DIR, m + '_ema.pt')}"

def cmd_for(m, stages):
    c = [sys.executable, "-u", "-m", "src.eval.score", "run", "--model", spec(m), "--name", m, "--n-denoise", N_DENOISE, "--stages", stages,
         "--out", os.path.join(RUNS_ROOT, "m3", "score", m)]       # explicit: the default is relative to the repo clone, which is not kept
    return [str(x) for x in c + (["--start-stride", STRIDE] if STRIDE > 1 else [])]

def launch(cmd, slot, log_name):
    env = dict(ENV)
    if NGPU:
        env["CUDA_VISIBLE_DEVICES"] = str(slot % NGPU)
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=open(os.path.join(LOGS, log_name), "a"), stderr=subprocess.STDOUT)

def tail(log_name, n=10):
    p = os.path.join(LOGS, log_name)
    return "".join(open(p).readlines()[-n:]) if os.path.exists(p) else ""

def elapsed_h():
    return (time.time() - START) / 3600

def run_jobs(jobs, what, took, est_h_fn=None, deadline_h=HARD_HOURS):
    """jobs: [(model, stages)] in priority order, WORKERS at a time. A job starts only if est_h_fn() hours fit before the deadline.
    A crashed job is restarted once (stages are resumable). `took` is filled with {model: seconds} as jobs finish."""
    queue, running, free, tries = deque(jobs), {}, list(range(WORKERS)), {}
    skipped = []
    while queue or running:
        while queue and free:
            m, stages = queue[0]
            need = est_h_fn() if est_h_fn else 0
            if elapsed_h() + need > deadline_h:
                skipped.append(queue.popleft()[0]); continue
            queue.popleft()
            slot = free.pop(0)
            running[m] = (slot, launch(cmd_for(m, stages), slot, f"{what}_{m}.log"), time.time(), stages)
            print(f"{what}: started {m} on GPU {slot % max(NGPU, 1)} at {elapsed_h():.2f} h", flush=True)
        if not running:
            break
        time.sleep(5 if SMOKE else 30)
        for m in list(running):
            slot, p, t0, stages = running[m]
            rc = p.poll()
            if rc is None:
                if elapsed_h() > deadline_h + 0.3:
                    p.kill()
                continue
            del running[m]; free.append(slot)
            if rc != 0 and tries.get(m, 0) < 1 and elapsed_h() < deadline_h:
                tries[m] = 1
                print(f"{m} exited with {rc}, restarting once:\\n{tail(f'{what}_{m}.log')}", flush=True)
                queue.appendleft((m, stages)); continue
            if rc != 0:
                ERRORS.append(f"{what} {m} exited with {rc}:\\n{tail(f'{what}_{m}.log', 25)}")
            else:
                took[m] = time.time() - t0
                print(f"{what}: {m} finished in {took[m] / 60:.1f} min at {elapsed_h():.2f} h", flush=True)
    for m in skipped:
        note(f"{what}: {m} SKIPPED (not enough time left before the {deadline_h:.1f} h limit)")

def stage(name, fn):
    print(f"\\n##### {name}  ({elapsed_h():.2f} h elapsed)", flush=True)
    try:
        fn()
    except Exception:
        ERRORS.append(f"{name}:\\n{traceback.format_exc()}")
        print(ERRORS[-1], flush=True)
        if SMOKE:
            raise

HARNESS_TOOK, CONTROL_TOOK = {}, {}
def harness_stage():
    run_jobs([(m, "harness") for m in MODELS], "harness", HARNESS_TOOK, deadline_h=(HARD_HOURS if SMOKE else HARD_HOURS - CONTROL_EST_H))
    if HARNESS_TOOK:
        note(f"harness (60 s rollouts, {'2' if SMOKE else '30'} starts) per model: " + ", ".join(f"{m} {s / 60:.1f} min" for m, s in HARNESS_TOOK.items()))

def control_stage():
    est = lambda: (max(CONTROL_TOOK.values()) / 3600 * 1.1) if CONTROL_TOOK else CONTROL_EST_H     # measured time of the slowest finished score, once there is one
    done = [m for m in MODELS if os.path.exists(os.path.join(RUNS_ROOT, "m3/score", m, "summary.json"))]
    run_jobs([(m, "control,shuffle,detective,rules,patterns") for m in MODELS if m in done], "control", CONTROL_TOOK, est_h_fn=est)
    if CONTROL_TOOK:
        note("control score per model: " + ", ".join(f"{m} {s / 3600:.2f} h" for m, s in CONTROL_TOOK.items()))

stage("harness for every model", harness_stage)
stage("control score in priority order", control_stage)
''')
md("## 2. Comparison table")
code('''
def g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d

def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

def compare():
    rows = ["| model | time to break, median frames (N=15; 15 frames = 1 s) | share surviving 60 s | per stage day / snow / dusk / night / fog | LPIPS at 15 s / 60 s | PSNR at 15 s | key detective ratio | speed-error obeys index (0.5 ignores keys, 1 follows) | control score |",
            "|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for m in MODELS:
        f = os.path.join(RUNS_ROOT, "m3/score", m, "summary.json")
        if not os.path.exists(f):
            rows.append(f"| {m} | not scored | | | | | | | |"); continue
        s = json.load(open(f))
        t = g(s, "time_to_break", "15", default={})
        ps = g(t, "per_stage", default={})
        stages = " / ".join(fmt(g(ps, k, "median_censored"), 1) for k in ("day", "snow", "dusk", "night", "fog"))
        cp = g(s, "control", "control_pass")
        rows.append(f"| {m} | {fmt(g(t, 'median_censored'), 1)} | {fmt(g(t, 'survive_share'))} | {stages} | {fmt(g(s, 'picture', '15', 'lpips', 'median'))} / {fmt(g(s, 'picture', '60', 'lpips', 'median'))} | "
                    f"{fmt(g(s, 'picture', '15', 'psnr', 'median'), 1)} | {fmt(g(s, 'headline', 'detective_ratio', 'overall'))} | {fmt(g(s, 'headline', 'obeys_speed_err', 'overall'))} | "
                    f"{'-' if cp is None else ('pass' if cp else 'fail')} |")
        table[m] = {"time_to_break_15": t, "picture": s.get("picture"), "control": s.get("control"), "headline": s.get("headline"), "n_starts": g(s, "starts", "n")}
    text = "\\n".join(rows)
    open(os.path.join(REPORT, "m3_compare.md"), "w").write(text + "\\n")
    json.dump(table, open(os.path.join(REPORT, "m3_compare.json"), "w"), indent=1)
    note("\\n" + text)

stage("comparison table", compare)
''')
md("## 3. Finish")
code('''
if not SMOKE:
    shutil.rmtree(REPO, ignore_errors=True)                    # keep the output small: scores, logs and the table stay
status = ["RUN: " + ("FINISHED WITH ERRORS" if ERRORS else "FINISHED, NO ERRORS"), f"total time: {elapsed_h():.2f} h", "", *NOTES, "", *ERRORS]
with open(os.path.join(WORK, "RUN_STATUS.txt"), "w") as f:
    f.write("\\n".join(status) + "\\n")
print("\\n".join(status))
if SMOKE and not ERRORS:
    print("\\nSMOKE TEST OK. The numbers mean nothing here (2 starts only). Now set SMOKE = False and use Save & Run All.")
''')
NOTEBOOK = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m3_score.ipynb").write_text(build())
