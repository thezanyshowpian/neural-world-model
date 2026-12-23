"""Builds enduro_m1_explorer.ipynb from the source files one folder up. Run: python build_notebook.py
The notebook is self-contained: it embeds those files and writes them into a clone of the repo on Kaggle."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["situations.py", "policy.py", "report.py", "baseline_hybrid.json"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M1 data: noisy explorer (Yuvraj's half, about 4 h)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Input: the private dataset `enduro-m1-yuvraj-nets`** (the trained networks).

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It saves its output and stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt` first, then `report/quality_report.txt`.

**Two kinds of explorer.** *Pure*: random keys held for 1-30 steps in three styles (drunk, brake-happy, mixed), no expert inside.
*Anchored*: the skilled hybrid driver plus short bursts of random keys, more often next to cars, at night and after crashes.
**Steering:** after every round the data is measured (keys, situations x keys, rare situations) and the next round is aimed at what is missing.
**Checks:** every round (cheap), TinyNet every 1.6 h, the complete `score.py` with 3 seeds at the end.""")
code('''
import os, sys, json, glob, shutil, subprocess, zipfile, time, math, traceback
from concurrent.futures import ThreadPoolExecutor

SMOKE = True            # <- set to False for the real run
SMOKE = os.environ.get("YV_SMOKE", "1" if SMOKE else "0") == "1"
WORK = os.environ.get("YV_WORK", "/kaggle/working")
INPUT = os.environ.get("YV_INPUT", "/kaggle/input")
COMMIT = "320dfa8"                              # team repo version this was tested against (has the hybrid policy)
START = time.time()

MAX_HOURS, RESERVE_HOURS = 8.0, 1.0             # the run is planned to end well before Kaggle's 12 h limit
TARGET_HOURS, EXTRA_ROUNDS = 4.2, 3             # brief: about 4 h; up to 3 small top-up rounds if a check still fails
# group: (kind, style, who anchors, share of a round). Pure about 65%, anchored about 35% of the time:
# the anchored driver accelerates most of the time, so a smaller share keeps the key balance reachable.
GROUPS = {"pure_drunk": ("pure", "drunk", "expert", 0.22), "pure_brake": ("pure", "brake", "expert", 0.22),
          "pure_mixed": ("pure", "mixed", "expert", 0.21), "anch_expert": ("anchored", "auto", "expert", 0.14),
          "anch_rl": ("anchored", "auto", "rl", 0.11), "anch_varied": ("anchored", "auto", "varied", 0.10)}
ROUND_SIZES = [6, 8, 12, 14]                    # episodes per round (small first rounds: the steering starts early); then 14
MAX_STEPS, WORKERS = 6656, 4
TINYNET_EVERY, TINYNET_STEPS = 1.6, None        # hours of gameplay; None = the full recipe
if SMOKE:
    TARGET_HOURS, EXTRA_ROUNDS, ROUND_SIZES, MAX_STEPS = 0.12, 1, [3, 3], 300
    TINYNET_EVERY, TINYNET_STEPS = 0.05, 50
print("SMOKE =", SMOKE, "| target hours of gameplay:", TARGET_HOURS)
''')
code('''
def sh(cmd, **kw):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)

# torch is preinstalled on Kaggle: do NOT install the repo's requirements.txt there
sh([sys.executable, "-m", "pip", "install", "-q", "ale-py==0.12.1", "gymnasium==1.4.0", "pillow", "stable-baselines3==2.9.2"])
REPO = os.path.join(WORK, "repo")
if not os.path.isdir(REPO):
    sh(["git", "clone", "-q", "https://github.com/thezanyshowpian/neural-world-model", REPO])
    sh(["git", "-C", REPO, "checkout", "-q", COMMIT])
import numpy as np, torch
NGPU = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], "| CPU cores:", os.cpu_count())
if not SMOKE and NGPU < 1:
    raise SystemExit("Choose Accelerator = GPU T4 x2, then run again.")
''')
code("FILES = " + json.dumps(files, indent=1) + '''
PKG = os.path.join(REPO, "src/data/policies/explorer/yuvraj")
os.makedirs(PKG, exist_ok=True)
for d in (os.path.dirname(PKG), PKG):
    open(os.path.join(d, "__init__.py"), "a").close()
for name, text in FILES.items():
    with open(os.path.join(PKG, name), "w") as f:
        f.write(text)
print("wrote", list(FILES), "to", PKG)
''')
code('''
DATA = os.path.join(WORK, "data", "explorer_yuvraj")
LOGS, REPORT = (os.path.join(WORK, d) for d in ("logs", "report"))
for d in (DATA, LOGS, REPORT):
    os.makedirs(d, exist_ok=True)
TARGET_FILE = os.path.join(REPORT, "target.json")
# the trained networks of the earlier run (attached as Input); episodes of an earlier explorer run are picked up too
NETS = sorted(glob.glob(INPUT + "/**/*.sb3", recursive=True))
for z in glob.glob(INPUT + "/**/data_explorer_yuvraj.zip", recursive=True):
    zipfile.ZipFile(z).extractall(DATA)
print("networks:", [os.path.basename(p) for p in NETS], "| episodes already there:", len(glob.glob(DATA + "/*/*.npz")))
if not NETS:
    print("WARNING: no networks found (add the Input dataset). The 'rl' anchored group will be driven by the scripted expert.")

ERRORS, NOTES = [], []
def note(text):
    NOTES.append(text); print(text, flush=True)

def stage(name, fn):
    """A failed stage is logged and the run goes on, so finished work is still saved."""
    print(f"\\n##### {name}  ({(time.time() - START) / 3600:.2f} h elapsed)", flush=True)
    try:
        fn()
    except Exception:
        ERRORS.append(f"{name}:\\n{traceback.format_exc()}")
        print(ERRORS[-1], flush=True)
        if SMOKE:
            raise

def time_left():
    return START + (MAX_HOURS - RESERVE_HOURS) * 3600 - time.time()

def module(name, *args):
    return [sys.executable, "-u", "-m", name, *map(str, args)]
''')
md("## 1. Record in rounds, measure after every round, aim the next round at what is missing")
code('''
CTRL = {"anchored": 1.0, "latest": None}
TINY = {"next_hours": TINYNET_EVERY}

def record(group, kind, style, lead, episodes, seed_base):
    """Records with the team's recorder (src.data.record). Retries once."""
    folder = os.path.join(DATA, "yuvraj_" + group)
    have = lambda: len(glob.glob(folder + "/*.npz"))
    want = have() + episodes
    env = dict(os.environ, YE_KIND=kind, YE_STYLE=style, YE_LEAD=lead, YE_GROUP=group, YE_CKPTS=json.dumps(NETS), OMP_NUM_THREADS="1")
    if os.path.exists(TARGET_FILE):
        env["YE_TARGET_FILE"] = TARGET_FILE
    err = ""
    for attempt in (0, 1):
        if have() >= want:
            return True
        cmd = module("src.data.record", "--policy", "src.data.policies.explorer.yuvraj.policy:make",
                     "--episodes", want - have(), "--seed", seed_base + have() + 500_000 * attempt,
                     "--max-steps", MAX_STEPS, "--out", DATA, "--track", "explorer_yuvraj")
        try:
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=max(time_left(), 900))
            if r.returncode == 0:
                return True
            err = r.stderr[-1500:]
        except subprocess.TimeoutExpired:
            err = "timed out"
        for tmp in glob.glob(folder + "/*.tmp.npz"):
            os.remove(tmp)
        print(f"{group} attempt {attempt + 1} failed: {err}", flush=True)
    ERRORS.append(f"recording {group}: {err}")
    return False

def run_round(round_, size, only_pure=False):
    jobs = []
    for i, (group, (kind, style, lead, share)) in enumerate(GROUPS.items()):
        if only_pure and kind != "pure":
            continue
        mult = CTRL["anchored"] if kind == "anchored" else 1.0
        jobs.append((group, kind, style, lead, max(1, round(size * share * mult)), 20_000_000 + (i + 1) * 1_000_000))
    print(f"round {round_}: {sum(j[4] for j in jobs)} episodes, anchored share x{CTRL['anchored']:.2f}", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        return all(list(ex.map(lambda j: record(*j), jobs)))

def report(level, out, steps=None):
    cmd = module("src.data.policies.explorer.yuvraj.report", DATA, out, "--level", level, "--device", "cuda" if NGPU else "cpu")
    sh(cmd + (["--steps", steps] if steps else []), cwd=REPO, timeout=3 * 3600)

def adjust():
    """Measure, write the target table the policy steers by, and set the share of anchored episodes for the next round."""
    report("cheap", REPORT)
    r = json.load(open(os.path.join(REPORT, "latest.json")))
    CTRL["latest"] = r
    k, need = np.array(r["key_pct"]), json.load(open(TARGET_FILE))["rare_need"]
    keys_fine = k[[0, 2, 3, 4, 5, 6]].min() >= 8.3 and k[[1, 7, 8]].max() <= 20
    if keys_fine:        # anchored driving makes crashes, passes and fast braking; pure driving makes the key balance
        CTRL["anchored"] = 1 + 0.6 * max(need["crashes"], need["passed"], need["brake_at_speed"])
    else:
        CTRL["anchored"] = 0.8
    note(f"at {r['hours']:.1f} h: keys {' '.join(f'{x:.1f}' for x in k)} | anchored share x{CTRL['anchored']:.2f}")

def tinynet():
    """When due, recording pauses for the TinyNet test, so weak data is noticed before more of it is made."""
    hours = CTRL["latest"]["hours"]
    if hours < TINY["next_hours"] or hours >= TARGET_HOURS or time_left() <= 0:
        return
    TINY["next_hours"] = hours + TINYNET_EVERY
    out = os.path.join(REPORT, "tinynet")
    cmd = module("src.data.policies.rl.yuvraj.checks", DATA, out, "--level", "intermediate", "--device", "cuda" if NGPU else "cpu")
    sh(cmd + (["--steps", TINYNET_STEPS] if TINYNET_STEPS else []), cwd=REPO, timeout=3 * 3600)
    t = json.load(open(os.path.join(out, "tinynet.json")))
    note(f"TinyNet at {t['hours']:.1f} h: drop {t['drop_db']:.2f} dB (target 1.5 for the explorer, 0.5 is the team minimum)")

def hard_checks_pass():
    c = CTRL["latest"]["checks"]
    return all(v for k, v in c.items() if k[0] in "12345")

def collect():
    if glob.glob(DATA + "/*/*.npz"):
        adjust()
    round_, extra, failed = 0, 0, 0
    while time_left() > 0:
        hours = CTRL["latest"]["hours"] if CTRL["latest"] else 0
        only_pure = False
        if hours >= TARGET_HOURS:
            if hard_checks_pass() or extra >= EXTRA_ROUNDS:
                break
            extra, only_pure = extra + 1, True
        size = 6 if only_pure else ROUND_SIZES[min(round_, len(ROUND_SIZES) - 1)]
        round_ += 1
        failed = 0 if run_round(round_, size, only_pure) else failed + 1
        if failed >= 3:
            raise RuntimeError("recording failed three rounds in a row")
        adjust()
        try:
            tinynet()
        except Exception:                      # a failed test must not stop the recording
            ERRORS.append("intermediate TinyNet test failed:\\n" + traceback.format_exc())
    if time_left() <= 0:
        note(f"time budget reached at {CTRL['latest']['hours']:.1f} h; run again with this output as Input to add more")

stage("record, measure, aim", collect)
''')
md("## 2. Full evaluation: integrity, key balance, rare situations, novelty, then the complete `score.py` with 3 seeds")
code('''
def final():
    for tmp in glob.glob(DATA + "/*/*.tmp.npz"):
        os.remove(tmp)
    report("final", REPORT, TINYNET_STEPS)

stage("final evaluation", final)
''')
md("## 3. Package and finish")
code('''
def package():
    out = os.path.join(WORK, "data_explorer_yuvraj.zip")
    files = sorted(p for p in glob.glob(DATA + "/*/*.npz") if not p.endswith(".tmp.npz"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:      # npz is already compressed
        for p in files:
            z.write(p, os.path.relpath(p, DATA))
    assert files and len(zipfile.ZipFile(out).namelist()) == len(files), "zip is incomplete"
    shutil.copytree(PKG, os.path.join(WORK, "code_explorer_yuvraj"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"{out}: {len(files)} episodes, {os.path.getsize(out) / 1e6:.0f} MB")
    if not SMOKE:                                                  # keep the output small: the zip holds everything
        for d in (os.path.join(WORK, "data"), REPO):
            shutil.rmtree(d, ignore_errors=True)

stage("package", package)

report_file = os.path.join(REPORT, "quality_report.txt")
quality_line = open(report_file).readline().strip() if os.path.exists(report_file) else "QUALITY: not checked"
status = ["RUN: " + ("FINISHED WITH ERRORS" if ERRORS else "FINISHED, NO ERRORS"), quality_line,
          f"total time: {(time.time() - START) / 3600:.2f} h", "", *NOTES, "", *ERRORS]
with open(os.path.join(WORK, "RUN_STATUS.txt"), "w") as f:
    f.write("\\n".join(status) + "\\n")
print("\\n".join(status))
if SMOKE and not ERRORS:
    print("\\nSMOKE TEST OK. Quality checks are expected to fail here (tiny data). Now set SMOKE = False and use Save & Run All.")
''')
NOTEBOOK = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m1_explorer.ipynb").write_text(build())
