"""Builds enduro_m1_hybrid.ipynb from the source files one folder up. Run: python build_notebook.py
The notebook is self-contained: it embeds those files and writes them into a clone of the repo on Kaggle."""
import json, pathlib
root = pathlib.Path(__file__).parent
files = {n: (root.parent / n).read_text() for n in ["common.py", "teacher.py", "bc.py", "train.py", "policy.py", "checks.py"]}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""# Enduro M1 data: hybrid driver (Yuvraj), 2 x T4
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**.

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It runs in the background, saves the
   output itself and shuts down when done. Then stop your interactive session.
3. Open the version's **Output**: read `RUN_STATUS.txt`, then create a Kaggle dataset from the output.

To continue an earlier run, add its output as an **Input**: trained networks and episodes are picked up.

**Driver = scripted expert + learned RL (imitation, then PPO) + short windows of random exploration.**
**Checks:** cheap ones after every round (about 1 h of gameplay), the TinyNet test every 4.5 h, the full `score.py` at the end.""")
code('''
import os, sys, json, glob, shutil, subprocess, zipfile, time, math, traceback
from concurrent.futures import ThreadPoolExecutor

SMOKE = True            # <- set to False for the real run
SMOKE = os.environ.get("YV_SMOKE", "1" if SMOKE else "0") == "1"
WORK = os.environ.get("YV_WORK", "/kaggle/working")
INPUT = os.environ.get("YV_INPUT", "/kaggle/input")
COMMIT = "d3775cd"                              # team repo version this was tested against
START = time.time()

MAX_HOURS = 11.0        # Kaggle stops a run at 12 h; everything is planned to finish before this
RESERVE_HOURS = 1.5     # kept free for the full score.py run and packaging
BC = dict(episodes=36, rounds=3, epochs=4, max_steps=6656)              # learn to imitate the expert
PPO_HOURS, PPO_STEPS, ENVS = 1.5, 6_000_000, 8                          # then improve with RL
AGENTS = {"a": dict(seed=1, ent=0.005), "b": dict(seed=2, ent=0.015)}   # one per T4; b explores more
SKILL_GATE = 0.6        # a network is used only if it passes at least 60% as many cars as the expert
# group: (who mostly drives, exploration strength, share of episodes)
GROUPS = {"explore_rl": ("rl", 1.0, 0.25), "explore_expert": ("expert", 1.0, 0.25),
          "long_rl": ("rl", 0.25, 0.20), "long_expert": ("expert", 0.25, 0.15),     # these reach day 2 more often
          "varied": ("varied", 1.0, 0.15)}                                           # weaker, different styles
TARGET_HOURS, ROUND_EPS, MAX_STEPS, EVAL_EPS, WORKERS = 20.5, 12, 6656, 8, 4
TINYNET_EVERY, TINYNET_STEPS = 4.5, None      # hours of gameplay (or of clock time); None = the full recipe
if SMOKE:
    BC = dict(episodes=2, rounds=2, epochs=1, max_steps=300)
    PPO_HOURS, PPO_STEPS, ENVS = 0.2, 4096, 2
    TARGET_HOURS, MAX_STEPS, EVAL_EPS = 0.2, 300, 1
    TINYNET_EVERY, TINYNET_STEPS = 0.1, 50
print("SMOKE =", SMOKE, "| target hours of gameplay:", TARGET_HOURS)
''')
code('''
def sh(cmd, **kw):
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
if not SMOKE and NGPU < 2:
    raise SystemExit("Choose Accelerator = GPU T4 x2, then run again.")
''')
code("FILES = " + json.dumps(files, indent=1) + '''
PKG = os.path.join(REPO, "src/data/policies/rl/yuvraj")
os.makedirs(PKG, exist_ok=True)
for d in (os.path.dirname(PKG), PKG):
    open(os.path.join(d, "__init__.py"), "a").close()
for name, text in FILES.items():
    with open(os.path.join(PKG, name), "w") as f:
        f.write(text)
print("wrote", list(FILES), "to", PKG)
''')
code('''
CKPT, DATA = os.path.join(WORK, "checkpoints"), os.path.join(WORK, "data", "yuvraj")
EVAL, LOGS, REPORT = (os.path.join(WORK, d) for d in ("eval_episodes", "logs", "report"))
for d in [DATA, EVAL, LOGS, REPORT, os.path.join(CKPT, "bc")] + [os.path.join(CKPT, a) for a in AGENTS]:
    os.makedirs(d, exist_ok=True)
# pick up networks and episodes from an earlier run attached as Input
for p in glob.glob(INPUT + "/**/checkpoints/*/*.sb3", recursive=True):
    shutil.copy(p, os.path.join(CKPT, os.path.basename(os.path.dirname(p))))
for z in glob.glob(INPUT + "/**/data_yuvraj.zip", recursive=True):
    zipfile.ZipFile(z).extractall(DATA)
for p in glob.glob(INPUT + "/**/yuvraj_*/*.npz", recursive=True):
    d = os.path.join(DATA, os.path.basename(os.path.dirname(p)))
    if os.path.basename(d).startswith("yuvraj_skill"):            # test drives are not data
        continue
    os.makedirs(d, exist_ok=True); shutil.copy(p, d)
print("found networks:", len(glob.glob(CKPT + "/*/*.sb3")), "| episodes:", len(glob.glob(DATA + "/*/*.npz")))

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
    """Seconds left before the reserve for scoring and packaging starts."""
    return START + (MAX_HOURS - RESERVE_HOURS) * 3600 - time.time()

def module(name, *args):
    return [sys.executable, "-u", "-m", name, *map(str, args)]
''')
md("## 1. Learned behaviour: imitate the expert, then improve with RL (one network per T4)")
code('''
BC_NET = os.path.join(CKPT, "bc", "bc.sb3")
def imitate():
    if os.path.exists(BC_NET):
        return print("imitation network already there")
    sh(module("src.data.policies.rl.yuvraj.bc", "--out", os.path.join(CKPT, "bc"), "--episodes", BC["episodes"],
              "--rounds", BC["rounds"], "--epochs", BC["epochs"], "--max-steps", BC["max_steps"], "--workers", WORKERS),
       cwd=REPO, env=dict(os.environ, OMP_NUM_THREADS="1"), timeout=3 * 3600)

def log_tail(name, n=1):
    lines = open(os.path.join(LOGS, f"train_{name}.log")).read().strip().splitlines()
    return "\\n".join(lines[-n:]) if lines else "(starting)"

def start_agent(i, name):
    cmd = module("src.data.policies.rl.yuvraj.train", "--out", os.path.join(CKPT, name), "--steps", PPO_STEPS,
                 "--early", 10**12, "--mid", 10**12, "--hours", PPO_HOURS, "--envs", ENVS,
                 "--seed", AGENTS[name]["seed"], "--ent", AGENTS[name]["ent"])
    if os.path.exists(BC_NET):
        cmd += ["--init", BC_NET]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if NGPU:
        env["CUDA_VISIBLE_DEVICES"] = str(i % NGPU)
    log = open(os.path.join(LOGS, f"train_{name}.log"), "a")
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)

def train():
    todo = [a for a in AGENTS if not os.path.exists(os.path.join(CKPT, a, "strong.sb3"))]
    procs = {a: start_agent(i, a) for i, a in enumerate(AGENTS) if a in todo}
    retried, last = set(), 0
    hard_stop = time.time() + (PPO_HOURS + 0.5) * 3600
    while procs:
        time.sleep(5 if SMOKE else 30)
        for i, a in enumerate(AGENTS):
            if a not in procs:
                continue
            code_ = procs[a].poll()
            if code_ is None:
                if time.time() > hard_stop:
                    procs[a].kill()
                continue
            del procs[a]
            if code_ != 0 and a not in retried and time.time() < hard_stop:
                print(f"agent {a} crashed, restarting once:\\n{log_tail(a, 15)}", flush=True)
                retried.add(a); procs[a] = start_agent(i, a)
            elif code_ != 0:
                ERRORS.append(f"training agent {a} exited with {code_}:\\n{log_tail(a, 15)}")
            else:
                print(f"agent {a}: {log_tail(a)}", flush=True)
        if time.time() - last > 600:
            last = time.time()
            for a in procs:
                print(f"agent {a}: {log_tail(a)}", flush=True)
    for a in AGENTS:                      # if training was cut off, keep the newest network
        latest, strong = (os.path.join(CKPT, a, n + ".sb3") for n in ("latest", "strong"))
        if not os.path.exists(strong) and os.path.exists(latest):
            shutil.copy(latest, strong)

stage("imitate the expert", imitate)
stage("reinforcement learning", train)
''')
md("## 2. Skill gate: a network drives only if it is good enough")
code('''
NETS = []
def record(group, lead, explore, episodes, out, seed_base, weights=None):
    """Records with the team's recorder (src.data.record). Retries once."""
    folder = os.path.join(out, "yuvraj_" + group)
    have = lambda: len(glob.glob(folder + "/*.npz"))
    want = have() + episodes
    env = dict(os.environ, YV_GROUP=group, YV_LEAD=lead, YV_EXPLORE=str(explore), YV_CKPTS=json.dumps(NETS),
               OMP_NUM_THREADS="1")
    if weights:
        env["YV_WEIGHTS"] = json.dumps(weights)
    err = ""
    for attempt in (0, 1):
        if have() >= want:
            return True
        cmd = module("src.data.record", "--policy", "src.data.policies.rl.yuvraj.policy:make",
                     "--episodes", want - have(), "--seed", seed_base + have() + 500_000 * attempt,
                     "--max-steps", MAX_STEPS, "--out", out, "--track", "yuvraj")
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

def net_cars(group):
    scores = [float(np.load(p)["rewards"].sum()) for p in glob.glob(os.path.join(EVAL, "yuvraj_" + group, "*.npz"))]
    return float(np.mean(scores)) if scores else float("nan")

def skill_gate():
    global NETS
    paths = [BC_NET] + [os.path.join(CKPT, a, "strong.sb3") for a in AGENTS]
    paths = [p for p in paths if os.path.exists(p)]
    names = {p: "skill_" + os.path.basename(os.path.dirname(p)) for p in paths}
    record("skill_expert", "eval_expert", 0, EVAL_EPS, EVAL, 9_000_000)
    def one(p):
        global NETS
        folder = os.path.join(EVAL, "yuvraj_" + names[p])
        need = EVAL_EPS - len(glob.glob(folder + "/*.npz"))
        if need > 0:
            env = dict(os.environ, YV_GROUP=names[p], YV_LEAD="eval_rl", YV_EXPLORE="0", YV_CKPTS=json.dumps([p]),
                       OMP_NUM_THREADS="1")
            subprocess.run(module("src.data.record", "--policy", "src.data.policies.rl.yuvraj.policy:make", "--episodes",
                                  need, "--seed", 9_000_000, "--max-steps", MAX_STEPS, "--out", EVAL, "--track", "yuvraj"),
                           cwd=REPO, env=env, check=True, capture_output=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, paths))
    expert = net_cars("skill_expert")
    note(f"skill check: scripted expert passes {expert:.0f} net cars per episode")
    keep = []
    for p in paths:
        cars = net_cars(names[p])
        ok = SMOKE or cars >= SKILL_GATE * expert
        note(f"  network {names[p][6:]}: {cars:.0f} net cars -> {'used' if ok else 'not used'}")
        if ok:
            keep.append(p)
    NETS = keep
    if not NETS:
        note("WARNING: no network passed the skill check; the expert drives in their place (data is less varied)")

stage("skill gate", skill_gate)
''')
md("## 3. Record, check after every round, adjust, TinyNet test every 4.5 h")
code('''
CTRL = {"explore": 1.0, "long": 1.0, "fill": None, "latest": None}
TINY = {"next_hours": TINYNET_EVERY, "next_time": time.time() + TINYNET_EVERY * 3600}

def check(level, out, device="cpu", steps=None):
    args = [DATA, out, "--level", level, "--device", device] + (["--steps", steps] if steps else [])
    sh(module("src.data.policies.rl.yuvraj.checks", *args), cwd=REPO, timeout=3 * 3600)

def run_round(round_):
    jobs = []
    for i, (group, (lead, explore, share)) in enumerate(GROUPS.items()):
        boost = CTRL["long"] if group.startswith("long") else 1.0
        n = max(1, round(ROUND_EPS * share * boost))
        jobs.append((group, lead, explore * CTRL["explore"], n, DATA, (i + 1) * 1_000_000, None))
    if CTRL["fill"]:
        jobs.append(("fill", "expert", 1.0, max(2, ROUND_EPS // 4), DATA, 8_000_000, CTRL["fill"]))
    print(f"round {round_}: {sum(j[3] for j in jobs)} episodes, exploration x{CTRL['explore']:.2f}", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        return all(list(ex.map(lambda j: record(*j), jobs)))

def adjust():
    """Cheap checks, then steer the next round."""
    check("cheap", REPORT)
    r = json.load(open(os.path.join(REPORT, "latest.json")))
    CTRL["latest"] = r
    goal = np.array([3.0 if i in (4, 5, 6) else 5.0 for i in range(9)]) + 0.3
    short = np.maximum(goal - np.array(r["action_pct"]), 0)
    CTRL["fill"] = [round(float(x), 3) for x in short] if short.any() else None
    c = r["checks"]
    if not (c["diversity: routes differ"] and c["diversity: lanes used"] and c["diversity: not too safe"]):
        CTRL["explore"] = min(CTRL["explore"] * 1.25, 1.8)
        note(f"at {r['hours']:.1f} h: driving too similar or too safe -> exploration x{CTRL['explore']:.2f}")
    elif not c["diversity: not mostly stopped"]:
        CTRL["explore"] = max(CTRL["explore"] * 0.8, 0.5)
        note(f"at {r['hours']:.1f} h: car stopped too often -> exploration x{CTRL['explore']:.2f}")
    if r["past_day_1"] < 0.2:
        CTRL["long"] = min(CTRL["long"] * 1.3, 2.0)

def tinynet():
    """When due, recording pauses for the TinyNet test, so weak data is noticed before more of it is made."""
    hours = CTRL["latest"]["hours"]
    due = hours >= TINY["next_hours"] or time.time() >= TINY["next_time"]
    if not due or hours >= TARGET_HOURS or time_left() <= 0:
        return
    TINY.update(next_hours=hours + TINYNET_EVERY, next_time=time.time() + TINYNET_EVERY * 3600)
    out = os.path.join(REPORT, "tinynet")
    check("intermediate", out, "cuda" if NGPU else "cpu", TINYNET_STEPS)
    t = json.load(open(os.path.join(out, "tinynet.json")))
    note(f"TinyNet at {t['hours']:.1f} h: drop {t['drop_db']:.2f} dB (target 0.50)")
    if t["drop_db"] < 0.5:
        CTRL["explore"] = min(CTRL["explore"] * 1.25, 1.8)
        note(f"  below target -> more exploration (x{CTRL['explore']:.2f}) so actions show more in the frames")

def collect():
    if glob.glob(DATA + "/*/*.npz"):
        adjust()
    round_, extra, failed = 0, 0, 0
    while time_left() > 0:
        hours = CTRL["latest"]["hours"] if CTRL["latest"] else 0
        if hours >= TARGET_HOURS:
            if not CTRL["fill"] or extra >= 4:
                break
            extra += 1
        round_ += 1
        failed = 0 if run_round(round_) else failed + 1
        if failed >= 3:
            raise RuntimeError("recording failed three rounds in a row")
        adjust()
        try:
            tinynet()
        except Exception:                      # a failed test must not stop the recording
            ERRORS.append("intermediate TinyNet test failed:\\n" + traceback.format_exc())
    if time_left() <= 0:
        note(f"time budget reached at {CTRL['latest']['hours']:.1f} h; run again with this output as Input to add more")

stage("record and check", collect)
''')
md("## 4. Full evaluation: integrity, then the complete `score.py` pipeline with 3 seeds")
code('''
def final():
    for tmp in glob.glob(DATA + "/*/*.tmp.npz"):
        os.remove(tmp)
    check("final", REPORT, "cuda" if NGPU else "cpu", TINYNET_STEPS)

stage("final evaluation", final)
''')
md("## 5. Package and finish")
code('''
def package():
    out = os.path.join(WORK, "data_yuvraj.zip")
    files = sorted(p for p in glob.glob(DATA + "/*/*.npz") if not p.endswith(".tmp.npz"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:      # npz is already compressed
        for p in files:
            z.write(p, os.path.relpath(p, DATA))
    assert files and len(zipfile.ZipFile(out).namelist()) == len(files), "zip is incomplete"
    shutil.copytree(PKG, os.path.join(WORK, "code_yuvraj"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"{out}: {len(files)} episodes, {os.path.getsize(out) / 1e6:.0f} MB")
    if not SMOKE:                                                  # keep the output small: the zip holds everything
        for d in (os.path.join(WORK, "data"), REPO, EVAL):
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
    (root / "enduro_m1_hybrid.ipynb").write_text(build())
