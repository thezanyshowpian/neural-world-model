# /// script
# requires-python = ">=3.10"
# dependencies = ["kaggle==2.2.5", "six"]
# ///
"""Start the Enduro M2 sweep notebook (six world-model variants against a baseline) on Kaggle from this computer,
wait, and download the output.

  uv run run_sweep_on_kaggle.py --test       short test run (SMOKE = True, a few minutes)
  uv run run_sweep_on_kaggle.py              real run (about 10-11 hours; Kaggle stops it by itself at 12 h)
  uv run run_sweep_on_kaggle.py --models     real run, then also save the trained models as a private Kaggle dataset
  uv run run_sweep_on_kaggle.py --wait       only wait for and download the run started earlier

Log in once first:  uvx --with six kaggle auth login
The Kaggle run stops by itself. If this script is closed, the run carries on; start it again with --wait."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "enduro_m2_sweep.ipynb"
OUT = Path.home() / "Downloads" / "enduro_m2_sweep"
SLUG = "enduro-m2-sweep"
MODELS = "enduro-m2-sweep-models"
VARIANTS = ("base_s0", "ctx8", "noise_mid", "ctx16", "noise_lo", "noise_hi", "base_s1")
INPUTS = ["mdadnankhalid/enduro-m1-v1"]      # the team dataset m1-v1 (owner/name)
DONE = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")


def login():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        user = api.get_config_value("username")
        assert user
    except (Exception, SystemExit) as e:
        sys.exit(f"Not logged in to Kaggle ({e}).\nRun:  uvx --with six kaggle auth login")
    return api, user


def push(api, user, test):
    nb = json.loads(NOTEBOOK.read_text())
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
    source, n = re.subn(r"^SMOKE = (True|False)", f"SMOKE = {test}", "".join(cell["source"]), flags=re.M)
    assert n == 1, "SMOKE line not found in the notebook"
    cell["source"] = source
    slug = SLUG + ("-test" if test else "")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "nb.ipynb").write_text(json.dumps(nb))
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}", "title": slug, "code_file": "nb.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": list(INPUTS), "kernel_sources": [], "competition_sources": [],
            "model_sources": []}))
        r = api.kernels_push(tmp, 3600 if test else 42000, "NvidiaTeslaT4")     # NvidiaTeslaT4 = GPU T4 x2
    if r is None or r.error:
        sys.exit(f"Kaggle refused the run: {getattr(r, 'error', 'no answer')}")
    run = {"ref": f"{user}/{slug}/{r.version_number}", "test": test, "url": r.url}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "last_run.json").write_text(json.dumps(run))
    print(f"started on Kaggle: {r.url}")
    return run


def wait(api, ref, every):
    last = None
    while True:
        try:
            r = api.kernels_status(ref)
            state = r.status.name
            if state != last:
                print(f"{time.strftime('%H:%M')}  {state.lower()}", flush=True)
                last = state
            if state in DONE:
                return state, r.failure_message
        except Exception as e:                       # network drop or sleeping computer: keep trying
            print(f"{time.strftime('%H:%M')}  could not reach Kaggle, will retry ({e})", flush=True)
        time.sleep(every)


def download(api, ref, folder):
    for attempt in range(1, 6):
        try:
            api.kernels_output(ref, str(folder), r"^(?!repo/)", False, False, page_size=200)
            return
        except Exception as e:
            print(f"download attempt {attempt} failed: {e}", flush=True)
            time.sleep(60)
    sys.exit("Download failed. The output is still on Kaggle: run again with --wait.")


def verify(folder):
    status = folder / "RUN_STATUS.txt"
    print("\n" + (status.read_text() if status.exists() else "no RUN_STATUS.txt: the run did not finish, read the .log files"))
    ok = all((folder / "runs" / r / "ema.pt").exists() for r in VARIANTS)
    ok &= (folder / "report" / "compare.md").exists()
    print("all models and the comparison table are present" if ok else "SOMETHING IS MISSING (models or comparison table)")
    return ok


def save_models(api, user, folder):
    """The EMA weights only (about 35 MB each for size m), for the next steps (rollout demos, M3)."""
    with tempfile.TemporaryDirectory() as tmp:
        for run in VARIANTS:
            shutil.copy(folder / "runs" / run / "ema.pt", Path(tmp) / f"{run}_ema.pt")
            cfg = folder / "runs" / run / "config.json"          # size, context, noise, steps, data version: what each result is labelled with
            if cfg.exists():
                shutil.copy(cfg, Path(tmp) / f"{run}_config.json")
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"id": f"{user}/{MODELS}", "title": MODELS, "licenses": [{"name": "unknown"}]}))
        r = api.dataset_create_new(tmp, public=False, convert_to_csv=False)
        if "already in use" in str(getattr(r, "error", "")):
            r = api.dataset_create_version(tmp, "new run", convert_to_csv=False)
    print(f"models NOT saved: {r.error}" if getattr(r, "error", "") else f"saved as private dataset: https://www.kaggle.com/datasets/{user}/{MODELS}")


def notify(text):
    if sys.platform == "darwin":
        subprocess.run(["osascript", "-e", f'display notification "{text}" with title "Enduro M2 sweep" sound name "Glass"'], check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="short test run")
    ap.add_argument("--wait", action="store_true", help="do not start a new run")
    ap.add_argument("--models", action="store_true", help="save the trained models as a private Kaggle dataset")
    ap.add_argument("--every", type=int, default=300, help="seconds between status checks")
    a = ap.parse_args()
    api, user = login()
    run = json.loads((OUT / "last_run.json").read_text()) if a.wait else push(api, user, a.test)
    if sys.platform == "darwin":                      # keep the Mac awake while this script runs
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    state, message = wait(api, run["ref"], a.every)
    folder = OUT / (("test" if run["test"] else "run") + "_v" + run["ref"].rsplit("/", 1)[1])
    download(api, run["ref"], folder)
    good = verify(folder) and state == "COMPLETE"
    if state != "COMPLETE":
        print(f"Kaggle run ended as {state}: {message}")
    if good and a.models and not run["test"]:
        save_models(api, user, folder)
    print(f"\noutput saved to {folder}")
    notify("Finished and downloaded" if good else f"Run ended with a problem ({state.lower()})")
