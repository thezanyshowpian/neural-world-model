# /// script
# requires-python = ">=3.10"
# dependencies = ["kaggle==2.2.5", "six"]
# ///
"""Start the Enduro EXPLORER notebook on Kaggle from this computer, wait, and download the output.

  uv run run_on_kaggle.py --nets       once: save the trained networks as a private Kaggle dataset (the notebook needs them)
  uv run run_on_kaggle.py --test       short test run (SMOKE = True)
  uv run run_on_kaggle.py --dataset    real run, then also save it as a private Kaggle dataset
  uv run run_on_kaggle.py --wait       only wait for and download the run started earlier

Log in once first:  uvx --with six kaggle auth login
The Kaggle run stops by itself. If this script is closed, the run carries on; start it again with --wait."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "enduro_m1_explorer.ipynb"
OUT = Path.home() / "Downloads" / "enduro_m1_explorer"
SLUG = "enduro-m1-explorer"
DATASET = "enduro-m1-explorer-yuvraj"
NETS = "enduro-m1-yuvraj-nets"
NET_FILES = {"bc.sb3": "checkpoints/bc/bc.sb3", "a_strong.sb3": "checkpoints/a/strong.sb3", "b_strong.sb3": "checkpoints/b/strong.sb3"}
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
            "dataset_sources": [f"{user}/{NETS}"], "kernel_sources": [], "competition_sources": [], "model_sources": []}))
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
    print("\n" + (status.read_text() if status.exists() else "no RUN_STATUS.txt: the run did not finish, read the .log file"))
    data = folder / "data_explorer_yuvraj.zip"
    if not data.exists():
        return False
    with zipfile.ZipFile(data) as z:
        bad, n = z.testzip(), len(z.namelist())
    print(f"data_explorer_yuvraj.zip: {n} episodes, {data.stat().st_size / 1e6:.0f} MB, " + ("DAMAGED" if bad else "file is intact"))
    return not bad


def save_dataset(api, user, folder):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(folder / "data_explorer_yuvraj.zip", tmp)
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"id": f"{user}/{DATASET}", "title": DATASET, "licenses": [{"name": "unknown"}]}))
        r = api.dataset_create_new(tmp, public=False, convert_to_csv=False)
        if "already in use" in str(getattr(r, "error", "")):
            r = api.dataset_create_version(tmp, "new run", convert_to_csv=False)
    if getattr(r, "error", ""):
        print(f"dataset NOT saved: {r.error}")
    else:
        print(f"saved as private dataset: https://www.kaggle.com/datasets/{user}/{DATASET}")


def save_nets(api, user, run_folder):
    """Copies the three trained networks of the earlier run into a private dataset the notebook uses as Input."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, rel in NET_FILES.items():
            shutil.copy(run_folder / rel, Path(tmp) / name)
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"id": f"{user}/{NETS}", "title": NETS, "licenses": [{"name": "unknown"}]}))
        r = api.dataset_create_new(tmp, public=False, convert_to_csv=False)
        if "already in use" in str(getattr(r, "error", "")):
            r = api.dataset_create_version(tmp, "networks", convert_to_csv=False)
    print(f"networks NOT saved: {r.error}" if getattr(r, "error", "") else f"networks saved as private dataset {user}/{NETS}")


def notify(text):
    if sys.platform == "darwin":
        subprocess.run(["osascript", "-e", f'display notification "{text}" with title "Enduro dataset" sound name "Glass"'],
                       check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="short test run")
    ap.add_argument("--wait", action="store_true", help="do not start a new run")
    ap.add_argument("--nets", action="store_true", help="save the trained networks (from --nets-folder) as a private dataset, then stop")
    ap.add_argument("--nets-folder", default=str(Path.home() / "Downloads" / "enduro_m1" / "run_v1"), help="output folder of the hybrid run")
    ap.add_argument("--dataset", action="store_true", help="save the result as a private Kaggle dataset")
    ap.add_argument("--every", type=int, default=300, help="seconds between status checks")
    a = ap.parse_args()
    api, user = login()
    if a.nets:
        save_nets(api, user, Path(a.nets_folder))
        sys.exit(0)
    if a.wait:
        run = json.loads((OUT / "last_run.json").read_text())
    else:
        run = push(api, user, a.test)
    if sys.platform == "darwin":                      # keep the Mac awake while this script runs
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    state, message = wait(api, run["ref"], a.every)
    folder = OUT / (("test" if run["test"] else "run") + "_v" + run["ref"].rsplit("/", 1)[1])
    download(api, run["ref"], folder)
    good = verify(folder) and state == "COMPLETE"
    if state != "COMPLETE":
        print(f"Kaggle run ended as {state}: {message}")
    if good and a.dataset and not run["test"]:
        save_dataset(api, user, folder)
    print(f"\noutput saved to {folder}")
    notify("Finished and downloaded" if good else f"Run ended with a problem ({state.lower()})")
