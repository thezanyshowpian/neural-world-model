"""Package-relative paths of src/eval (never relative to the CWD): the two packaged start lists and the data / runs roots."""
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))
STARTS_M3 = os.path.join(PKG_DIR, "starts", "m3_starts.json")
STARTS_YUVRAJ_M2 = os.path.join(PKG_DIR, "starts", "m3_starts_yuvraj_m2.json")


def data_root() -> str:
    return os.environ.get("NWM_DATA_ROOT", os.path.join(REPO_DIR, "data"))


def runs_root() -> str:
    return os.environ.get("NWM_RUNS_ROOT", os.path.join(REPO_DIR, "runs"))
