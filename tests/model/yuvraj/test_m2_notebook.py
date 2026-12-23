"""The committed notebook must be the one the sources build, and every cell must compile."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3] / "src/model/yuvraj/kaggle"


def test_committed_notebook_is_current():
    sys.path.insert(0, str(ROOT))
    try:
        import build_notebook
        assert (ROOT / "enduro_m2_baseline.ipynb").read_text() == build_notebook.build()
    finally:
        sys.path.remove(str(ROOT))
        sys.modules.pop("build_notebook", None)


def test_cells_compile_and_default_is_smoke():
    nb = json.loads((ROOT / "enduro_m2_baseline.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code):
        compile(c, f"cell{i}", "exec")
    assert "SMOKE = True" in code[0]


def test_notebook_makes_the_repo_importable_from_any_folder():
    """On Kaggle the notebook runs in /kaggle/working, not in the repo: `from src...` only works if REPO is on sys.path."""
    nb = json.loads((ROOT / "enduro_m2_baseline.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    first_import = next(i for i, c in enumerate(code) if "from src." in c)
    inserted = next(i for i, c in enumerate(code) if "sys.path.insert(0, REPO)" in c)
    assert inserted < first_import
