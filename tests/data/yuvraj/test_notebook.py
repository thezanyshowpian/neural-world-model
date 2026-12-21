"""The Kaggle notebook is generated from the source files; keep the committed copy in sync."""
import importlib.util
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parents[3] / "src/data/policies/rl/yuvraj"


def builder():
    spec = importlib.util.spec_from_file_location("build_notebook", HERE / "kaggle/build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_notebook_is_up_to_date():
    assert builder().build() == (HERE / "kaggle/enduro_m1_hybrid.ipynb").read_text(), \
        "run `python src/data/policies/rl/yuvraj/kaggle/build_notebook.py` and commit the notebook"


def test_notebook_cells_compile_and_default_to_smoke():
    nb = json.loads((HERE / "kaggle/enduro_m1_hybrid.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code):
        compile(c, f"cell{i}", "exec")
    assert code[0].count("SMOKE = True") >= 1
