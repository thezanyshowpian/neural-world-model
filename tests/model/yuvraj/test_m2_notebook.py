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


def _sweep_code():
    nb = json.loads((ROOT / "enduro_m2_sweep.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_committed_sweep_notebook_is_current_and_compiles():
    sys.path.insert(0, str(ROOT))
    try:
        import build_sweep_notebook
        assert (ROOT / "enduro_m2_sweep.ipynb").read_text() == build_sweep_notebook.build()
    finally:
        sys.path.remove(str(ROOT))
        sys.modules.pop("build_sweep_notebook", None)
    code = _sweep_code()
    for i, c in enumerate(code):
        compile(c, f"sweep{i}", "exec")
    assert "SMOKE = True" in code[0]


def test_sweep_notebook_makes_the_repo_importable_and_names_the_same_variants_as_the_runner():
    code = _sweep_code()
    assert next(i for i, c in enumerate(code) if "sys.path.insert(0, REPO)" in c) < next(i for i, c in enumerate(code) if "from src." in c)
    import re
    names = re.findall(r'^    "(\w+)":\s+\[', code[0], flags=re.M)
    runner = (ROOT / "run_sweep_on_kaggle.py").read_text()
    assert names and all(f'"{n}"' in runner for n in names) and len(names) == len(set(names))


def _m3_code():
    nb = json.loads((ROOT / "enduro_m3_score.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_committed_m3_notebook_is_current_compiles_and_defaults_to_smoke():
    sys.path.insert(0, str(ROOT))
    try:
        import build_m3_notebook
        assert (ROOT / "enduro_m3_score.ipynb").read_text() == build_m3_notebook.build()
    finally:
        sys.path.remove(str(ROOT))
        sys.modules.pop("build_m3_notebook", None)
    code = _m3_code()
    for i, c in enumerate(code):
        compile(c, f"m3cell{i}", "exec")
    assert "SMOKE = True" in code[0]


def test_m3_notebook_scores_the_sweep_models_and_uses_the_three_inputs():
    import re
    code = "\n".join(_m3_code())
    models = re.search(r'MODELS = \[(.*?)\]\s+# priority', code).group(1)
    names = re.findall(r'"(\w+)"', models)
    runner = (ROOT / "run_m3_on_kaggle.py").read_text()
    assert len(names) == 7 and all(f'"{n}"' in runner for n in names)
    for ds in ("mdadnankhalid/enduro-m1-v1", "mdadnankhalid/enduro-m3-scoring-kit", "bhattyuvraj22/enduro-m2-sweep-models"):
        assert ds in runner
    assert "NWM_DATA_ROOT" in code and "NWM_RUNS_ROOT" in code and 'src.eval.score", "check"' in code
