"""Builds enduro_m3_rollout.ipynb: the team's M3 harness and control score on the two own-rollout experiment models (noise_roll, noise_mid_s1).
It is the M3 notebook (build_m3_notebook.py) with another model list and model dataset. Run: python build_m3_rollout_notebook.py"""
import copy, json, pathlib
import build_m3_notebook as m3

root = pathlib.Path(__file__).parent


def rep(text, old, new):
    assert text.count(old) == 1, f"patch target not found exactly once: {old[:60]!r}"
    return text.replace(old, new)


def cell_with(cells, marker):
    hits = [c for c in cells if marker in "".join(c["source"])]
    assert len(hits) == 1, f"{marker!r}: {len(hits)} cells"
    return hits[0]


def edit(cell, *pairs):
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    for old, new in pairs:
        src = rep(src, old, new)
    cell["source"] = src


cells = copy.deepcopy(m3.cells)
edit(cells[0],
     ("# Enduro M3 scoring of the M2 sweep models (2 x T4)", "# Enduro M3 scoring of the own-rollout experiment models (2 x T4)"),
     ("`bhattyuvraj22/enduro-m2-sweep-models`**.", "`bhattyuvraj22/enduro-m2-rollout-models`** (models `noise_roll` and `noise_mid_s1`)."))
edit(cell_with(cells, 'COMMIT = "f17b131"'),
     ('MODELS = ["base_s0", "noise_mid", "base_s1", "noise_lo", "noise_hi", "ctx16", "ctx8"]', 'MODELS = ["noise_roll", "noise_mid_s1"]'),
     ("CONTROL_EST_H = 3.0 ", "CONTROL_EST_H = 4.5 "),
     ('["base_s0", "noise_mid"], 15, 0.5, 0.2', '["noise_roll", "noise_mid_s1"], 15, 0.5, 0.2'))
edit(cell_with(cells, 'ckpts = glob.glob'),
     ('"/**/base_s0_ema.pt"', '"/**/noise_roll_ema.pt"'),
     ("enduro-m2-sweep-models", "enduro-m2-rollout-models"))
edit(cell_with(cells, "def compare():"),
     ('''    text = "\\n".join(rows)
    open(os.path.join(REPORT, "m3_compare.md"), "w")''', '''    for m in MODELS:                                           # keep the small result files of every model (the score folders are not part of the download otherwise)
        src, dst = os.path.join(RUNS_ROOT, "m3", "score", m), os.path.join(REPORT, "score", m)
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            for fn in os.listdir(src):
                p = os.path.join(src, fn)
                if os.path.isfile(p) and os.path.getsize(p) < 5_000_000:
                    shutil.copy(p, dst)
    text = "\\n".join(rows)
    open(os.path.join(REPORT, "m3_compare.md"), "w")'''))

NOTEBOOK = {"cells": cells, "metadata": m3.NOTEBOOK["metadata"], "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m3_rollout.ipynb").write_text(build())
