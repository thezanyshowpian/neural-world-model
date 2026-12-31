"""Builds enduro_m2_rollout.ipynb: the own-rollout experiment. It is the M2 sweep notebook (build_sweep_notebook.py) with two variants instead of
seven: `noise_mid_s1` (context noise 0.3, a second seed of the best sweep model, the control) and `noise_roll` (the same plus own-rollout training).
Run: python build_rollout_notebook.py"""
import copy, json, pathlib
import build_sweep_notebook as sweep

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


cells = copy.deepcopy(sweep.cells)

cells[0]["source"] = """# Enduro M2 own-rollout experiment: does training on the model's own generated frames make it last longer? (2 x T4)
Settings before running: **Accelerator: GPU T4 x2**, **Internet: on**, **Input: the team dataset `mdadnankhalid/enduro-m1-v1`**.

1. **Test:** leave `SMOKE = True` and run all cells (a few minutes). It must end with `SMOKE TEST OK`.
2. **Real run:** set `SMOKE = False`, then **Save Version > Save & Run All (Commit)**. It trains two models, evaluates them and stops by itself.
3. Open the version's **Output**: `RUN_STATUS.txt`, then `report/compare.md`. The team's M3 check on these models is a separate notebook (`enduro_m3_rollout.ipynb`).

**Why:** the sweep models only ever see real past frames in training, but at test time they see their own slightly wrong frames, so errors build up and the game
state breaks after about one second (M3). Own-rollout training replaces the newest 1-3 frames of the context of half of every batch by frames the model itself generated
(EMA copy, 3 Euler steps, with the real keys) and still asks for the real next frame, so the model learns to pull its own drift back to the real game.
**Variants** (same data, size `m`, steps, batch and test episodes; the team split `m1_final.json`):
`noise_mid_s1` = context noise 0.3, seed 1 (the control: the best sweep model again, to see how much a second run moves by chance);
`noise_roll` = context noise 0.3 plus own-rollout training (half of each batch, depth 1-3, from step 3000).
Both then get the same tests against the real game as the sweep (PSNR with real vs shuffled keys, 60-second rollouts, key probe)."""

settings = cell_with(cells, 'COMMIT = "c44592b"')
edit(settings,
     ('SIZE, BATCH, STEPS_MAX, STEPS_MIN = "m", 64, 20_000, 6_000', 'SIZE, BATCH, STEPS_MAX, STEPS_MIN = "m", 64, 30_000, 6_000'),
     ("TRAIN_HOURS = 8.0 ", "TRAIN_HOURS = 6.5 "),
     ('''VARIANTS = {                                    # name -> extra arguments of train.py, in the order they are started
    "base_s0":   ["--seed", "0"],
    "ctx8":      ["--ctx", "8"],
    "noise_mid": ["--ctx-noise", "0.3"],
    "ctx16":     ["--ctx", "16"],
    "noise_lo":  ["--ctx-noise", "0.15"],
    "noise_hi":  ["--ctx-noise", "0.6"],
    "base_s1":   ["--seed", "1"],
}''', '''ROLL_START = 3000                               # step at which own-rollout training starts (the EMA copy that generates the frames needs to be usable)
VARIANTS = {                                    # name -> extra arguments of train.py; both run at the same time, one per GPU
    "noise_mid_s1": ["--ctx-noise", "0.3", "--seed", "1"],
    "noise_roll":   ["--ctx-noise", "0.3", "--seed", "1", "--rollout-frac", "0.5", "--rollout-max", "3", "--rollout-start", str(ROLL_START)],
}'''),
     ('"xs", 16, 40, 20, 0.05, 30\n', '"xs", 16, 40, 20, 0.05, 30\n    ROLL_START = 5\n    VARIANTS["noise_roll"][-1] = str(ROLL_START)\n'))

speed = cell_with(cells, "def speed_test():")
edit(speed,
     ('''def speed_test():''', '''def speed_extra(extra):
    """the speed test must exercise the slow part (own-rollout training) from its first step"""
    e = list(extra)
    if "--rollout-start" in e:
        e[e.index("--rollout-start") + 1] = "0"
    return e

def speed_test():'''),
     ('''    """200 steps of two baseline models at the same time -> steps per second each, to see how many steps fit in the budget."""''',
      '''    """200 steps of both variants at the same time -> steps per second each; the slower (own-rollout) one sets the number of steps."""'''),
     ('''jobs = [(n, lambda slot, n=n: popen(train_cmd(n, 200, 1), slot, f"speed_{n}.log")) for n in names]''',
      '''jobs = [(n, lambda slot, n=n, ex=ex: popen(train_cmd(n, 200, 1, speed_extra(ex)), slot, f"speed_{n}.log"))
            for n, ex in zip(names, VARIANTS.values())]'''))

train_cell = cell_with(cells, 'stage("train the variants", train_all)')
checks = '''
if SMOKE:                                                         # the own-rollout pieces, on the smoke caches (CPU, tiny model)
    from src.model.yuvraj import diffusion as dfn
    w = Windows(TRAIN_CACHE)
    fr, ac, tg = w.batch_deep(np.random.default_rng(0), 8, 3, "cpu")
    assert tuple(fr.shape) == (8, 7, 3, 64, 64) and tuple(ac.shape) == (8, 4) and tuple(tg.shape) == (8, 3, 64, 64)
    edm = dfn.EDM("xs", 4, 0.3).eval()
    ctx = dfn.rollout_context(edm, fr, ac, steps=1)
    assert tuple(ctx.shape) == (8, 12, 64, 64) and not ctx.requires_grad and bool(torch.isfinite(ctx).all())
    assert bool(torch.equal(ctx[:, :3], fr[:, 3].reshape(8, 3, 64, 64)))                # depth 3 of 4: only the oldest context frame is still real, three are generated
    cfg = json.load(open(os.path.join(OUT, "noise_roll", "config.json")))
    assert cfg["rollout_frac"] == 0.5 and cfg["rollout_start"] == ROLL_START and cfg["train_steps"] >= ROLL_START, cfg
    ctrl = json.load(open(os.path.join(OUT, "noise_mid_s1", "config.json")))
    assert ctrl["rollout_frac"] == 0.0 and ctrl["ctx_noise"] == 0.3, ctrl
    print("own-rollout checks OK")
'''
cells.insert(cells.index(train_cell) + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": checks.strip("\n")})

NOTEBOOK = {"cells": cells, "metadata": sweep.NOTEBOOK["metadata"], "nbformat": 4, "nbformat_minor": 4}


def build() -> str:
    return json.dumps(NOTEBOOK, indent=1)


if __name__ == "__main__":
    (root / "enduro_m2_rollout.ipynb").write_text(build())
