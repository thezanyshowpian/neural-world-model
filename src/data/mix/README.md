# src/data/mix: M1 frozen split + blend comparison

Version tag `m1-v1`. Design: `internal notes` (user decisions are final).

## Build the manifest
```
python -m src.data.mix.split --data-root data --out data/splits/m1_final.json [--seed 0] \
    [--track NAME=FOLDER ...] [--explorer-candidates explorer_yuvraj=FILE.json]
```
Prints a table (episodes, hours per track per split). The `.npz` files are not copied. Re-running gives the same
manifest (only `created` changes; `--created YYYY-MM-DD` pins it). Hours = n_steps * frameskip / 60 / 3600.

Rules: dedupe by content hash (first track in order v4, hybrid, explorers, extras, v3 wins; dropped ones listed);
main test = 40 whole episodes = 2 explorer slots (one per half) + 38 expert episodes split by track hours (largest
remainder); v4 test/val are drawn ONLY from its frozen 30 (`adnan/scripted_v4/split_98_22_30.json`, key `test`), the
rest of that 30 is val, the old frozen train/val go to train; hybrid test/val stratified over its sub-folders (hours
proportional, >= 1 each), 10 hybrid val; explorer_val = one explorer episode per half, distinct from the test one;
v3 = `unused`; every Enduro stage must appear in the test split (deterministic swaps); hard checks for frozen-in-train,
episode in two splits, duplicate hashes.

Explorer episodes: taken from `explorer_test_candidates.json` (`--explorer-candidates NAME=FILE`; default
`internal notes`) when it exists, else >= 1 episode per sub-folder (7% in total), hash-ranked: first = test, next from a different sub-folder = explorer_val.

## Adnan's explorer half (pending)
Until his folder exists the manifest has `"pending": ["explorer_adnan"]` and `pending_slots` (1 test, 1 explorer_val).
When it lands, re-run with `--track explorer_adnan=adnan/explorer_x` (folder relative to data-root or cwd; v2 episodes).
Its two slots are filled by the same rule, the test set becomes 40 episodes, and blends that name `explorer_adnan`
start to contain it. Test episodes of the other tracks do not change, except through the largest-remainder hours
split if the hours change (they do not, the expert tracks are unchanged).

## Compare blends
```
python -m src.data.mix.compare --manifest data/splits/m1_final.json --data-root data \
    --blend D=v4+hybrid --blend B=v4+hybrid+explorer_yuvraj --k 24 --seeds 3 --steps 3000 --out DIR
```
Draws K train episodes per blend (per-track counts proportional to train hours, largest remainder, stratified by
sub-folder), trains the fixed `sensitivity.TinyNet` recipe per seed, evaluates on the SAME frozen windows for every blend:
main test, expert-only subset, explorer_val. Writes `compare.json` and `compare.md`, prints the gate
(`--gate-b B --gate-d D`: B > D and B >= 0.5 dB absolute; the gain is printed next to its seed spread). Blends naming a pending/empty track warn and skip it.
`--device` defaults to auto (mps if available, else cpu). Episode datasets use cache=True and the test datasets are built once and shared by all blends and seeds.
`--steps` below 3000 is for smoke tests only.

Tests: `pytest tests/data/mix -q`.

## Blend "D", explorer pick rule, val size, Python API
Default expert baseline blend **D = v4 + hybrid**: all train entries of both tracks (K drawn proportional to train hours);
B adds `explorer_yuvraj` (and later `explorer_adnan`).

Explorer pick rule: candidates (file key `test_candidates`) are hash-ranked with the seed; the first -> main test, the next
one from a DIFFERENT sub-folder -> explorer_val. Val = 19 v4 episodes (the frozen 30 minus the 11 in test) + 10 hybrid.

One code path trains and evaluates (`_compare_sets`); the CLI is a wrapper around it. Direct use with episode lists:
```python
from src.data.mix.compare import compare_lists
r = compare_lists({"D": d_paths, "B": b_paths}, test_paths, seeds=3, steps=3000, device=None, n_eval=1024)
r["B"]["drop_db_mean"] - r["D"]["drop_db_mean"]   # also drop_db_per_seed, drop_db_std, psnr_true, psnr_shuffled (+ *_std)
```
The test dataset is built once, so every name is scored on identical windows.
