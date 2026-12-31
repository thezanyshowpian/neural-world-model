"""M3 stage-1 reader: split-conformal sets/intervals per stage and per-stage Mahalanobis unfamiliarity.

Consumes only the dict from `ReaderEnsemble.raw_predict` (speed (R,N), x (R,N), stage_logits (R,N,5),
grid_logits (R,N,12), feat (R,N,F)) plus label dicts with keys speed, player_x, stage, grid (or car_grid) (n,12).
Decided design: internal notes USER DECISIONS 5, 6. Nothing here ever sees test data.

Conventions
- Interval for speed / x: ensemble mean +- q[stage]; q from |y - mean| on calib per TRUE stage; applied with the PREDICTED stage.
- Stage set: classes c with 1 - p(c) <= q_stage[true stage] ("per stage" choice; a global q is stored too and reported).
- Grid cell: p = mean sigmoid. Nonconformity of the true label = 1-p (occupied) or p (empty). Set = {labels with score <= q}.
  q per (stage, cell); fallback to the stage-pooled q (all cells of that stage) where the (stage, cell) has < MIN_CLASS
  positives or negatives (listed in `Calib.meta["grid_fallback"]`). `grid_state`: 0 empty, 1 occupied, 2 "can't tell"
  (both labels in the set, or - rare, q < .5 and p ~ .5 - neither).
- Unfamiliarity: per stage and per reader, Mahalanobis d^2 / F with a shared (ridge) covariance fitted on TRAIN features;
  averaged over readers. Cutoff = 99th percentile of calib scores of frames of that predicted stage (pooled cutoff also stored).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

N_STAGES = 5
N_CELLS = 12
MIN_CLASS = 30          # min positives AND negatives for a (stage, cell) threshold
MIN_STAGE_N = 20        # min calib frames for a per-stage q (else pooled q)
MIN_UNFAM_N = 50        # min calib frames for a per-stage unfamiliarity cutoff
RIDGE = 1e-2            # covariance ridge, relative to mean variance


def runs_root() -> str:
    return os.environ.get("NWM_RUNS_ROOT", "runs")


def live_manifest() -> str:
    """The split manifest the M3 stages read: runs/m3/reader/m1_final.live.json if present
    (a local copy written during M3 development), else the shipped team split
    <NWM_DATA_ROOT>/splits/m1_final.json. Both hold the same episodes and split labels."""
    live = os.path.join(runs_root(), "m3", "reader", "m1_final.live.json")
    if os.path.exists(live):
        return live
    from src.eval.state_labels import data_root
    return os.path.join(data_root(), "splits", "m1_final.json")


def calib_dir() -> str:
    return os.path.join(runs_root(), "m3", "reader", "calib")


def _grid(lab: dict) -> np.ndarray:
    g = lab["grid"] if "grid" in lab else lab["car_grid"]
    return np.asarray(g).astype(bool)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def conf_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: ceil((n+1)(1-alpha))/n level; +inf when n is too small to reach it."""
    s = np.asarray(scores, np.float64).ravel()
    n = len(s)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(s)[k - 1])


def ensemble_mean(raw: dict) -> dict:
    sp = np.asarray(raw["speed"], np.float64)
    x = np.asarray(raw["x"], np.float64)
    pst = _softmax(np.asarray(raw["stage_logits"], np.float64)).mean(0)
    pg = _sigmoid(np.asarray(raw["grid_logits"], np.float64)).mean(0)
    return dict(speed_mean=sp.mean(0), speed_std=sp.std(0), x_mean=x.mean(0), x_std=x.std(0), stage_prob=pst,
                stage_pred=pst.argmax(-1), grid_p=pg)


def _fit_maha(feat: np.ndarray, stage: np.ndarray):
    """feat (R,N,F), stage (N,) true -> mu (R,S,F), prec (R,S,F,F). Stages without enough data use the pooled fit."""
    R, N, F = feat.shape
    mu = np.zeros((R, N_STAGES, F))
    prec = np.zeros((R, N_STAGES, F, F))
    for r in range(R):
        f = feat[r].astype(np.float64)
        pooled_mu = f.mean(0)
        for s in range(N_STAGES):
            m = stage == s
            use = f[m] if m.sum() >= 2 else None
            if use is None:
                mu[r, s] = pooled_mu
                c = np.cov(f.T)
            else:
                mu[r, s] = use.mean(0)
                c = np.cov(use.T)
            c = np.atleast_2d(c)
            c = c + RIDGE * np.trace(c) / F * np.eye(F) + 1e-12 * np.eye(F)
            prec[r, s] = np.linalg.inv(c)
    return mu, prec


def maha_scores(feat: np.ndarray, stage: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """(R,N,F), stage (N,) used for the stat lookup -> (N,) mean over readers of d^2 / F."""
    R, N, F = feat.shape
    out = np.zeros(N)
    for r in range(R):
        d = feat[r].astype(np.float64) - mu[r][stage]                 # (N,F)
        out += _quad(d, prec[r], stage)
    return out / R / F


def _quad(d, prec_r, stage):
    out = np.zeros(len(d))
    for s in np.unique(stage):
        m = stage == s
        out[m] = np.einsum("nf,fg,ng->n", d[m], prec_r[s], d[m])
    return out


class Calib:
    def __init__(self, alpha: float, arrays: dict, meta: dict):
        self.alpha = alpha
        self.a = arrays
        self.meta = meta

    # ---- persistence -------------------------------------------------------------------------------
    def save(self, d: str | None = None, extra_meta: dict | None = None) -> str:
        d = d or calib_dir()
        os.makedirs(d, exist_ok=True)
        meta = dict(self.meta, alpha=self.alpha, **(extra_meta or {}))
        with open(os.path.join(d, "calib.json"), "w") as f:
            json.dump(meta, f, indent=1, default=float)
        np.savez(os.path.join(d, "calib.npz"), **self.a)
        return d

    @classmethod
    def load(cls, d: str | None = None) -> "Calib":
        d = d or calib_dir()
        with open(os.path.join(d, "calib.json")) as f:
            meta = json.load(f)
        z = np.load(os.path.join(d, "calib.npz"))
        return cls(meta["alpha"], {k: z[k] for k in z.files}, meta)

    # ---- apply -------------------------------------------------------------------------------------
    def apply(self, raw: dict, stage: np.ndarray | None = None) -> dict:
        """Calibrated outputs. `stage` (N,) overrides the predicted stage used for the lookups (e.g. true stage in diagnostics)."""
        m = ensemble_mean(raw)
        st = m["stage_pred"] if stage is None else np.asarray(stage).astype(int)
        a = self.a
        o = dict(m)
        o["stage_used"] = st
        o["speed_lo"], o["speed_hi"] = m["speed_mean"] - a["q_speed"][st], m["speed_mean"] + a["q_speed"][st]
        o["x_lo"], o["x_hi"] = m["x_mean"] - a["q_x"][st], m["x_mean"] + a["q_x"][st]
        v2 = self.meta.get("calib_version", "v1") == "v2"
        pg = m["grid_p"]
        if v2:
            # v2: stage = the ensemble top answer (no conformal set); grid = Mondrian by label
            o["stage_set"] = np.eye(N_STAGES, dtype=bool)[m["stage_pred"]]
            qg = a["q_grid_lab"][st]                                  # (N,12,2): [q for label absent, q for label present]
            occ = (1 - pg) <= qg[..., 1]
            emp = pg <= qg[..., 0]
        else:
            o["stage_set"] = (1 - m["stage_prob"]) <= a["q_stage"][st][:, None]
            q = a["q_grid"][st]                                       # (N,12)
            occ = (1 - pg) <= q
            emp = pg <= q
        o["grid_set"] = np.stack([emp, occ], -1)                      # (N,12,2): [empty, occupied]
        state = np.full(pg.shape, 2, np.int8)
        state[emp & ~occ] = 0
        state[occ & ~emp] = 1
        o["grid_state"] = state
        if "feat" in raw:
            u = maha_scores(np.asarray(raw["feat"]), st, a["mu"], a["prec"])
            o["unfam"] = u
            o["unfam_cutoff"] = a["cutoff"][st]
            o["unfam_flag"] = u > a["cutoff"][st]
        return o


def fit_grid_mondrian(sc: np.ndarray, yg: np.ndarray, ts: np.ndarray, alpha: float):
    """Label-conditional (Mondrian) grid thresholds. sc (n,12) score of the TRUE label, yg (n,12) bool, ts (n,) true stage.
    Returns q (S,12,2) [label absent, label present], list of pooled groups [stage, cell, label, n_cell, n_pooled], counts (S,12,2).
    Group (stage, cell, label) with >= MIN_CLASS calib samples gets its own q; else the q pooled over the 12 cells of that stage
    for that label (a stage x label group with fewer than MIN_CLASS samples falls back to all stages for that label)."""
    q = np.zeros((N_STAGES, N_CELLS, 2))
    cnt = np.zeros((N_STAGES, N_CELLS, 2), int)
    pooled = []
    for y in (0, 1):
        sel_all = yg == bool(y)
        glob = conf_quantile(sc[sel_all], alpha)
        for s in range(N_STAGES):
            k = ts == s
            sel = sel_all[k]
            n_pool = int(sel.sum())
            q_pool = conf_quantile(sc[k][sel], alpha) if n_pool >= MIN_CLASS else glob
            for c in range(N_CELLS):
                nc = int(sel[:, c].sum())
                cnt[s, c, y] = nc
                if nc >= MIN_CLASS:
                    q[s, c, y] = conf_quantile(sc[k][sel[:, c], c], alpha)
                else:
                    q[s, c, y] = q_pool
                    pooled.append([s, c, y, nc, n_pool])
    return q, pooled, cnt.tolist()


# ---- fit -------------------------------------------------------------------------------------------
def fit(raw_calib: dict, labels_calib: dict, raw_train_feat: np.ndarray, labels_train: dict, alpha: float = 0.1,
        calib_version: str = "v1") -> Calib:
    """calib_version "v1": the M3-1B rules (one grid q per (stage, cell)). "v2": Mondrian-by-label grid q per (stage, cell, label)."""
    assert calib_version in ("v1", "v2")
    m = ensemble_mean(raw_calib)
    ts = np.asarray(labels_calib["stage"]).astype(int)
    ysp = np.asarray(labels_calib["speed"], np.float64)
    yx = np.asarray(labels_calib["player_x"], np.float64)
    yg = _grid(labels_calib)
    n = len(ts)
    notes = []

    def per_stage_q(score, name):
        qs = np.zeros(N_STAGES)
        pooled = conf_quantile(score, alpha)
        for s in range(N_STAGES):
            k = ts == s
            if k.sum() >= MIN_STAGE_N:
                qs[s] = conf_quantile(score[k], alpha)
            else:
                qs[s] = pooled
                notes.append(f"{name}: stage {s} has {int(k.sum())} calib frames (< {MIN_STAGE_N}); pooled q used")
        return qs, pooled

    q_speed, q_speed_pool = per_stage_q(np.abs(ysp - m["speed_mean"]), "speed")
    q_x, q_x_pool = per_stage_q(np.abs(yx - m["x_mean"]), "x")
    s_stage = 1 - m["stage_prob"][np.arange(n), ts]
    q_stage, q_stage_global = per_stage_q(s_stage, "stage_set")

    # grid: score of the true label per (frame, cell)
    pg = m["grid_p"]
    sc = np.where(yg, 1 - pg, pg)
    q_grid = np.zeros((N_STAGES, N_CELLS))
    fallback = []
    q_grid_pool = np.zeros(N_STAGES)
    for s in range(N_STAGES):
        k = ts == s
        q_grid_pool[s] = conf_quantile(sc[k], alpha) if k.sum() >= MIN_STAGE_N else conf_quantile(sc, alpha)
        for c in range(N_CELLS):
            npos = int((yg[k, c]).sum())
            nneg = int(k.sum()) - npos
            if npos < MIN_CLASS or nneg < MIN_CLASS:
                q_grid[s, c] = q_grid_pool[s]
                fallback.append([s, c, npos, nneg])
            else:
                q_grid[s, c] = conf_quantile(sc[k, c], alpha)

    # unfamiliarity
    tr_feat = np.asarray(raw_train_feat)
    tr_stage = np.asarray(labels_train["stage"]).astype(int)
    mu, prec = _fit_maha(tr_feat, tr_stage)
    pred = m["stage_pred"]
    u = maha_scores(np.asarray(raw_calib["feat"]), pred, mu, prec)
    pooled_cut = float(np.percentile(u, 99))
    cutoff = np.zeros(N_STAGES)
    for s in range(N_STAGES):
        k = pred == s
        if k.sum() >= MIN_UNFAM_N:
            cutoff[s] = np.percentile(u[k], 99)
        else:
            cutoff[s] = pooled_cut
            notes.append(f"unfam: predicted stage {s} has {int(k.sum())} calib frames (< {MIN_UNFAM_N}); pooled cutoff used")

    arrays = dict(q_speed=q_speed, q_x=q_x, q_stage=q_stage, q_grid=q_grid, mu=mu, prec=prec, cutoff=cutoff)
    extra = {}
    if calib_version == "v2":
        q_lab, pooled_groups, n_lab = fit_grid_mondrian(sc, yg, ts, alpha)
        arrays["q_grid_lab"] = q_lab
        extra = dict(grid_mondrian_pooled=pooled_groups, n_grid_groups_pooled=len(pooled_groups),
                     n_grid_label_counts=n_lab)
    meta = dict(n_calib=int(n), n_calib_per_stage=[int((ts == s).sum()) for s in range(N_STAGES)],
                q_speed_pooled=q_speed_pool, q_x_pooled=q_x_pool, q_stage_global=q_stage_global,
                q_grid_stage_pooled=q_grid_pool.tolist(), grid_fallback=fallback,
                n_grid_cells_fallback=len(fallback), unfam_cutoff_pooled=pooled_cut,
                unfam_cutoff_per_stage=cutoff.tolist(), notes=notes, n_train_feat=int(tr_feat.shape[1]),
                feat_dim=int(tr_feat.shape[2]), ridge=RIDGE, calib_version=calib_version, **extra)
    return Calib(alpha, arrays, meta)
