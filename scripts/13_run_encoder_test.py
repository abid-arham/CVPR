#!/usr/bin/env python3
"""Phase 9: local weighting and dermatology encoders, nested patient-grouped CV.

    python scripts/13_run_encoder_test.py --encoders dinov2
    python scripts/13_run_encoder_test.py            # all three, then the tables

The rules were fixed in reports/phase9_protocol.md before this was run. A saved
run is skipped, and a clone that has results/encoder_test/ rebuilds the tables
without any data.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skinxpop.eval.calibration import ece, fit_temperature, softmax  # noqa: E402
from skinxpop.eval.selective import selective_report  # noqa: E402
from skinxpop.models.dino_probe import load_embeddings  # noqa: E402
from skinxpop.utils.io import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("rq2", ROOT / "scripts/06_run_rq2.py")
rq2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq2)

DATASETS = ("dermacon", "skindisnet")
CLASSES = ["contact_dermatitis", "eczema", "scabies", "tinea_corporis"]
ENCODERS = {"dinov2": "h0", "dermlip": "dermlip_h0", "dermfm": "dermfm_h0"}
KS, K_MAIN, C_GRID = (5, 10, 20), 10, (0.1, 1.0, 10.0, 100.0, 1000.0)
REPEATS, FOLDS, CALIB_REPEATS = 10, 5, 2
ARMS = ["source", "local_all"] + [f"{a}{k}" for k in KS for a in ("equal", "half")]
N_BOOT, N_PRIMARY = 10_000, 6
OUT = ROOT / "results" / "encoder_test"


# --- the method -----------------------------------------------------------

def class_weights(y) -> np.ndarray:
    """Weights with mean 1 that give every class the same total."""
    y = np.asarray(y)
    n = np.bincount(y, minlength=len(CLASSES))
    return len(y) / (np.count_nonzero(n) * n[y])


def domain_weights(ys, yk, mode: str) -> np.ndarray:
    """equal: one pool. half: the local photos hold half of the total weight."""
    n = len(ys) + len(yk)
    if mode == "equal":
        return class_weights(np.r_[ys, yk])
    return np.r_[class_weights(ys) * n / (2 * len(ys)),
                 class_weights(yk) * n / (2 * len(yk))]


def fit(X, y, C: float, w) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000).fit(X, y, sample_weight=w)


def folds(groups, y, seed: int):
    return StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups)


def choose_C(X, y, groups) -> float:
    """Inner loop: source patients only."""
    score = {C: np.mean([balanced_accuracy_score(
        y[b], fit(X[a], y[a], C, class_weights(y[a])).predict(X[b]))
        for a, b in folds(groups, y, 0)]) for C in C_GRID}
    return max(score, key=score.get)


def unseen_in_pilot(group: str) -> bool:
    """The 30% of groups that the exploratory pilot never scored."""
    return zlib.crc32(("lock1|" + group).encode()) % 100 < 30


def per_patient(p, patients) -> np.ndarray:
    """Every photo of a patient gets the patient's mean. Labels are not used."""
    return pd.DataFrame(p).groupby(np.asarray(patients)).transform("mean").to_numpy()


# --- one encoder, one direction -------------------------------------------

def load(encoder: str):
    cfg = load_config()
    m = pd.read_csv(ROOT / cfg["paths"]["metadata"], dtype=str).fillna("")
    m = m[m.dataset.isin(DATASETS) & m.label_shared.isin(CLASSES)
          & (m.is_augmented_copy != "True")].reset_index(drop=True)
    emb, ids = load_embeddings(ROOT / cfg["paths"]["embeddings"], ENCODERS[encoder], DATASETS)
    row = pd.Series(range(len(ids)), index=ids).reindex(m.image_id)
    if row.isna().any():
        raise SystemExit(f"{encoder}: {int(row.isna().sum())} photos have no embedding")
    X = emb[row.to_numpy(int)].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    # `pos` survives the index reset inside sample_k_by_group. Never look up a
    # sampled photo by its index: a pilot did that and trained on wrong photos.
    return m.assign(y=m.label_shared.map(CLASSES.index), pos=range(len(m))), X


def run_repeat(job):
    encoder, src, tgt, rep, C = job
    m, X = load(encoder)
    S, T = m[m.dataset == src], m[m.dataset == tgt].reset_index(drop=True)
    Xs, ys, Xt = X[S.pos], S.y.to_numpy(), X[T.pos]
    out = {a: np.zeros((len(T), len(CLASSES))) for a in ARMS}
    cal = {a: np.zeros((len(T), len(CLASSES))) for a in (f"equal{K_MAIN}", f"half{K_MAIN}")}
    p_source = fit(Xs, ys, C, class_weights(ys)).predict_proba(Xt)
    for f, (rest, test) in enumerate(folds(T.group_id, T.y, rep)):
        pool = T.iloc[rest]
        assert not set(pool.group_id) & set(T.group_id.iloc[test]), "patient leak"
        out["source"][test] = p_source[test]
        out["local_all"][test] = fit(Xt[rest], pool.y, C,
                                     class_weights(pool.y)).predict_proba(Xt[test])
        for k in KS:
            shot = rq2.sample_k_by_group(pool, k, 100 * rep + f)
            assert set(shot.pos) <= set(pool.pos)
            Xk, yk = X[shot.pos], shot.y.to_numpy()
            for mode in ("equal", "half"):
                arm = f"{mode}{k}"
                clf = fit(np.vstack([Xs, Xk]), np.r_[ys, yk], C, domain_weights(ys, yk, mode))
                z = clf.decision_function(Xt[test])
                out[arm][test] = softmax(z)
                if k == K_MAIN and rep < CALIB_REPEATS:
                    oof = np.zeros((len(yk), len(CLASSES)))
                    for a, b in folds(shot.group_id, yk, 0):
                        oof[b] = fit(np.vstack([Xs, Xk[a]]), np.r_[ys, yk[a]], C,
                                     domain_weights(ys, yk[a], mode)).decision_function(Xk[b])
                    cal[arm][test] = softmax(z / fit_temperature(oof, yk))
    # One row per (patient, diagnosis). The patient's answer never uses the label.
    first = ~T.duplicated(["patient_id", "y"]).to_numpy()
    done = {a: per_patient(p, T.patient_id)[first].astype(np.float32) for a, p in out.items()}
    if rep < CALIB_REPEATS:
        done |= {f"cal_{a}": per_patient(p, T.patient_id)[first].astype(np.float32)
                 for a, p in cal.items()}
    return done, T.y.to_numpy()[first], T.group_id.to_numpy(str)[first]


def run(encoder: str, src: str, tgt: str, pool) -> None:
    m, X = load(encoder)
    S = m[m.dataset == src]
    C = choose_C(X[S.pos], S.y.to_numpy(), S.group_id.to_numpy())
    got = list(pool.map(run_repeat, [(encoder, src, tgt, r, C) for r in range(REPEATS)]))
    blobs = {a: np.stack([g[0][a] for g in got if a in g[0]])
             for a in ARMS + [f"cal_equal{K_MAIN}", f"cal_half{K_MAIN}"]}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"tmp_{encoder}_{src}.npz"
    np.savez_compressed(tmp, y=got[0][1], groups=got[0][2], C=C, **blobs)
    tmp.rename(OUT / f"{encoder}_{src}_to_{tgt}.npz")
    print(f"done {encoder} {src} to {tgt}: C={C}", flush=True)


# --- tables, from the saved probabilities only ----------------------------

def group_hits(p, y, groups, names):
    """Correct (mean over repeats) and total, for each (patient group, class)."""
    ix = pd.Series(range(len(names)), index=names)[groups].to_numpy()
    hit, tot = np.zeros((2, len(names), len(CLASSES)))
    np.add.at(tot, (ix, y), 1)
    np.add.at(hit, (ix, y), (p.argmax(2) == y).mean(0))
    return hit, tot


def boot(hit, tot, W) -> np.ndarray:
    return ((W @ hit) / (W @ tot)).mean(axis=1)


def comparisons(encoders):
    """(minuend, subtrahend, k, primary)"""
    for k in KS:
        for e in encoders:
            yield (e, "half"), (e, "equal"), k, e == "dinov2" and k == K_MAIN
            if e != "dinov2":
                yield (e, "half"), ("dinov2", "half"), k, k == K_MAIN
                yield (e, "half"), ("dinov2", "equal"), k, False


def make_tables() -> None:
    rows, tests = [], []
    for src, tgt in (DATASETS, DATASETS[::-1]):
        files = {e: dict(np.load(OUT / f"{e}_{src}_to_{tgt}.npz")) for e in ENCODERS
                 if (OUT / f"{e}_{src}_to_{tgt}.npz").exists()}
        ref = next(iter(files.values()))
        y, groups = ref["y"], ref["groups"]
        assert all((f["y"] == y).all() and (f["groups"] == groups).all() for f in files.values())
        for part, keep in (("all", np.ones(len(y), bool)),
                           ("unseen_in_pilot", np.array([unseen_in_pilot(g) for g in groups]))):
            names = sorted(set(groups[keep]))
            W = np.random.default_rng(0).multinomial(
                len(names), np.full(len(names), 1 / len(names)), size=N_BOOT)
            B, point = {}, {}
            for e, f in files.items():
                for arm in ARMS:
                    p = f[arm][:, keep].astype(float)
                    hit, tot = group_hits(p, y[keep], groups[keep], names)
                    recall = hit.sum(0) / tot.sum(0)
                    B[e, arm], point[e, arm] = boot(hit, tot, W), recall.mean()
                    lo, hi = np.nanpercentile(B[e, arm], [2.5, 97.5])
                    r = {"source": src, "target": tgt, "patients": part, "encoder": e,
                         "arm": arm, "n": int(keep.sum()), "balanced_accuracy": recall.mean(),
                         "ci_low": lo, "ci_high": hi,
                         **{f"recall_{c}": v for c, v in zip(CLASSES, recall)}}
                    if part == "all" and f"cal_{arm}" in f:
                        q = f[f"cal_{arm}"].astype(float)
                        r["ece_raw"] = np.mean([ece(x, y) for x in p[:CALIB_REPEATS]])
                        r["ece"] = np.mean([ece(x, y) for x in q])
                        r["acc@100"] = np.mean([selective_report(x, y, (1.0,))["acc@100"] for x in q])
                        r["acc@80"] = np.mean([selective_report(x, y, (0.8,))["acc@80"] for x in q])
                    rows.append(r)
            for a, b, k, primary in comparisons(files):
                a, b = (a[0], f"{a[1]}{k}"), (b[0], f"{b[1]}{k}")
                primary = primary and part == "all"
                tail = 2.5 / N_PRIMARY if primary else 2.5
                lo, hi = np.nanpercentile(B[a] - B[b], [tail, 100 - tail])
                d = point[a] - point[b]
                tests.append({"source": src, "target": tgt, "patients": part, "k": k,
                              "new": " ".join(a), "minus": " ".join(b), "primary": primary,
                              "difference": d, "ci_level": round(100 - 2 * tail, 2),
                              "ci_low": lo, "ci_high": hi,
                              "passed": bool(lo > 0) if primary else "",
                              "at_least_0.03": bool(d >= 0.03) if primary else ""})
    t = ROOT / "results" / "tables"
    for name, r in (("encoder_test.csv", rows), ("encoder_test_tests.csv", tests)):
        pd.DataFrame(r).to_csv(t / name, index=False)
        print(f"wrote {name}: {len(r)} rows")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="*", default=list(ENCODERS), choices=list(ENCODERS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    todo = [(e, s, t) for e in args.encoders for s, t in (DATASETS, DATASETS[::-1])
            if not (OUT / f"{e}_{s}_to_{t}.npz").exists()]
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as pool:
            for job in todo:
                run(*job, pool)
    make_tables()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
