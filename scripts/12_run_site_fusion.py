#!/usr/bin/env python3
"""Phase 8: does body site repair the cross-site drop?

    python scripts/12_run_site_fusion.py --workers 3

The method and the decision rule were fixed in reports/phase8_protocol.md
before this was run. Finished runs are skipped, so a killed run resumes, and a
clone that has results/site_fusion/ rebuilds the tables without any data.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skinxpop.data.splits import cross_dataset_split  # noqa: E402
from skinxpop.eval.calibration import EPS, ece, fit_temperature, nll, softmax  # noqa: E402
from skinxpop.eval.metrics import compute_metrics, paired_wilcoxon  # noqa: E402
from skinxpop.eval.selective import selective_report  # noqa: E402
from skinxpop.models.dino_probe import DinoProbe, load_embeddings  # noqa: E402
from skinxpop.utils.io import append_jsonl, config_hash, git_commit, load_config, load_yaml  # noqa: E402

_spec = importlib.util.spec_from_file_location("rq2", ROOT / "scripts/06_run_rq2.py")
rq2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq2)

DATASETS = ("dermacon", "skindisnet")
SEEDS = range(5, 25)
CLASSES = ["contact_dermatitis", "eczema", "scabies", "tinea_corporis"]
K, W_MAX, N_BOOT = 5, 3.0, 2000
ARMS = ("image", "site", "both", "image_patient", "site_patient", "both_patient")
SETTINGS = ("zero", "local5", "target")
# (arm, compared with, is it the primary test?)
TESTS = (("both_patient", "image", True), ("both_patient", "image_patient", False),
         ("both_patient", "site_patient", False), ("image_patient", "image", False))
OUT = ROOT / "results" / "site_fusion"


# --- the method -----------------------------------------------------------

def region_lookup(cfg: dict) -> dict:
    """(dataset, raw label) -> its regions. Refuses an unapproved grouping."""
    if cfg.get("status") != "approved":
        raise SystemExit("configs/body_site_map.yaml is not approved")
    out: dict = {}
    for region, by_ds in cfg["regions"].items():
        for ds, labels in by_ds.items():
            for lab in labels:
                out.setdefault((ds, lab), []).append(region)
    return out


def regions_of(ds: str, raw: str, lookup: dict) -> list[str]:
    """An unknown label raises: a silent miss would look like weak evidence."""
    return [r for t in raw.split(",") if t.strip() for r in lookup[ds, t.strip()]]


def site_table(sites, y, regions) -> np.ndarray:
    """log p(region | class), with one added to every cell."""
    pos = {r: i for i, r in enumerate(regions)}
    c = np.ones((len(regions), len(CLASSES)))
    for s, k in zip(sites, y):
        for r in s:
            c[pos[r], k] += 1 / len(s)
    return np.log(c / c.sum(axis=0))


def site_scores(sites, table, regions) -> np.ndarray:
    pos = {r: i for i, r in enumerate(regions)}
    return np.stack([table[[pos[r] for r in s]].mean(axis=0) for s in sites])


def fuse(logits, T: float, site, w: float) -> np.ndarray:
    return softmax(np.log(np.clip(softmax(logits / T), EPS, 1)) + w * site)


def fit_weight(logits, T: float, site, y) -> float:
    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(lambda w: nll(fuse(logits, T, site, w), y),
                                 bounds=(0, W_MAX), method="bounded").x)


def per_patient(p, patients) -> np.ndarray:
    return pd.DataFrame(p).groupby(np.asarray(patients)).transform("mean").to_numpy()


# --- one split ------------------------------------------------------------

def run_one(job) -> list[dict]:
    src, tgt, seed = job
    cfg = load_config()
    lookup_cfg = load_yaml(ROOT / "configs/body_site_map.yaml")
    lookup, regions = region_lookup(lookup_cfg), list(lookup_cfg["regions"])

    m = pd.read_csv(ROOT / cfg["paths"]["metadata"], dtype=str).fillna("")
    m = m[m.dataset.isin(DATASETS) & m.label_shared.isin(CLASSES)]
    emb, ids = load_embeddings(ROOT / cfg["paths"]["embeddings"], "h0", DATASETS)
    row = pd.Series(range(len(ids)), index=ids)
    m = m.assign(row=row.reindex(m.image_id).to_numpy(),
                 y=m.label_shared.map(CLASSES.index),
                 sites=[regions_of(d, s, lookup) for d, s in zip(m.dataset, m.body_site)])
    if m.row.isna().any():
        raise SystemExit(f"{int(m.row.isna().sum())} images have no embedding: "
                         "run scripts/04_extract_embeddings.py")
    if not m.sites.map(len).all():
        raise SystemExit("some images have no body region")

    assign, _ = cross_dataset_split(m, src, tgt, CLASSES, cfg["split"]["val_frac"],
                                    cfg["split"]["adapt_frac"], seed)
    m = m.set_index("image_id", drop=False)
    part = {n: m.loc[assign.image_id[assign.split == n]]
            for n in ("train", "val", "adapt", "test")}
    te = part["test"]
    assert not set(te.group_id) & set(pd.concat(
        [part["train"], part["val"], part["adapt"]]).group_id), "patient leak"

    def X(f):
        return emb[f.row.astype(int)]

    def originals(f):
        return f[f.is_augmented_copy != "True"]

    def fit(f, val):
        p = DinoProbe(seed=seed).fit(X(f), f.label_shared, X(val), val.label_shared)
        assert list(p.classes_) == CLASSES
        return p

    def side(fit_part, val_part, C_val):
        """Everything one training side learns: probe, T, site table, w."""
        probe, val = fit(fit_part, C_val), originals(val_part)
        tr = originals(fit_part)
        table = site_table(tr.sites, tr.y, regions)
        z = probe.decision_logits(X(val))
        T = fit_temperature(z, val.y)
        w = fit_weight(z, T, site_scores(val.sites, table, regions), val.y)
        return probe, T, w, site_scores(te.sites, table, regions)

    def arms(image_p, site, both_p):
        a = {"image": image_p, "site": softmax(site), "both": both_p}
        return a | {f"{k}_patient": per_patient(v, te.patient_id) for k, v in a.items()}

    probe, T, w, site = side(part["train"], part["val"], part["val"])
    z = probe.decision_logits(X(te))
    shot = rq2.sample_k_by_group(part["adapt"], K, seed)
    T5 = fit_temperature(probe.decision_logits(X(shot)), shot.y)
    plus = fit(pd.concat([part["train"], shot]), part["val"])
    val0 = originals(part["val"])
    T_plus = fit_temperature(plus.decision_logits(X(val0)), val0.y)

    pool_fit, pool_val = rq2.hold_out_groups(part["adapt"], seed)
    t_probe, t_T, t_w, t_site = side(pool_fit, pool_val, pool_val)
    t_z = t_probe.decision_logits(X(te))

    done = {
        "zero": (arms(softmax(z / T), site, fuse(z, T, site, w)), T, w),
        "local5": (arms(softmax(plus.decision_logits(X(te)) / T_plus), site,
                        fuse(z, T5, site, w)), T5, w),
        "target": (arms(softmax(t_z / t_T), t_site, fuse(t_z, t_T, t_site, t_w)), t_T, t_w),
    }
    recs, blobs = [], {}
    for setting, (a, T_, w_) in done.items():
        for arm, p in a.items():
            blobs[f"{setting}__{arm}"] = p.astype(np.float32)
            recs.append({"run_id": f"phase8_{src}_to_{tgt}_s{seed}_{setting}_{arm}",
                         "rq": "phase8", "model": "dino_probe+site", "variant": "h0",
                         "source": src, "target": tgt, "seed": seed,
                         "setting": setting, "arm": arm, "temperature": T_,
                         "site_weight": w_, "n_test": len(te),
                         "n_test_groups": int(te.group_id.nunique()),
                         "config_hash": config_hash(cfg), "git_commit": git_commit(),
                         **compute_metrics(te.y, p.argmax(1))})
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"tmp_{src}_{seed}.npz"
    np.savez_compressed(tmp, y=te.y.to_numpy(), groups=te.group_id.to_numpy(str),
                        image_ids=te.image_id.to_numpy(str), **blobs)
    tmp.rename(OUT / f"{src}_to_{tgt}_s{seed}.npz")
    return recs


# --- tables, from the saved probabilities only ----------------------------

def boot_counts(files, setting: str, arm: str, groups):
    """Per seed: correct and total photos for each (patient group, class)."""
    pos = {g: i for i, g in enumerate(groups)}
    hit = np.zeros((len(files), len(groups), len(CLASSES)))
    tot = np.zeros_like(hit)
    for s, f in enumerate(files):
        g = [pos[x] for x in f["groups"]]
        np.add.at(tot[s], (g, f["y"]), 1)
        np.add.at(hit[s], (g, f["y"]),
                  f[f"{setting}__{arm}"].argmax(1) == f["y"])
    return hit, tot


def boot_bal_acc(hit, tot, W) -> np.ndarray:
    """Mean over seeds of balanced accuracy, for each row of weights W."""
    h, t = (np.einsum("bg,sgc->bsc", W, a, optimize=True) for a in (hit, tot))
    return (h / t).mean(axis=(1, 2))


def make_tables() -> None:
    rows, tests = [], []
    for src, tgt in (DATASETS, DATASETS[::-1]):
        paths = [OUT / f"{src}_to_{tgt}_s{s}.npz" for s in SEEDS]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"no tables: {len(missing)} runs missing, {missing[:3]}")
        files = [dict(np.load(p)) for p in paths]
        groups = sorted(set(np.concatenate([f["groups"] for f in files])))
        W = np.random.default_rng(0).multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=N_BOOT)
        for setting in SETTINGS:
            seeds, boots = {}, {}
            for arm in ARMS:
                hit, tot = boot_counts(files, setting, arm, groups)
                boots[arm] = boot_bal_acc(hit, tot, W)
                P = [f[f"{setting}__{arm}"].astype(float) for f in files]
                per = pd.DataFrame([
                    {**compute_metrics(f["y"], p.argmax(1)), "ece": ece(p, f["y"]),
                     **selective_report(p, f["y"], (1.0, 0.8))}
                    for f, p in zip(files, P)])
                seeds[arm] = per.balanced_accuracy.to_numpy()
                lo, hi = np.percentile(boots[arm], [2.5, 97.5])
                rows.append({"source": src, "target": tgt, "setting": setting, "arm": arm,
                             "n_seeds": len(files),
                             "balanced_accuracy": seeds[arm].mean(),
                             "std": seeds[arm].std(ddof=1), "ci_low": lo, "ci_high": hi,
                             **per[["accuracy", "macro_f1", "ece", "aurc", "acc@80"]].mean()})
            for a, b, first in TESTS:
                primary = first and setting == "local5"
                tail = 1.25 if primary else 2.5
                lo, hi = np.percentile(boots[a] - boots[b], [tail, 100 - tail])
                d = seeds[a] - seeds[b]
                tests.append({"source": src, "target": tgt, "setting": setting,
                              "arm": a, "minus": b, "primary": primary,
                              "difference": d.mean(), "ci_level": 100 - 2 * tail,
                              "ci_low": lo, "ci_high": hi,
                              "excludes_zero": bool(lo > 0 or hi < 0),
                              "seeds_better": int((d > 0).sum()), "n_seeds": len(d),
                              "wilcoxon_p": paired_wilcoxon(seeds[a], seeds[b])["p_value"]})
    t = ROOT / "results" / "tables"
    for name, r in (("site_fusion.csv", rows), ("site_fusion_tests.csv", tests)):
        pd.DataFrame(r).to_csv(t / name, index=False)
        print(f"\n{name}\n{pd.DataFrame(r).round(3).to_string(index=False)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = ap.parse_args()
    jobs = [(s, t, k) for k in args.seeds for s, t in (DATASETS, DATASETS[::-1])
            if not (OUT / f"{s}_to_{t}_s{k}.npz").exists()]
    if jobs:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as pool:
            for job, recs in zip(jobs, pool.map(run_one, jobs)):
                for r in recs:
                    append_jsonl(r, ROOT / "results" / "runs.jsonl")
                # Progress only. Scores wait for the tables, all seeds at once.
                print("done", *job, flush=True)
    if all((OUT / f"{s}_to_{t}_s{k}.npz").exists() for k in SEEDS
           for s, t in (DATASETS, DATASETS[::-1])):
        make_tables()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
