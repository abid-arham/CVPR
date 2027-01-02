#!/usr/bin/env python3
"""Accuracy by skin tone, from the saved Phase 9 predictions (no training).

    python scripts/14_skin_tone.py      # needs data/processed/metadata.csv

Target site DermaCon-IN only: SkinDisNet has no skin-tone labels. Secondary
analysis. These rules were fixed before any score by skin tone was seen:

- A patient gets the most common label of their photos. A tie takes the darker.
- Main comparison: Fitzpatrick 5-6 minus 3-4, which uses every labelled patient.
- A tone with fewer than 30 photos, or fewer than 10 patients in any class, is
  marked unreliable and gets no interval.

Added after the scores were seen, and named "post hoc" in the table: the change
of the 5-6 minus 3-4 gap between the two pipelines, and that gap per disease.

The table holds totals only, so no patient label is published.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("enc", ROOT / "scripts/13_run_encoder_test.py")
enc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(enc)

MIN_PHOTOS, MIN_PER_CLASS = 30, 10
PIPELINES = {"baseline": ("dinov2", "equal10"), "new": ("dermfm", "half10"),
             "new, no local photos": ("dermfm", "source"),
             "new, all local photos": ("dermfm", "local_all")}


def patient_tone(tones: pd.Series) -> str:
    """Most common label; a tie takes the darker one. Empty if none is given."""
    n = tones[tones != ""].value_counts()
    return max(n[n == n.max()].index) if len(n) else ""


def main() -> int:
    m = pd.read_csv(ROOT / "data/processed/metadata.csv", dtype=str).fillna("")
    T = m[(m.dataset == "dermacon") & m.label_shared.isin(enc.CLASSES)
          & (m.is_augmented_copy != "True")].reset_index(drop=True)
    T["y"] = T.label_shared.map(enc.CLASSES.index)
    first = ~T.duplicated(["patient_id", "y"])
    files = {e: np.load(enc.OUT / f"{e}_skindisnet_to_dermacon.npz") for e in ("dinov2", "dermfm")}
    y, groups = T.y[first].to_numpy(), T.group_id[first].to_numpy(str)
    for f in files.values():        # the saved rows must be these patients
        assert (f["y"] == y).all() and (f["groups"] == groups).all()
    names = sorted(set(groups))
    W = np.random.default_rng(0).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=enc.N_BOOT)

    rows = []
    for scale, pooled in (("fitzpatrick", {"FST 3-4": ["FST 3", "FST 4"], "FST 5-6": ["FST 5", "FST 6"]}),
                          ("monk", {})):
        by_patient = T.groupby("patient_id")[scale]
        tone = T.patient_id[first].map(by_patient.agg(patient_tone)).to_numpy()
        mixed = T.patient_id[first].map(by_patient.nunique() > 1).to_numpy()
        photo_tone = T.patient_id.map(by_patient.agg(patient_tone)).to_numpy()
        print(f"{scale}: {int(mixed.sum())} of {len(y)} rows have photos with different labels, "
              f"{int((tone == '').sum())} have none")
        parts = {t: [t] for t in sorted(set(tone) - {""})} | pooled
        sets = [("all", np.ones(len(y), bool))] + ([("one label only", ~mixed)] if pooled else [])
        for who, ok in sets:
            B, point, R = {}, {}, {}
            for t, members in parts.items():
                keep = np.isin(tone, members) & ok
                per_class = np.bincount(y[keep], minlength=len(enc.CLASSES))
                photos = int(np.isin(photo_tone, members).sum())
                good = photos >= MIN_PHOTOS and per_class.min() >= MIN_PER_CLASS
                for name, (e, arm) in PIPELINES.items():
                    p = files[e][arm][:, keep].astype(float)
                    hit, tot = enc.group_hits(p, y[keep], groups[keep], names)
                    with np.errstate(all="ignore"):
                        recall = hit.sum(0) / tot.sum(0)
                        R[t, name] = recall, (W @ hit) / (W @ tot)
                        B[t, name] = enc.boot(hit, tot, W)
                    point[t, name] = recall.mean()
                    lo, hi = np.nanpercentile(B[t, name], [2.5, 97.5]) if good else (np.nan,) * 2
                    rows.append({"scale": scale, "patients": who, "tone": t, "pipeline": name,
                                 "n": int(keep.sum()), "photos": photos if who == "all" else "",
                                 "smallest_class": int(per_class.min()), "reliable": good,
                                 "accuracy": hit.sum() / tot.sum(),
                                 "balanced_accuracy": recall.mean(), "ci_low": lo, "ci_high": hi,
                                 **{f"recall_{c}": v for c, v in zip(enc.CLASSES, recall)}})
            if not pooled:
                continue
            diffs = [("FST 5-6 minus FST 3-4", n, ("FST 5-6", n), ("FST 3-4", n)) for n in PIPELINES]
            diffs += [(t, "new minus baseline", (t, "new"), (t, "baseline"))
                      for t in ("FST 3", "FST 4", "FST 5", "FST 3-4", "FST 5-6")]
            for t, name, a, b in diffs:
                lo, hi = np.nanpercentile(B[a] - B[b], [2.5, 97.5])
                rows.append({"scale": scale, "patients": who, "tone": t, "pipeline": name,
                             "reliable": True, "balanced_accuracy": point[a] - point[b],
                             "ci_low": lo, "ci_high": hi})
            dark, light = "FST 5-6", "FST 3-4"
            gap = {n: (point[dark, n] - point[light, n], B[dark, n] - B[light, n]) for n in PIPELINES}
            extra = [("change of the gap, new minus baseline (post hoc)", "balanced_accuracy",
                      gap["new"][0] - gap["baseline"][0], gap["new"][1] - gap["baseline"][1])]
            for n in ("baseline", "new"):
                (ra, ba), (rb, bb) = R[dark, n], R[light, n]
                extra += [(f"{n}, gap in recall (post hoc)", f"recall_{c}", ra[i] - rb[i],
                           ba[:, i] - bb[:, i]) for i, c in enumerate(enc.CLASSES)]
            for name, column, d, b in extra:
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                rows.append({"scale": scale, "patients": who, "tone": "FST 5-6 minus FST 3-4",
                             "pipeline": name, "reliable": True, column: d, "ci_low": lo, "ci_high": hi})
    out = ROOT / "results/tables/skin_tone.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out.name}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
