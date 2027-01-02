#!/usr/bin/env python3
"""Every table and figure, from results/ only (CLAUDE.md Phase 7).

    python scripts/09_make_tables_figures.py

Reads `results/` and writes `results/tables/*.md` and
`results/figures/*.png`. It touches no image, no checkpoint and no dataset,
so a fresh clone with only `results/` reproduces every figure in the report.
That is the definition-of-done test in CLAUDE.md section 8.

Anything missing is reported and skipped. A half-finished project should
still produce the figures it has earned, and should say plainly which ones it
has not.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.eval.metrics import aggregate_runs, paired_wilcoxon, verdict  # noqa: E402
from skinxpop.utils.io import (  # noqa: E402
    dedupe_runs, load_logits, read_jsonl, repo_root,
)

DONE, SKIP = [], []


def note(ok: bool, what: str, why: str = "") -> None:
    (DONE if ok else SKIP).append(what if ok else f"{what}  ({why})")


def to_markdown(csv: Path, out: Path) -> None:
    """Hand-rolled, because pandas.to_markdown needs `tabulate` and
    CLAUDE.md asks for a small dependency list."""
    df = pd.read_csv(csv)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(4)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    out.write_text(f"<!-- generated from {csv.name}; do not edit -->\n\n"
                   + "\n".join([head, rule, *body]) + "\n")


def _matched_modes(g: pd.DataFrame, metric: str):
    """One row per (seed, fold) that every one of the three modes scored.

    Returns None when any mode is missing, so the caller reports nothing
    rather than a difference computed across unequal coverage.
    """
    modes = ("grouped", "leaky", "leaky_originals")
    frames = []
    for m in modes:
        sub = g[g["mode"] == m][["seed", "fold", metric]]
        if sub.empty:
            return None
        frames.append(sub.rename(columns={metric: m}))
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["seed", "fold"], how="inner")
    return out if len(out) else None


def table_rq1(root: Path, tables: Path):
    """Rebuild rq1.csv from runs.jsonl, for EVERY model.

    scripts/05_run_rq1.py writes the probe's own rows as it goes, and
    scripts/11_train_cnn.py appends one line per CNN fold. Neither can see
    the other, so the combined table is assembled here, where Phase 7 says
    all tables are made. The paired Wilcoxon runs over folds matched by
    (seed, fold), which is CLAUDE.md's condition for calling any difference
    real rather than "statistically tied".
    """
    # A timing run is either `--limit` (a subset) or `--smoke` (one epoch).
    # Either way its score is meaningless and must not reach a table.
    raw = [r for r in read_jsonl(root / "results" / "runs.jsonl")
           if r.get("rq") == "rq1"
           and r.get("mode") in ("grouped", "leaky", "leaky_originals")
           and not r.get("limit") and not r.get("smoke")]
    runs = dedupe_runs(raw)
    if len(raw) != len(runs):
        note(True, f"dropped {len(raw) - len(runs)} duplicate rq1 rows "
                   "(a re-run appended the same folds again)")
    if not runs:
        return note(False, "rq1.csv", "no rq1 rows in runs.jsonl")
    df = pd.DataFrame(runs)
    rows = []
    df["recipe"] = df.get("recipe", pd.Series(["baseline"] * len(df))).fillna("baseline")
    for (ds, model, rec), g in df.groupby(["dataset", "model", "recipe"]):
        row = {"dataset": ds, "model": model, "recipe": rec,
               "variant": g["variant"].iloc[0],
               "grouped_valid": bool(g.get("grouped_valid",
                                           pd.Series([True])).iloc[0])}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            for mode in ("grouped", "leaky", "leaky_originals"):
                a = aggregate_runs(g[g["mode"] == mode].to_dict("records"), metric)
                row[f"{mode}_{metric}_mean"] = a["mean"]
                row[f"{mode}_{metric}_std"] = a["std"]
                row[f"{mode}_n_runs"] = a["n"]
            row[f"delta_{metric}"] = (row[f"leaky_{metric}_mean"]
                                      - row[f"grouped_{metric}_mean"])
            # The same gap, split by cause: patient_leak is different
            # photographs of one patient on both sides, copy_leak is augmented
            # copies of ONE photograph on both sides.
            #
            # Computed over folds present in ALL THREE modes, never over the
            # three column means. Those means can cover different seed sets --
            # five seeds of `leaky` against one of `leaky_originals`, say --
            # and subtracting them then reports a difference that is really
            # just a difference in coverage. On DermaCon, which has no
            # augmented copies at all, that produced a copy_leak of 0.006
            # where the only correct answer is 0.
            m3 = _matched_modes(g, metric)
            row[f"patient_leak_{metric}"] = (
                None if m3 is None else float((m3["leaky_originals"] - m3["grouped"]).mean()))
            row[f"copy_leak_{metric}"] = (
                None if m3 is None else float((m3["leaky"] - m3["leaky_originals"]).mean()))
            if metric == "balanced_accuracy":
                row["n_leak_split_folds"] = 0 if m3 is None else len(m3)
        # Pair folds by (seed, fold): the same partition under both protocols.
        key = ["seed", "fold"]
        a = g[g["mode"] == "leaky"].sort_values(key)
        b = g[g["mode"] == "grouped"].sort_values(key)
        n = min(len(a), len(b))
        w = paired_wilcoxon(a["balanced_accuracy"].to_numpy()[:n],
                            b["balanced_accuracy"].to_numpy()[:n])
        row.update({"wilcoxon_p": w["p_value"], "n_pairs": w["n_pairs"],
                    "median_paired_diff": w["median_diff"],
                    "verdict": verdict(w["p_value"])})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["dataset", "model"])
    out.to_csv(tables / "rq1.csv", index=False)
    note(True, f"rq1.csv ({len(out)} dataset x model rows)")


def fig_rq1(tables: Path, figs: Path):
    import matplotlib.pyplot as plt
    f = tables / "rq1.csv"
    if not f.exists():
        return note(False, "rq1_leaky_vs_grouped.png", "no rq1.csv")
    df = pd.read_csv(f)
    df["label"] = df["dataset"] + "\n" + df.get("model", "dino_probe").astype(str)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(1.9 * len(df) + 3, 4.2))
    for off, mode, colour in ((-0.19, "grouped", "#1f4e79"),
                              (0.19, "leaky", "#8a3d10")):
        mean = df[f"{mode}_balanced_accuracy_mean"]
        std = df.get(f"{mode}_balanced_accuracy_std", pd.Series(0, index=df.index))
        ax.bar(x + off, mean, 0.36, yerr=std, capsize=4, label=mode,
               color=colour, alpha=0.9)
    for i, r in df.iterrows():
        d = r["delta_balanced_accuracy"]
        top = max(r["grouped_balanced_accuracy_mean"],
                  r["leaky_balanced_accuracy_mean"])
        ax.text(i, top + 0.045, f"Δ {d:+.3f}", ha="center", fontsize=9)
        if not bool(r.get("grouped_valid", True)):
            ax.text(i, 0.02, "grouped\nnot valid", ha="center", fontsize=7.5,
                    color="#8a3d10")
    ax.set_xticks(x, df["label"], fontsize=9)
    ax.set_ylabel("balanced accuracy")
    ax.set_title("RQ1: a leaky split against a group-aware split")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "rq1_leaky_vs_grouped.png", dpi=150)
    plt.close(fig)
    note(True, "rq1_leaky_vs_grouped.png")


def fig_rq2(tables: Path, figs: Path):
    import matplotlib.pyplot as plt
    f = tables / "rq2.csv"
    if not f.exists():
        return note(False, "rq2_recovery.png", "no rq2.csv")
    df = pd.read_csv(f)
    shots = df[df.arm == "source_plus_k"]
    if shots.empty:
        return note(False, "rq2_recovery.png", "no k-shot rows")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for (src, tgt), g in shots.groupby(["source", "target"]):
        g = g.sort_values("k_shot")
        ax.errorbar(g.k_shot, g.balanced_accuracy_mean,
                    yerr=g.balanced_accuracy_std, marker="o", capsize=3,
                    label=f"{src} -> {tgt}")
    for (src, tgt), g in df[df.arm == "target_upper_bound"].groupby(
            ["source", "target"]):
        ax.axhline(g.balanced_accuracy_mean.mean(), ls="--", lw=1,
                   color="#5a6472")
        ax.text(0.02, g.balanced_accuracy_mean.mean() + 0.008,
                f"{tgt} target-only ceiling", fontsize=8, color="#5a6472")
    ax.set_xlabel("target images per class (k)")
    ax.set_ylabel("balanced accuracy")
    ax.set_title("RQ2: how far a few local images recover the drop")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "rq2_recovery.png", dpi=150)
    plt.close(fig)
    note(True, "rq2_recovery.png")


def fig_confound(tables: Path, figs: Path):
    import matplotlib.pyplot as plt
    f = tables / "confound_probe.csv"
    if not f.exists():
        return note(False, "confound_probe.png", "no confound_probe.csv")
    df = pd.read_csv(f)
    df = df[df.reliable] if "reliable" in df else df
    if df.empty:
        return note(False, "confound_probe.png", "no reliable rows")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for pair, g in df.groupby("pair"):
        for scope, gg in g.groupby("scope"):
            gg = gg.sort_values("variant")
            ax.plot(gg.variant, gg.excess_over_chance, marker="o",
                    label=f"{pair} | {scope}", alpha=0.85)
    ax.axhline(0, color="#1a1a1a", lw=0.8)
    ax.set_ylabel("balanced accuracy above chance")
    ax.set_xlabel("harmonisation step")
    ax.set_title("Can a probe name the dataset? Lower is better")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "confound_probe.png", dpi=150)
    plt.close(fig)
    note(True, "confound_probe.png")


def _rq3_sets(logits_dir: Path) -> dict[str, list[Path]]:
    """Label -> logits files, pooled over seeds.

    The RQ3 comparison is one target test set scored by a model from the same
    site and by a zero-shot model from the other. Without RQ2 logits, fall
    back to the grouped in-domain runs.
    """
    sets = {}
    for f in sorted(logits_dir.glob("rq2_*.npz")):
        if m := re.fullmatch(r"rq2_upper_(\w+?)_h0_s\d+", f.stem):
            sets.setdefault(f"{m[1]}, same site", []).append(f)
        elif m := re.fullmatch(r"rq2_(\w+?)_to_(\w+?)_h0_s\d+_k0", f.stem):
            sets.setdefault(f"{m[2]}, from {m[1]}", []).append(f)
    if not sets:
        for f in sorted(logits_dir.glob("rq1_*_grouped_h0_*.npz")):
            sets.setdefault(f.stem.split("_")[1] + ", grouped", []).append(f)
    return dict(sorted(sets.items()))


def _pooled(files: list[Path], use_T: bool):
    from skinxpop.eval.calibration import apply_temperature, fit_temperature, softmax
    ps, ys = [], []
    for f in files:
        z = load_logits(f)
        T = fit_temperature(z["val_logits"], z["val_y"]) if use_T else 1.0
        ps.append(softmax(apply_temperature(z["logits"], T)))
        ys.append(z["y_true"])
    return np.concatenate(ps), np.concatenate(ys)


def fig_reliability(root: Path, figs: Path):
    import matplotlib.pyplot as plt
    from skinxpop.eval.calibration import reliability
    sets = _rq3_sets(root / "results" / "logits")
    if not sets:
        return note(False, "reliability.png", "no logits")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for ax, (tag, use_T) in zip(axes, (("before", False), ("after", True))):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#5a6472")
        for label, files in sets.items():
            r = reliability(*_pooled(files, use_T), n_bins=15)
            m = r["bin_count"] > 0
            ax.plot(r["bin_conf"][m], r["bin_acc"][m], marker=".", lw=1.2,
                    label=label)
        ax.set_title(f"{tag} temperature scaling")
        ax.set_xlabel("stated confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("observed accuracy")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("RQ3: reliability diagrams")
    fig.tight_layout()
    fig.savefig(figs / "reliability.png", dpi=150)
    plt.close(fig)
    note(True, "reliability.png")


def fig_risk_coverage(root: Path, figs: Path):
    import matplotlib.pyplot as plt
    from skinxpop.eval.selective import aurc, risk_coverage
    sets = _rq3_sets(root / "results" / "logits")
    if not sets:
        return note(False, "risk_coverage.png", "no logits")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for label, files in sets.items():
        p, y = _pooled(files, use_T=False)
        rc = risk_coverage(p, y)
        ax.plot(rc["coverage"], rc["risk"], lw=1.2,
                label=f"{label}  AURC {aurc(p, y):.3f}")
    ax.set_xlabel("coverage (share of cases the model keeps)")
    ax.set_ylabel("error among accepted cases")
    ax.set_title("RQ3: risk against coverage")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "risk_coverage.png", dpi=150)
    plt.close(fig)
    note(True, "risk_coverage.png")


def fig_site_fusion(tables: Path, figs: Path):
    """Phase 8: each arm with its interval, given 5 local images per class."""
    import matplotlib.pyplot as plt
    f = tables / "site_fusion.csv"
    if not f.exists():
        return note(False, "site_fusion.png", "no site_fusion.csv")
    df = pd.read_csv(f)
    names = {"image": "Image, per photo (previous)",
             "image_patient": "Image, per patient",
             "site_patient": "Body site only, per patient",
             "both_patient": "Image + site, per patient (proposed)"}
    pairs = list(df.groupby(["source", "target"], sort=False).groups)
    fig, axes = plt.subplots(1, len(pairs), figsize=(10, 3.4), sharey=True, sharex=True)
    for ax, (src, tgt) in zip(axes, pairs):
        g = df[(df.source == src) & (df.target == tgt)]
        loc = g[g.setting == "local5"].set_index("arm").loc[list(names)]
        y = np.arange(len(loc))[::-1]
        mid = loc.balanced_accuracy
        ax.errorbar(mid, y, xerr=[mid - loc.ci_low, loc.ci_high - mid],
                    fmt="o", capsize=3, color="#2f5d8a")
        for v, h in zip(mid, y):
            ax.text(v, h + 0.14, f"{v:.3f}", ha="center", fontsize=8.5)
        top = g[(g.setting == "target") & (g.arm == "image")].balanced_accuracy.item()
        ax.axvline(top, ls="--", lw=1, color="#5a6472")
        ax.text(top, len(loc) - 0.45, "trained at target,\nper photo", ha="center",
                va="bottom", fontsize=8, color="#5a6472")
        ax.set_title(f"{src} -> {tgt}", pad=30)
        ax.set_xlabel("balanced accuracy (chance 0.25)")
        ax.set_yticks(y, list(names.values()))
        ax.set_ylim(-0.5, len(loc) - 0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "site_fusion.png", dpi=150)
    plt.close(fig)
    note(True, "site_fusion.png")


def fig_encoder_test(tables: Path, figs: Path):
    """Phase 9: each pipeline with its interval, given 10 local images per class."""
    import matplotlib.pyplot as plt
    f = tables / "encoder_test.csv"
    if not f.exists():
        return note(False, "encoder_test.png", "no encoder_test.csv")
    df = pd.read_csv(f)
    df = df[df.patients == "all"]
    names = {("dinov2", "equal10"): "DINOv2, equal weight (baseline)",
             ("dinov2", "half10"): "DINOv2, half weight",
             ("dermlip", "half10"): "DermLIP, half weight",
             ("dermfm", "half10"): "DermFM-Zero, half weight"}
    pairs = list(df.groupby(["source", "target"], sort=False).groups)
    fig, axes = plt.subplots(1, len(pairs), figsize=(10, 3.4), sharey=True, sharex=True)
    for ax, (src, tgt) in zip(axes, pairs):
        g = df[(df.source == src) & (df.target == tgt)].set_index(["encoder", "arm"])
        loc = g.loc[list(names)]
        y = np.arange(len(loc))[::-1]
        mid = loc.balanced_accuracy
        ax.errorbar(mid, y, xerr=[mid - loc.ci_low, loc.ci_high - mid],
                    fmt="o", capsize=3, color="#2f5d8a")
        for v, h in zip(mid, y):
            ax.text(v, h + 0.14, f"{v:.3f}", ha="center", fontsize=8.5)
        top = g.loc[("dermfm", "local_all"), "balanced_accuracy"]
        ax.axvline(top, ls="--", lw=1, color="#5a6472")
        ax.text(top, len(loc) - 0.45, "DermFM-Zero, all local\nphotos, no source photos",
                ha="center", va="bottom", fontsize=8, color="#5a6472")
        ax.set_title(f"{src} -> {tgt}", pad=30)
        ax.set_xlabel("balanced accuracy per patient (chance 0.25)")
        ax.set_yticks(y, list(names.values()))
        ax.set_ylim(-0.5, len(loc) - 0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "encoder_test.png", dpi=150)
    plt.close(fig)
    note(True, "encoder_test.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    root = repo_root()
    tables, figs = root / "results" / "tables", root / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    if not tables.is_dir():
        print(f"{tables} does not exist -- nothing to render")
        return 1

    tables.mkdir(parents=True, exist_ok=True)
    table_rq1(root, tables)

    for csv in sorted(tables.glob("*.csv")):
        to_markdown(csv, tables / f"{csv.stem}.md")
        note(True, f"{csv.stem}.md")

    fig_rq1(tables, figs)
    fig_rq2(tables, figs)
    fig_confound(tables, figs)
    fig_reliability(root, figs)
    fig_risk_coverage(root, figs)
    fig_site_fusion(tables, figs)
    fig_encoder_test(tables, figs)

    print(f"=== wrote {len(DONE)} outputs to results/ ===")
    for d in DONE:
        print(f"  + {d}")
    if SKIP:
        print(f"=== skipped {len(SKIP)} ===")
        for s in SKIP:
            print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
