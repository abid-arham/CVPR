"""Config loading, JSONL run logging and small path helpers."""
from __future__ import annotations

import hashlib
import json
import re
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Project root = the nearest directory containing CLAUDE.md.

    The current working directory wins when it is inside a project, so an
    editable install elsewhere on sys.path cannot silently redirect reads and
    writes to another checkout.
    """
    cwd = Path.cwd().resolve()
    for cand in (cwd, *cwd.parents):
        if (cand / "CLAUDE.md").exists():
            return cand
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "CLAUDE.md").exists():
            return parent
    return here.parents[3]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/base.yaml, with env overrides for machine-specific paths.

    SKINXPOP_RAW_ROOT and SKINXPOP_CACHE_ROOT let the same config run on a
    laptop and in Colab (where data lives in Drive, outside the repo) without
    editing the committed file. Absolute values win over the repo-relative
    defaults because `Path(root) / "/abs"` yields "/abs".
    """
    path = Path(path) if path else repo_root() / "configs" / "base.yaml"
    cfg = load_yaml(path)
    overrides = {
        "SKINXPOP_RAW_ROOT": ("raw",),
        "SKINXPOP_CACHE_ROOT": ("embeddings",),
    }
    for env, (key,) in overrides.items():
        val = os.environ.get(env)
        if val:
            cfg.setdefault("paths", {})[key] = val
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a configured path against the repo root (absolute values pass through)."""
    return repo_root() / cfg["paths"][key]


def dataset_root(cfg: dict[str, Any], dataset: str) -> Path:
    """Where `dataset`'s files live.

    Order: SKINXPOP_ROOT_<DATASET> env var, then the config's `root`, then the
    default `<paths.raw>/<dataset>`. The env var is what lets the same config
    run unchanged on Kaggle, where the data is mounted read-only elsewhere.
    """
    env = os.environ.get(f"SKINXPOP_ROOT_{dataset.upper()}")
    if env:
        return Path(env)
    root = (cfg.get("datasets", {}).get(dataset) or {}).get("root")
    if root:
        return repo_root() / root
    return resolve(cfg, "raw") / dataset


def image_path(cfg: dict[str, Any], rel_path: str) -> Path:
    """Absolute path of a `metadata.csv` row.

    `rel_path` is "<dataset>/<path within that dataset's root>", so the CSV is
    portable across machines even though the roots are not.
    """
    dataset, _, rest = str(rel_path).partition("/")
    return dataset_root(cfg, dataset) / rest


def save_yaml(obj: Any, path: str | Path, header: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        if header:
            fh.write(header if header.endswith("\n") else header + "\n")
        yaml.safe_dump(obj, fh, sort_keys=False, allow_unicode=True, default_flow_style=False)


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable short hash of a config dict, for run provenance."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root(), capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "no-git"
    except Exception:
        return "no-git"


def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def dedupe_runs(records: list[dict], key: str = "run_id") -> list[dict]:
    """Keep the last record per run_id, in first-seen order.

    `append_jsonl` appends unconditionally, which is right: the file is an
    append-only log and losing history would hide that a run was repeated.
    But a re-run of the same cell writes the same deterministic result twice,
    and a paired test over the result would then count one fold as two. That
    leaves the means unchanged and makes every p-value optimistic.

    So the log stays complete and the readers de-duplicate. A record without
    the key is kept, because dropping it would lose evidence.
    """
    out, pos = [], {}
    for r in records:
        k = r.get(key)
        if k is None:
            out.append(r)
        elif k in pos:
            out[pos[k]] = r
        else:
            pos[k] = len(out)
            out.append(r)
    return out


def load_logits(path) -> dict:
    """Read a logits npz from either writer, with labels as integer indices.

    `scripts/05_run_rq1.py` saves `y_true` as the raw label STRINGS, because
    sklearn's classes are strings. `src/skinxpop/train.py` saves integer
    indices, because a torch loss needs them. Both are correct locally and
    the two are incompatible, so Phase J normalises here rather than in every
    reader: whatever a run wrote, this returns indices into `classes`.

    allow_pickle is required because a pandas object column lands in the file
    as an object array. These files are written by this repository, so that
    is not a trust boundary.
    """
    import numpy as np

    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    classes = [str(c) for c in out.get("classes", [])]

    def as_index(y):
        y = np.asarray(y)
        if y.size == 0:
            return y.astype(np.int64)
        if np.issubdtype(y.dtype, np.integer):
            return y.astype(np.int64)
        if not classes:
            raise ValueError(f"{path} has non-integer labels and no classes")
        pos = {c: i for i, c in enumerate(classes)}
        missing = sorted({str(v) for v in y} - set(pos))
        if missing:
            raise ValueError(f"{path}: labels absent from classes: {missing}")
        return np.array([pos[str(v)] for v in y], dtype=np.int64)

    for key in list(out):
        if key in ("y_true", "val_y") or re.fullmatch(r"kshot\d+_y", key):
            out[key] = as_index(out[key])
    out["classes"] = np.array(classes)
    for key in ("groups", "image_ids", "val_groups"):
        if key in out:
            out[key] = np.asarray(out[key]).astype(str)
    return out
