"""Config loading, JSONL run logging and small path helpers."""
from __future__ import annotations

import hashlib
import json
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
