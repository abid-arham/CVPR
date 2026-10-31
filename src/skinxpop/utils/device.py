"""Device auto-detection: cuda -> mps -> cpu (CLAUDE.md §1.7)."""
from __future__ import annotations


def get_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device() -> str:
    dev = get_device()
    if dev == "cuda":
        import torch
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return dev
