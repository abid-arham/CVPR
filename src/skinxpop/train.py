"""Resumable fine-tuning loop (CLAUDE.md Phase 3.2).

A Kaggle session ends at twelve hours, and the sessions driving this project
have already been killed five times mid-run. So resume is not a convenience
here, it is the contract. And resume is where training loops go quietly wrong:
a checkpoint that restores only the weights restarts the cosine schedule from
its first step and resets the early-stopping counter. The run then completes,
reports a healthy curve, and is wrong. `_snapshot` and `_restore` therefore
carry the epoch, the optimiser, the scheduler, the gradient scaler, the best
score so far and the patience counter, and a resume into a different class
order raises instead of guessing.

Two more rules from CLAUDE.md are enforced rather than trusted:

* Early stopping reads **validation** macro-F1. Test data touches nothing
  until the final evaluation, which happens once, from `best.pt`.
* The final evaluation writes val and test logits to
  `results/logits/<run_id>.npz`, in the same schema `05_run_rq1.py` writes, so
  Phase J reads one format for the probe and the CNNs and never retrains.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .eval.metrics import compute_metrics
from .utils.device import get_device


@dataclass
class TrainConfig:
    epochs: int = 15
    lr_head: float = 3.0e-4
    lr_backbone: float = 1.0e-4
    wd: float = 1.0e-2
    patience: int = 4
    amp: bool = True
    grad_clip: float = 5.0
    monitor: str = "macro_f1"


def _snapshot(epoch, model, opt, sched, scaler, best, best_epoch, bad, classes,
              cfg: TrainConfig) -> dict:
    return {"epoch": epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best": best, "best_epoch": best_epoch, "bad_epochs": bad,
            "classes": list(classes), "config": asdict(cfg)}


def _restore(path: Path, model, opt, sched, scaler, classes, device):
    """Load a checkpoint, or return the fresh-start state when absent."""
    import torch
    if not Path(path).exists():
        return 0, -np.inf, -1, 0
    ck = torch.load(path, map_location=device, weights_only=False)
    if list(ck.get("classes", [])) != list(classes):
        raise RuntimeError(
            f"{path} was trained on a different class order "
            f"({ck.get('classes')} vs {list(classes)}); a resume would "
            "silently mislabel every column of the saved logits")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    return ck["epoch"], ck["best"], ck["best_epoch"], ck["bad_epochs"]


def predict_logits(model, loader, n_rows: int, n_classes: int, device):
    """Logits placed by ROW INDEX, so worker order cannot shuffle them."""
    import torch
    model.eval()
    out = np.full((n_rows, n_classes), np.nan, dtype=np.float32)
    y = np.full(n_rows, -1, dtype=np.int64)
    with torch.no_grad():
        for x, yb, idx in loader:
            logits = model(x.to(device)).float().cpu().numpy()
            rows = idx.numpy()
            out[rows] = logits
            y[rows] = yb.numpy()
    if np.isnan(out).any():
        raise RuntimeError("some rows received no prediction")
    return out, y


def _epoch(model, loader, opt, loss_fn, scaler, device, grad_clip):
    import torch
    model.train()
    total, n = 0.0, 0
    use_amp = scaler is not None and scaler.is_enabled()
    for x, yb, _ in loader:
        x, yb = x.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = loss_fn(model(x), yb)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        total += loss.detach().item() * len(yb)
        n += len(yb)
    return total / max(n, 1)


def fit(model, loaders, frames, space, cfg: TrainConfig, run_id: str,
        ckpt_dir: Path, log_path: Path | None = None,
        device: str | None = None, resume: bool = True) -> dict:
    """Train, early-stop on validation macro-F1, then evaluate from best.pt.

    `loaders` and `frames` are keyed train/val/test. The frames supply
    `group_id` and `image_id` for the saved logits, by row index.
    """
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    from .data.dataset import class_weights
    from .models.cnn import param_groups

    device = device or get_device()
    model = model.to(device)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    opt = AdamW(param_groups(model, cfg.lr_head, cfg.lr_backbone),
                weight_decay=cfg.wd)
    sched = CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = bool(cfg.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    w = torch.tensor(class_weights(frames["train"], space), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    last, best_p = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    start, best, best_epoch, bad = (
        _restore(last, model, opt, sched, scaler, space.classes, device)
        if resume else (0, -np.inf, -1, 0))
    if start:
        print(f"  resumed {run_id} at epoch {start}, best={best:.4f}")

    history = []
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        loss = _epoch(model, loaders["train"][0], opt, loss_fn, scaler, device,
                      cfg.grad_clip)
        sched.step()

        vlog, vy = predict_logits(model, loaders["val"][0],
                                  len(frames["val"]), len(space), device)
        vm = compute_metrics(vy, vlog.argmax(1))
        score = vm[cfg.monitor]
        improved = score > best
        if improved:
            best, best_epoch, bad = score, epoch, 0
        else:
            bad += 1

        rec = {"run_id": run_id, "epoch": epoch, "train_loss": loss,
               "val_" + cfg.monitor: score,
               "val_balanced_accuracy": vm["balanced_accuracy"],
               "lr_head": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1),
               "best": best, "bad_epochs": bad}
        history.append(rec)
        print(f"  epoch {epoch:2d} loss={loss:.4f} val_{cfg.monitor}={score:.4f}"
              f"{'  *' if improved else ''} ({rec['seconds']}s)")
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

        snap = _snapshot(epoch + 1, model, opt, sched, scaler, best,
                         best_epoch, bad, space.classes, cfg)
        torch.save(snap, last)
        if improved:
            torch.save(snap, best_p)
        if bad >= cfg.patience:
            print(f"  early stop: no gain for {bad} epochs "
                  f"(best epoch {best_epoch})")
            break

    # The last epoch is not the best one. Evaluate the model we kept.
    if best_p.exists():
        ck = torch.load(best_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])

    result = {"run_id": run_id, "best_epoch": best_epoch,
              "best_val_" + cfg.monitor: float(best) if np.isfinite(best) else None,
              "epochs_run": len(history), "device": device, "amp": use_amp}
    vlog, vy = predict_logits(model, loaders["val"][0], len(frames["val"]),
                              len(space), device)
    tlog, ty = predict_logits(model, loaders["test"][0], len(frames["test"]),
                              len(space), device)
    result.update(compute_metrics(ty, tlog.argmax(1)))
    result["n_train"] = len(frames["train"])
    result["n_test"] = len(frames["test"])
    result["n_test_groups"] = int(frames["test"]["group_id"].nunique())
    result["history"] = history
    result["logits"] = {
        "logits": tlog, "y_true": ty,
        "groups": frames["test"]["group_id"].to_numpy().astype(str),
        "image_ids": frames["test"]["image_id"].to_numpy().astype(str),
        "classes": np.array(space.classes),
        "val_logits": vlog, "val_y": vy,
        "val_groups": frames["val"]["group_id"].to_numpy().astype(str),
    }
    return result


def save_logits(result: dict, path: Path) -> None:
    """Write the npz Phase J reads. Same keys as scripts/05_run_rq1.py."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result["logits"])
