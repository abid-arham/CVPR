"""timm backbones with a fresh head (CLAUDE.md Phase 3.1).

Two small models, chosen for a reason the design depends on: this project
needs *many* runs, not one large model. RQ1 alone is 2 models x 2 split kinds
x 5 folds x 2 seeds per dataset, and RQ2 multiplies that by direction and by
k. A model that trains in minutes on a T4 is what makes that matrix fit in a
weekly quota.

`param_groups` is the part worth reading. CLAUDE.md asks for 3e-4 on the head
and 1e-4 on the backbone. Without an explicit split those two numbers are
decoration, because one optimiser group would apply a single rate to
everything. The function also asserts that the two groups cover every
trainable parameter exactly once: a parameter silently left out of both would
simply never train.
"""
from __future__ import annotations

MODELS = ("mobilenetv3_large_100", "efficientnet_b0")


def build_model(name: str, n_classes: int, pretrained: bool = True,
                drop_rate: float = 0.0):
    """An ImageNet-pretrained backbone with a new classifier of `n_classes`.

    `drop_rate` is dropout before the classifier. Both backbones ship with it
    at 0.0, so without this argument there is no dropout anywhere in the
    network -- only the 46 or 49 BatchNorm layers, which stabilise training
    but do not regularise it the same way.

    It defaults to 0.0 so the runs already on disk stay reproducible. Raising
    it changes the recipe, and a changed recipe must not be mixed into one
    table; `recipe_tag` keeps the two apart.
    """
    import timm
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be at least 2, got {n_classes}")
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
    return timm.create_model(name, pretrained=pretrained,
                             num_classes=n_classes, drop_rate=drop_rate)


def recipe_tag(drop_rate: float = 0.0, aug: str = "mild") -> str:
    """A short suffix naming a non-baseline training recipe.

    The baseline returns "" so every run_id already on disk keeps its name and
    Phase H's skip-if-done check still recognises it. Any other recipe gets a
    distinct suffix, so a regularised run writes its own logits file instead
    of overwriting a baseline one and quietly mixing two recipes in one table.
    """
    if drop_rate == 0.0 and aug == "mild":
        return ""
    return f"_d{int(round(drop_rate * 100)):02d}{aug[0]}"


def head_parameter_ids(model) -> set[int]:
    """Identity of every parameter in the classifier.

    `get_classifier()` is timm's own accessor, so this keeps working across
    backbones whose head attribute is named differently. MobileNetV3's
    `conv_head` stays in the backbone group deliberately: it carries
    pretrained weights, and only the new Linear layer is randomly initialised.
    """
    return {id(p) for p in model.get_classifier().parameters()}


def param_groups(model, lr_head: float, lr_backbone: float) -> list[dict]:
    """Two optimiser groups: the new head fast, the pretrained body slow."""
    head_ids = head_parameter_ids(model)
    head, backbone = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (head if id(p) in head_ids else backbone).append(p)

    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    if len(head) + len(backbone) != trainable:
        raise RuntimeError(
            f"parameter groups cover {len(head) + len(backbone)} of "
            f"{trainable} trainable tensors; some would never train")
    if not head:
        raise RuntimeError("no classifier parameters found")

    groups = [{"params": head, "lr": lr_head, "name": "head"}]
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone, "name": "backbone"})
    return groups


def freeze_backbone(model, frozen: bool = True) -> int:
    """Head-only mode for RQ2's k-shot arm. Returns the number frozen.

    CLAUDE.md Phase 5.2 compares head-only adaptation against the full
    network at a tenth of the learning rate. This is the first of the two.
    """
    head_ids = head_parameter_ids(model)
    n = 0
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad_(not frozen)
            n += int(frozen)
    return n


def count_parameters(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
