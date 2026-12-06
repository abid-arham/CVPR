"""Propose a shared-label mapping from raw diagnosis strings.

Conservative by design: it only groups labels whose normalised forms match
exactly or whose fuzzy similarity is high AND which share a clinical keyword.
Everything else goes to `unmapped:` for the user to decide (CLAUDE.md §1.4).
Merging clinically different diseases to inflate class overlap is forbidden.
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

FUZZY_THRESHOLD = 0.88

# Canonical clinical anchors. A pair of labels is only merged if they agree on
# the anchor they match, so e.g. "contact dermatitis" never merges into
# "atopic dermatitis" on shared-substring similarity alone.
ANCHORS: dict[str, list[str]] = {
    "eczema":                ["eczema", "eczematous"],
    "atopic_dermatitis":     ["atopic dermatitis", "atopic eczema"],
    "contact_dermatitis":    ["contact dermatitis", "allergic contact", "irritant contact"],
    "seborrheic_dermatitis": ["seborrheic dermatitis", "seborrhoeic dermatitis", "seborrheic eczema"],
    "scabies":               ["scabies", "scabietic"],
    # Site-specific. A bare "tinea" anchor would fold Tinea Cruris (545 images),
    # Faciei (137), Capitis (32) and Versicolor (78) into tinea_corporis and
    # inflate the shared class ~4x. These are distinct presentations on
    # different body sites, and SkinDisNet's class is specifically corporis.
    "tinea_corporis":        ["tinea corporis"],
    "tinea_cruris":          ["tinea cruris"],
    "tinea_faciei":          ["tinea faciei"],
    "tinea_capitis":         ["tinea capitis"],
    "tinea_pedis":           ["tinea pedis"],
    "tinea_manuum":          ["tinea manuum"],
    "tinea_versicolor":      ["tinea versicolor", "pityriasis versicolor"],
    "vitiligo":              ["vitiligo"],
    "psoriasis":             ["psoriasis", "psoriatic"],
    "acne":                  ["acne", "acne vulgaris"],
    "urticaria":             ["urticaria", "hives"],
    "lichen_planus":         ["lichen planus"],
    "melasma":               ["melasma", "chloasma"],
    "alopecia":              ["alopecia"],
    "wart":                  ["wart", "verruca"],
    "herpes_zoster":         ["herpes zoster", "shingles"],
    "leprosy":               ["leprosy", "hansen"],
}

# More specific anchors must win over the generic ones they contain.
_ANCHOR_ORDER = [
    "atopic_dermatitis", "contact_dermatitis", "seborrheic_dermatitis",
    "tinea_corporis", "tinea_cruris", "tinea_faciei", "tinea_capitis",
    "tinea_pedis", "tinea_manuum", "tinea_versicolor",
    "lichen_planus", "herpes_zoster",
    "eczema", "scabies", "vitiligo", "psoriasis", "acne", "urticaria",
    "melasma", "alopecia", "wart", "leprosy",
]


def normalise(label: str) -> str:
    s = str(label).lower().strip()
    s = re.sub(r"[_\-/]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def match_anchor(label: str) -> str | None:
    """Return the most specific anchor whose phrase appears in the label."""
    norm = normalise(label)
    for key in _ANCHOR_ORDER:
        for phrase in ANCHORS[key]:
            if phrase in norm:
                return key
    return None


def propose(labels_by_dataset: dict[str, dict[str, int]]) -> dict:
    """labels_by_dataset: {dataset: {label_raw: count}} -> proposed mapping dict."""
    # anchor -> dataset -> [raw labels]
    grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    unmapped: dict[str, list[dict]] = defaultdict(list)

    for dataset, counts in labels_by_dataset.items():
        for raw, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            anchor = match_anchor(raw)
            if anchor is None:
                anchor = _fuzzy_anchor(raw)
            if anchor is not None:
                grouped[anchor][dataset].append(raw)
            else:
                unmapped[dataset].append({"label_raw": raw, "n_images": int(n)})

    # Keep only anchors present in >= 2 datasets; a single-dataset anchor is not
    # a *shared* class, so it belongs in unmapped for the user to judge.
    shared_classes: dict[str, dict[str, list[str]]] = {}
    for anchor, per_ds in sorted(grouped.items()):
        if len(per_ds) >= 2:
            shared_classes[anchor] = {ds: sorted(v) for ds, v in sorted(per_ds.items())}
        else:
            for ds, raws in per_ds.items():
                for raw in raws:
                    unmapped[ds].append({
                        "label_raw": raw,
                        "n_images": int(labels_by_dataset[ds][raw]),
                        "note": f"matched '{anchor}' but only in this dataset",
                    })

    return {
        "status": "proposed",
        "shared_classes": shared_classes,
        "unmapped": {ds: sorted(v, key=lambda d: -d["n_images"])
                     for ds, v in sorted(unmapped.items())},
    }


def _fuzzy_anchor(raw: str) -> str | None:
    """Fuzzy fallback: near-miss spellings of an anchor phrase."""
    norm = normalise(raw)
    best, best_score = None, 0.0
    for key in _ANCHOR_ORDER:
        for phrase in ANCHORS[key]:
            score = difflib.SequenceMatcher(None, norm, phrase).ratio()
            if score > best_score:
                best, best_score = key, score
    return best if best_score >= FUZZY_THRESHOLD else None


def to_label_shared(label_raw: str, mapping: dict) -> str:
    """Map one raw label to its shared class using an APPROVED mapping."""
    norm = normalise(label_raw)
    for shared, per_ds in (mapping.get("shared_classes") or {}).items():
        for raws in per_ds.values():
            if any(normalise(r) == norm for r in raws):
                return shared
    return ""


def is_approved(mapping: dict) -> bool:
    return str(mapping.get("status", "")).strip().lower() == "approved"
