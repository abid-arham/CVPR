"""The label-map proposer must not merge clinically distinct diseases."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinxpop.data import label_map as lm


def test_normalise():
    assert lm.normalise("Atopic_Dermatitis") == "atopic dermatitis"
    assert lm.normalise("Tinea  Corporis (Ringworm)") == "tinea corporis ringworm"


def test_specific_anchor_beats_generic():
    # "contact dermatitis" must not fall into eczema/atopic just by substring.
    assert lm.match_anchor("Allergic contact dermatitis") == "contact_dermatitis"
    assert lm.match_anchor("Atopic dermatitis") == "atopic_dermatitis"
    assert lm.match_anchor("Seborrheic Dermatitis") == "seborrheic_dermatitis"
    assert lm.match_anchor("Eczema") == "eczema"


def test_distinct_diseases_stay_separate():
    labels = {
        "skindisnet": {"Atopic Dermatitis": 10, "Contact Dermatitis": 10,
                       "Seborrheic Dermatitis": 10},
        "skindiseasebd": {"Contact Dermatitis": 10, "Eczema": 10},
    }
    prop = lm.propose(labels)
    shared = prop["shared_classes"]
    # The only class present in both datasets is contact dermatitis.
    assert set(shared) == {"contact_dermatitis"}
    assert shared["contact_dermatitis"]["skindisnet"] == ["Contact Dermatitis"]
    assert shared["contact_dermatitis"]["skindiseasebd"] == ["Contact Dermatitis"]
    # Single-dataset matches are surfaced, not quietly merged.
    unmapped_labels = {d["label_raw"] for v in prop["unmapped"].values() for d in v}
    assert {"Atopic Dermatitis", "Eczema", "Seborrheic Dermatitis"} <= unmapped_labels


def test_proposal_is_never_auto_approved():
    assert lm.propose({"a": {"Eczema": 1}, "b": {"Eczema": 1}})["status"] == "proposed"
    assert not lm.is_approved({"status": "proposed"})
    assert lm.is_approved({"status": "approved"})


def test_to_label_shared_roundtrip():
    mapping = {"status": "approved",
               "shared_classes": {"scabies": {"ds1": ["Scabies"], "ds2": ["scabies "]}}}
    assert lm.to_label_shared("SCABIES", mapping) == "scabies"
    assert lm.to_label_shared("Vitiligo", mapping) == ""


def test_augmented_filename_detection():
    from skinxpop.data.loaders import is_augmented_name
    for stem in ["img_001_aug3", "aug_img_001", "photo_rotated", "photo_flip2",
                 "x_brightness", "scan (1)"]:
        assert is_augmented_name(stem), stem
    for stem in ["img_001", "IMG20230101", "patient_12_lesion_2", "augustine_case"]:
        assert not is_augmented_name(stem), stem
