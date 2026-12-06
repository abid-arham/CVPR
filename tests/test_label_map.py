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
                 "x_brightness"]:
        assert is_augmented_name(stem), stem
    for stem in ["img_001", "IMG20230101", "patient_12_lesion_2", "augustine_case"]:
        assert not is_augmented_name(stem), stem


def test_trailing_index_is_not_an_augmentation_marker():
    """SkinDisNet names its ORIGINALS "AD (1).jpg".

    Treating a trailing " (n)" as an augmentation marker flagged all 1,710
    source photographs as generated copies.
    """
    from skinxpop.data.loaders import is_augmented, is_augmented_name
    for stem in ["scan (1)", "AD (1)", "CD (459)"]:
        assert not is_augmented_name(stem), stem
        assert not is_augmented("skindisnet", stem), stem


def test_per_dataset_augmentation_rules():
    from skinxpop.data.loaders import is_augmented, source_stem

    # SkinDisNet: "_01".."_07" suffixes are the 7 generated copies per source.
    assert is_augmented("skindisnet", "AD (1)_03")
    assert source_stem("skindisnet", "AD (1)_03") == "AD (1)"
    # A source image maps to itself.
    assert source_stem("skindisnet", "AD (1)") == "AD (1)"
    # "_08" is outside the documented range, so it is not a known copy.
    assert not is_augmented("skindisnet", "AD (1)_08")

    # SkinDiseaseBD: every labelled file is augmented; no source is recoverable.
    assert is_augmented("skindiseasebd", "aug_0_101063")
    assert source_stem("skindiseasebd", "aug_0_101063") == "aug_0_101063"
    # Its raw folder holds plain integers, which are not copies.
    assert not is_augmented("skindiseasebd", "137")

    # DermaCon ships no augmented copies at all.
    for stem in ["IMG_0002", "IMG20241220161747", "IMG-0031-WA0007"]:
        assert not is_augmented("dermacon", stem), stem


def test_sidecar_delimiter_is_sniffed_not_assumed(tmp_path):
    """DermaCon's Dataverse file is named .tab but is comma-separated."""
    from skinxpop.data.loaders import _read_table
    f = tmp_path / "Skin_Metadata.tab"
    f.write_text("Image_name,Subject_ID,Disease_label\nIMG_0002.jpg,SUB00001,Eczema\n")
    df = _read_table(f)
    assert df is not None
    assert list(df.columns) == ["Image_name", "Subject_ID", "Disease_label"]
    assert df.iloc[0]["Subject_ID"] == "SUB00001"


def test_lookup_matches_name_stem_and_source():
    """The three join routes the three datasets actually need."""
    from pathlib import Path
    from skinxpop.data.loaders import _lookup
    index = {"img_0002.jpg": {"patient_id": "SUB1"},   # DermaCon: full filename
             "ad (1)": {"patient_id": "P_001"}}        # SkinDisNet: stem only
    assert _lookup(index, "dermacon", Path("IMG_0002.jpg"))["patient_id"] == "SUB1"
    assert _lookup(index, "skindisnet", Path("AD (1).jpg"))["patient_id"] == "P_001"
    # An augmented copy inherits its source photograph's patient.
    assert _lookup(index, "skindisnet", Path("AD (1)_05.jpg"))["patient_id"] == "P_001"
    assert _lookup(index, "dermacon", Path("nope.jpg")) == {}
