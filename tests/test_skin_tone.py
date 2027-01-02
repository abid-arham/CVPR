import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "tone", Path(__file__).resolve().parents[1] / "scripts/14_skin_tone.py")
tone = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tone)


def test_patient_tone():
    f = lambda *x: tone.patient_tone(pd.Series(x))
    assert f("FST 3", "FST 5", "FST 3") == "FST 3"
    assert f("FST 3", "FST 5") == "FST 5"          # tie: the darker one
    assert f("", "FST 4") == "FST 4" and f("", "") == ""
