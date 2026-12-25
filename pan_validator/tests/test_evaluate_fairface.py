"""Validate the evaluation math with generated inputs only."""
import hashlib
from datetime import date

import numpy as np
import pytest

from pan_validator.evaluate_fairface import PaddedSession, agreement, prepare, standalone
from pan_validator.generate_mock_batch import draw_asset
from pan_validator.media import load_index
from pan_validator.models.open_models import OpenModels
from pan_validator.rules import check_rows, load_batch


def test_evaluation_distinguishes_skips_from_disagreements():
    scores = agreement("FFMM", ["M", "F", "M", ""])
    assert scores["reference_then_output"] == {"FF": 1, "FM": 1, "MF": 0, "MM": 1}
    assert scores["agreement_pct"] == 66.667
    assert scores["matched_of_all_pct"] == 50
    assert scores["skipped"] == 1
    assert agreement("F", [""])["agreement_pct"] is None
    with pytest.raises(ValueError):
        agreement("FF", ["F"])


def test_fixed_batch_omits_padding():
    class Session:
        def run(self, names, inputs):
            assert names is None
            assert inputs["x"].shape == (4, 2)
            return [inputs["x"], inputs["x"] + 1]

    padded = PaddedSession(Session(), 4)
    for n in (1, 3, 4):
        inputs = np.arange(2*n).reshape(n, 2)
        first, second = padded.run(None, {"x": inputs})
        np.testing.assert_array_equal(first, inputs)
        np.testing.assert_array_equal(second, inputs+1)
    with pytest.raises(ValueError):
        padded.run(None, {"x": np.zeros((5, 2))})


def test_evaluation_fixture_and_full_coverage(tmp_path):
    sample = [("mock", n, "M", draw_asset(n, True, 0)) for n in range(3)]
    index = prepare(tmp_path, sample)
    manifest, df = load_batch(tmp_path)
    assert manifest.get("evaluation_only") and not manifest.get("synthetic")
    assert load_index(tmp_path, manifest) == index
    assert check_rows(df, "EVAL", date.today())["_errors"].to_list() == [""]*3
    packed = (tmp_path / "media.pack").read_bytes()
    for name, (pos, size) in index.items():
        assert hashlib.sha256(packed[pos:pos+size]).hexdigest() == manifest["media_sha256"][name]
    engine = OpenModels(batch_size=2)
    summary, (counts, genders) = standalone(engine, tmp_path, index, "MMM")
    _, parallel = standalone(engine, tmp_path, index, "MMM", prefetch=True)
    assert parallel == (counts, genders)
    assert len(counts) == len(genders) == summary["aligned_crop"]["classified"] == 3
    assert sum(summary[k] for k in ("no_face", "exactly_one", "multiple")) == 3
