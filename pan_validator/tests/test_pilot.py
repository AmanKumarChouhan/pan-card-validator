import json
from types import SimpleNamespace

import numpy as np
import pytest

from pan_validator import quality
from pan_validator.calibrate import fit
from pan_validator.generate_mock_batch import generate
from pan_validator.models.open_models import calibrated_probabilities
from pan_validator.pilot import check_models, review
from pan_validator.resident import Resident
from pan_validator.schema import BatchError


def test_calibration_direction_and_bounds():
    raw = np.array([[1., 0.], [.5, .5], [0., 1.]])
    for aligned in (True, False):
        result = calibrated_probabilities(raw, aligned=aligned)
        np.testing.assert_allclose(result.sum(axis=1), 1)
        assert np.isfinite(result).all()
        assert 0 <= result[0, 1] < result[1, 1] < .5 < result[2, 1] <= 1
    assert fit(np.array([-1., 1.]), np.array([False, True]))[0] > 0
    assert quality.STANDARD == (55, 230, 80)
    assert quality.PILOT == (40, 215, 50)


def test_pilot_review(tmp_path):
    check_models()
    root = generate(tmp_path / "BATCH_UNIT", 4, packed=True, valid_only=True)
    out = tmp_path / "out"
    with Resident("cpu", pilot=True) as engine:
        with pytest.raises(BatchError, match="PILOT_INPUT"):
            review(engine, root, out, None)
        assert not list(out.iterdir())
        with pytest.raises(BatchError, match="INVALID_REVIEW_OUTPUT"):
            review(engine, root, root / "review", None)
        # Exercise the offline input schema using only generated test data.
        control = root / "manifest.json"
        manifest = json.loads(control.read_text())
        manifest.pop("synthetic")
        control.write_text(json.dumps(manifest))
        result = review(engine, root, out, None)
        assert result["rows"] == 4 and result["mode"] == "review_only"
        assert result["providers"] == ["CPUExecutionProvider"] * 2
        folder = out / result["job"]
        assert {p.name for p in folder.iterdir()} == {
            "pending_review.csv", "quarantine_report.csv", "summary.json"}
        assert "PAN_NUMBER" not in (folder / "summary.json").read_text()


def test_failure_removes_incomplete_review(tmp_path):
    def fail(source, stage, names):
        stage.mkdir()
        (stage / "clean_batch.csv").touch()
        raise BatchError("failure")
    with pytest.raises(BatchError, match="failure"):
        review(SimpleNamespace(review=fail), tmp_path / "in", tmp_path / "out", None)
    assert not list((tmp_path / "out").iterdir())
