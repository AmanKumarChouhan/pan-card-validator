"""Resident validation must not reuse the previous batch's images or output."""
import pytest
import numpy as np
from types import SimpleNamespace

from pan_validator import quality, resident
from pan_validator.models.onnx import LocalModels
from pan_validator.generate_mock_batch import generate
from pan_validator.models import Prediction
from pan_validator.schema import BatchError
from pan_validator.service import read, write


def test_atomic_messages(tmp_path):
    filename = tmp_path / "job.request"
    write(filename, {"action": "validate", "batch": "BATCH_ONE"})
    assert read(filename)["batch"] == "BATCH_ONE"
    assert list(tmp_path.iterdir()) == [filename]


@pytest.mark.parametrize("packed", [False, True])
def test_worker_matches_original_preprocessing(packed):
    spec = SimpleNamespace(name="pixels" if packed else "in", type="tensor(uint8)")
    model = SimpleNamespace(size=128, face=SimpleNamespace(get_inputs=lambda: [spec]))
    rng = np.random.default_rng(151)
    images = [rng.integers(0, 256, (height, 200, 3), dtype=np.uint8) for height in (200, 70)]
    expected = LocalModels._prepare(model, images)
    result = np.empty_like(expected)
    quality.prepare_pair(images, result)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name", ["../BATCH_ONE", "BATCH_../../escape", "BATCH_A/b", "C:/test"])
def test_path_limits(tmp_path, name):
    with pytest.raises(BatchError, match="INVALID_BATCH_PATH"):
        resident.batch_path(tmp_path, name)


def test_resident_switches_files_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setattr(resident, "FIXTURES", tmp_path)
    calls = []

    class MockSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Backend:
        def __init__(self, *args, **kwargs):
            self.face = self.classifier = MockSession()
            calls.append(1)

        def predict(self, samples, stress=False, prepared=None):
            if not stress:
                assert prepared.shape == (2 * len(samples), 128, 128, 3)
                self.detected_images += 2 * len(samples)
                self.classified_images += len(samples)
            return [Prediction(1, 0) for _ in samples]

    monkeypatch.setattr(resident, "OpenModels", Backend)
    first = generate(tmp_path / "BATCH_A", 20, packed=True)
    second = generate(tmp_path / "BATCH_B", 20, packed=True, valid_only=True)
    denied = generate(tmp_path / "BATCH_C", 1, packed=True)
    manifest = denied / "manifest.json"
    info = read(manifest)
    info["synthetic"] = False
    write(manifest, info)

    service = resident.Resident("cpu")
    service.workers = 2
    with service:
        a = service.validate(first.name, tmp_path / "first")
        assert a["clean"] == 14
        with pytest.raises(BatchError, match="SYNTHETIC_ONLY"):
            service.validate(denied.name, tmp_path / "denied")
        b = service.validate(second.name, tmp_path / "second")
        assert b["clean"] == 20 and b["detections"] == 40
        assert service.validate(first.name, tmp_path / "third")["flags"] == a["flags"]
        assert not (tmp_path / "denied").exists()
    assert len(calls) == 1
