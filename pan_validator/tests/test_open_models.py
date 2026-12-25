"""Regression tests for the bundled detector, input convention and probability order."""
from types import SimpleNamespace

import numpy as np
import pytest

from pan_validator.models import assess
from pan_validator.models.open_models import OpenModels, decode_yunet
from pan_validator.quality import Inspection, prepare_pair
from pan_validator.schema import BatchError


def heads():
    return [np.zeros((2, cells, width), np.float32)
            for width in (1, 1, 4) for cells in (256, 64, 16)]


def test_yunet_overlaps_and_batch_boundaries():
    data = heads()
    data[0][0, [17, 18], 0] = 1.
    data[3][0, [17, 18], 0] = .96
    data[6][0, 18, 0] = -1.
    data[0][1, 20, 0] = .99
    data[3][1, 20, 0] = .1
    assert list(decode_yunet(data, 2)) == [[[4., 4., 8., 8.]], []]
    with pytest.raises(BatchError):
        list(decode_yunet(data[:-1], 2))


def test_bgr_worker_input_matches_direct_path():
    rng = np.random.default_rng(7)
    pair = [rng.integers(0, 256, (h, 200, 3), np.uint8) for h in (200, 70)]
    expected = OpenModels._prepare(pair)
    actual = np.full_like(expected, 13)
    prepare_pair(pair, actual, bgr=True)
    np.testing.assert_array_equal(actual, expected)
    assert not actual[1, 45:].any()


def test_bundled_cpu_sessions():
    model = OpenModels()
    pair = (np.zeros((200, 200, 3), np.uint8), np.full((70, 200, 3), 255, np.uint8))
    samples = [Inspection(i, images=pair) for i in range(3)]
    results = model.predict(samples, stress=True)
    assert model.detected_images == 6 and model.classified_images == 3
    assert all(r.faces == 0 and not r.gender for r in results)
    assert model.face.get_providers()[0] == "CPUExecutionProvider"


@pytest.mark.parametrize("prob, label, expected", [
    ([.96, .04], "F", "WARN_GENDER_NAME_MISMATCH"),
    ([.89, .11], "F", ""),
    ([.03, .97], "M", ""),
])
def test_probabilities_are_not_softmaxed_twice(prob, label, expected):
    model = OpenModels.__new__(OpenModels)
    model.batch_size = 64
    model.classified_images = 0
    model.detect = lambda *_: [[(0, 0, 100, 100)], []]
    model.classifier = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="bgr", shape=["B", 62, 62, 3])],
        run=lambda *_: [np.array([prob], np.float32)])
    image = np.zeros((200, 200, 3), np.uint8)
    result, = model.predict([Inspection(0, images=(image, image))])
    assert result.gender == label and result.conf == pytest.approx(max(prob))
    code, _ = assess(result, "TEST", {"TEST": {"gender": "M", "conf": .98}})
    assert code == expected
