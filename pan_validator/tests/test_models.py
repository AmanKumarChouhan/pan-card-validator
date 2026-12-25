"""Exercise tensor preparation, decoding, NMS and batching without a weight download."""
from types import SimpleNamespace

import numpy as np
import pytest

from pan_validator.models import onnx
from pan_validator.quality import Inspection
from pan_validator.schema import BatchError


class Session:
    def __init__(self, detector, fixed):
        self.detector, self.fixed, self.calls = detector, fixed, []

    def get_inputs(self):
        return [SimpleNamespace(shape=[self.fixed, 3, 32, 32], name="data")]

    def run(self, outputs, inputs):
        batch = inputs["data"]
        n = len(batch)
        self.calls.append(n)
        assert batch.dtype == np.float32 and batch.shape[1:] == (3, 32, 32)
        if self.fixed:
            assert n == self.fixed
        if not self.detector:
            logits = np.zeros((n, 18), dtype=np.float32)
            logits[:, 8] = 4.0
            return [logits]
        scores = [np.zeros((n, count, 1), dtype=np.float32) for count in (32, 8, 2)]
        boxes = [np.ones((n, count, 4), dtype=np.float32) for count in (32, 8, 2)]
        # A pair of overlapping predictions per light photo must collapse to one.
        scores[0][batch[:, 0, 0, 0] > 0, 20:22, 0] = .97
        heads = scores + boxes
        return [x[0] for x in heads] if self.fixed == 1 else heads


@pytest.mark.parametrize("fixed", [None, 1, 4])
def test_end_to_end_adapter(monkeypatch, fixed):
    face = Session(True, fixed)
    classifier = Session(False, fixed)
    sessions = iter([face, classifier])
    monkeypatch.setattr(onnx, "_session", lambda *_: next(sessions))
    engine = onnx.LocalModels("face", "classifier", batch_size=4)
    photo = np.full((200, 200, 3), 200, np.uint8)
    sig = np.zeros((70, 200, 3), np.uint8)
    predictions = engine.predict([Inspection(i, images=(photo, sig)) for i in range(3)])
    assert len(predictions) == 3
    for result in predictions:
        assert result.faces == 1 and result.signature_faces == 0
        assert result.gender == "F" and result.conf > .90
    assert face.calls == {None: [4, 2], 1: [1]*6, 4: [4, 4]}[fixed]
    assert classifier.calls == {None: [3], 1: [1]*3, 4: [4]}[fixed]


def test_bad_model_output_aborts():
    with pytest.raises(BatchError, match="ERR_MODEL_FORMAT"):
        list(onnx._decode([np.zeros((1, 2, 3))]*6, 1, 32))


class PackedSession(Session):
    def get_inputs(self):
        size = 32 if self.detector else 96
        return [SimpleNamespace(shape=["B", size, size, 3], name="pixels", type="tensor(uint8)")]

    def get_outputs(self):
        return [SimpleNamespace(shape=["B", 3])]

    def run(self, outputs, inputs):
        images = inputs["pixels"]
        assert images.dtype == np.uint8
        if self.detector:
            # Red BGR test patch must become red RGB in channel zero.
            return super().run(outputs, {"data": images.transpose(0, 3, 1, 2).astype(np.float32)})
        assert images.shape[1:] == (96, 96, 3)
        self.calls.append(len(images))
        return np.tile(np.array([[4, 0, 57]], np.float32), (len(images), 1)),


def test_packed_inputs_and_stress_never_rescue_rejections(monkeypatch):
    detector, classifier = PackedSession(True, None), PackedSession(False, None)
    sessions = iter([detector, classifier])
    monkeypatch.setattr(onnx, "_session", lambda *_: next(sessions))
    engine = onnx.LocalModels("face", "attribute", batch_size=4)
    photo = np.zeros((200, 200, 3), np.uint8)
    photo[:, :, 2] = 160
    sig = np.zeros((70, 200, 3), np.uint8)
    samples = [Inspection(0, images=(photo, sig)), Inspection(1, images=(photo*0, sig))]
    normal = engine.predict(samples)
    assert normal[0].gender == "F" and normal[0].conf > .9
    assert normal[1].faces == 0 and not normal[1].gender
    assert engine.predict(samples, stress=True) == normal
    assert engine.detected_images == 8 and engine.classified_images == 3
    assert classifier.calls == [1, 2]
