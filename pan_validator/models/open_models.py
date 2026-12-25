"""Commercially licensed model alternatives. Both expect raw BGR uint8, NHWC."""
from pathlib import Path

import cv2
import numpy as np

from ..schema import BatchError
from . import Prediction
from .onnx import _run, _session

DIR = Path(__file__).parent / "permissive"
MODEL_SET = "YuNet 2023mar + Intel retail-0013"
SIZE = 128
SCORE = 0.85
NMS = 0.30


def decode_yunet(heads, batch):
    """Decode one anchor per cell at each of three strides, then suppress duplicates."""
    if len(heads) != 9:
        raise BatchError("ERR_MODEL_FORMAT")
    candidates = [[] for _ in range(batch)]
    for i, stride in enumerate((8, 16, 32)):
        side = SIZE // stride
        cls, obj, offsets = heads[i], heads[i+3], heads[i+6]
        if (cls.shape != (batch, side**2, 1) or obj.shape != cls.shape
                or offsets.shape != (batch, side**2, 4)):
            raise BatchError("ERR_MODEL_FORMAT")
        scores = np.sqrt(np.clip(cls[:, :, 0], 0, 1) * np.clip(obj[:, :, 0], 0, 1))
        ids, cells = np.where(scores >= SCORE)
        if not cells.size:
            continue
        rows, cols = np.divmod(cells, side)
        dx, dy, logw, logh = offsets[ids, cells].T
        width, height = stride * np.exp(logw), stride * np.exp(logh)
        boxes = np.column_stack(((cols+dx)*stride - width/2, (rows+dy)*stride - height/2,
                                 width, height))
        for b, box, score in zip(ids.tolist(), boxes.tolist(), scores[ids, cells].tolist()):
            candidates[b].append((box, score))
    for items in candidates:
        if not items:
            yield []
            continue
        boxes, scores = zip(*items)
        indices = cv2.dnn.NMSBoxes(list(boxes), list(scores), SCORE-1e-6, NMS)
        yield [boxes[int(i)] for i in np.asarray(indices).reshape(-1)]


class PaddedSession:
    """Use a single CUDA input shape. Discard every padding output."""

    def __init__(self, session, size):
        self.session = session
        self.size = size

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, names, inputs):
        (name, array), = inputs.items()
        n = len(array)
        if n == self.size:
            return self.session.run(names, inputs)
        if not 0 < n < self.size:
            raise ValueError("Invalid input size")
        batch = np.zeros((self.size, *array.shape[1:]), dtype=array.dtype)
        batch[:n] = array
        return [output[:n] for output in self.session.run(names, {name: batch})]


def calibrated_probabilities(probabilities, *, aligned=False):
    """Frozen logistic fit on the 203 calibration photos, see calibration.json."""
    scale, bias = (.776524, -.90044) if aligned else (1.016234, -1.05303)
    female, male = np.clip(probabilities.astype(np.float32), 1e-6, 1).T
    adjusted = 1 / (1 + np.exp(-(scale*np.log(male/female) + bias)))
    return np.column_stack((1-adjusted, adjusted))


class OpenModels:
    calibrated = False
    def __init__(self, *, cuda=False, batch_size=64, cpu_threads=4, classify=True):
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        suffix = "_fp16.onnx" if cuda else "_fp32.onnx"
        self.batch_size = batch_size
        detector = DIR / ("yunet128" + suffix)
        classifier = DIR / ("retail62" + suffix)
        if not detector.is_file() or (classify and not classifier.is_file()):
            raise BatchError("ERR_MODEL_MISSING")
        self.face = _session(detector, provider, cpu_threads)
        self.classifier = _session(classifier, provider, cpu_threads) if classify else None
        self.detected_images = self.classified_images = 0

    @staticmethod
    def _prepare(images):
        batch = np.zeros((len(images), SIZE, SIZE, 3), np.uint8)
        for dst, image in zip(batch, images):
            h, w = image.shape[:2]
            factor = SIZE / max(h, w)
            height, width = round(h*factor), round(w*factor)
            cv2.resize(image, (width, height), dst=dst[:height, :width])
        return batch

    def detect(self, images, prepared=None):
        detected = []
        for used, total, heads in _run(self.face, images, self._prepare, self.batch_size, prepared):
            self.detected_images += used
            for boxes, image in zip(decode_yunet(heads, total), images[len(detected):][:used]):
                h, w = image.shape[:2]
                scale = max(h, w) / SIZE
                clipped = []
                for x, y, bw, bh in boxes:
                    x1, y1 = max(0, int(x*scale)), max(0, int(y*scale))
                    x2, y2 = min(w, round((x+bw)*scale)), min(h, round((y+bh)*scale))
                    if x1 < x2 and y1 < y2:
                        clipped.append((x1, y1, x2, y2))
                detected.append(clipped)
        return detected

    @staticmethod
    def _crop(images):
        dst = np.empty((len(images), 62, 62, 3), np.uint8)
        for source, target in zip(images, dst):
            cv2.resize(source, (62, 62), dst=target)
        return dst

    def predict(self, samples, *, stress=False, prepared=None):
        boxes = self.detect([im for sample in samples for im in sample.images], prepared)
        results, crops, indices = [], [], []
        for i, sample in enumerate(samples):
            photo, sig = boxes[2*i:2*i+2]
            results.append(Prediction(len(photo), len(sig)))
            if self.classifier and len(photo) == 1 and not sig:
                x1, y1, x2, y2 = photo[0]
                crops.append(sample.images[0][y1:y2, x1:x2])
                indices.append(i)
            elif self.classifier and stress:
                crops.append(sample.images[0])
                indices.append(None)
        positions = iter(indices)
        if crops:
            for used, total, outputs in _run(self.classifier, crops, self._crop, self.batch_size):
                probabilities, = outputs
                if probabilities.shape != (total, 2):
                    raise BatchError("ERR_MODEL_FORMAT")
                if (probabilities.min() < 0 or probabilities.max() > 1
                        or not np.allclose(probabilities.sum(axis=1), 1, atol=.002)):
                    raise BatchError("ERR_MODEL_OUTPUT")
                self.classified_images += used
                if self.calibrated:
                    probabilities = calibrated_probabilities(probabilities)
                # Intel's prob output already contains probabilities in female, male order.
                for female, male in probabilities[:used].tolist():
                    pos = next(positions)
                    if pos is not None:
                        results[pos] = Prediction(1, 0, "M" if male > female else "F", max(male, female))
        return results
