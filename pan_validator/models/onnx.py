"""SCRFD detector, optional two-logit, FairFace or InsightFace classifier."""
import os
from pathlib import Path
import cv2
import numpy as np

from ..schema import BatchError
from . import Prediction


_cuda_dirs = []


def _cuda_paths():
    if os.name == "nt" and os.environ.get("CUDA_PATH") and not _cuda_dirs:
        root = Path(os.environ["CUDA_PATH"]) / "bin"
        for path in (root, root / "x64"):
            if path.is_dir():
                _cuda_dirs.append(os.add_dll_directory(str(path)))
                os.environ["PATH"] = str(path) + os.pathsep + os.environ["PATH"]


def _session(path, provider, threads=2):
    import onnxruntime as ort

    if provider not in ort.get_available_providers():
        raise BatchError("ERR_PROVIDER_UNAVAILABLE")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    options.log_severity_level = 3
    providers = [provider]
    if provider == "CUDAExecutionProvider":
        _cuda_paths()
        providers = [(provider, {"cudnn_conv_algo_search": "HEURISTIC"})]
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if session.get_providers()[0] != provider:
        raise BatchError("ERR_PROVIDER_UNAVAILABLE")
    session.disable_fallback()
    return session


def _size(session, default):
    shape = session.get_inputs()[0].shape
    if _packed(session):
        shape = [shape[0], shape[3], shape[1], shape[2]]
    if len(shape) != 4 or shape[1] != 3:
        raise BatchError("ERR_MODEL_FORMAT")
    h, w = [x if isinstance(x, int) and x > 0 else default for x in shape[2:]]
    if h != w or h % 32:
        raise BatchError("ERR_MODEL_FORMAT")
    return h


def _packed(session):
    spec = session.get_inputs()[0]
    return spec.name == "pixels" and getattr(spec, "type", "") == "tensor(uint8)"


def _run(session, images, prepare, limit, prepared=None):
    """Pad the last fixed-size batch. Never silently reshape a non-batched export."""
    spec = session.get_inputs()[0]
    fixed = spec.shape[0] if isinstance(spec.shape[0], int) else 0
    step = fixed or limit
    for start in range(0, len(images), step):
        part = images[start:start+step]
        batch = prepare(part) if prepared is None else prepared[start:start+step]
        if fixed and len(part) < fixed:
            batch = np.pad(batch, ((0, fixed-len(part)), (0, 0), (0, 0), (0, 0)))
        outputs = session.run(None, {spec.name: batch})
        if any(not np.isfinite(x).all() for x in outputs):
            raise BatchError("ERR_MODEL_OUTPUT")
        yield len(part), len(batch), outputs


def _decode(outputs, batch, size):
    if len(outputs) not in (6, 9):
        raise BatchError("ERR_MODEL_FORMAT")
    candidates = [[] for _ in range(batch)]
    for i, stride in enumerate((8, 16, 32)):
        grid = size // stride
        n = 2 * grid * grid
        scores, offsets = outputs[i], outputs[i+3]
        if batch == 1 and scores.ndim == 2:
            scores, offsets = scores[None], offsets[None]
        if scores.shape != (batch, n, 1) or offsets.shape != (batch, n, 4):
            raise BatchError("ERR_MODEL_FORMAT")
        if scores.min() < 0 or scores.max() > 1:
            raise BatchError("ERR_MODEL_OUTPUT")
        batch_ids, anchors = np.where(scores[:, :, 0] >= 0.50)
        if not anchors.size:
            continue
        y, x = np.divmod(anchors // 2, grid)
        left, top, right, bottom = (offsets[batch_ids, anchors] * stride).T
        boxes = np.column_stack((x*stride - left, y*stride - top, left + right, top + bottom))
        for b, box, score in zip(batch_ids.tolist(), boxes.tolist(),
                                 scores[batch_ids, anchors, 0].tolist()):
            if box[2] > 0 and box[3] > 0:
                candidates[b].append((box, score))
    for items in candidates:
        if not items:
            yield []
            continue
        boxes, scores = zip(*items)
        keep = cv2.dnn.NMSBoxes(list(boxes), list(scores), 0.49, 0.4)
        yield [boxes[int(k)] for k in np.asarray(keep).reshape(-1)]


class LocalModels:
    def __init__(self, detector, classifier=None, cuda=False, batch_size=32, cpu_threads=None):
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        self.batch_size = batch_size
        options = {} if cpu_threads is None else {"threads": cpu_threads}
        self.face = _session(detector, provider, **options)
        self.size = _size(self.face, 320)
        self.classifier = _session(classifier, provider, **options) if classifier else None
        self.insight = False
        self.detected_images = self.classified_images = 0
        if self.classifier:
            self.crop_size = _size(self.classifier, 224)
            self.insight = self.crop_size == 96 and self.classifier.get_outputs()[0].shape[-1] == 3

    def _prepare(self, images):
        canvas = np.zeros((len(images), self.size, self.size, 3), dtype=np.uint8)
        for dst, image in zip(canvas, images):
            h, w = image.shape[:2]
            scale = self.size / max(h, w)
            width, height = round(w*scale), round(h*scale)
            cv2.resize(image, (width, height), dst=dst[:height, :width])
        if _packed(self.face):
            flat = canvas.reshape(-1, self.size, 3)
            return cv2.cvtColor(flat, cv2.COLOR_BGR2RGB).reshape(canvas.shape)
        return cv2.dnn.blobFromImages(canvas, 1/128, mean=(127.5,)*3, swapRB=True)

    def _detect(self, images, prepared=None):
        detected = []
        for used, total, outputs in _run(self.face, images, self._prepare, self.batch_size, prepared):
            self.detected_images += used
            decoded = list(_decode(outputs, total, self.size))
            for boxes, image in zip(decoded[:used], images[len(detected):]):
                h, w = image.shape[:2]
                scale = max(h, w) / self.size
                clipped = []
                for x, y, bw, bh in boxes:
                    x1, y1 = max(int(x*scale), 0), max(int(y*scale), 0)
                    x2, y2 = min(round((x+bw)*scale), w), min(round((y+bh)*scale), h)
                    if x1 < x2 and y1 < y2:
                        clipped.append((x1, y1, x2, y2))
                detected.append(clipped)
        return detected

    def _crop(self, images):
        size = (self.crop_size, self.crop_size)
        if _packed(self.classifier):
            canvas = np.empty((len(images), *size, 3), np.uint8)
            for dst, image in zip(canvas, images):
                cv2.resize(image, size, dst=dst)
            flat = canvas.reshape(-1, self.crop_size, 3)
            return cv2.cvtColor(flat, cv2.COLOR_BGR2RGB).reshape(canvas.shape)
        if self.insight:
            return cv2.dnn.blobFromImages(images, 1.0, size, swapRB=True)
        batch = cv2.dnn.blobFromImages(images, 1/255, size, swapRB=True)
        batch -= np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        batch /= np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
        return batch

    def _region(self, image, box):
        x1, y1, x2, y2 = box
        if not self.insight:
            return image[y1:y2, x1:x2]
        scale = self.crop_size / (1.5 * max(x2-x1, y2-y1))
        matrix = np.array([[scale, 0, (self.crop_size - scale*(x1+x2))/2],
                           [0, scale, (self.crop_size - scale*(y1+y2))/2]], np.float32)
        return cv2.warpAffine(image, matrix, (self.crop_size, self.crop_size))

    def predict(self, samples, *, stress=False, prepared=None):
        boxes = self._detect([im for item in samples for im in item.images], prepared)
        results, crops, indices = [], [], []
        for i, sample in enumerate(samples):
            photo, sig = boxes[2*i:2*i+2]
            results.append(Prediction(len(photo), len(sig)))
            if self.classifier and len(photo) == 1 and not sig:
                crops.append(self._region(sample.images[0], photo[0]))
                indices.append(i)
            elif self.classifier and stress:
                # Throughput probe only. Never turn a failed detection into a pass.
                crops.append(sample.images[0])
                indices.append(None)
        if crops:
            positions = iter(indices)
            for used, total, outputs in _run(self.classifier, crops, self._crop, self.batch_size):
                logits = outputs[0]
                self.classified_images += used
                if self.insight and logits.shape == (total, 3):
                    logits = logits[:, [1, 0]]
                if logits.shape == (total, 18):
                    logits = logits[:, 7:9]
                if logits.shape != (total, 2):
                    raise BatchError("ERR_MODEL_FORMAT")
                scores = np.exp(logits[:used] - logits[:used].max(axis=1, keepdims=True))
                confidence = scores.max(axis=1) / scores.sum(axis=1)
                for label, prob in zip(scores.argmax(axis=1).tolist(), confidence.tolist()):
                    index = next(positions)
                    if index is None:
                        continue
                    results[index] = Prediction(1, 0, "MF"[label], prob)
        return results
