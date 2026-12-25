"""CPU media checks. Workers return decoded images only for surviving rows."""
import hashlib
import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .media import MediaError, map_pack, read_asset

PHOTO_BYTES = 200 * 200 * 3
SLOT_BYTES = PHOTO_BYTES + 70 * 200 * 3


@dataclass
class Inspection:
    index: int
    errors: str = ""
    metrics: str = ""
    images: tuple = ()
    digests: tuple = ()


def init_worker():
    cv2.setNumThreads(1)


def _read(root, relative, folder, pan, suffix, mapping, entry):
    raw = read_asset(root, relative, folder, pan, suffix, mapping, entry)
    # Read only the header before allocating a decoded image.
    with Image.open(io.BytesIO(raw), formats=("JPEG",)) as header:
        if header.size != (200, 200 if suffix == "P" else 70):
            raise MediaError("ERR_INVALID_MEDIA")
    return raw


def photo_metrics(image):
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, std = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_64F))
    return cv2.mean(gray)[0], float(std[0, 0] ** 2)


STANDARD = (55, 230, 80)
PILOT = (40, 215, 50)
_limits = STANDARD


def inspect(task, mapping=None, locations=(None, None)):
    index, root, pan, photo, signature, expected = task
    if not photo or not signature:
        return Inspection(index, "ERR_MISSING_MEDIA")
    try:
        blobs = (_read(root, photo, "photos", pan, "P", mapping, locations[0]),
                 _read(root, signature, "signatures", pan, "S", mapping, locations[1]))
        digests = tuple(hashlib.sha256(raw).hexdigest() for raw in blobs)
        if expected is not None and digests != expected:
            return Inspection(index, "ERR_MEDIA_MISMATCH")
        images = tuple(cv2.imdecode(np.frombuffer(raw, np.uint8),
                                    cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                       for raw in blobs)
    except MediaError as exc:
        return Inspection(index, str(exc))
    except (cv2.error, RuntimeError, ValueError, OSError, Image.DecompressionBombError):
        return Inspection(index, "ERR_INVALID_MEDIA")
    if any(im is None for im in images) or (images[0].shape[:2], images[1].shape[:2]) != (
        (200, 200), (70, 200)
    ):
        return Inspection(index, "ERR_INVALID_MEDIA")
    brightness, blur = photo_metrics(images[0])
    sig = cv2.cvtColor(images[1], cv2.COLOR_BGR2GRAY)
    ink = cv2.countNonZero(cv2.compare(sig, 200, cv2.CMP_LT)) / sig.size
    metrics = f"brightness={brightness:.2f}, blur={blur:.2f}, ink={ink:.5f}"
    errors = []
    dark, bright, sharp = _limits
    if brightness < dark:
        errors.append("ERR_DARK_PHOTO")
    elif brightness > bright:
        errors.append("ERR_OVEREXPOSED_PHOTO")
    if blur < sharp:
        errors.append("ERR_BLURRY_PHOTO")
    if ink < 0.01:
        errors.append("ERR_BLANK_SIG")
    elif ink > 0.45:
        errors.append("ERR_INVALID_SIG_BOX")
    if errors:
        return Inspection(index, "|".join(errors), metrics)
    return Inspection(index, "", metrics, images, digests)


def slot_images(buffer, slot):
    data = np.frombuffer(buffer, np.uint8, SLOT_BYTES, slot * SLOT_BYTES)
    return data[:PHOTO_BYTES].reshape(200, 200, 3), data[PHOTO_BYTES:].reshape(70, 200, 3)


def detector_view(pixels, size):
    raw = np.ctypeslib.as_array(pixels)
    if raw.dtype == np.uint8:
        return raw.reshape(-1, 2, size, size, 3)
    return raw.reshape(-1, 2, 3, size, size)


def prepare_pair(images, target, *, bgr=False):
    """Letterbox for YuNet (BGR) or an explicitly supplied SCRFD export (RGB)."""
    size = target.shape[2]
    for image, dst in zip(images, target, strict=True):
        h, w = image.shape[:2]
        scale = size / max(h, w)
        width, height = round(w*scale), round(h*scale)
        if bgr:
            if (height, width) != (size, size):
                dst.fill(0)
            cv2.resize(image, (width, height), dst=dst[:height, :width])
            continue
        resized = cv2.resize(image, (width, height))
        if dst.dtype == np.uint8:
            if width != size or height != size:
                dst.fill(0)
            cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=dst[:height, :width])
        else:
            if width != size or height != size:
                resized = cv2.copyMakeBorder(resized, 0, size-height, 0, size-width, cv2.BORDER_CONSTANT)
            dst[:] = cv2.dnn.blobFromImage(resized, 1/128, mean=(127.5,)*3, swapRB=True)[0]


def init_process(buffer, pack_path, pixels=None, size=0, bgr=False, limits=STANDARD):
    # The pool owns these resources for its lifetime. Each task has an exclusive slot.
    global _buffer, _mapping, _detector, _bgr, _limits
    _limits = limits
    _bgr = bgr
    init_worker()
    _buffer = buffer
    _mapping = map_pack(pack_path) if pack_path else None
    _detector = detector_view(pixels, size) if pixels is not None else None


def inspect_shared(job):
    slot, task, locations = job
    return _write_slot(slot, task, locations, _mapping)


def inspect_block(block):
    # A long-lived worker never retains the previous batch's mapping between jobs.
    path, jobs = block
    with map_pack(path) as mapping:
        return [_write_slot(slot, task, locations, mapping) for slot, task, locations in jobs]


def _write_slot(slot, task, locations, mapping):
    sample = inspect(task, mapping, locations)
    if not sample.errors:
        if _detector is not None:
            prepare_pair(sample.images, _detector[slot], bgr=_bgr)
        for target, source in zip(slot_images(_buffer, slot), sample.images):
            np.copyto(target, source)
        sample.images = ()
    return sample


def inspect_local(job):
    task, mapping, locations = job
    return inspect(task, mapping, locations)
