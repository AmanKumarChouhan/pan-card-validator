import csv
import json

import cv2
import numpy as np
import pytest

from pan_validator import models
from pan_validator.generate_mock_batch import generate
from pan_validator.media import INDEX, PACK, MediaError
from pan_validator.pack import pack
from pan_validator.validator import validate


def test_converter_preserves_reports_and_source(tmp_path):
    folder = generate(tmp_path / "folder")
    indexed = pack(folder, tmp_path / "indexed")
    assert not (folder / PACK).exists()
    assert not (indexed / "media").exists()
    for batch, out in ((folder, "a"), (indexed, "b")):
        assert validate(batch, tmp_path / out, demo=True, workers=2) == 0
    for name in ("clean_batch.csv", "quarantine_report.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    with pytest.raises(ValueError):
        pack(folder, indexed)


def test_converter_refuses_to_rehash_changed_media(tmp_path):
    folder = generate(tmp_path / "folder", 2)
    a, b = (folder / "media" / "photos").glob("*.jpg")
    a.write_bytes(b.read_bytes())
    with pytest.raises(MediaError, match="ERR_MEDIA_MISMATCH"):
        pack(folder, tmp_path / "indexed")
    assert not (tmp_path / "indexed").exists()


@pytest.mark.parametrize("fault", ["negative", "overlap", "truncated", "missing_hash", "missing_pack"])
def test_broken_index_aborts_batch(tmp_path, fault):
    root = generate(tmp_path / "packed", 2, packed=True)
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    first, second, *_ = data[INDEX]
    if fault == "negative":
        data[INDEX][first][0] = -1
    elif fault == "overlap":
        data[INDEX][second][0] -= 1
    elif fault == "truncated":
        with (root / PACK).open("r+b") as f:
            f.truncate(40)
    elif fault == "missing_hash":
        del data["media_sha256"][second]
    else:
        (root / PACK).unlink()
    manifest.write_text(json.dumps(data))
    out = tmp_path / "out"
    assert validate(root, out, demo=True) == 2
    assert "ERR_INVALID_MEDIA_INDEX" in (out / "quarantine_report.csv").read_text()
    assert len((out / "clean_batch.csv").read_text().splitlines()) == 1


def test_tampered_jpeg_is_quarantined(tmp_path):
    root = generate(tmp_path / "packed", 2, packed=True)
    with (root / PACK).open("r+b") as stream:
        stream.seek(1000)
        byte = stream.read(1)
        stream.seek(1000)
        stream.write(bytes([byte[0] ^ 1]))
    out = tmp_path / "out"
    assert validate(root, out, demo=True, workers=1) == 0
    with (out / "quarantine_report.csv").open() as f:
        failures = list(csv.DictReader(f))
    assert len(failures) == 1 and failures[0]["ERROR_CODES"] == "ERR_MEDIA_MISMATCH"


def test_shared_slots_match_exact_decoded_pixels_across_groups(tmp_path, monkeypatch):
    root = generate(tmp_path / "packed", 523, packed=True)
    raw = (root / PACK).read_bytes()
    info = json.loads((root / "manifest.json").read_text())
    offsets = {info["media_sha256"][ref]: loc for ref, loc in info[INDEX].items()}
    original = models.Demo.predict
    seen = []

    def check_pixels(self, samples):
        for sample in samples:
            seen.append(sample.index)
            for digest, image in zip(sample.digests, sample.images, strict=True):
                offset, length = offsets[digest]
                reference = cv2.imdecode(np.frombuffer(raw, np.uint8, length, offset), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(image, reference)
        return original(self, samples)

    monkeypatch.setattr(models.Demo, "predict", check_pixels)
    assert validate(root, tmp_path / "out", demo=True, workers=2, executor="process") == 0
    assert seen == list(range(8)) + list(range(14, 523))
