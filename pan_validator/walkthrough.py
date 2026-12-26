"""Run three versions of the same fictional application through the CPU validator."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from .generate_mock_batch import generate
from .media import INDEX, MediaWriter
from .quality import photo_metrics
from .resident import FIXTURES, PROJECT, Resident
from .rules import load_batch


def stage(root, panel):
    """Use the regular demo schema with a real JPEG input and no prediction tags."""
    source = generate(root / "source", count=1, valid_only=True)
    manifest, table = load_batch(source)
    row = table.row(0, named=True)
    (root / "EXAMPLE_DATA.txt").write_bytes((source / "source_DATA.txt").read_bytes())
    photo = cv2.resize(panel, (200, 200), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Could not prepare the example input")
    with MediaWriter(root, True) as media:
        media.add(row["PHOTO_PATH"], jpeg.tobytes())
        media.add(row["SIG_PATH"], (source / row["SIG_PATH"]).read_bytes())
    manifest[INDEX] = media.index
    manifest["media_sha256"] = media.digests
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return photo_metrics(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))


def run(pilot=False):
    picture = PROJECT / "docs/images/photo-quality.png"
    image = cv2.imdecode(np.frombuffer(picture.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    clear, dark, blurry = np.hsplit(image, 3)
    FIXTURES.mkdir(exist_ok=True)
    output = PROJECT / "output-walkthrough" / uuid4().hex[:10]
    print("Profile:", "pilot" if pilot else "standard")
    print("Output:", output)
    with Resident("cpu", pilot=pilot) as engine:
        for name, panel in (("1-dark", dark), ("2-blurry", blurry), ("3-clear", clear)):
            with TemporaryDirectory(dir=FIXTURES, prefix="BATCH_GUIDE_") as temp:
                root = Path(temp)
                brightness, sharpness = stage(root, panel)
                result = engine.validate(root.name, output / name)
            with (output / name / "quarantine_report.csv").open(encoding="utf-8", newline="") as f:
                reasons = [r["ERROR_CODES"] for r in csv.DictReader(f)]
            print(f"{name:9} brightness={brightness:.2f} sharpness={sharpness:.2f} "
                  f"passed={result['clean']} classified={result['classifications']} "
                  f"{', '.join(reasons) or 'No flags'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Try the pilot profile for this run")
    run(parser.parse_args().pilot)
