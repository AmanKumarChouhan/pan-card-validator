"""Build a synthetic detection-positive timing fixture, never a labeled accuracy set."""
import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .media import INDEX, PACK, MediaWriter, load_index, map_pack
from .rules import load_batch


def build(source, dest, variant=0):
    if not 0 <= variant <= 99:
        raise ValueError("Variant must be 0..99")
    source, dest = source.resolve(), dest.resolve()
    manifest, rows = load_batch(source)
    if dest.exists() or not manifest.get("synthetic") or rows.height != 10000:
        raise ValueError("Select the existing 10,000-row synthetic batch and a new destination")
    locations = load_index(source, manifest)
    pkg = importlib.util.find_spec("skimage")
    if not pkg:
        raise RuntimeError("Requires the locally installed scikit-image test data")
    samples = np.load(Path(pkg.origin).parent / "data/lfw_subset.npy", allow_pickle=False)
    # One composite of all 100 positive thumbnails. No individual photo is exported.
    mean = samples[:100].mean(axis=0)
    rng = np.random.default_rng(527 + variant)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=dest.parent) as work:
        stage = Path(work) / "fixture"
        stage.mkdir()
        master, = source.glob("*_DATA.txt")
        if variant:
            manifest["batch_id"] = f"SERVICE_{variant:02}"
            table = stage / f"{dest.name}_DATA.txt"
            with table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="|")
                writer.writerow(rows.columns)
                for i, row in enumerate(rows.iter_rows(), 1):
                    writer.writerow((f"{variant:02}{i:013}", row[1], manifest["batch_id"], *row[3:]))
            manifest["checksum_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
        else:
            shutil.copyfile(master, stage / master.name)
        with MediaWriter(stage, True) as writer, map_pack(source / PACK) as original:
            for photo, sig in rows.select("PHOTO_PATH", "SIG_PATH").iter_rows():
                width = int(rng.integers(126, 165))
                left, top = (100 - width//2 + rng.integers(-6, 7, 2)).tolist()
                image = np.full((200, 200), int(rng.integers(160, 201)), np.uint8)
                tile = cv2.resize(mean, (width, width), interpolation=cv2.INTER_CUBIC)
                values = (tile - 0.45)*rng.uniform(325, 365) + rng.uniform(120, 136)
                image[top:top+width, left:left+width] = np.clip(values, 0, 255).astype(np.uint8)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError("JPEG encoder failed")
                writer.add(photo, encoded.tobytes())
                start, length = locations[sig]
                if writer.add(sig, original[start:start+length]) != manifest["media_sha256"][sig]:
                    raise ValueError("Signature checksum mismatch")
        manifest[INDEX] = writer.index
        manifest["media_sha256"] = writer.digests
        manifest["fixture"] = "composite-100-v1"
        (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        print(f"{rows.height} rows, {len(set(writer.digests.values()))} distinct assets", flush=True)
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--variant", type=int, default=0)
    args = parser.parse_args()
    build(args.source, args.destination, args.variant)
