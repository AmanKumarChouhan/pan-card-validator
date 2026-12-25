"""Convert a folder batch into a separate indexed batch without changing the source."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .media import INDEX, PATH, MediaError, MediaWriter, read_file
from .rules import load_batch
from .schema import BatchError


def pack(source: Path, destination: Path):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new directory outside the source batch")
    manifest, rows = load_batch(source)
    if INDEX in manifest:
        raise ValueError("Batch is already indexed")
    for folder in ("photos", "signatures"):
        parent = source / "media" / folder
        if parent.resolve() != parent:
            raise MediaError("ERR_INVALID_MEDIA_PATH")
    previous = manifest.get("media_sha256")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "batch"
        stage.mkdir()
        master, = source.glob("*_DATA.txt")
        shutil.copyfile(master, stage / master.name)
        if hashlib.sha256((stage / master.name).read_bytes()).hexdigest() != manifest["checksum_sha256"]:
            raise BatchError("ERR_MANIFEST_MISMATCH")
        if manifest.get("synthetic"):
            tags = source / "demo_predictions.json"
            if tags.is_symlink():
                raise BatchError("ERR_DEMO_FIXTURE")
            shutil.copyfile(tags, stage / tags.name)
        with MediaWriter(stage, True) as assets:
            for refs in rows.select("PHOTO_PATH", "SIG_PATH").iter_rows():
                for ref in refs:
                    if not ref or ref in assets.index:
                        continue
                    if not PATH.fullmatch(ref):
                        raise MediaError("ERR_INVALID_MEDIA_PATH")
                    try:
                        raw = read_file(source / ref)
                    except MediaError as exc:
                        if str(exc) == "ERR_MISSING_MEDIA":
                            continue
                        raise
                    if not raw:
                        continue
                    digest = assets.add(ref, raw)
                    if previous is not None and previous.get(ref) != digest:
                        raise MediaError("ERR_MEDIA_MISMATCH")
        manifest[INDEX] = assets.index
        manifest["media_sha256"] = assets.digests
        (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        print(pack(args.source, args.destination))
    except (BatchError, MediaError, ValueError, OSError) as exc:
        parser.error(str(exc))
