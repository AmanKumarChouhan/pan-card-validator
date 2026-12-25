"""Offline FairFace evaluation. No per-image predictions or faces in project outputs."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .generate_mock_batch import draw_asset
from .media import PACK, MediaWriter, load_index, map_pack
from .models.onnx import _run
from .models.open_models import MODEL_SET, NMS, SCORE, PaddedSession, calibrated_probabilities
from .resident import PROJECT, Resident, verify_results
from .rules import check_rows, load_batch
from .schema import COLUMNS
from .validator import _inspect, _publish, _tasks

REVISION = "54d573cdb8b5af490ba8da9da2799628f6e5c496"
FILES = {
    "train-00000-of-00002-d405faba4f4b9b85.parquet":
        "acebfc4a735050d0ee618b3c690ad91e1b11bcc25151f398f06990bc15e99d06",
    "train-00001-of-00002-dd3cb68164727418.parquet":
        "e8ec1fb27f0745c166b218708bf4923811cd41d85cb998f09f8f624b0eb40326",
    "validation-00000-of-00001-951dbd63c8724ee1.parquet":
        "d0cfac2888356b3d3fa3d837bc30961d8c860934e4c5df862e8cb87812bfa137",
}
COUNT = 10_000
CREDIT = """FairFace by Kimmo Karkkainen and Jungseock Joo (2021)
https://github.com/joojs/fairface
https://creativecommons.org/licenses/by/4.0/
Source: https://huggingface.co/datasets/HuggingFaceM4/FairFace (0.25)
Local evaluation only. Source files unmodified. Sample selected by image digest.
Temporary resized 200x200 JPEGs and mock data removed after benchmarking.
Prior Flickr photo licenses and individual rights may also apply.
"""


def select(folder, *, calibration=False):
    import pyarrow.parquet as pq

    candidates = {}
    for filename, digest in FILES.items():
        path = folder / filename
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected source file: {filename}")
        parquet = pq.ParquetFile(path)
        features = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        names = {key: features[key]["names"] for key in ("race", "age", "gender")}
        offset = 0
        for group in parquet.iter_batches(batch_size=1024):
            for i, row in enumerate(group.to_pylist(), offset):
                if (names["race"][row["race"]] != "Indian"
                        or names["age"][row["age"]] in ("0-2", "3-9", "10-19")):
                    continue
                label = {"Male": "M", "Female": "F"}[names["gender"][row["gender"]]]
                raw = row["image"]["bytes"]
                key = hashlib.sha256(raw).hexdigest()
                candidates.setdefault(key, (filename, i, label, raw))
            offset += group.num_rows
    if len(candidates) < COUNT:
        raise ValueError("Insufficient distinct source images")
    chosen = sorted(candidates)[:COUNT]
    if calibration:
        return [candidates[key] for key in sorted(candidates)[COUNT:]], len(candidates)
    with (folder / "sample-index.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("sample", "source_file", "zero_based_row", "image_sha256"))
        for n, key in enumerate(chosen, 1):
            writer.writerow((n, *candidates[key][:2], key))
    (folder / "ATTRIBUTION.txt").write_text(CREDIT, encoding="utf-8")
    return [candidates[key] for key in chosen], len(candidates)


def decode(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Undecodable image")
    return image


def prepare(root, chosen):
    master = root / "FAIRFACE_DATA.txt"
    with MediaWriter(root, True) as assets, master.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(COLUMNS)
        for n, (_, _, _, raw) in enumerate(chosen, 1):
            photo = cv2.resize(decode(raw), (200, 200), interpolation=cv2.INTER_AREA)
            ok, compressed = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("JPEG compression failed")
            pan = f"ZZZPT{n % 10000:04}X"
            p, s = f"media/photos/{pan}_P.jpg", f"media/signatures/{pan}_S.jpg"
            assets.add(p, compressed.tobytes())
            assets.add(s, draw_asset(n, False, 0))
            qr = f"PAN:{pan}|NAME:TEST TEST|FNAME:TEST|DOB:01/01/1990|SIG:MOCK{n}"
            writer.writerow((f"{n:015}", pan, "EVAL", "TEST TEST", "TEST", "01/01/1990",
                             p, s, qr, "TEST", "", "TEST", "TEST", "100000", f"EE{n:09}IN"))
    manifest = dict(batch_id="EVAL", record_count=len(chosen), evaluation_only=True,
                    checksum_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),
                    media_sha256=assets.digests, media_index_v1=assets.index)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return assets.index


def agreement(labels, outputs):
    pairs = Counter(zip(labels, outputs, strict=True))
    n = sum(v for (_, prediction), v in pairs.items() if prediction)
    correct = pairs["M", "M"] + pairs["F", "F"]
    return dict(classified=n, matched=correct, skipped=len(labels)-n,
                agreement_pct=round(100*correct/n, 3) if n else None,
                matched_of_all_pct=round(100*correct/len(labels), 3),
                reference_then_output={i+j: pairs[i, j] for i in "MF" for j in "MF"})


def image_batches(source, index, size, prefetch):
    entries = list(index.values())

    def read_group(pos):
        return [decode(source[offset:offset+length])
                for offset, length in entries[pos:pos+2*size]]

    positions = range(0, len(entries), 2*size)
    if not prefetch:
        yield from map(read_group, positions)
        return
    # Keep only two future batches in RAM. Never reorder labels or photo/signature pairs.
    pending = deque()
    with ThreadPoolExecutor(2) as pool:
        for pos in positions:
            pending.append(pool.submit(read_group, pos))
            if len(pending) == 3:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def standalone(engine, root, index, labels, *, prefetch=False):
    # Measure both models on every record with no quality or detection filtering.
    faces, signatures, classes = [], [], []
    start = perf_counter()
    with map_pack(root / PACK) as source:
        for images in image_batches(source, index, engine.batch_size, prefetch):
            boxes = engine.detect(images)
            faces.extend(map(len, boxes[::2]))
            signatures.extend(map(len, boxes[1::2]))
            for used, _, outputs in _run(engine.classifier, images[::2], engine._crop,
                                         engine.batch_size):
                probs, = outputs
                if engine.calibrated:
                    probs = calibrated_probabilities(probs, aligned=True)
                classes.extend("M" if m > f else "F" for f, m in probs[:used])
    seconds = round(perf_counter()-start, 4)
    if len(faces) != len(labels) or len(signatures) != len(labels):
        raise ValueError("Incomplete detection run")
    return dict(elapsed_s=seconds, photos=len(faces), no_face=faces.count(0),
                exactly_one=faces.count(1), multiple=sum(n > 1 for n in faces),
                detected_pct=round(100*(1-faces.count(0)/len(faces)), 3),
                mock_signature_hits=sum(n > 0 for n in signatures),
                aligned_crop=agreement(labels, classes)), (faces, classes)


class Scorer:
    def __init__(self, engine, count):
        self.engine = engine
        self.outputs = [""] * count

    def predict(self, samples, **kwargs):
        predictions = self.engine.predict(samples, **kwargs)
        for sample, pred in zip(samples, predictions, strict=True):
            self.outputs[sample.index] = pred.gender
        return predictions


def pipeline(resident, root, labels, out):
    engine = resident.engine
    engine.detected_images = engine.classified_images = 0
    scorer = Scorer(engine, len(labels))
    flags = {}
    start = perf_counter()
    manifest, df = load_batch(root)
    index = load_index(root, manifest)
    rows = check_rows(df, manifest["batch_id"], date.today())
    if rows["_errors"].str.len_chars().sum() or rows["_minor"].any():
        raise ValueError("Mock fields failed validation")
    tasks = _tasks(rows, root, manifest["media_sha256"], flags)
    _inspect(tasks, rows, flags, scorer, {}, resident.workers, "process", resident.size,
             [0.] * 4, root, index, active_pool=resident.pool)
    out.mkdir()
    clean = _publish(out, rows, flags, None)
    verify_results(out, df["ACK_NO"].to_list())
    seconds = round(perf_counter()-start, 4)
    accuracy = agreement(labels, scorer.outputs)
    if clean != engine.classified_images or clean != accuracy["classified"]:
        raise ValueError("Unexpected classifier coverage")
    return dict(elapsed_s=seconds, rows=df.height, clean=clean, verified=True,
                flags=dict(Counter(c for codes, _ in flags.values() for c in codes.split("|"))),
                photos_reaching_detector=engine.detected_images//2, detected_crop=accuracy)


def service_evaluation(resident):
    """Only the pinned local dataset is accepted, never a client-specified path."""
    if not resident.pilot:
        raise ValueError("Pilot profile required")
    folder = Path.home() / "AppData/Local/PANValidator/datasets/FairFace-025"
    chosen, _ = select(folder)
    labels = [item[2] for item in chosen]
    digest = hashlib.sha256((folder/"sample-index.csv").read_bytes()).hexdigest()
    runs = []
    direct_times = []
    with TemporaryDirectory(dir=folder) as work:
        root = Path(work)
        index = prepare(root, chosen)
        if resident.pool is None:
            resident._pool()
        try:
            for i in range(3):
                runs.append(pipeline(resident, root, labels, root / f"validation-{i}"))
            resident.engine.calibrated = False
            raw = pipeline(resident, root, labels, root / "comparison")
        except BaseException:
            resident.resources.close()
            resident.pool = None
            raise
        finally:
            resident.engine.calibrated = True
        if any((r["clean"], r["flags"]) != (raw["clean"], raw["flags"]) for r in runs):
            raise ValueError("Mismatch in detection or quality across runs")
        previous = None
        for _ in range(3):
            direct, outputs = standalone(resident.engine, root, index, labels, prefetch=True)
            if previous is not None and previous != outputs:
                raise ValueError("Unstable all-photo predictions")
            previous = outputs
            direct_times.append(direct.pop("elapsed_s"))
    return dict(rows=len(labels), sample_index_sha256=digest, providers=resident.providers,
                profile="pilot", fixed_gpu=resident.fixed_gpu, batch_size=resident.size,
                pipeline=runs, median_s=median(r["elapsed_s"] for r in runs),
                before_calibration_same_gate=raw["detected_crop"],
                standalone=dict(**direct, runs_s=direct_times, median_s=median(direct_times)))


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path(os.environ.get("LOCALAPPDATA", Path.home()))
                        / "PANValidator/datasets/FairFace-025")
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--fixed-gpu", action="store_true",
                        help="Compare CUDA padding on the same three validation runs")
    parser.add_argument("--optimized", action="store_true",
                        help="Use CUDA padding plus two JPEG readers in the all-image pass")
    args = parser.parse_args()
    if args.fixed_gpu and args.device != "gpu":
        parser.error("--fixed-gpu requires --device gpu")
    folder = args.dataset.resolve()
    if folder.is_relative_to(PROJECT):
        parser.error("Use a private data directory outside the project")
    chosen, eligible = select(folder)
    labels = [item[2] for item in chosen]
    report = dict(source=CREDIT, revision=REVISION, eligible=eligible, rows=len(labels),
                  sample_index_sha256=hashlib.sha256((folder/"sample-index.csv").read_bytes()).hexdigest(),
                  labels=dict(Counter(labels)), splits=dict(Counter(x[0].split("-")[0] for x in chosen)),
                  model=MODEL_SET, threshold=SCORE, nms=NMS, onnxruntime=ort.__version__)
    print("Selected", len(labels), report["labels"], flush=True)
    devices = ("cpu", "gpu") if args.device == "both" else (args.device,)
    dest = PROJECT / ("fairface-results.json" if len(devices) == 2
                      else f"fairface-{args.device}-results.json")
    if args.fixed_gpu:
        dest = PROJECT / "fairface-gpu-fixed-results.json"
        report["fixed_gpu"] = True
    if args.optimized:
        dest = PROJECT / f"fairface-{args.device}-optimized-results.json"
        report.update(prefetch_workers=2, fixed_gpu="gpu" in devices)
    reference = None
    with TemporaryDirectory(dir=folder) as work:
        root = Path(work)
        index = prepare(root, chosen)
        print("Prepared temporary media", flush=True)
        for device in devices:
            with Resident(device, fixed_gpu=args.fixed_gpu or args.optimized) as r:
                print(device, r.providers, flush=True)
                full = []
                for i in range(3):
                    result = pipeline(r, root, labels, root / f"{device}-{i}")
                    print(device, i+1, result, flush=True)
                    full.append(result)
                direct, outputs = standalone(r.engine, root, index, labels, prefetch=args.optimized)
                if args.optimized:
                    timings = [direct["elapsed_s"]]
                    for _ in range(2):
                        repeat, other = standalone(r.engine, root, index, labels, prefetch=True)
                        if other != outputs:
                            raise ValueError("Inconsistent predictions across repeated passes")
                        timings.append(repeat["elapsed_s"])
                    direct.update(runs_s=timings, median_s=median(timings))
                print(device, direct, flush=True)
                report[device] = dict(providers=r.providers, workers=r.workers, batch_size=r.size,
                                      pipeline=full, median_s=median(t["elapsed_s"] for t in full),
                                      standalone=direct)
                if reference is not None:
                    report["cpu_gpu_differences"] = {
                        key: sum(a != b for a, b in zip(x, y, strict=True))
                        for key, x, y in zip(("face_count", "aligned_class"), reference, outputs)}
                reference = outputs
            del r
            dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved aggregate results to", dest)


if __name__ == "__main__":
    main()
