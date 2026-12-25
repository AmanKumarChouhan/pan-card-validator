"""Validate a decrypted batch offline. Run with --help for options."""
import argparse
import csv
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import date
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl

from pan_validator import models, quality
from pan_validator.media import PACK, MediaError, load_index, map_pack
from pan_validator.rules import check_rows, load_batch
from pan_validator.schema import BatchError, COLUMNS, DEMO_ID, REPORT

BASE = Path(__file__).resolve().parent
DEMO_NAMES = BASE / "data" / "indian_names_gender.json"
DEFAULT_WORKERS = min(os.cpu_count() or 1, 6)


def _chunks(iterator, size):
    while group := list(islice(iterator, size)):
        yield group


def _tasks(rows, root, hashes, flags):
    for folder in ("photos", "signatures"):
        parent = root / "media" / folder
        if parent.resolve() != parent:
            raise BatchError("ERR_INVALID_MEDIA_PATH")
    for index, pan, photo, signature, minor, errors in rows.select(
        "_id", "PAN_NUMBER", "PHOTO_PATH", "SIG_PATH", "_minor", "_errors"
    ).iter_rows():
        if errors:
            flags[index] = (errors, "")
        elif not minor:
            expected = None if hashes is None else (hashes.get(photo), hashes.get(signature))
            yield index, root, pan, photo, signature, expected


def _backend(root, manifest, demo, detector, classifier, names, cuda, batch_size):
    if demo:
        if manifest.get("synthetic") is not True or classifier or names or cuda:
            raise BatchError("ERR_DEMO_MODE")
        return models.Demo(root), models.load_names(DEMO_NAMES)
    if manifest.get("synthetic"):
        raise BatchError("ERR_DEMO_MODE")
    if detector is None and classifier is None:
        from pan_validator.models.open_models import OpenModels
        return (OpenModels(cuda=cuda, batch_size=batch_size, classify=bool(names)),
                models.load_names(names) if names else {})
    if detector is None:
        raise BatchError("ERR_MODEL_MISSING")
    if not detector.is_file() or (classifier and not classifier.is_file()):
        raise BatchError("ERR_MODEL_MISSING")
    if bool(classifier) != bool(names):
        raise BatchError("ERR_NAME_DICTIONARY")
    from pan_validator.models.onnx import LocalModels
    return (LocalModels(detector, classifier, cuda, batch_size),
            models.load_names(names) if names else {})


@contextmanager
def shared_workers(workers, pack_path, capacity=512, *, size=0, packed=False, bgr=False,
                   limits=quality.STANDARD):
    context = mp.get_context("spawn")
    buffer = context.RawArray("B", capacity * quality.SLOT_BYTES)
    pixels = context.RawArray("B" if packed else "f", capacity * 6 * size**2) if size else None
    with ProcessPoolExecutor(workers, mp_context=context, initializer=quality.init_process,
                             initargs=(buffer, pack_path, pixels, size, bgr, limits)) as pool:
        yield pool, buffer, pack_path, quality.detector_view(pixels, size) if size else None


def _inspect(tasks, rows, flags, backend, dictionary, workers, executor, batch_size, times,
             root, index, active_pool=None):
    quality.init_worker()
    if executor == "auto":
        executor = "process" if rows.height >= 512 else "thread"
    shared = executor == "process" and workers > 1
    slots = min(256, rows.height)
    banks = 2 if shared and rows.height > slots else 1
    pack_path = root / PACK if index else None
    if index == {}:
        # An empty container must never fall back to loose files.
        for task in tasks:
            flags[task[0]] = ("ERR_MISSING_MEDIA", "")
        return
    with ExitStack() as resources:
        prepared = None
        if shared:
            pool, buffer, mapped_path, prepared = active_pool or resources.enter_context(
                shared_workers(workers, pack_path, banks * slots))
            if ((mapped_path is not None and mapped_path != pack_path)
                    or len(buffer) < banks * slots * quality.SLOT_BYTES):
                raise BatchError("ERR_WORKER_CONFIGURATION")
        else:
            mapping = resources.enter_context(map_pack(pack_path)) if pack_path else None
            pool = resources.enter_context(ThreadPoolExecutor(workers)) if workers > 1 else None
        def submit(group, offset):
            locations = [(index.get(task[3]), index.get(task[4])) if index else (None, None)
                         for task in group]
            if shared:
                jobs = zip(range(offset, offset + len(group)), group, locations)
                if mapped_path is None and pack_path is not None:
                    blocks = ((pack_path, group_jobs) for group_jobs in _chunks(jobs, 16))
                    return chain.from_iterable(pool.map(quality.inspect_block, blocks))
                return pool.map(quality.inspect_shared, jobs, chunksize=8)
            jobs = ((task, mapping, loc) for task, loc in zip(group, locations))
            return (pool.map if pool else map)(quality.inspect_local, jobs)

        # Alternate exclusive banks. CPU workers can fill the next one during inference.
        groups = _chunks(tasks, slots)
        start = perf_counter()
        first = next(groups, None)
        checks = submit(first, 0) if first else None
        offset = 0
        while checks is not None:
            following = next(groups, None)
            other = slots - offset if banks == 2 else 0
            pending = submit(following, other) if following else None
            survivors = []
            selected = []
            for slot, sample in enumerate(checks, offset):
                if sample.errors:
                    flags[sample.index] = (sample.errors, sample.metrics)
                else:
                    if shared:
                        sample.images = quality.slot_images(buffer, slot)
                        selected.append(slot)
                    survivors.append(sample)
            times[2] += perf_counter() - start
            start = perf_counter()
            for pos in range(0, len(survivors), batch_size):
                part = survivors[pos:pos+batch_size]
                if prepared is None:
                    predictions = backend.predict(part)
                else:
                    ids = selected[pos:pos+batch_size]
                    if ids[-1] - ids[0] == len(ids) - 1:
                        tensor = prepared[ids[0]:ids[-1]+1]
                    else:
                        tensor = prepared[ids]
                    predictions = backend.predict(part, prepared=tensor.reshape(-1, *tensor.shape[2:]))
                for sample, prediction in zip(part, predictions, strict=True):
                    errors, metrics = models.assess(prediction, rows[sample.index, "NAME"], dictionary)
                    if errors:
                        flags[sample.index] = (errors, sample.metrics + ", " + metrics)
            times[3] += perf_counter() - start
            offset, checks = other, pending
            start = perf_counter()


def _publish(output, rows, flags, failure):
    rejected = []
    with TemporaryDirectory(dir=output) as stage:
        clean = Path(stage) / "clean_batch.csv"
        report = Path(stage) / "quarantine_report.csv"
        with report.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(REPORT)
            if failure:
                writer.writerow(("", "", failure, "ERROR", "batch rejected"))
            else:
                for index, (codes, metrics) in sorted(flags.items()):
                    hard = codes.startswith("ERR_")
                    if hard:
                        rejected.append(index)
                    writer.writerow((rows[index, "ACK_NO"], rows[index, "PAN_NUMBER"],
                                     codes, "ERROR" if hard else "WARNING", metrics))
        if failure:
            clean.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
        else:
            rows.filter(~pl.col("_id").is_in(rejected)).select(COLUMNS).write_csv(clean)
        # Publish the release file last. A consumer must also check the run exit code.
        report.replace(output / report.name)
        clean.replace(output / clean.name)
    return 0 if failure else rows.height - len(rejected)


def validate(root: Path, output: Path, *, demo=False, detector=None,
             classifier=None, names=None, cuda=False, workers=DEFAULT_WORKERS, executor="auto",
             batch_size=32, today=None):
    start = perf_counter()
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Use a dedicated output directory outside the input batch")
    if not 1 <= workers <= 61 or not 1 <= batch_size <= 256:
        raise ValueError("workers must be 1..61 and batch-size 1..256")
    output.mkdir(parents=True, exist_ok=True)
    times = [0.0] * 4
    flags, failure, rows = {}, None, None
    lock = output / ".validating"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError("Output is locked. Use a separate output directory.") from exc
    try:
        # Never leave a previous release in place while processing a new batch.
        (output / "clean_batch.csv").unlink(missing_ok=True)
        try:
            tick = perf_counter()
            manifest, df = load_batch(root)
            index = load_index(root, manifest)
            times[0] = perf_counter() - tick
            tick = perf_counter()
            rows = check_rows(df, manifest["batch_id"], today or date.today())
            tasks = _tasks(rows, root, manifest.get("media_sha256"), flags)
            times[1] = perf_counter() - tick
            tick = perf_counter()
            engine, dictionary = _backend(root, manifest, demo, detector, classifier,
                                          names, cuda, batch_size)
            times[3] = perf_counter() - tick
            _inspect(tasks, rows, flags, engine, dictionary, workers, executor, batch_size, times,
                     root, index)
        except (BatchError, MediaError) as exc:
            failure = str(exc)
        except Exception as exc:
            # Avoid echoing personal data, filenames or model inputs to the console.
            failure = "ERR_VALIDATION_FAILED"
            print(f"Validation aborted ({type(exc).__name__})", file=sys.stderr)
        released = _publish(output, rows, flags, failure)
    finally:
        lock.unlink(missing_ok=True)
    print(" | ".join(f"Stage {i} {label} {times[i]:.4f}s" for i, label in
                     enumerate(("manifest", "rules", "media", "inference"))))
    print(f"Total {perf_counter()-start:.4f}s | clean {released} | "
          f"reported {1 if failure else len(flags)} | {'DEMO ONLY' if demo else 'ONNX'}")
    if failure:
        print(failure, file=sys.stderr)
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, nargs="?", default=Path(DEMO_ID))
    parser.add_argument("-o", "--output", type=Path, default=Path("output"),
                        help="Dedicated directory. Both CSV outputs are replaced.")
    parser.add_argument("--demo", action="store_true", help="Use the synthetic fixture tags only")
    parser.add_argument("--detector", type=Path, help="Custom SCRFD export instead of bundled YuNet")
    parser.add_argument("--classifier", type=Path, help="Optional advisory classifier")
    parser.add_argument("--names", type=Path, help="Enable Intel advisory comparison or pair with a custom classifier")
    parser.add_argument("--cuda", action="store_true", help="Require ONNX Runtime CUDA provider")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--executor", choices=("auto", "thread", "process"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = vars(parser.parse_args())
    try:
        return validate(args.pop("batch"), **args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
