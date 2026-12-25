"""Offline, CPU-only review of authorized indexed batches. No printing or network."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .models import load_names
from .models.open_models import DIR
from .resident import Resident
from .schema import BatchError

WEIGHTS = {
    "retail62_fp32.onnx": "954399d7bd4e00e926127921ef7d2b63002dbbea0dbac1e278b569bdc0410edc",
    "yunet128_fp32.onnx": "cb0dbadf8a3737a0ee22c3c2b537fcf10f16a9baa634dcb84971656b9b937ea0",
}


def check_models():
    for name, expected in WEIGHTS.items():
        with (DIR / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise BatchError("ERR_MODEL_CHECKSUM")


def review(engine, source, destination, names):
    source = source.resolve()
    destination = destination.resolve()
    if destination.is_relative_to(source):
        raise BatchError("ERR_INVALID_REVIEW_OUTPUT")
    destination.mkdir(parents=True, exist_ok=True)
    job = uuid4().hex
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp) / "review"
        result = engine.review(source, stage, names)
        (stage / "clean_batch.csv").rename(stage / "pending_review.csv")
        summary = {k: result[k] for k in ("rows", "clean", "flags", "detections",
                                          "classifications", "elapsed_s")}
        summary.update(job=job, profile="pilot" if engine.pilot else "standard",
                       providers=engine.providers, mode="review_only")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(destination / job)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--names", type=Path, help="Optional approved advisory dictionary")
    parser.add_argument("--calibrated", action="store_true", help="Use experimental pilot thresholds")
    parser.add_argument("--check", action="store_true", help="Verify models and warm up CPU")
    args = parser.parse_args()
    if not args.check and not (args.batches and args.output):
        parser.error("Provide one or more indexed batches and --output, or use --check")
    try:
        check_models()
        names = load_names(args.names) if args.names else {}
        with Resident("cpu", pilot=args.calibrated) as engine:
            if args.check:
                print(json.dumps(dict(ready=True, providers=engine.providers)))
                return
            for source in args.batches:
                print(json.dumps(review(engine, source, args.output, names)), flush=True)
    except Exception as exc:
        print(json.dumps(dict(ready=False, error=str(exc) if isinstance(exc, BatchError)
                              else type(exc).__name__)))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
