"""Validate all-pass synthetic data in fresh processes and check every output field."""
import argparse
import csv
import os
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from .generate_mock_batch import generate


def verify(batch, output, count):
    master, = batch.glob("*_DATA.txt")
    with master.open(encoding="utf-8-sig", newline="") as source, \
            (output / "clean_batch.csv").open(encoding="utf-8", newline="") as clean, \
            (output / "quarantine_report.csv").open(encoding="utf-8", newline="") as report:
        pairs = zip_longest(csv.reader(source, delimiter="|"), csv.reader(clean))
        seen = 0
        for expected, obtained in pairs:
            if expected != obtained:
                raise SystemExit(f"Output mismatch at CSV row {seen + 1}")
            seen += 1
        if seen != count + 1 or len(list(csv.reader(report))) != 1:
            raise SystemExit("Benchmark aborted. Unexpected validation result.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 6))
    parser.add_argument("--executor", choices=("thread", "process", "both"), default="process")
    parser.add_argument("--repeat", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--loose", action="store_true", help="Generate individual JPEG files")
    group.add_argument("--existing", type=Path, help="Reuse a generated all-pass demo batch")
    args = parser.parse_args()
    if args.repeat < 1 or not 1 <= args.count <= 99999:
        parser.error("Use repeat >= 1 and count between 1 and 99999")
    with TemporaryDirectory() as folder:
        base = Path(folder)
        batch = args.existing
        if batch is None:
            print(f"Generating {args.count} synthetic records...", flush=True)
            start = perf_counter()
            batch = generate(base / "BATCH_BENCH", args.count, valid_only=True, packed=not args.loose)
            print(f"Preparation {perf_counter()-start:.4f}s (excluded)", flush=True)
        print(f"Demo inference | {args.count} rows | {args.workers} workers | "
              f"{'indexed' if (batch / 'media.pack').exists() else 'loose'} media", flush=True)
        for kind in (("thread", "process") if args.executor == "both" else (args.executor,)):
            times = []
            for run in range(args.repeat):
                output = base / f"output_{kind}_{run}"
                command = [sys.executable, "-m", "pan_validator.validator", str(batch), "--demo",
                           "--output", str(output), "--workers", str(args.workers), "--executor", kind]
                start = perf_counter()
                subprocess.run(command, check=True)
                elapsed = perf_counter() - start
                verify(batch, output, args.count)
                times.append(elapsed)
                print(f"{kind} run {run + 1} including Python startup {elapsed:.4f}s | "
                      f"verified all {args.count} rows, 0 flags", flush=True)
            print(f"Median {median(times):.4f}s | max {max(times):.4f}s | "
                  f"under 12s in {sum(t < 12 for t in times)}/{len(times)} runs", flush=True)


if __name__ == "__main__":
    main()
