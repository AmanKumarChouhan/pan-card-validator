"""ONNX timing for YuNet and Intel retail on synthetic data, with no release to a printer."""
import argparse
import csv
from collections import Counter
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from .media import PACK, load_index
from .models.open_models import OpenModels
from .rules import check_rows, load_batch
from .validator import DEMO_NAMES, _inspect, _publish, _tasks, models, shared_workers

BASE = Path(__file__).resolve().parent.parent / ".bench"


class TimedBackend:
    def __init__(self, network, stress):
        self.network = network
        self.stress = stress

    def predict(self, part):
        return self.network.predict(part, stress=self.stress)


def run(args, network, stress, output, pool):
    start = perf_counter()
    root = args.batch.resolve()
    manifest, df = load_batch(root)
    if manifest.get("synthetic") is not True:
        raise ValueError("Requires a synthetic benchmark batch")
    index = load_index(root, manifest)
    rows = check_rows(df, manifest["batch_id"], date.today())
    times = [0.] * 4
    flags = {}
    tasks = _tasks(rows, root, manifest.get("media_sha256"), flags)
    names = models.load_names(DEMO_NAMES)
    before = perf_counter()
    if network is None:
        network = OpenModels(cuda=True, batch_size=args.batch_size, cpu_threads=2)
        print(f"Providers: {network.face.get_providers()[0]}, "
              f"{network.classifier.get_providers()[0]}", flush=True)
    init = perf_counter() - before
    network.detected_images = network.classified_images = 0
    _inspect(tasks, rows, flags, TimedBackend(network, stress), names, args.workers, "process",
             args.batch_size, times, root, index, active_pool=pool)
    released = _publish(output, rows, flags, None)
    elapsed = perf_counter() - start
    with (output / "clean_batch.csv").open(newline="", encoding="utf-8") as f:
        clean = {r["ACK_NO"] for r in csv.DictReader(f)}
    with (output / "quarantine_report.csv").open(newline="", encoding="utf-8") as f:
        rejected = {r["ACK_NO"] for r in csv.DictReader(f) if r["SEVERITY"] == "ERROR"}
    if (clean & rejected or clean | rejected != set(df["ACK_NO"]) or len(clean) != released
            or network.detected_images != 2 * df.height
            or (stress and network.classified_images != df.height)):
        raise RuntimeError("Output or inference count mismatch")
    counts = Counter(code for codes, _ in flags.values() for code in codes.split("|"))
    print(f"{'stress' if stress else 'normal'} | {df.height} rows | "
          f"{network.detected_images} detector inputs | {network.classified_images} classifier inputs | "
          f"{released} clean | {dict(counts)}", flush=True)
    print(f"model init {init:.3f}s | media {times[2]:.3f}s | inference {times[3]:.3f}s | "
          f"total {elapsed:.3f}s | under 12s = {elapsed < 12}", flush=True)
    return network, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BASE / "BATCH_10000")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mode", choices=["normal", "stress", "both"], default="normal")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 256 or not 1 <= args.workers <= 61 or args.repeat < 1:
        parser.error("Invalid batch size, workers or repeat")
    print(f"CUDA | FP16 | YuNet 128 | Intel retail 62 | batch {args.batch_size} | "
          f"{args.workers} workers | synthetic only", flush=True)
    print(f"Fixture {args.batch.name}", flush=True)
    network = None
    warm = {"normal": [], "stress": []}
    shared = shared_workers(args.workers, args.batch.resolve() / PACK) if args.workers > 1 else nullcontext()
    with TemporaryDirectory() as temp, shared as pool:
        for _ in range(args.repeat):
            for mode in (["stress", "normal"] if args.mode == "both" else [args.mode]):
                print("Cold start" if network is None else "Warm sessions and workers", flush=True)
                cold = network is None
                network, elapsed = run(args, network, mode == "stress", Path(temp), pool)
                if not cold:
                    warm[mode].append(elapsed)
    for mode, times in warm.items():
        if times:
            print(f"Warm {mode}: median {median(times):.3f}s | max {max(times):.3f}s | "
                  f"under 12s {sum(t < 12 for t in times)}/{len(times)}", flush=True)


if __name__ == "__main__":
    main()
