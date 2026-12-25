"""Keep ONNX sessions and media workers alive between independent indexed jobs."""
import csv
import re
from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np

from . import quality
from .media import load_index
from .models import load_names
from .models.open_models import OpenModels, PaddedSession
from .rules import check_rows, load_batch
from .schema import BatchError
from .validator import DEMO_NAMES, _inspect, _publish, _tasks, shared_workers

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / ".bench"


def batch_path(folder, name):
    if not re.fullmatch(r"BATCH_[A-Za-z0-9_-]{1,70}", name):
        raise BatchError("ERR_INVALID_BATCH_PATH")
    path = folder.resolve() / name
    if path.resolve() != path or not path.is_dir():
        raise BatchError("ERR_INVALID_BATCH_PATH")
    return path


def verify_results(output, ids):
    with (output / "clean_batch.csv").open(encoding="utf-8", newline="") as stream:
        clean = [row["ACK_NO"] for row in csv.DictReader(stream)]
    with (output / "quarantine_report.csv").open(encoding="utf-8", newline="") as stream:
        errors = [row["ACK_NO"] for row in csv.DictReader(stream) if row["SEVERITY"] == "ERROR"]
    if Counter(clean + errors) != Counter(ids):
        raise BatchError("ERR_OUTPUT_MISMATCH")


class Resident:
    def __init__(self, device, *, pilot=False, fixed_gpu=True):
        self.pilot = pilot
        self.fixed_gpu = fixed_gpu and device == "gpu"
        self.device = device
        self.workers = 6 if device == "gpu" else 4
        self.size = 64
        self.resources = ExitStack()
        self.pool = None

    def __enter__(self):
        cuda = self.device == "gpu"
        self.engine = OpenModels(cuda=cuda, batch_size=self.size, cpu_threads=2 if cuda else 4)
        self.providers = [session.get_providers()[0] for session in
                          (self.engine.face, self.engine.classifier)]
        self.names = load_names(DEMO_NAMES)
        self.engine.calibrated = self.pilot
        if self.fixed_gpu:
            self.engine.face = PaddedSession(self.engine.face, self.size)
            self.engine.classifier = PaddedSession(self.engine.classifier, self.size)
        try:
            self._pool()
            quality.init_worker()
            images = (np.zeros((200, 200, 3), np.uint8), np.zeros((70, 200, 3), np.uint8))
            # Initialize CUDA kernels for full and last partial batches. Discard warmup results.
            for n in (self.size, 16):
                self.engine.predict([quality.Inspection(i, images=images) for i in range(n)],
                                    stress=True)
            return self
        except BaseException:
            self.resources.close()
            raise

    def _pool(self):
        self.pool = self.resources.enter_context(shared_workers(
            self.workers, None, size=128, packed=True, bgr=True,
            limits=quality.PILOT if self.pilot else quality.STANDARD))
        futures = [self.pool[0].submit(quality.init_worker) for _ in range(self.workers)]
        for future in futures:
            future.result()

    def __exit__(self, *exc):
        self.resources.close()

    def validate(self, name, output):
        start = perf_counter()
        root = batch_path(FIXTURES, name)
        manifest, df = load_batch(root)
        if manifest.get("synthetic") is not True:
            raise BatchError("ERR_SYNTHETIC_ONLY")
        return self._process(root, output, manifest, df, self.names, start)

    def review(self, root, output, names=None):
        """Explicit offline CPU pilot. Never called by the service request handler."""
        start = perf_counter()
        root = Path(root).resolve()
        output = Path(output).resolve()
        if output == root or root in output.parents or output.exists():
            raise BatchError("ERR_INVALID_REVIEW_OUTPUT")
        manifest, df = load_batch(root)
        if manifest.get("synthetic") or manifest.get("evaluation_only"):
            raise BatchError("ERR_PILOT_INPUT")
        return self._process(root, output, manifest, df, names or {}, start)

    def _process(self, root, output, manifest, df, names, start):
        name = root.name
        index = load_index(root, manifest)
        if index is None:
            raise BatchError("ERR_INDEX_REQUIRED")
        rows = check_rows(df, manifest["batch_id"], date.today())
        flags = {}
        times = [0.] * 4
        tasks = _tasks(rows, root, manifest["media_sha256"], flags)
        self.engine.detected_images = self.engine.classified_images = 0
        if self.pool is None:
            self._pool()
        try:
            _inspect(tasks, rows, flags, self.engine, names, self.workers, "process",
                     self.size, times, root, index, active_pool=self.pool)
        except Exception:
            # Drain any prefetched work before a different batch can reuse the slots.
            self.resources.close()
            self.pool = None
            raise
        output.mkdir(parents=True, exist_ok=False)
        clean = _publish(output, rows, flags, None)
        verify_results(output, df["ACK_NO"].to_list())
        return dict(batch=name, batch_id=manifest["batch_id"], rows=df.height, clean=clean,
                    flags=dict(Counter(c for codes, _ in flags.values() for c in codes.split("|"))),
                    detections=self.engine.detected_images, classifications=self.engine.classified_images,
                    media_wait_s=round(times[2], 4), inference_s=round(times[3], 4),
                    elapsed_s=round(perf_counter() - start, 4), output=str(output))
