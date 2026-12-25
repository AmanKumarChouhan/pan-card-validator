"""Windows per-user PAN benchmark service and lightweight local client."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
HOME = Path.home() / "AppData" / "Local" / "PANValidator" / "v1"
BATCHES = ("BATCH_FACE_10000", "BATCH_SERVICE_1", "BATCH_SERVICE_2")


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.025)


def read(path):
    # A Windows reader can briefly encounter a sharing violation during replacement.
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.025)


def acquire(folder):
    import msvcrt
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder / "service.lock").open("a+b")
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        return None
    return handle


def status(folder):
    handle = acquire(folder)
    if handle:
        handle.close()
        return {"state": "stopped"}
    try:
        return read(folder / "state.json")
    except FileNotFoundError:
        return {"state": "starting"}


def serve(device):
    folder = HOME / device
    lock = acquire(folder)
    if lock is None:
        return
    started = time.perf_counter()
    state = dict(device=device, pid=os.getpid(), instance=uuid4().hex, completed=0, failed=0)
    def update(value):
        state["state"] = value
        write(folder / "state.json", state)
    with lock:
        update("starting")
        try:
            from .resident import Resident
            from .models.open_models import MODEL_SET
            from .schema import BatchError
            inbox = folder / state["instance"]
            inbox.mkdir()
            with Resident(device, pilot=True) as engine:
                state.update(models=MODEL_SET, providers=engine.providers,
                             profile="pilot", fixed_gpu=engine.fixed_gpu, batch_size=engine.size,
                             startup_s=round(time.perf_counter()-started, 3))
                update("ready")
                while True:
                    queue = sorted(inbox.glob("*.request"), key=lambda p: p.stat().st_mtime_ns)
                    if not queue:
                        time.sleep(.08)
                        continue
                    path = queue[0]
                    job = path.stem
                    reply = dict(instance=state["instance"], pid=os.getpid(), device=device, job=job)
                    stopping = False
                    try:
                        if path.is_symlink() or path.stat().st_size > 2048:
                            raise ValueError("Invalid request")
                        request = read(path)
                        if request == {"action": "stop"}:
                            stopping = True
                            reply["stopped"] = True
                        elif request == {"action": "evaluate"}:
                            from .evaluate_fairface import service_evaluation
                            update("busy")
                            reply.update(service_evaluation(engine))
                            state["completed"] += 1
                            state["last_s"] = reply["median_s"]
                        elif request.get("action") == "validate":
                            update("busy")
                            result = engine.validate(request["batch"], PROJECT / "output-service" / device / job)
                            reply.update(result)
                            state["completed"] += 1
                            state["last_s"] = result["elapsed_s"]
                        else:
                            raise ValueError("Unknown command")
                    except Exception as exc:
                        reply["error"] = str(exc) if isinstance(exc, BatchError) else type(exc).__name__
                        state["failed"] += 1
                    path.unlink()
                    update("stopping" if stopping else "ready")
                    write(inbox / (job + ".reply"), reply)
                    if stopping:
                        break
            update("stopped")
        except Exception as exc:
            state["error"] = type(exc).__name__
            update("failed")
            import traceback
            (folder / "startup-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise


def wait_ready(device, timeout=180):
    folder = HOME / device
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = status(folder)
        if state["state"] in ("ready", "busy"):
            return state
        if state["state"] == "stopped" and (folder / "state.json").exists():
            last = read(folder / "state.json")
            if last["state"] == "failed":
                raise RuntimeError(f"Service failed to load. See {folder / 'startup-error.txt'}")
        time.sleep(.25)
    raise TimeoutError(f"{device} service did not become ready")


def start(device):
    if status(HOME / device)["state"] == "stopped":
        exe = Path(sys.executable).with_name("pythonw.exe")
        child = subprocess.Popen([str(exe), "-m", "pan_validator.service", "serve", "--device", device],
                                 cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(.5)
        if child.poll() is not None and status(HOME / device)["state"] == "stopped":
            raise RuntimeError("Service failed to start")
    return wait_ready(device)


def request(device, action, batch=None):
    folder = HOME / device
    if status(folder)["state"] == "stopped":
        if action == "stop":
            return {"state": "stopped"}
        raise RuntimeError(f"Start the {device} service first")
    state = wait_ready(device)
    inbox = folder / state["instance"]
    ticket = uuid4().hex
    result = inbox / (ticket + ".reply")
    start_time = time.perf_counter()
    write(inbox / (ticket + ".request"), dict(action=action, batch=batch) if batch else dict(action=action))
    deadline = time.monotonic() + 600
    next_check = time.monotonic() + 2
    while not result.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Request timed out. Check service status before retrying.")
        if time.monotonic() > next_check:
            current = status(folder)
            if current.get("instance") != state["instance"] and not result.exists():
                raise RuntimeError("The service exited before the request completed")
            next_check = time.monotonic() + 2
        time.sleep(.025)
    answer = read(result)
    result.unlink()
    answer["round_trip_s"] = round(time.perf_counter() - start_time, 4)
    if "error" in answer:
        raise RuntimeError(answer["error"])
    if action == "stop":
        while status(folder)["state"] != "stopped":
            if time.monotonic() > deadline:
                raise TimeoutError("Service did not shut down")
            time.sleep(.1)
    return answer


def benchmark(device):
    initial = wait_ready(device)
    print(json.dumps(initial), flush=True)
    runs = []
    for batch in BATCHES:
        run = request(device, "validate", batch)
        print(json.dumps(run), flush=True)
        if (run["instance"] != initial["instance"] or run["rows"] != 10000 or
                run["detections"] != 20000 or run["classifications"] != 10000):
            raise RuntimeError("Unexpected restart, row count or inference count")
        runs.append(run)
    if len({run["batch_id"] for run in runs}) != len(runs):
        raise RuntimeError("Batches must be distinct")
    times = [run["round_trip_s"] for run in runs]
    return dict(device=device, records=30000, median_s=median(times), max_s=max(times),
                under_12s=sum(t < 12 for t in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "start", "stop", "status", "submit", "benchmark", "evaluate"))
    parser.add_argument("batch", nargs="?")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    device = args.device
    if args.action == "serve":
        serve(device)
        return
    if args.action == "start":
        result = start(device)
    elif args.action == "stop":
        result = request(device, "stop")
    elif args.action == "status":
        result = status(HOME / device)
    elif args.action == "evaluate":
        start(device)
        result = request(device, "evaluate")
        write(PROJECT / f"pilot-{device}.json", result)
    elif args.action == "benchmark":
        start(device)
        result = benchmark(device)
    else:
        if not args.batch:
            parser.error("Specify a synthetic batch directory name under .bench")
        result = request(device, "validate", args.batch)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
