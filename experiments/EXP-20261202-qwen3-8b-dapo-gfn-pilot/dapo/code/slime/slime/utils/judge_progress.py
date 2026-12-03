from collections import defaultdict
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import threading
import time


_lock = threading.Lock()
_counts = {"requests": defaultdict(lambda: {"queued": 0, "running": 0, "completed": 0, "failed": 0}),
           "models": defaultdict(lambda: {"running": 0, "completed": 0, "failed": 0})}


def snapshot():
    with _lock:
        return json.loads(json.dumps(_counts))


def record(kind, name, event, elapsed=None):
    with _lock:
        counts = _counts[kind][name]
        if event == "queued":
            counts["queued"] += 1
        elif event == "started":
            if kind == "requests":
                counts["queued"] -= 1
            counts["running"] += 1
        elif event == "dispatch_failed":
            counts["queued"] -= 1
            counts["failed"] += 1
        else:
            counts["running"] -= 1
            counts[event] += 1
        if elapsed is not None:
            counts["last_seconds"] = elapsed
            counts["total_seconds"] = counts.get("total_seconds", 0) + elapsed
        path = os.environ.get("JUDGE_PROGRESS_PATH")
        if path:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "kind": kind,
                     "name": name, "event": event, "elapsed_seconds": elapsed,
                     "progress": _counts}
            text = json.dumps(entry) + "\n"
            with destination.open("a", encoding="utf-8") as output:
                output.write(text)
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(destination.with_name("judge-progress.json"))


def judge_usage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            started = time.monotonic()
            record("models", name, "started")
            try:
                result = function(*args, **kwargs)
            except Exception:
                record("models", name, "failed", time.monotonic() - started)
                raise
            record("models", name, "completed", time.monotonic() - started)
            return result
        return wrapped
    return decorate
