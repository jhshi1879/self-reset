from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def append_metrics(output, stream, step, metrics):
    directory = Path(output) / "metrics"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "metrics": {key: value.item() if hasattr(value, "item") else value for key, value in metrics.items()},
    }
    with (directory / f"{stream}.jsonl").open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, allow_nan=False) + "\n")


def queue_publication(output, event):
    if os.environ.get("DAPO_AUTO_PUBLISH", "YES") == "NO":
        return
    script = Path(__file__).resolve().parents[2] / "scripts/publish_run.py"
    subprocess.run([sys.executable, str(script), "prepare", str(output),
                    "--event", f"{event}-{time.time_ns()}"], check=True)


def finish_tracking(args):
    if args.use_tensorboard:
        from slime.utils.tensorboard_utils import _TensorboardAdapter
        _TensorboardAdapter(args).finish()
    if args.use_wandb:
        import wandb
        wandb.finish()
        wandb.teardown()
