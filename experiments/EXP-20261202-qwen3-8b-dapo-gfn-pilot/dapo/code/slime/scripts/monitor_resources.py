import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import threading
import time


def memory_snapshot(root=Path("/")):
    host = {}
    for line in (root / "proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable"):
            host[key] = int(value.split()[0]) * 1024
    result = {"host_total_bytes": host["MemTotal"], "host_available_bytes": host["MemAvailable"]}
    layouts = (("sys/fs/cgroup", ("memory.current", "memory.peak", "memory.max"),
                {"anon": "cgroup_anon_bytes", "file": "cgroup_file_bytes",
                 "shmem": "cgroup_shmem_bytes", "inactive_file": "cgroup_inactive_file_bytes",
                 "file_dirty": "cgroup_dirty_bytes", "file_writeback": "cgroup_writeback_bytes",
                 "pgscan": "cgroup_pgscan", "pgsteal": "cgroup_pgsteal",
                 "pgmajfault": "cgroup_pgmajfault"}),
               ("sys/fs/cgroup/memory", ("memory.usage_in_bytes", "memory.max_usage_in_bytes",
                                         "memory.limit_in_bytes"),
                {"total_rss": "cgroup_anon_bytes", "total_cache": "cgroup_file_bytes",
                 "total_shmem": "cgroup_shmem_bytes", "total_inactive_file": "cgroup_inactive_file_bytes",
                 "total_dirty": "cgroup_dirty_bytes", "total_writeback": "cgroup_writeback_bytes",
                 "total_pgscan": "cgroup_pgscan", "total_pgsteal": "cgroup_pgsteal",
                 "total_pgmajfault": "cgroup_pgmajfault"}))
    for folder, names, stat_names in layouts:
        if (root / folder / names[0]).is_file():
            for key, name in zip(("cgroup_current_bytes", "cgroup_peak_bytes", "cgroup_limit_bytes"), names):
                path = root / folder / name
                text = path.read_text().strip() if path.is_file() else ""
                result[key] = int(text) if text.isdigit() else None
            stat = {}
            for line in (root / folder / "memory.stat").read_text().splitlines():
                key, value = line.split()
                if key in stat_names:
                    stat[stat_names[key]] = int(value)
            result.update(stat)
            for name in ("memory.events", "memory.oom_control"):
                path = root / folder / name
                if path.is_file():
                    for line in path.read_text().splitlines():
                        key, value = line.split()
                        if key in ("oom", "oom_kill", "under_oom"):
                            result[f"cgroup_{key}"] = int(value)
            failcnt = root / folder / "memory.failcnt"
            if failcnt.is_file():
                result["cgroup_failcnt"] = int(failcnt.read_text().strip())
            pressure = root / folder / "memory.pressure"
            if pressure.is_file():
                for line in pressure.read_text().splitlines():
                    kind, *values = line.split()
                    for value in values:
                        key, number = value.split("=", 1)
                        if kind in ("some", "full") and key == "total":
                            result[f"cgroup_pressure_{kind}_microseconds"] = int(number)
            break
    else:
        raise RuntimeError("No readable cgroup v1/v2 memory counters; refusing host-only RAM telemetry.")
    return result


def checkpoint_snapshot(output, advise):
    events_path = output / "events.jsonl"
    if not events_path.exists():
        return None
    content = events_path.read_text()
    lines = content.splitlines()
    if content and not content.endswith("\n"):
        lines.pop()
    if not lines:
        return None
    event = json.loads(lines[-1])
    if event.get("event") != "checkpoint_start":
        return None
    iteration = event["rollout_id"]
    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"Invalid checkpoint iteration: {iteration!r}")
    folder = output / f"iter_{iteration:07d}"
    files = []
    for path in sorted(folder.glob("*.distcp")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError(f"Checkpoint shard is not a regular file: {path}")
            item = {"name": path.name, "size_bytes": info.st_size}
            if advise and info.st_size:
                start = time.monotonic()
                os.posix_fadvise(fd, 0, info.st_size, os.POSIX_FADV_DONTNEED)
                item["advised_bytes"] = info.st_size
                item["advice_seconds"] = time.monotonic() - start
            files.append(item)
        finally:
            os.close(fd)
    return {"rollout_id": iteration, "cache_advice": advise, "shards": files}


def gpu_snapshot(gpu_ids):
    result = subprocess.run([
        "nvidia-smi", f"--id={gpu_ids}",
        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], check=True, text=True, capture_output=True, timeout=15)
    rows = []
    for index, uuid, used, total, utilization in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        rows.append({"index": int(index), "uuid": uuid, "used_mib": float(used),
                     "total_mib": float(total), "utilization_percent": float(utilization)})
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPUs for the resource monitor.")
    return rows


def scalar_metrics(memory, gpus, progress):
    metrics = {f"resources/{key}": value for key, value in memory.items() if value is not None}
    for gpu in gpus:
        for key in ("used_mib", "total_mib", "utilization_percent", "sampled_run_peak_mib"):
            metrics[f"resources/gpu_{gpu['index']}/{key}"] = gpu[key]
    for kind, entries in progress.items():
        for name, counters in entries.items():
            for key, value in counters.items():
                metrics[f"judges/{kind}/{name}/{key}"] = value
    return metrics


def main(output, interval, gpu_ids):
    from torch.utils.tensorboard import SummaryWriter
    import wandb

    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir = output / "wandb/resources"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(output / "tensorboard/resources"))
    run = wandb.init(project="dapo", group=output.name, name=f"{output.name}-resources",
                     mode="offline", dir=str(wandb_dir))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    step = 0
    cache_advice = os.environ.get("CHECKPOINT_CACHE_ADVICE", "NO")
    if cache_advice not in ("YES", "NO"):
        raise ValueError("CHECKPOINT_CACHE_ADVICE must be YES or NO.")
    if cache_advice == "YES" and not hasattr(os, "posix_fadvise"):
        raise RuntimeError("Checkpoint cache advice requires os.posix_fadvise.")
    ram_peak = 0
    gpu_peaks = {}
    try:
        while not stop.is_set():
            memory, gpus = memory_snapshot(), gpu_snapshot(gpu_ids)
            timestamp = datetime.now(timezone.utc).isoformat()
            ram_peak = max(ram_peak, memory["cgroup_current_bytes"])
            memory["sampled_run_peak_bytes"] = ram_peak
            for gpu in gpus:
                gpu_peaks[gpu["uuid"]] = max(gpu_peaks.get(gpu["uuid"], 0), gpu["used_mib"])
                gpu["sampled_run_peak_mib"] = gpu_peaks[gpu["uuid"]]
            progress_path = metrics_dir / "judge-progress.json"
            progress = json.loads(progress_path.read_text())["progress"] if progress_path.exists() else {}
            entry = {"timestamp": timestamp,
                     "memory": memory, "gpus": gpus, "judge_progress": progress,
                     "checkpoint": checkpoint_snapshot(output, cache_advice == "YES")}
            with (metrics_dir / "resources.jsonl").open("a") as destination:
                destination.write(json.dumps(entry, allow_nan=False) + "\n")
            scalars = scalar_metrics(memory, gpus, progress)
            for key, value in scalars.items():
                writer.add_scalar(key, value, step)
            writer.flush()
            run.log(scalars, step=step)
            (metrics_dir / "monitor.ready").touch()
            step += 1
            stop.wait(interval)
    finally:
        writer.close()
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    main(args.output, args.interval, args.gpu_ids)
