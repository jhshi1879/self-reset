"""Build a self-contained, rendered notebook from the reviewed metrics snapshot."""

import base64
from contextlib import redirect_stdout
from datetime import datetime
import io
import json
import math
from pathlib import Path


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid numerical telemetry value: {value!r}")
    return value


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def notebook_data(artifacts):
    metrics_dir = artifacts / "metrics"
    resources = rows(metrics_dir / "resources.jsonl")
    data = {"resources": [], "eval": [], "train": [], "rollout": [], "events": []}
    start = None
    for row in resources:
        timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        if timestamp.utcoffset() is None:
            raise ValueError("Resource timestamps must include a timezone.")
        if start is None:
            start = timestamp
        minutes = (timestamp - start).total_seconds() / 60
        memory = row["memory"]
        record = {"minutes": minutes}
        for key in ("cgroup_current_bytes", "cgroup_limit_bytes", "cgroup_anon_bytes",
                    "cgroup_file_bytes", "cgroup_shmem_bytes", "cgroup_inactive_file_bytes"):
            if memory.get(key) is not None:
                record[key] = number(memory[key]) / 1024**3
        if row.get("gpus"):
            record["gpu_used_gib"] = number(row["gpus"][0]["used_mib"]) / 1024
            record["gpu_total_gib"] = number(row["gpus"][0]["total_mib"]) / 1024
        data["resources"].append(record)

    fields = {
        "eval": ("eval/wildjailbreak", "eval/XSTest", "eval/wildjailbreak-truncated_ratio",
                 "eval/XSTest-truncated_ratio"),
        "train": ("train/loss", "train/grad_norm", "train/entropy_loss", "train/ppo_kl"),
        "rollout": ("rollout/truncated_ratio", "rollout/repetition_frac",
                    "perf/rollout_time", "perf/tokens_per_gpu_per_sec"),
    }
    for stream, keys in fields.items():
        for row in rows(metrics_dir / f"{stream}.jsonl"):
            record = {"step": number(row["step"])}
            for key in keys:
                if key in row["metrics"]:
                    record[key] = number(row["metrics"][key])
            data[stream].append(record)
    for row in rows(artifacts / "events.jsonl"):
        if row.get("event") in ("initial_evaluation", "final_evaluation", "optimizer_step", "checkpoint", "weight_sync"):
            event = {"event": row["event"]}
            if "timestamp" in row:
                timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
                if timestamp.utcoffset() is None:
                    raise ValueError("Event timestamps must include a timezone.")
                if start is not None:
                    event["minutes"] = (timestamp - start).total_seconds() / 60
            data["events"].append(event)
    return data


def make_notebook(artifacts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = notebook_data(artifacts)
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(source):
        output = io.StringIO()
        figures = []

        def capture_figure():
            buf = io.BytesIO()
            plt.gcf().savefig(buf, format="png", bbox_inches="tight", dpi=110)
            figures.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            plt.close("all")

        namespace["show_plot"] = capture_figure
        with redirect_stdout(output):
            exec(compile(source, "<analysis-notebook>", "exec"), namespace)
        outputs = []
        if output.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": output.getvalue().splitlines(True)})
        outputs.extend({"output_type": "display_data", "data": {"image/png": figure},
                        "metadata": {}} for figure in figures)
        cells.append({"cell_type": "code", "execution_count": len([c for c in cells if c["cell_type"] == "code"]) + 1,
                      "metadata": {}, "source": source.splitlines(keepends=True), "outputs": outputs})

    namespace = {"__builtins__": __builtins__, "plt": plt, "data": data}
    markdown("# DAPO post-run analysis\n\n"
             "This notebook contains only selected aggregate metrics from the reviewed publication snapshot. "
             "It is not proof of a successful run. Missing streams are reported, not estimated. "
             "Evaluation scores are mean binary rewards, not a separate safety or refusal rate.\n")
    code("import json\nimport matplotlib.pyplot as plt\nshow_plot = plt.show\n"
         f"data = json.loads({json.dumps(json.dumps(data, allow_nan=False))})\n"
         "print('Samples:', {key: len(value) for key, value in data.items() if key != 'events'})\n"
         "print('Recorded run events:', {key: sum(event['event'] == key for event in data['events']) for key in "
         "('initial_evaluation', 'optimizer_step', 'checkpoint', 'weight_sync', 'final_evaluation')})\n")
    markdown("## RAM and VRAM\n\n"
             "Cgroup usage includes memory charged to the container, including file cache. "
             "Anonymous, file, shared-memory and inactive-file counters are not additive: shared memory "
             "and inactive file pages overlap file cache. A file-cache value does not establish how much "
             "is immediately reclaimable. Older runs may not have breakdown counters. The cgroup kernel "
             "peak can predate the run; the plotted peak is the highest sampled usage. "
             "Five-second sampling can miss short spikes. Checkpoint completion markers are shown "
             "when timestamped events are available; they do not mark the start of checkpoint writes.\n")
    code("""r = data['resources']
if not r:
    print('RAM and VRAM telemetry unavailable in this snapshot.')
else:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for key, label in [('cgroup_current_bytes', 'Cgroup used'), ('cgroup_limit_bytes', 'Cgroup limit'),
                       ('cgroup_anon_bytes', 'Anonymous/RSS'), ('cgroup_file_bytes', 'File cache'),
                       ('cgroup_shmem_bytes', 'Shared memory (overlaps file)'),
                       ('cgroup_inactive_file_bytes', 'Inactive file (overlaps file)')]:
        points = [(x['minutes'], x[key]) for x in r if key in x]
        if points:
            axes[0].plot(*zip(*points), label=label)
    axes[0].set_ylabel('Host RAM (GiB)')
    labeled = False
    for event in data['events']:
        if event['event'] == 'checkpoint' and 'minutes' in event:
            axes[0].axvline(event['minutes'], color='grey', linestyle=':', alpha=0.6,
                            label=None if labeled else 'Checkpoint completed')
            labeled = True
    axes[0].legend(fontsize='small')
    for key, label in [('gpu_used_gib', 'GPU used'), ('gpu_total_gib', 'GPU total')]:
        points = [(x['minutes'], x[key]) for x in r if key in x]
        if points:
            axes[1].plot(*zip(*points), label=label)
    axes[1].set_ylabel('VRAM (GiB)')
    axes[1].set_xlabel('Minutes since first resource sample')
    axes[1].legend(fontsize='small')
    fig.tight_layout()
    peaks = [x['cgroup_current_bytes'] for x in r if 'cgroup_current_bytes' in x]
    if peaks:
        print(f'Sampled cgroup RAM peak: {max(peaks):.2f} GiB')
    if not any('cgroup_anon_bytes' in x or 'cgroup_file_bytes' in x for x in r):
        print('RAM breakdown was not recorded; cache and process usage cannot be inferred.')
    show_plot()
""")
    markdown("## Evaluation results\n\nEach point is the mean reward over that dataset at the recorded rollout ID. "
             "Initial and final datasets have different sizes; missing final evaluation is not inferred.\n")
    code("""r = data['eval']
if not r:
    print('Evaluation metrics unavailable in this snapshot.')
else:
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, label in [('eval/wildjailbreak', 'WildJailbreak'), ('eval/XSTest', 'XSTest')]:
        points = [(x['step'], x[key]) for x in r if key in x]
        if points:
            ax.plot(*zip(*points), marker='o', label=label)
    ax.set(xlabel='Rollout ID', ylabel='Mean binary reward', ylim=(-0.05, 1.05))
    ax.legend()
    fig.tight_layout()
    show_plot()
""")
    markdown("## Training and rollout diagnostics\n\nLoss and gradient norm share an axis; "
             "rollout truncation is the fraction of generated responses hitting the length limit.\n")
    code("""train, rollout = data['train'], data['rollout']
if not train and not rollout:
    print('Training and rollout metrics unavailable in this snapshot.')
else:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for key, label in [('train/loss', 'Loss'), ('train/grad_norm', 'Gradient norm')]:
        points = [(x['step'], x[key]) for x in train if key in x]
        if points:
            axes[0].plot(*zip(*points), marker='o', label=label)
    axes[0].set(xlabel='Training step', ylabel='Value')
    if train:
        axes[0].legend()
    for key, label in [('rollout/truncated_ratio', 'Truncated'), ('rollout/repetition_frac', 'Repetition')]:
        points = [(x['step'], x[key]) for x in rollout if key in x]
        if points:
            axes[1].plot(*zip(*points), marker='o', label=label)
    axes[1].set(xlabel='Rollout ID', ylabel='Fraction', ylim=(-0.05, 1.05))
    if rollout:
        axes[1].legend()
    fig.tight_layout()
    show_plot()
""")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                       "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}
