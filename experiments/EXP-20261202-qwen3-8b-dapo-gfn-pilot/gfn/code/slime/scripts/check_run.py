import argparse
import json
from pathlib import Path


def verify(output, stage, epochs=3):
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    steps = [event for event in events if event["event"] == "optimizer_step"]
    if len(steps) < (2 if stage in ("smoke", "resume-smoke") else 1):
        raise ValueError("Missing completed optimizer steps.")
    last = steps[-1]["rollout_id"]
    for name in ("checkpoint", "weight_sync", "final_evaluation"):
        if not any(event["event"] == name and event["rollout_id"] == last for event in events):
            raise ValueError(f"Missing final {name} for rollout {last}.")
    if stage == "smoke" and not any(event["event"] == "initial_evaluation" for event in events):
        raise ValueError("Missing initial evaluation.")
    final = next(event for event in reversed(events) if event["event"] == "final_evaluation")
    if stage == "train" and final["epoch"] < epochs:
        raise ValueError(f"Training stopped at epoch {final['epoch']}, expected {epochs}.")
    iteration = (output / "latest_checkpointed_iteration.txt").read_text().strip()
    if not iteration.isdigit():
        raise ValueError("Invalid checkpoint tracker.")
    if int(iteration) != last:
        raise ValueError("Checkpoint tracker does not match the final trained rollout.")
    checkpoint = output / f"iter_{int(iteration):07d}"
    if not checkpoint.is_dir() or not any(
        p.is_file() and p.name != "gfn_flow.pt" and p.stat().st_size for p in checkpoint.rglob("*")
    ):
        raise ValueError(f"Missing checkpoint shards: {checkpoint}")
    manifest = json.loads((output / "manifest.json").read_text())
    if stage == "resume-smoke":
        source = manifest.get("resume_from")
        if not source:
            raise ValueError("Resume smoke is missing its source checkpoint.")
        previous = (Path(source) / "latest_checkpointed_iteration.txt").read_text().strip()
        if not previous.isdigit() or steps[0]["rollout_id"] != int(previous) + 1:
            raise ValueError("Resume smoke did not start after the source checkpoint.")
    if manifest["settings"].get("post_train_model", "dapo") == "gfn":
        flow = checkpoint / "gfn_flow.pt"
        if not flow.is_file() or not flow.stat().st_size:
            raise ValueError(f"Missing GFN prefix-flow checkpoint: {flow}")
    for path in (output / f"rollout/global_dataset_state_dict_{last}.pt",
                 output / f"samples/{last}.pt", output / f"samples/eval_{last}.pt"):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing saved rollout or evaluation: {path}")
    print(f"Verified {stage}: {len(steps)} optimizer steps, epoch {final['epoch']}, checkpoint {checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("smoke", "resume-smoke", "train"))
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    verify(args.output, args.stage, args.epochs)
