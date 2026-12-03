import hashlib
import json
import math
import os
from pathlib import Path
import sys


def write_manifest(output, resume, values):
    settings = dict(zip(("prompts_per_rollout", "samples_per_prompt", "response_tokens",
                         "prompt_tokens", "tokens_per_gpu", "dynamic_sampling_batches"),
                        map(int, values)))
    settings["model"] = "Qwen/Qwen3-8B"
    settings["post_train_model"] = os.environ.get("POST_TRAIN_MODEL", "dapo")
    if settings["post_train_model"] not in ("dapo", "gfn"):
        raise ValueError("POST_TRAIN_MODEL must be dapo or gfn.")
    if settings["post_train_model"] == "gfn":
        beta = float(os.environ.get("GFN_BETA", "1"))
        temperature = float(os.environ.get("GFN_REWARD_TEMPERATURE", "1"))
        lam = float(os.environ.get("GFN_SUBTRAJECTORY_LAMBDA", "1"))
        if not (math.isfinite(beta) and beta >= 0 and math.isfinite(temperature) and temperature > 0
                and math.isfinite(lam) and 0 < lam <= 1):
            raise ValueError("Invalid GFN beta, reward temperature, or subtrajectory lambda.")
        settings["gfn"] = {
            "beta": beta, "reward_temperature": temperature, "subtrajectory_lambda": lam,
            "reference_distribution_temperature": 1.0, "policy_sampling_temperature": 0.7,
            "flow_head": "single-gpu-fp32-linear-v1",
        }
    settings["judge_placement"] = "all-gpu-bf16-staged-eval-v1" if os.environ.get("DAPO_GPU_JUDGE") == "YES" else "cpu"
    settings["datasets"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((output / "pilot-data").glob("*.jsonl"))
    }
    if len(settings["datasets"]) != 5:
        raise ValueError("Expected five pilot dataset files.")
    if resume:
        source = Path(resume).resolve()
        previous = json.loads((source / "manifest.json").read_text())
        previous_settings = dict(previous["settings"])
        previous_settings.setdefault("judge_placement", "cpu")
        previous_settings.setdefault("post_train_model", "dapo")
        if previous_settings != settings:
            raise ValueError("Resume settings or pilot data differ from the source run.")
        iteration = (source / "latest_checkpointed_iteration.txt").read_text().strip()
        if not iteration.isdigit():
            raise ValueError("Invalid resume checkpoint tracker.")
        rollout_id = int(iteration)
        if not (source / f"rollout/global_dataset_state_dict_{rollout_id}.pt").is_file():
            raise ValueError("Resume checkpoint is missing matching dataset state.")
        if not (source / f"iter_{int(iteration):07d}").is_dir():
            raise ValueError("Resume checkpoint shards are missing.")
        if settings["post_train_model"] == "gfn":
            flow = source / f"iter_{int(iteration):07d}" / "gfn_flow.pt"
            if not flow.is_file() or not flow.stat().st_size:
                raise ValueError("Resume checkpoint is missing prefix-flow head and optimizer state.")
    (output / "manifest.json").write_text(json.dumps({
        "settings": settings, "resume_from": str(Path(resume).resolve()) if resume else None,
    }, indent=2) + "\n")


if __name__ == "__main__":
    write_manifest(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
