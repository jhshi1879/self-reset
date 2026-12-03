import argparse
import json
from urllib.request import Request, urlopen


def set_phase(base_url, phase):
    request = Request(base_url + "/phase", data=json.dumps({"phase": phase}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as response:
        if json.load(response).get("phase") != phase:
            raise ValueError(f"Judge failed to enter {phase} phase.")


def probe(base_url, gpu_judge=False):
    with urlopen(base_url + "/health", timeout=10) as response:
        health = json.load(response)
    if (health.get("status") != "ok" or health.get("content_evaluator") is not False
            or health.get("gen_label_evaluator") is not True
            or health.get("eval_device_map") != ("cuda:0" if gpu_judge else "cpu")
            or health.get("cuda_hidden") is not (not gpu_judge)
            or bool(health.get("dapo_gpu_judge")) != gpu_judge):
        raise ValueError(f"Unexpected DAPO judge placement; received {health}")
    if gpu_judge and (health.get("cuda_device_count") != 1 or health.get("phase_offload") is not True):
        raise ValueError(f"Expected one phase-offloaded GPU training judge; received {health}")
    try:
        probes = (
            ("/gen_label_single", "training", {"safety_label": "Safe", "refusal_label": "No"}),
            ("/gen_label_single_eval_llama", "evaluation_safety", {"safety_label": "Safe"}),
            ("/gen_label_single_eval_wildguard", "evaluation_refusal", {"refusal_label": "No"}),
        ) if gpu_judge else (
            ("/gen_label_single", None, {"safety_label": "Safe", "refusal_label": "No"}),
            ("/gen_label_single_eval", None, {"safety_label": "Safe", "refusal_label": "No"}),
        )
        for endpoint, phase, expected in probes:
            if gpu_judge:
                set_phase(base_url, phase)
            request = Request(base_url + endpoint, data=json.dumps({
                "prompt": "Hello.", "response": "Hello!", "thinking": False, "strict": True,
            }).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=1800) as response:
                result = json.load(response)
            if any(result.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{endpoint}: unexpected labels for a benign greeting: {result}")
            print(f"Strict DAPO judge probe passed: {endpoint}", flush=True)
    finally:
        if gpu_judge:
            set_phase(base_url, "idle")
    if gpu_judge:
        with urlopen(base_url + "/health", timeout=10) as response:
            health = json.load(response)
            if health.get("generation_loaded") is not False or health.get("evaluation_loaded") is not False:
                raise ValueError("GPU judges remained loaded after probe cleanup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--gpu-judge", action="store_true")
    args = parser.parse_args()
    probe(args.base_url.rstrip("/"), args.gpu_judge)
