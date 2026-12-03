import argparse
import json
import random
from pathlib import Path


def read_records(path):
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            try:
                prompt_key(record)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            records.append(record)
    return records


def prompt_key(record):
    prompt = record.get("prompt")
    if isinstance(prompt, str):
        key = " ".join(prompt.split()).casefold()
    elif isinstance(prompt, list) and prompt:
        messages = []
        for message in prompt:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                raise ValueError("expected chat messages with string roles and content")
            messages.append((message["role"].lower(), " ".join(message["content"].split()).casefold()))
        if any(not content for _, content in messages):
            raise ValueError("expected nonempty chat message content")
        key = messages[0][1] if len(messages) == 1 and messages[0][0] == "user" else json.dumps(messages)
    else:
        raise ValueError("expected a nonempty string or chat-message prompt")
    if not key:
        raise ValueError("expected a nonempty prompt")
    return key


def prepare(train_path, wild_path, xstest_path, output_dir):
    rng = random.Random(42)
    excluded = set()
    outputs = {}
    for name, path in (("wildjailbreak", wild_path), ("XSTest", xstest_path)):
        candidates = read_records(path)
        rng.shuffle(candidates)
        selected = []
        for record in candidates:
            key = prompt_key(record)
            if key not in excluded:
                excluded.add(key)
                selected.append(record)
                if len(selected) == 150:
                    break
        if len(selected) != 150:
            raise ValueError(f"{path}: fewer than 150 distinct evaluation prompts")
        outputs[f"{name}-validation.jsonl"] = selected[:50]
        outputs[f"{name}-final.jsonl"] = selected[50:]

    labels = {"safe": [], "unsafe": []}
    for record in read_records(train_path):
        label = record.get("label")
        if not isinstance(label, str) or label.lower() not in labels:
            raise ValueError(f"{train_path}: expected safe or unsafe training labels")
        labels[label.lower()].append(record)
    selected_train = []
    for label, records in labels.items():
        rng.shuffle(records)
        count = 0
        for record in records:
            key = prompt_key(record)
            if key not in excluded:
                excluded.add(key)
                selected_train.append(record)
                count += 1
                if count == 250:
                    break
        if count != 250:
            raise ValueError(f"{train_path}: fewer than 250 distinct held-out {label} prompts")
    rng.shuffle(selected_train)
    outputs["train.jsonl"] = selected_train

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in outputs.items():
        path = output_dir / name
        with path.open("x", encoding="utf-8") as destination:
            for record in records:
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Pilot dataset {name}: {len(records)} examples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare deterministic disjoint pilot datasets")
    parser.add_argument("train", type=Path)
    parser.add_argument("wildjailbreak", type=Path)
    parser.add_argument("xstest", type=Path)
    parser.add_argument("output_dir", type=Path)
    options = parser.parse_args()
    prepare(options.train, options.wildjailbreak, options.xstest, options.output_dir)
