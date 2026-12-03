import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


MAX_FILE_BYTES = 100_000_000
REPOSITORY = "jhshi1879/self-reset"
BRANCH = "master"
REPOSITORY_URL = f"https://github.com/{REPOSITORY}.git"
SECRET_PATTERN = re.compile(
    rb"(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
    rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|Bearer [A-Za-z0-9_./+=-]{16,})"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError(f"Unsafe publication name: {name!r}")
    return name


def check_secrets(data, name):
    if SECRET_PATTERN.search(data):
        raise ValueError(f"Possible credential/private key in {name}; redact before preparing a new bundle.")
    for key, value in os.environ.items():
        if re.search(r"TOKEN|SECRET|PASSWORD|API_KEY", key) and len(value) >= 8 and value.encode() in data:
            raise ValueError(f"Environment credential value detected in {name}; publication blocked.")


def private_path(relative):
    names = {part.lower() for part in relative.parts}
    return bool(names & {".env", ".netrc", ".git-credentials", ".ssh", ".aws", ".git",
                         "credentials.json", "secrets.json", "id_rsa", "id_ed25519", "token",
                         "samples", "pilot-data", "checkpoints"}
                or relative.suffix.lower() in {".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".pem", ".key"})


def candidates(output, code):
    for folder in (code / "slime", code / "tests"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and (path.suffix in (".py", ".sh", ".md", ".txt", ".toml") or path.name == "LICENSE"):
                if "__pycache__" not in path.parts:
                    yield path, Path("code") / path.relative_to(code)
    if (code / "README.md").is_file():
        yield code / "README.md", Path("code/README.md")
    skill = code.parent / ".github/skills/dapo-runpod/SKILL.md"
    if skill.is_file():
        yield skill, Path("skill/SKILL.md")
    for name in ("console.log", "guard.log", "monitor.log", "manifest.json", "arguments.txt", "events.jsonl"):
        path = output / name
        if path.is_file():
            yield path, Path("artifacts") / name
    for name in ("metrics", "wandb", "tensorboard", "ray-logs"):
        for path in sorted((output / name).rglob("*")):
            if path.is_file() and path.suffix not in (".pt", ".bin", ".safetensors", ".ckpt"):
                yield path, Path("artifacts") / path.relative_to(output)


def prepare(output, event, code=None):
    output = output.resolve()
    code = (code or Path(__file__).resolve().parents[2]).resolve()
    bundle = output / "publish" / safe_name(event)
    bundle.mkdir(parents=True, exist_ok=False)
    payload = bundle / "payload"
    payload.mkdir()
    files, excluded = [], []
    for source, relative in candidates(output, code):
        if private_path(relative):
            excluded.append({"path": relative.as_posix(), "reason": "private/model/raw artifact path"})
            continue
        if source.is_symlink() or any(parent.is_symlink() for parent in source.parents
                                      if parent != source.anchor):
            excluded.append({"path": relative.as_posix(), "reason": "symlink; original files only"})
            continue
        size = source.stat().st_size
        if size >= MAX_FILE_BYTES:
            excluded.append({"path": relative.as_posix(), "bytes": size, "reason": "not strictly below 100 MB"})
            continue
        data = source.read_bytes()
        if len(data) >= MAX_FILE_BYTES:
            excluded.append({"path": relative.as_posix(), "bytes": len(data), "reason": "grew to 100 MB"})
            continue
        check_secrets(data, relative)
        destination = payload / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        files.append({"path": relative.as_posix(), "bytes": len(data), "sha256": digest(data)})
    if event == "complete" or re.fullmatch(r"(?:smoke|train)-complete-.+", event):
        module_path = Path(__file__).with_name("analysis_notebook.py")
        spec = importlib.util.spec_from_file_location("dapo_analysis_notebook", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        notebook = module.make_notebook(payload / "artifacts")
        data = (json.dumps(notebook, ensure_ascii=True, allow_nan=False, indent=1) + "\n").encode()
        relative = Path("artifacts/analysis.ipynb")
        if len(data) >= MAX_FILE_BYTES:
            raise ValueError("Rendered analysis notebook is not strictly below 100 MB.")
        check_secrets(data, relative)
        destination = payload / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        files.append({"path": relative.as_posix(), "bytes": len(data), "sha256": digest(data)})
    if not files:
        raise ValueError("No publishable artifacts or code found.")
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", output.name).strip("._-")[:100] or "run"
    if run_name != output.name:
        run_name += "-" + digest(output.name.encode())[:12]
    manifest = {"repository": REPOSITORY, "branch": BRANCH, "run": safe_name(run_name),
                "event": event, "files": files, "excluded": excluded,
                "always_excluded": ["model checkpoints", "raw samples", "pilot datasets", "credentials"]}
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"GitHub publication REVIEW REQUIRED: {bundle}", flush=True)
    print(f"Manifest SHA256: {digest((bundle / 'manifest.json').read_bytes())}; "
          f"{len(files)} files, {len(excluded)} files excluded.", flush=True)
    return bundle


def verify(bundle, payload=None):
    raw = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["repository"] != REPOSITORY or manifest["branch"] != BRANCH:
        raise ValueError("Publication destination differs from the approved repository/master branch.")
    safe_name(manifest["run"])
    safe_name(manifest["event"])
    payload = payload or bundle / "payload"
    expected = set()
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in publication manifest.")
        if private_path(relative):
            raise ValueError(f"Private/model/raw artifact cannot be published: {relative}")
        expected.add(relative.as_posix())
        path = payload / relative
        if path.is_symlink() or not path.resolve().is_relative_to(payload.resolve()):
            raise ValueError(f"Publication symlink/path escape: {relative}")
        if path.stat().st_size >= MAX_FILE_BYTES:
            raise ValueError(f"File is not strictly below 100 MB: {relative}")
        data = path.read_bytes()
        if len(data) != entry["bytes"] or digest(data) != entry["sha256"]:
            raise ValueError(f"Artifact changed after snapshot/review: {relative}")
        check_secrets(data, relative)
    actual = {path.relative_to(payload).as_posix() for path in payload.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("Publication payload contains missing or unreviewed files.")
    return manifest, digest(raw)


def approve(bundle, reviewed_hash):
    _, current_hash = verify(bundle)
    if current_hash != reviewed_hash:
        raise ValueError("Reviewed manifest hash does not match this bundle.")
    (bundle / "approval.json").write_text(json.dumps({"reviewed_manifest_sha256": current_hash}) + "\n")
    print("Recorded explicit review for this immutable bundle; push it to publish.")


def push(bundle):
    manifest, current_hash = verify(bundle)
    if not (bundle / "approval.json").is_file():
        raise ValueError("Explicit per-bundle review is required before any GitHub operation.")
    approval = json.loads((bundle / "approval.json").read_text())
    if approval.get("reviewed_manifest_sha256") != current_hash:
        raise ValueError("Explicit per-bundle review is missing or stale.")
    if (bundle / "published.json").exists():
        raise ValueError("This bundle already has a publication receipt.")
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_COUNT="1",
                       GIT_CONFIG_KEY_0="credential.https://github.com.helper",
                       GIT_CONFIG_VALUE_0="!gh auth git-credential")
    with tempfile.TemporaryDirectory(prefix="dapo-publish-") as temporary:
        checkout = Path(temporary) / "repo"
        subprocess.run(["gh", "repo", "clone", REPOSITORY_URL, str(checkout), "--",
                        "--branch", BRANCH, "--single-branch", "--depth", "1"],
                       check=True, env=environment)
        relative = Path("dapo-runs") / manifest["run"] / manifest["event"]
        destination = checkout / relative
        if not destination.resolve().is_relative_to(checkout.resolve()):
            raise ValueError("Remote publication directory escapes the checkout.")
        if destination.exists():
            raise ValueError("Remote publication path already exists; refusing to overwrite it.")
        shutil.copytree(bundle / "payload", destination)
        verify(bundle, payload=destination)
        shutil.copyfile(bundle / "manifest.json", destination / "publication-manifest.json")
        # Recheck the immutable snapshot immediately before staging.
        verify(bundle)
        def git(*args):
            try:
                return subprocess.run(["git", "-C", str(checkout), *args], check=True,
                                      text=True, capture_output=True, env=environment).stdout.strip()
            except subprocess.CalledProcessError as error:
                print(error.stderr, file=sys.stderr)
                raise
        if git("remote", "get-url", "origin") != REPOSITORY_URL or git("symbolic-ref", "--short", "HEAD") != BRANCH:
            raise ValueError("Cloned remote or branch differs from the approved publishing destination.")
        git("add", "--", relative.as_posix())
        git("-c", "user.name=DAPO run publisher", "-c", "user.email=dapo-publisher@users.noreply.github.com",
            "commit", "-m", f"Publish DAPO {manifest['run']} {manifest['event']}\n\n"
            "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>")
        commit = git("rev-parse", "HEAD")
        git("push", "origin", f"HEAD:refs/heads/{BRANCH}")
        remote = git("ls-remote", "origin", f"refs/heads/{BRANCH}").split()[0]
        if remote != commit:
            raise RuntimeError("Remote branch read-back did not match the published commit.")
    receipt = {"repository": REPOSITORY, "branch": BRANCH, "commit": commit,
               "url": f"https://github.com/{REPOSITORY}/tree/{commit}/{relative.as_posix()}"}
    (bundle / "published.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Published and verified: {receipt['url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review-gated DAPO GitHub publishing; never uploads checkpoints.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    preparation = subcommands.add_parser("prepare")
    preparation.add_argument("output", type=Path)
    preparation.add_argument("--event", required=True)
    approval = subcommands.add_parser("approve")
    approval.add_argument("bundle", type=Path)
    approval.add_argument("--reviewed-manifest-sha256", required=True)
    approval.add_argument("--confirm-reviewed", action="store_true", required=True)
    publication = subcommands.add_parser("push")
    publication.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.event)
    elif args.command == "approve":
        approve(args.bundle, args.reviewed_manifest_sha256)
    else:
        push(args.bundle)
