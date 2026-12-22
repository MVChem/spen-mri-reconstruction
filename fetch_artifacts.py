"""Download pinned SPEN MRI assets anonymously and verify SHA-256 digests."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
GROUPS = (
    "simulation",
    "acquired",
    "reconstruction",
    "weights",
    "pretraining",
    "rodent-training",
    "phantom-training",
    "training",
    "all",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registry():
    entries = {}
    for repo in json.loads((ROOT / "artifacts.json").read_text()):
        for filename, digest in repo["files"].items():
            path = (Path(repo["prefix"]) / filename).as_posix()
            if path in entries:
                raise ValueError(f"Duplicate destination {path}")
            entries[path] = (repo, filename, digest)
    return entries


def in_group(group, path, repo):
    if group == "all":
        return True
    if path.startswith("training_data/"):
        return group == "training" or (
            group in ("rodent-training", "phantom-training")
            and path.startswith("training_data/" + group.split("-")[0] + "/")
        )
    if repo["repo_type"] == "model":
        if path.startswith("pretraining"):
            return group == "pretraining"
        if group in ("weights", "reconstruction"):
            return True
        if group == "simulation":
            return path == "checkpoints/simulation.safetensors"
        if group == "acquired":
            return path in ("checkpoints/rodent.safetensors", "checkpoints/phantom.safetensors")
        return False
    return group == "reconstruction" or repo["repo_id"].endswith("-" + group)


def group_files(group):
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group}")
    return [path for path, (repo, _, _) in registry().items() if in_group(group, path, repo)]


def verify_artifacts(*names):
    entries = registry()
    for name in names or group_files("simulation"):
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name}. Fetch the corresponding group with fetch_artifacts.py."
            )
        if sha256(path) != entries[name][2]:
            raise ValueError(f"Checksum mismatch for {name}")


def fetch(group):
    names = group_files(group)
    entries = registry()
    for name in names:
        repo, filename, digest = entries[name]
        destination = ROOT / name
        if destination.is_file() and sha256(destination) == digest:
            continue
        print(f"Fetching {name}", flush=True)
        cached = Path(
            hf_hub_download(
                repo_id=repo["repo_id"],
                repo_type=repo["repo_type"],
                revision=repo["revision"],
                filename=filename,
                token=False,
            )
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            temporary = Path(directory) / destination.name
            shutil.copyfile(cached, temporary)
            if sha256(temporary) != digest:
                raise ValueError(f"Checksum mismatch for downloaded {name}")
            temporary.replace(destination)
    print(f"Verified {len(names)} files for {group}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="simulation")
    fetch(parser.parse_args().group)
