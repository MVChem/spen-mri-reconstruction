"""Download and check the files needed to reproduce the simulation benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent


def repositories():
    return json.loads((ROOT / "artifacts.json").read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_artifacts(*names):
    checksums = {
        name: checksum
        for repo in repositories()
        for name, checksum in repo["files"].items()
    }
    for name in names or checksums:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Run python fetch_artifacts.py.")
        if sha256(path) != checksums[name]:
            raise ValueError(f"Checksum mismatch for {name}. Run python fetch_artifacts.py.")


def fetch():
    for repo in repositories():
        for name, checksum in repo["files"].items():
            destination = ROOT / name
            if destination.is_file() and sha256(destination) == checksum:
                continue
            cached = Path(hf_hub_download(
                repo_id=repo["repo_id"],
                repo_type=repo["repo_type"],
                revision=repo["revision"],
                filename=name,
                token=False,
            ))
            if sha256(cached) != checksum:
                raise ValueError(f"Checksum mismatch for the Hub file {name}")

            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as directory:
                temporary = Path(directory) / destination.name
                shutil.copyfile(cached, temporary)
                temporary.replace(destination)
            print(f"Downloaded {name}")
    verify_artifacts()
    print("All benchmark files verified.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fetch()
