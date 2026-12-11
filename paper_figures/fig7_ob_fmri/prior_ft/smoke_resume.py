"""Verify that restarting after SIGKILL at smoke step 10 reproduces the reference run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ.get("SPEN_DATA", "spen_data"))
SCRATCH = ROOT / "ob_fmri/prior_ft"
RODENT = ROOT / ("hf_cache/models--txz32102--spen-mri-diffusion-priors/snapshots/"
                 "2c3540043675ee6221dda7e3847cb86dfe59efbd/checkpoints/rodent.safetensors")
TRAINER = Path(__file__).with_name("finetune.py")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(cmd, kill_after_checkpoint):
    started = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS=str(min(4, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                          text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if kill_after_checkpoint and line.startswith("{") and json.loads(line).get("saved_step") == 10:
                proc.kill()
        status = proc.wait()
    expected = -signal.SIGKILL if kill_after_checkpoint else 0
    if status != expected:
        raise RuntimeError(f"Expected exit {expected}, observed {status}")
    return dict(status=status, elapsed_sec=time.monotonic() - started)


def compare(left, right):
    import torch
    torch.set_num_threads(1)
    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b

    artifacts = {}
    for name in ("ema.safetensors", "train_metrics.jsonl", "samples_final.png", "latest.pt"):
        a, b = sha(left / name), sha(right / name)
        artifacts[name] = dict(reference=a, resumed=b, identical=a == b)
    ref, resumed = (torch.load(p / "latest.pt", map_location="cpu", weights_only=False)
                    for p in (left, right))
    assert ref.keys() == resumed.keys() and ref["step"] == resumed["step"] == 20
    equality = {k: equal(ref[k], resumed[k]) for k in ref}
    assert all(equality.values()), equality
    assert all(artifacts[n]["identical"] for n in ("ema.safetensors", "train_metrics.jsonl", "samples_final.png"))
    return dict(artifacts=artifacts, state_field_equality=equality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SCRATCH / "smoke/resume_test")
    parser.add_argument("--stage1", type=Path, default=SCRATCH / "data/stage1")
    parser.add_argument("--init", type=Path, default=RODENT)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    a, b = args.out / "train", args.out / "train_resume"
    if a.exists() or b.exists():
        parser.error("Choose a fresh --out for the interruption test")
    common = [sys.executable, "-B", str(TRAINER), "--smoke", "--stage1", str(args.stage1),
              "--init", str(args.init), "--seed", str(args.seed), "--out"]
    timings = {"uninterrupted": run([*common, str(a)], False),
               "killed": run([*common, str(b)], True),
               "resumed": run([*common, str(b)], False)}
    results = dict(runs=timings, **compare(a, b))
    (args.out / "resume_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
