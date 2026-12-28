"""Reconstruct simulated or acquired SPEN cases from local observations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fetch_artifacts import verify_artifacts
from src.initialization import AcquiredPhaseInitConfig
from src.pipeline import calibrate_hybrid_phase, reconstruct_hybrid_phase
from src.prior import load_strong_prior
from src.refinement import IterativePhaseConfig

ROOT = Path(__file__).resolve().parent


def reconstruct(case, config, prior, device, output):
    with np.load(ROOT / case["input"]) as data:
        arrays = {key: data[key].copy() for key in data.files}
    if case["cohort"] == "simulation":
        index = case["index"]
        for key in ["observation", "initial"]:
            arrays[key] = arrays[key][index : index + 1]
    tensors = {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
    # Preserve scanner tensor layout and its floating-point reduction order.
    for key, strides in case.get("tensor_strides", {}).items():
        value = tensors[key]
        restored = torch.empty_strided(value.shape, strides, dtype=value.dtype, device=device)
        tensors[key] = restored.copy_(value)
    calibration = calibrate_hybrid_phase(
        tensors["observation"],
        tensors["encoding"],
        tensors["inva"],
        tensors["odd"],
        tensors["even"],
        tensors["amplitudes"],
        common_phase_enabled=case["common_scanner_phase"],
        initialization=AcquiredPhaseInitConfig(**config["initialization"]),
        refinement=IterativePhaseConfig(**config["refinement"]),
    )
    image, phase, residual, _, report = reconstruct_hybrid_phase(
        prior,
        tensors["encoding"],
        calibration,
        tensors["initial"],
        refinement=IterativePhaseConfig(**config["refinement"]),
        **case["sampler"],
    )
    assert not any(p.requires_grad or p.grad is not None for p in prior.parameters())
    native = ((image[0, 0] + 1) / 2).cpu().numpy()
    display = np.clip(native.clip(0, 1) / case["display_scale"], 0, 1)
    if case["rotate_display_180"]:
        display = np.rot90(display, 2).copy()
    assert np.isfinite(native).all()
    np.savez_compressed(
        output / (case["id"] + ".npz"),
        diffusion=native,
        display=display,
        final_phase=phase.cpu().numpy(),
        field_residual=residual.cpu().numpy(),
    )
    record = {
        "case": case["id"],
        "sampler": case["sampler"],
        "calibration": calibration["report"],
        "refinement": report,
    }
    (output / (case["id"] + ".json")).write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        default="simulation_03",
        help="A case ID, all (30 simulations), acquired (11 frames), or both (41)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--prior",
        type=Path,
        help="Override the released checkpoint with a trained SafeTensors prior for a single cohort",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Cases written by simulation.generate. Combine with a case ID or --case all",
    )
    args = parser.parse_args()
    selected = []
    if args.manifest:
        manifests = []
        config = json.loads(args.manifest.read_text())
        for case in config["cases"]:
            case["input"] = str((args.manifest.parent / case["input"]).resolve())
            if args.case in ("all", case["id"]):
                selected.append((case, config))
    elif args.case in ("both", "all") or args.case.startswith("simulation_"):
        manifests = ["inputs/manifest.json"]
    elif args.case == "acquired" or args.case.startswith(("rodent_", "phantom_")):
        manifests = ["inputs/acquired.json"]
    else:
        parser.error("Unknown case: " + args.case)
    if args.case == "both":
        manifests.append("inputs/acquired.json")
    for manifest in manifests:
        verify_artifacts(manifest)
        config = json.loads((ROOT / manifest).read_text())
        for case in config["cases"]:
            if args.case in ("all", "both", "acquired", case["id"]):
                selected.append((case, config))
    if not selected:
        parser.error("Unknown case: " + args.case)
    if args.prior and len({case["cohort"] for case, _ in selected}) != 1:
        parser.error("--prior requires a single cohort")
    keys = [] if args.manifest else ["input"]
    if not args.prior:
        keys.append("checkpoint")
    verify_artifacts(*dict.fromkeys(case[k] for case, _ in selected for k in keys))
    args.out.mkdir(parents=True, exist_ok=True)
    for case, config in selected:
        for suffix in [".npz", ".json"]:
            path = args.out / (case["id"] + suffix)
            if path.exists():
                raise FileExistsError("Choose a fresh output folder: " + str(path))
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    loaded, prior = None, None
    for case, config in selected:
        if loaded != case["checkpoint"]:
            prior, _ = load_strong_prior(args.prior or ROOT / case["checkpoint"], device)
            loaded = case["checkpoint"]
        started = time.monotonic()
        print("Reconstructing " + case["id"], flush=True)
        reconstruct(case, config, prior, device, args.out)
        print(f"Saved {case['id']} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
