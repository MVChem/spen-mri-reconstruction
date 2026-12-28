"""Simulate SPEN measurements from magnitude images, or check the paper benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fetch_artifacts import ROOT, verify_artifacts

from .encoding import spen_matrices
from .forward import add_noise, encode, receiver_fields, starting_noise

SAMPLER_SEED = 72


def load_images(path, normalize):
    images = np.load(path)
    if images.ndim == 2:
        images = images[None]
    if images.ndim == 4 and images.shape[1] == 1:
        images = images[:, 0]
    if images.ndim != 3 or np.iscomplexobj(images):
        raise ValueError("Expected real magnitudes with shape (N, H, W)")
    if images.shape[1] % 8 or images.shape[2] % 8:
        raise ValueError("The prior needs image dimensions divisible by 8")
    if np.issubdtype(images.dtype, np.integer):
        images = images / np.iinfo(images.dtype).max
    images = images.astype(np.float32)
    if normalize:
        scale = np.quantile(np.maximum(images, 0), 0.995, axis=(1, 2), keepdims=True)
        images = np.clip(images / np.maximum(scale, 1e-6), 0, 1).astype(np.float32)
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Magnitudes must lie in [0, 1]. Scale them or add --normalize.")
    return images


def simulate(args):
    images = load_images(args.images, args.normalize)
    count, height, width = images.shape
    matrices = spen_matrices(height, args.fov_mm, args.r_value)
    # CPU generators give the same case on every machine.
    fields = receiver_fields(height, width, args.seed)
    clean = encode(torch.from_numpy(images), torch.from_numpy(matrices["encoding"]), fields)
    clean[:, :, 1::2] *= complex(np.exp(1j * args.even_phase))
    observation = add_noise(clean, args.noise, args.seed + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output folder")
    np.savez_compressed(
        args.out / "simulation.npz",
        observation=observation.numpy(),
        amplitudes=fields.abs()[None].numpy(),
        initial=starting_noise(count, height, width, SAMPLER_SEED).numpy(),
        **matrices,
    )
    # Kept apart from the inputs. Reconstruction reads simulation.npz only.
    np.savez_compressed(args.out / "reference.npz", reference=images, fields=fields.numpy())
    released = json.loads((ROOT / "inputs/manifest.json").read_text())
    sampler = {"steps": 60, "sigma_noise": max(args.noise, 1e-3), "lamb": 1.0, "seed": SAMPLER_SEED}
    manifest = {
        "initialization": released["initialization"],
        "refinement": released["refinement"],
        "simulation": {
            "fov_mm": args.fov_mm,
            "r_value": args.r_value,
            "noise": args.noise,
            "even_phase_rad": args.even_phase,
            "seed": args.seed,
        },
        "cases": [
            {
                "id": f"case_{i:04}",
                "cohort": "simulation",
                "checkpoint": "checkpoints/simulation.safetensors",
                "input": "simulation.npz",
                "common_scanner_phase": False,
                "sampler": sampler,
                "display_scale": 1.0,
                "rotate_display_180": False,
                "index": i,
            }
            for i in range(count)
        ],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {count} cases to {args.out}")


def benchmark_images(cases):
    """Look up the 30 reference magnitudes in the rodent test partition."""
    verify_artifacts("training_data/rodent/manifest.json", "training_data/rodent/test.npy")
    folder = ROOT / "training_data/rodent"
    records = json.loads((folder / "manifest.json").read_text())["records"]["test"]
    rows = {record["key"]: i for i, record in enumerate(records)}
    test = np.load(folder / "test.npy", mmap_mode="r")
    images = [test[rows[case["source_key"]]] / np.float32(65535) for case in cases]
    # Every second mouse is rotated to cover both orientations.
    images = [np.rot90(im, 2) if c["source"]["rotate_180"] else im for im, c in zip(images, cases)]
    return np.stack(images).astype(np.float32)


def check(name, actual, expected, tolerance):
    error = float(np.abs(actual - expected).max())
    if error > tolerance:
        raise ValueError(f"{name} differs from the archive by {error:.3g}")
    print(f"{name:<14} maximum difference {error:.2g}")


def check_benchmark():
    """Rebuild the noise-free benchmark and check what the noise adds to it."""
    verify_artifacts()
    cases = json.loads((ROOT / "inputs/manifest.json").read_text())["cases"]
    with np.load(ROOT / "inputs/simulation.npz") as archive:
        released = dict(archive)
    with np.load(ROOT / "inputs/forward_model.npz") as archive:
        fields = archive["fields"]
    with np.load(ROOT / "results/reconstructions.npz") as archive:
        reference = archive["simulation_reference"]
    images = benchmark_images(cases)
    matrices = spen_matrices()
    check("reference", images, reference, 1e-6)
    check("encoding", matrices["encoding"], released["encoding"], 5e-6)
    check("inva", matrices["inva"], released["inva"], 1e-6)
    check("amplitudes", np.abs(fields), released["amplitudes"][0], 1e-6)

    clean = encode(*map(torch.from_numpy, (images, matrices["encoding"], fields))).numpy()
    noise = released["observation"] - clean
    parts = np.stack([noise.real, noise.imag])
    print(f"noise          mean {parts.mean():.2g}, standard deviation {parts.std():.5f}")
    if abs(parts.mean()) > 1e-4 or abs(parts.std() - 0.01) > 1e-4:
        raise ValueError("The residual is inconsistent with the documented noise level")
    print("All 30 cases match the forward model with noise of 0.01 per component.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="NPY magnitudes with shape (N, H, W)")
    source.add_argument("--benchmark", action="store_true", help="Check the 30 paper cases")
    parser.add_argument("--out", type=Path, help="Empty output folder for --images")
    parser.add_argument("--normalize", action="store_true", help="Scale by the 99.5th percentile")
    parser.add_argument("--fov-mm", type=float, default=16.0, help="Field of view along SPEN")
    parser.add_argument("--r-value", type=float, default=120.0, help="Chirp time-bandwidth product")
    parser.add_argument("--noise", type=float, default=0.01, help="Standard deviation per component")
    parser.add_argument("--even-phase", type=float, default=0.0, help="Phase error in rad")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.benchmark:
        check_benchmark()
        return
    if not args.out:
        parser.error("--images requires --out")
    if args.noise < 0 or args.fov_mm <= 0 or args.r_value <= 0:
        parser.error("Noise must be nonnegative. Field of view and R must be positive.")
    simulate(args)


if __name__ == "__main__":
    main()
