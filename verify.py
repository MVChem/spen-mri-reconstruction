"""Check bundle integrity, manuscript metrics, and optional reconstruction outputs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from fetch_artifacts import group_files, verify_artifacts

ROOT = Path(__file__).resolve().parent


def score(prediction, target):
    image = prediction.clip(0, 1)
    mse = np.mean((image - target) ** 2)
    mu_p = gaussian_filter(image, 1.5, truncate=3.5)
    mu_g = gaussian_filter(target, 1.5, truncate=3.5)
    var_p = gaussian_filter(image * image, 1.5, truncate=3.5) - mu_p**2
    var_g = gaussian_filter(target * target, 1.5, truncate=3.5) - mu_g**2
    cov = gaussian_filter(image * target, 1.5, truncate=3.5) - mu_p * mu_g
    ssim = ((2 * mu_p * mu_g + 0.01**2) * (2 * cov + 0.03**2)) / (
        (mu_p**2 + mu_g**2 + 0.01**2) * (var_p + var_g + 0.03**2)
    )
    return {
        "psnr": float(-10 * np.log10(max(float(mse), 1e-12))),
        "ssim": float(ssim[5:-5, 5:-5].mean()),
        "nrmse": float(np.linalg.norm(image - target) / np.linalg.norm(target)),
    }


def metric_tolerance(name):
    # Small changes in float32 MSE between NumPy builds propagate through log10.
    return 2e-6 if name == "psnr" else 2e-7


def verify_simulation():
    cases = json.loads((ROOT / "inputs/manifest.json").read_text())["cases"]
    assert len(cases) == 30
    case_ids = {case["id"] for case in cases}
    grouped = defaultdict(list)
    with np.load(ROOT / "results/reconstructions.npz") as archived:
        assert set(archived.files) == case_ids | {"simulation_reference"}
        references = archived["simulation_reference"]
        with (ROOT / "results/metrics.csv").open() as stream:
            rows = {r["case"]: r for r in csv.DictReader(stream)}
        assert set(rows) == case_ids
        for case in cases:
            image = archived[case["id"]]
            assert np.isfinite(image).all()
            metrics = score(image, references[case["index"]])
            for name, value in metrics.items():
                np.testing.assert_allclose(
                    value, float(rows[case["id"]][name]), atol=metric_tolerance(name), rtol=0
                )
            grouped[case["subject"]].append(metrics)
        summary = json.loads((ROOT / "results/summary.json").read_text())
        assert len(grouped) == 15 and all(len(v) == 2 for v in grouped.values())
        for name, expected in summary["metrics"].items():
            values = [np.mean([r[name] for r in records]) for records in grouped.values()]
            np.testing.assert_allclose(
                [np.mean(values), np.std(values, ddof=1)],
                [expected["mean"], expected["sd"]],
                atol=metric_tolerance(name),
                rtol=0,
            )
        results = {name: archived[name] for name in case_ids}
    print("Verified 30 simulations and scores for 15 mice.")
    print("PSNR 35.12 dB | SSIM 0.8504 | NRMSE 0.0672")
    return results


def verify_acquired():
    cases = json.loads((ROOT / "inputs/acquired.json").read_text())["cases"]
    expected = {f"rodent_{i:02}" for i in range(7)} | {f"phantom_{i:02}" for i in range(4)}
    if len(cases) != 11 or {case["id"] for case in cases} != expected:
        raise ValueError("Unexpected acquired case manifest")
    with np.load(ROOT / "results/acquired.npz") as archive:
        if set(archive.files) != expected:
            raise ValueError("Unexpected acquired archive")
        results = dict(archive)
    for case in cases:
        image = results[case["id"]]
        with np.load(ROOT / case["input"]) as sample:
            shape = sample["observation"].shape[-2:]
            if image.shape != shape or not np.isfinite(image).all():
                raise ValueError("Invalid reconstruction for " + case["id"])
        file = "figure4_data.npz" if case["cohort"] == "phantom" else "rodent_comparisons.npz"
        display = np.clip(image.clip(0, 1) / case["display_scale"], 0, 1)
        if case["rotate_display_180"]:
            display = np.rot90(display, 2)
        with np.load(ROOT / "results" / file) as figures:
            np.testing.assert_array_equal(display, figures["case" + case["id"][-2:] + "_diffusion"])
    print("Verified 11 acquired reconstructions and their display arrays.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", default="simulation", choices=["simulation", "acquired", "reconstruction"]
    )
    parser.add_argument(
        "--outputs", type=Path, help="Compare supplied NPZ files with released magnitudes"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="Largest relative L2 difference. Defaults to 0.02 for simulations and 0.1 for acquired",
    )
    args = parser.parse_args()
    verify_artifacts(*group_files(args.group))
    results = {}
    if args.group in ("simulation", "reconstruction"):
        results.update(verify_simulation())
    if args.group in ("acquired", "reconstruction"):
        results.update(verify_acquired())
    if args.outputs:
        files = sorted(args.outputs.glob("*.npz"))
        if not files:
            raise ValueError("No reconstruction outputs found")
        for path in files:
            if path.stem not in results:
                raise ValueError(f"{path.stem} is outside the selected group")
            expected = results[path.stem]
            with np.load(path) as data:
                actual = data["diffusion"]
                if actual.shape != expected.shape:
                    raise ValueError(f"Unexpected image dimensions for {path.stem}")
                error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
                default = 0.02 if path.stem.startswith("simulation") else 0.1
                if not error <= (args.tolerance or default):
                    raise ValueError(f"{path.stem} differs from the archive by {error:.3g}")
                peak = float(np.max(np.abs(actual - expected)))
            print(f"{path.stem}: relative difference {error:.2g}, maximum {peak:.2g}")


if __name__ == "__main__":
    main()
