"""Score reconstructions of custom simulations against their reference magnitudes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.simulation / "manifest.json").read_text())["cases"]
    with np.load(args.simulation / "reference.npz") as archive:
        references = archive["reference"]
    rows = []
    for case in cases:
        path = args.outputs / f"{case['id']}.npz"
        if path.is_file():
            with np.load(path) as output:
                rows.append({"case": case["id"], **score(output["diffusion"], references[case["index"]])})
    if not rows:
        raise FileNotFoundError("No matching reconstructions in " + str(args.outputs))
    with (args.outputs / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("{case}  PSNR {psnr:.2f} dB  SSIM {ssim:.4f}  NRMSE {nrmse:.4f}".format(**row))
    mean = {name: np.mean([row[name] for row in rows]) for name in ("psnr", "ssim", "nrmse")}
    print("Mean of {} cases  PSNR {psnr:.2f} dB  SSIM {ssim:.4f}  NRMSE {nrmse:.4f}".format(len(rows), **mean))


if __name__ == "__main__":
    main()
