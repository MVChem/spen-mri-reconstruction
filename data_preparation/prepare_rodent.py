"""Rebuild the published rodent arrays in manifest order from OpenNeuro anatomy."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(root, name, digest, download):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not name.endswith(".nii.gz"):
        raise ValueError(f"Invalid relative BIDS path {name}")
    path = root / relative
    if not path.exists() and download:
        url = "https://s3.amazonaws.com/openneuro.org/" + quote(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            cached = Path(temp) / path.name
            with urlopen(url, timeout=90) as response, cached.open("wb") as output:
                shutil.copyfileobj(response, output)
            if sha256(cached) != digest:
                raise ValueError(f"OpenNeuro file changed. Supply the recorded version of {name}")
            cached.replace(path)
    if sha256(path) != digest:
        raise ValueError(f"Source checksum mismatch for {name}")
    return path


def normalize(image):
    image = np.maximum(np.nan_to_num(image), 0).astype(np.float32)
    # The recorded 99.5th percentile interpolates in float32. NumPy 1.x
    # promoted this step to float64, shifting a few uint16 pixels by one.
    position = (image.size - 1) * 0.995
    lo = int(position)
    left, right = np.partition(image.ravel(), [lo, lo + 1])[lo : lo + 2]
    fraction = position - lo
    if fraction >= 0.5:
        q = right - (right - left) * np.float32(1 - fraction)
    else:
        q = left + (right - left) * np.float32(fraction)
    scale = max(float(q), 1e-6)
    return np.clip(image / scale, 0, 1)


def physical_slice(volume, image, record):
    """Extract the original coronal plane, preserving its field of view in mm."""
    codes = nib.aff2axcodes(volume.affine)
    spacing = volume.header.get_zooms()
    ap = record["slice_axis"]
    if codes[ap] not in ("A", "P"):
        raise ValueError("Unexpected slice axis")
    ri = next(i for i, code in enumerate(codes) if code in ("R", "L"))
    si = next(i for i, code in enumerate(codes) if code in ("S", "I"))
    remaining = [i for i in range(3) if i != ap]
    plane = np.take(image, record["slice_index"], axis=ap)
    plane = plane.transpose(remaining.index(si), remaining.index(ri))
    if codes[si] == "S":
        plane = plane[::-1]
    if codes[ri] == "R":
        plane = plane[:, ::-1]

    target = record["fov_mm"] / 96
    steps = [target / float(spacing[i]) for i in (si, ri)]
    sigma = [max(step - 1, 0) * 0.5 for step in steps]
    plane = gaussian_filter(plane.astype(np.float32), sigma=sigma)
    coords = [
        (np.arange(96) - 47.5) * target / float(spacing[axis]) + (n - 1) / 2
        for n, axis in zip(plane.shape, (si, ri))
    ]
    grid = np.meshgrid(*coords, indexing="ij")
    return normalize(map_coordinates(plane, grid, order=1, mode="constant", cval=0))


def rebuild(args, manifest, crops, part):
    records = manifest["records"][part]
    result = np.empty((len(records), 96, 96), dtype=np.uint16)
    current = None
    for i, row in enumerate(records):
        if row["view"] == "legacy_crop":
            crop = crops[row["crop_index"]].astype(np.float32) / 255.0
            image = normalize(crop)
        else:
            name = row["source"]
            if name != current:
                path = source_file(args.raw, name, manifest["volumes"][name], args.download)
                volume = nib.load(path)
                data = volume.get_fdata(dtype=np.float32).squeeze()
                current = name
            image = physical_slice(volume, data, row)
        result[i] = np.round(image * 65535).astype(np.uint16)

    with TemporaryDirectory(dir=args.out) as tmp:
        output = Path(tmp) / f"{part}.npy"
        np.save(output, result)
        if sha256(output) != manifest["array_sha256"][part]:
            raise ValueError(f"{part} differs from the archive. Check NumPy and SciPy versions.")
        output.replace(args.out / output.name)
    print(f"Verified {part} with {len(result)} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training_data/rodent"))
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Folder containing ds002868, ds002870, ds005236 and ds006663",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing volumes from OpenNeuro's public S3 bucket",
    )
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    args = parser.parse_args()
    parts = ["train", "val", "test"] if args.split == "all" else [args.split]
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"{part}.npy").exists() for part in parts):
        parser.error("Choose an output folder without existing split arrays")
    manifest = json.loads((args.data / "manifest.json").read_text())
    with np.load(args.data / "legacy_crops.npz") as archive:
        crops = archive["pixels"]
    for part in parts:
        rebuild(args, manifest, crops, part)


if __name__ == "__main__":
    main()
