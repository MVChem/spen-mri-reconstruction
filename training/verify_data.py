"""Validate the training splits and their relationship to the paper benchmark."""

import json
from collections import Counter
from itertools import combinations

import numpy as np

from fetch_artifacts import ROOT, group_files, verify_artifacts


def disjoint(groups, label):
    for a, b in combinations(groups, 2):
        if groups[a] & groups[b]:
            raise ValueError(f"Overlapping {label} between {a} and {b}")


def main():
    verify_artifacts(*group_files("training"))
    root = ROOT / "training_data"
    meta = json.loads((root / "rodent/manifest.json").read_text())
    records = meta["records"]
    for field in ("subject", "split_group", "source"):
        disjoint({part: {r[field] for r in rows} for part, rows in records.items()}, field)
    for part, rows in records.items():
        images = np.load(root / f"rodent/{part}.npy", mmap_mode="r")
        if images.shape != (len(rows), 96, 96) or images.dtype != np.uint16:
            raise ValueError(f"Unexpected rodent {part} array")
        if any(row["source"] not in meta["volumes"] for row in rows):
            raise ValueError(f"Missing volume provenance for {part}")
        if Counter(r["view"] for r in rows) != meta["counts"][part]:
            raise ValueError(f"View counts differ for {part}")
        print(f"Rodent {part}  {len(rows):,} views from {len(meta['subjects'][part])} animals")
    np.testing.assert_allclose(sum(r["sample_weight"] for r in records["train"]), 1.0)
    benchmark = ROOT / "inputs/manifest.json"
    if benchmark.exists():
        verify_artifacts("inputs/manifest.json")
        test = {(r["subject"], r["key"]) for r in records["test"]}
        for case in json.loads(benchmark.read_text())["cases"]:
            if (case["subject"], case["source_key"]) not in test:
                raise ValueError(f"Case outside test partition {case['id']}")
        print("All simulation source views belong to the rodent test partition.")

    folder = root / "phantom"
    meta = json.loads((folder / "manifest.json").read_text())
    seen = set()
    for part, spec in meta["files"].items():
        images = np.load(folder / spec["path"], mmap_mode="r")
        if images.shape != tuple(spec["shape"]) or images.dtype != np.float32:
            raise ValueError(f"Unexpected phantom {part} array")
        counts = Counter()
        with (folder / spec["records_path"]).open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                if row["index"] != i or row["split"] != part or row["object_id"] in seen:
                    raise ValueError(f"Duplicate or misplaced phantom at {part} row {i}")
                counts[row["kind"]] += 1
                seen.add(row["object_id"])
        if counts != spec["class_counts"] or counts.total() != len(images):
            raise ValueError(f"Class counts differ for {part}")
        print(f"Phantom {part}  {len(images):,} objects from {len(counts)} classes")


if __name__ == "__main__":
    main()
