"""Build leave-one-mouse-out targets from non-overlapping classical Tikhonov block means."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zipfile import BadZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "prior_ft/cache/mpl"))
sys.path.insert(0, str(HERE.parent / "scout/scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from series import tissue_mask

RUNS = {"A": ("Neutral39",), "B": ("TMT_E9", "TMT_E8_all"),
        "C": ("female_E26", "female_E28"), "D": ("PEA_E29", "PEA_E30"),
        "E": ("SessionR_E14", "SessionR_E16")}
FOLDS = {"N": "BCD", "T": "ACD"}  # PLAN.md Amendment 1 excludes E from both target folds.
SEED = 73


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def classical_blocks(run, subject):
    path = ROOT / "classical" / run / "series.npz"
    while True:
        try:
            # The upstream writer publishes its manifest after closing the NPZ.
            source = json.loads((path.parent / "manifest.json").read_text())
            with np.load(path) as data:
                frames = data["frames"]
                volumes = data["poly_tikhonov_nc"]
            break
        except (FileNotFoundError, BadZipFile, EOFError, json.JSONDecodeError):
            print(f"Waiting for {path}", flush=True)
            time.sleep(30)
    assert source["run"] == run and not source["diffusion_prior_used"] and not source["neural_network_used"]
    count = {"A": 700, "B": 600, "C": 700, "D": 600, "E": 300}[subject]
    geom = "N" if subject in "AC" else "T"
    grid = (64, 128) if geom == "N" else (70, 96)
    assert np.array_equal(frames, np.arange(1, count + 1))
    assert volumes.shape == (count, *grid) and np.isfinite(volumes).all()
    mean = volumes.mean(axis=0, dtype=np.float64)
    # Native, unshifted PE/RO images. Use the scout's coarse anatomical box,
    # smoothed Otsu and filled largest component on the run's classical mean.
    mask = tissue_mask(run.removesuffix("_all"), mean)
    medians = np.median(volumes[:, mask], axis=1)
    median = float(np.median(medians))
    scale = float(np.percentile(mean, 99.5))
    assert median > 0 and scale > 0
    low = medians < 0.95 * median
    dropped = []
    records = []
    images = []
    for i in range(0, count, 10):
        bad = frames[i:i + 10][low[i:i + 10]]
        if len(bad):
            dropped.append({"first_frame": i + 1, "low_frames": bad.tolist()})
            continue
        block = np.clip(volumes[i:i + 10].mean(axis=0, dtype=np.float64) / scale, 0, 1)
        if geom == "T":
            block = np.pad(block, ((1, 1), (0, 0)), mode="reflect")
        images.append(block.astype(np.float32))
        records.append(dict(subject=subject, run=run, first_frame=i + 1, last_frame=i + 10, geometry=geom))
    nval = int(np.ceil(len(records) * .1))
    if not 0 < nval < len(records):
        raise ValueError(f"{run} has too few retained blocks for a chronological holdout")
    for i, row in enumerate(records):
        row["split"] = "val" if i >= len(records) - nval else "train"
    stats = dict(subject=subject, path=str(path), file_sha256=sha(path), variant="poly_tikhonov_nc",
                 geometry=geom, frames=count, total=count // 10, dropped=len(dropped),
                 rejected_blocks=dropped, train=len(records) - nval, val=nval,
                 run_median=median, mean_p995=scale, tissue_pixels=int(mask.sum()),
                 tissue_mask_sha256=hashlib.sha256(mask.astype("u1").tobytes()).hexdigest())
    print(run, {k: stats[k] for k in ("total", "dropped", "train", "val")}, flush=True)
    return stats, records, images


def qc(dest, records, arrays):
    runs = sorted({r["run"] for r in records})
    fig, axes = plt.subplots(len(runs), 4, figsize=(6.8, 1.35 * len(runs)), squeeze=False,
                             layout="constrained")
    for run, axes_row in zip(runs, axes):
        for j, ax in enumerate(axes_row):
            split = "train" if j < 2 else "val"
            pool = [r for r in records if r["run"] == run and r["split"] == split]
            row = pool[0 if j % 2 == 0 else -1]
            im = arrays[row["geometry"], split][row["index"]]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest")
            ax.set_title(f"{run} · {split} · {row['first_frame']}–{row['last_frame']}", fontsize=7)
            ax.set_axis_off()
    fig.savefig(dest / "qc_examples.png", dpi=145)
    plt.close(fig)


def build(fold, sources, dest):
    dest.mkdir(parents=True, exist_ok=True)
    records, pools, stats = [], defaultdict(list), {}
    for subject in FOLDS[fold]:
        for run in RUNS[subject]:
            stats[run], rows, images = sources[run]
            for row, im in zip(rows, images, strict=True):
                key = row["geometry"], row["split"]
                records.append(dict(row, index=len(pools[key])))
                pools[key].append(im)
    totals = Counter((r["subject"], r["split"]) for r in records)
    for row in records:
        row["weight"] = 1 / totals[row["subject"], row["split"]]
    subjects = sorted({r["subject"] for r in records})
    assert subjects == sorted(FOLDS[fold]) and {"N": "A", "T": "B"}[fold] not in subjects
    assert subjects == sorted({v["subject"] for v in stats.values()})
    files, arrays = {}, {}
    for (geom, split), items in pools.items():
        a = arrays[geom, split] = np.stack(items)
        path = dest / f"geom{geom}_{split}.npy"
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, a, allow_pickle=False)
        tmp.replace(path)
        files[path.name] = dict(shape=list(a.shape), dtype=str(a.dtype), sha256=sha(path))
    qc(dest, records, arrays)
    manifest = dict(stage=2, fold=fold, subjects=subjects, fmri_frame_subjects=subjects, seed=SEED,
                    runs=stats, arrays=files, records=records,
                    dropout="Any frame tissue median below 0.95 times the median of all frame tissue medians",
                    mask="Scout anatomical box, smoothed Otsu and filled largest component on the native run temporal mean",
                    validation="Last ceil(0.10 * retained blocks) per run, in acquisition order",
                    weight="Each animal has total weight one per split across its runs",
                    qc_sha256=sha(dest / "qc_examples.png"))
    tmp = dest / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "prior_ft/data", help="Parent of stage2_N and stage2_T")
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    folds = [args.fold] if args.fold else list(FOLDS)
    subjects = set().union(*(set(FOLDS[f]) for f in folds))
    sources = {r: classical_blocks(r, s) for s in sorted(subjects) for r in RUNS[s]}
    for fold in folds:
        build(fold, sources, args.out / f"stage2_{fold}")


if __name__ == "__main__":
    main()
