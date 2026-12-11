"""Collect the Brief 1 conventional female comparison in scanner coordinates."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from functional import ARR

SCOUT = Path(__file__).resolve().parents[1] / "scout"
sys.path.insert(0, str(SCOUT / "scripts"))
from series import SCRATCH, folder, nums


def collect(build_dir):
    csv_dir = Path(build_dir) / "csv"
    csv_dir.mkdir(exist_ok=True, parents=True)
    data_dir = ARR / "female"
    data_dir.mkdir(exist_ok=True, parents=True)
    runs = {}
    ref = None
    with (csv_dir / "female_maps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "pe_row", "ro_col", "mean", "tsnr", "own_mask", "translated_e26_mask"])
        for run in ("female_E26", "female_E28", "female_E36"):
            src = SCRATCH / f"analysis/{run}_conventional.npz"
            with np.load(src) as d:
                mean, tsnr, mask = (d[k] for k in ("mean", "tsnr", "mask"))
            if run != "female_E36":
                mean, tsnr, mask = (x[::-1] for x in (mean, tsnr, mask))
            header = folder(run) / "pdata/1/visu_pars"
            fov = nums(header, "VisuCoreExtent")
            scanner = nums(header, "VisuCoreSize").astype(int)
            if not np.array_equal(scanner[::-1], mean.shape):
                raise ValueError(f"{run}: scanner and analysis grids differ")
            spacing = fov[::-1] / np.array(mask.shape)
            center = np.array(ndimage.center_of_mass(mask))
            if ref is None:
                ref, origin = mask, center
            shift = center - origin
            translated = ndimage.shift(ref.astype("u1"), shift, order=0, mode="constant").astype(bool)
            rim = translated & ~ndimage.binary_erosion(translated, iterations=2)
            core = ndimage.binary_erosion(translated, iterations=3)
            path = data_dir / f"{run}.npz"
            np.savez_compressed(path, mean=mean, tsnr=tsnr, mask=mask, translated=translated)
            pe, ro = shift * spacing
            runs[run] = {
                "maps": str(path), "source": str(src), "fov_mm": fov.tolist(),
                "shift_pe_mm": float(pe), "shift_ro_mm": float(ro),
                "dice_after_translation": float(2 * (mask & translated).sum() / (mask.sum() + translated.sum())),
                "low_rim_pct": float(100 * np.mean(mean[rim] < 0.5 * np.median(mean[core]))),
                "own_median_tsnr": float(np.median(tsnr[mask])),
                "translated_median_tsnr": float(np.median(tsnr[translated])),
                "tissue_median_intensity": float(np.median(mean[mask])),
            }
            writer.writerows((run, i, j, float(mean[i,j]), float(tsnr[i,j]), int(mask[i,j]),
                              int(translated[i,j])) for i, j in np.ndindex(mask.shape))
    with (csv_dir / "female_geometry.csv").open("w", newline="") as f:
        fields = ["run", *[k for k in next(iter(runs.values())) if k not in ("source", "maps", "fov_mm")]]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for run, row in runs.items():
            writer.writerow(dict(run=run, **row))
    ref_cols = np.nonzero(ref)[1]
    crop = [0, ref.shape[0], max(0, int(ref_cols.min())-10), min(ref.shape[1], int(ref_cols.max())+11)]
    return {
        "display_crop_pe_ro_start_stop": crop, "scale_bar_mm": 2,
        "runs": runs, "reference": "female_E26",
        "alignment": "Original scanner FOV. Reverse SPEN PE axis. EPI is already in scanner orientation. "
                     "Translate the E26 mask by each segmented centroid displacement using nearest neighbor.",
        "scale": {"mean_relative_to_own_tissue_median_max": 2.0, "tsnr_max": 40.0},
    }
