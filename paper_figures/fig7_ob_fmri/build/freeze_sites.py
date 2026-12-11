"""Recreate the anatomical injection centres from frozen masks and conventional magnitude."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

BUILD = Path(__file__).resolve().parent
SCOUT = BUILD.parent / "scout"
sys.path.insert(0, str(SCOUT / "scripts"))
from series import N39, conventional, tissue_mask


def cardinal_sites(mask):
    # The entire three-pixel flat disk must be in tissue. Select the nearest
    # admissible centre to five points on the cardinal axes of the eroded mask.
    interior = np.argwhere(ndimage.distance_transform_edt(mask) > 3)
    centre = interior.mean(axis=0)
    low, high = np.quantile(interior, [.1, .9], axis=0)
    targets = dict(row_low=[low[0], centre[1]], row_high=[high[0], centre[1]],
                   col_low=[centre[0], low[1]], col_high=[centre[0], high[1]], centre=centre)
    sites = {name: interior[np.argmin(((interior - point) ** 2).sum(axis=1))].tolist()
             for name, point in targets.items()}
    if len({tuple(p) for p in sites.values()}) != len(sites):
        raise ValueError("Anatomical sites coincide")
    return sites


def main():
    with np.load(N39 / "analysis/aligned_maps_and_masks.npz") as saved:
        aligned = saved["tissue_mask"]
    assert aligned.sum() == 961
    neutral = np.zeros_like(aligned)
    neutral[:, 1:] = aligned[:, :-1]
    con = conventional("TMT_E9").mean(axis=0)
    mask = tissue_mask("TMT_E9", con)
    ratio = np.array([70, 96]) / con.shape
    tmt = ndimage.zoom(mask.astype("u1"), ratio, order=0).astype(bool)
    intensity = ndimage.zoom(con, ratio, order=0)
    sites = {k: cardinal_sites(m) for k, m in [("Neutral39", neutral), ("TMT_E9", tmt)]}
    # Outside the olfactory-bulb mask. Choose the bright magnitude patch from
    # the two PE strips, allowing the taper to end at the native FOV.
    smoothed = ndimage.gaussian_filter(intensity, 1.5)
    rows = np.array([2, tmt.shape[0] - 3])
    i, j = np.unravel_index(np.argmax(smoothed[rows, 6:-6]), (2, tmt.shape[1] - 12))
    edge = [int(rows[i]), int(j + 6)]
    with (SCOUT / "pilots/frames.csv").open() as f:
        plan = [r for r in csv.DictReader(f) if r["run"] == "TMT_E9"]
    by_condition = {label: [int(r["frame_1based"]) for r in plan if r["label"] == role]
                    for label, role in [("rest","Rest"), ("odor","Response peak")]}
    assert all(len(v) == 10 for v in by_condition.values())
    config = dict(
        coordinates="zero-based native [PE row, RO column], acquired frames one-based",
        selection="Anatomical masks eroded by flat disk radius. Nearest valid pixel to cardinal 10th/90th percentile targets and centroid. No functional maps enter the selection.",
        mask_sources={"Neutral39":"Fig 6 aligned 961-pixel tissue mask, shifted one column right to native",
                      "TMT_E9":"Scout anatomical box, blurred conventional mean, scaled Otsu, largest filled component, nearest resampling 100 to 96 columns"},
        native_mask_pixels={"Neutral39":int(neutral.sum()), "TMT_E9":int(tmt.sum())},
        native_mask_sha256={k:hashlib.sha256(m.astype("u1").tobytes()).hexdigest() for k,m in [("Neutral39",neutral),("TMT_E9",tmt)]},
        flat_radius_px=3, taper_end_px=6, fractions=[-.02,.02],
        sites=sites, controls_frames={"Neutral39":[175,350,525], "TMT_E9":[150,300,450]},
        pilot_frames=by_condition, pilot_injection_frames=[327,335],
        pilot_sites={"interior":sites["TMT_E9"]["centre"], "pe_edge":edge},
        edge_selection="Highest locally averaged conventional magnitude on native row 2 or 67, six columns clear of RO edges. The flat disk and taper are clipped at the PE FOV. This edge probe is outside the olfactory-bulb mask.")
    print(json.dumps(config, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
