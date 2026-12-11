"""Derive Neutral39 plot inputs from the original-scale series and report."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from scipy.special import erf


HERE = Path(__file__).resolve().parent
METHODS = {
    "conventional": "reference/conventional_primary_695.nii",
    "inva": "exports/matched_phase_InvA_original_scale_700.nii",
    "tikhonov": "exports/matched_phase_Tikhonov_original_scale_700.nii",
    "diffusion": "exports/DL_default_original_scale_700.nii",
}
MASKS = {961: "tissue_mask", 1292: "event_mask", 1269: "four_method_model_mask"}
ONSET_SECONDS = np.array([94, 256, 396, 548, 698, 850, 1006, 1152, 1304])
TR_SECONDS = 2
RELATIVE_SECONDS = np.arange(-20, 61, TR_SECONDS)
REPRESENTATIVE_FRAME = 350
MAIN_FRAMES = np.arange(3, 696)


def recover_report_masks(report):
    masks = {}
    with tempfile.TemporaryDirectory() as temporary:
        prefix = Path(temporary) / "report-page-2"
        subprocess.run(["pdfimages", "-f", "2", "-l", "2", "-png", report, prefix], check=True)
        for path in prefix.parent.glob("report-page-2-*.png"):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            if rgb.shape != (320, 640, 3):
                continue
            # The embedded mask overlays use 5 × 5 display pixels per voxel.
            # Center sampling identifies cyan and restores row zero to array order.
            centers = rgb[2::5, 2::5]
            mask = (centers[..., 1] > centers[..., 0])[::-1].copy()
            count = int(mask.sum())
            if count in MASKS:
                masks[MASKS[count]] = mask
    if set(masks) != set(MASKS.values()):
        raise ValueError(f"Expected report masks {MASKS}; found {list(masks)}")
    return masks


def spm_kernel(fwhm_pixels):
    variance = fwhm_pixels**2 / (8 * np.log(2))
    radius = round(6 * np.sqrt(variance))
    x = np.arange(-radius, radius + 1, dtype=float)
    denominator = np.sqrt(2 * variance)
    upper, lower = x + 1, x - 1
    integrated = (
        upper * erf(upper / denominator) + lower * erf(lower / denominator)
        - 2 * x * erf(x / denominator)
    ) / 2
    density = (
        np.exp(-upper**2 / (2 * variance)) + np.exp(-lower**2 / (2 * variance))
        - 2 * np.exp(-x**2 / (2 * variance))
    ) * np.sqrt(variance / (2 * np.pi))
    weights = (integrated + density).clip(min=0)
    return weights / weights.sum()


def read_aligned_series(reconstructions, method):
    volume = nib.load(reconstructions / METHODS[method]).get_fdata(dtype=np.float32)
    if method == "conventional":
        return volume[:, :, 0, : len(MAIN_FRAMES)]
    # Reconstruction column j+1 maps to conventional column j on the fixed grid.
    return np.pad(volume[:, 1:, 0, 2:695], ((0, 0), (0, 1), (0, 0)))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerows(rows)


def build(report, reconstructions, output):
    masks = recover_report_masks(report)
    tissue = masks["tissue_mask"]
    kernel = spm_kernel(2.5)
    # A symmetric spatial filter permits smoothing the ROI weights once.
    event_weights = convolve1d(masks["event_mask"].astype(float), kernel, axis=0, mode="constant")
    event_weights = convolve1d(event_weights, kernel, axis=1, mode="constant")
    event_weights /= event_weights.sum()
    offsets = ONSET_SECONDS[:, None] // TR_SECONDS + RELATIVE_SECONDS // TR_SECONDS
    arrays = {**masks, "main_frames_1_based": MAIN_FRAMES, "frame350_main_1_based": np.array(REPRESENTATIVE_FRAME)}
    rows, columns = np.nonzero(np.logical_or.reduce(list(masks.values())))
    arrays["mask_bounds_rc_start_stop_0_based"] = np.array(
        [[rows.min(), rows.max() + 1], [columns.min(), columns.max() + 1]]
    )

    metrics, curve_rows, event_rows, tissue_curves = [], [], [], {}
    for method in METHODS:
        series = read_aligned_series(reconstructions, method)
        if series.shape != (64, 128, len(MAIN_FRAMES)):
            raise ValueError(f"Unexpected aligned series geometry for {method}: {series.shape}")
        mean = series.mean(axis=-1, dtype=np.float64)
        stddev = series.std(axis=-1, ddof=1, dtype=np.float64)
        tsnr = np.full(mean.shape, np.nan)
        np.divide(mean, stddev, out=tsnr, where=stddev > 0)
        arrays[f"{method}_frame350"] = series[..., REPRESENTATIVE_FRAME - MAIN_FRAMES[0]]
        arrays[f"{method}_temporal_mean"] = mean
        arrays[f"{method}_tsnr"] = tsnr
        tissue_trace = series[tissue].mean(axis=0, dtype=np.float64)
        tissue_curves[method] = 100 * (tissue_trace / tissue_trace.mean() - 1)

        trace = np.einsum("ij,ijt->t", event_weights, series, optimize=True)
        event_signal = trace[offsets]
        event_response = 100 * (event_signal / event_signal[:, :10].mean(axis=1, keepdims=True) - 1)
        curve = event_response.mean(axis=0)
        across_event_sd = event_response.std(axis=0, ddof=1)
        if method == "conventional":
            reference_curve = curve
        peak = 10 + np.argmax(curve[10:31])
        tsnr_quartiles = np.percentile(tsnr[tissue], [25, 50, 75])
        metrics.append([
            method, *tsnr_quartiles, tissue_trace.mean() / tissue_trace.std(ddof=1),
            event_response[:, 10:23].mean(), curve[peak], RELATIVE_SECONDS[peak],
            np.corrcoef(curve, reference_curve)[0, 1],
        ])
        curve_rows.extend((method, seconds, mean, sd) for seconds, mean, sd in zip(
            RELATIVE_SECONDS, curve, across_event_sd, strict=True
        ))
        for number, (onset, response) in enumerate(zip(ONSET_SECONDS, event_response, strict=True), 1):
            event_rows.extend((method, number, onset, seconds, change) for seconds, change in zip(
                RELATIVE_SECONDS, response, strict=True
            ))

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "aligned_maps_and_masks.npz", **arrays)
    write_csv(output / "metrics.csv", [
        ("method", "tissue_tsnr_p25", "tissue_tsnr_median", "tissue_tsnr_p75", "tissue_mean_trace_tsnr",
         "event_response_mean_0_24s_percent", "peak_0_40s_percent", "peak_time_0_40s_seconds",
         "mean_curve_r_vs_conventional"), *metrics,
    ])
    write_csv(output / "mean_event_curves.csv", [
        ("method", "relative_seconds", "mean_percent_change", "event_sd_percent_change"), *curve_rows,
    ])
    write_csv(output / "individual_event_curves.csv", [
        ("method", "event_number", "onset_seconds", "relative_seconds", "percent_change"), *event_rows,
    ])
    write_csv(output / "events.csv", [
        ("event_number", "onset_seconds_from_analysis_start", "stimulus_duration_seconds"),
        *((number, onset, 25) for number, onset in enumerate(ONSET_SECONDS, 1)),
    ])
    write_csv(output / "tissue_time_courses.csv", [
        ("main_frame_1_based", "seconds_from_analysis_start", *METHODS),
        *((frame, index * TR_SECONDS, *(tissue_curves[method][index] for method in METHODS))
          for index, frame in enumerate(MAIN_FRAMES)),
    ])
    provenance = {
        "mask_source": "Cyan overlays reconstructed from page 2 of the supplied collaborator PDF",
        "event_source": "Archived SPM onset list and 25 s stimulus window reported on PDF page 4",
        "metric_sources": "PDF pages 1–4 and the archived local comparison analysis",
        "source_volumes": METHODS,
        "main_frames_inclusive_1_based": [3, 695],
        "effective_tr_seconds": TR_SECONDS,
        "alignment": "Conventional grid. Copy reconstruction column j+1 to j and pad the last column with zero.",
        "event_curves": {
            "mask_positions": 1292,
            "spm_smoothing_fwhm_pixels": 2.5,
            "baseline_seconds_inclusive": [-20, -2],
            "event_response_average_seconds_inclusive": [0, 24],
            "plotted_seconds_inclusive": [-20, 60],
        },
    }
    (output / "analysis_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE.parent / "neutral39_report.pdf")
    parser.add_argument("--reconstructions", type=Path, default=HERE.parent / "reconstructions")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    build(args.report, args.reconstructions, args.output)
