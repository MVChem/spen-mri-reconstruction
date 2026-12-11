"""Evaluate completed prior products using the frozen Fig. 7 analysis and PLAN.md endpoints."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build"
BASE = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri"))
ROOT = BASE / "prior_ft"
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLCONFIGDIR"] = str(ROOT / "cache/mpl")
# classical.evaluate creates its output directories at import time.
os.environ["OB_ANALYSIS_OUT"] = os.environ["OB_ANALYSIS_ARRAYS"] = str(ROOT / "cache/analysis")
os.environ["OB_PRODUCT_ROOT"] = str(BASE / "build")
sys.path[:0] = list(map(str, [HERE.parent / "classical", BUILD]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
import analyze_build
import controls_analysis
import evaluate as classical
from analyze_build import read_manifest as legacy_manifest
from brief3_report import grid_measure
from functional import compare_maps, geometry, measure, nifti_series
from make_fig6_v2 import COLORS, GRID, INK2, MUTED, W_IN
from recon_prior import (MIG_BACKEND, RODENT, SITES, SITE_FILE, SUBJECT, load_prior, prior_identity, r)

RUNS = ("Neutral39", "TMT_E9", "TMT_E8")
MEANS = {"A": ("Neutral39",), "B": ("TMT_E9", "TMT_E8_all"), "C": ("female_E26", "female_E28"),
         "D": ("PEA_E29", "PEA_E30"), "E": ("SessionR_E14", "SessionR_E16")}
SIGMAS = (.05, .1, .2, .4)
TAGS = ("rodent", "s1", "s2N", "s2T")
LABELS = {"poly_inva": "PhaseMap + InvA"}
for tag in ("rodent", "s1", "s2"):
    name = tag if tag == "rodent" else tag.upper()
    LABELS[tag + "_fixed"] = f"{name}, seed 73"
    LABELS[tag + "_seed"] = f"{name}, per frame"


def s2tag(run):
    return "s2N" if run == "Neutral39" else "s2T"


def pending():
    return {"status": "pending"}


def expected_frames(run, mode):
    if mode == "injections":
        return SITES["controls_frames"][run]
    return list(range(2, 362)) if run == "TMT_E8" else list(range(1, 701 if run == "Neutral39" else 601))


def find_product(run, tag, mode, identities, base):
    """Prefer the requested tagged product. Reuse the matched MIG rodent controls if present."""
    arm = f"{tag}_{mode}"
    folder = base / "prior_ft/products" / run / arm
    path = folder / "complete.json"
    if path.is_file():
        meta = json.loads(path.read_text())
        identity = identities[tag]
        if identity is None:
            return None
        for key in ("prior_sha256", "prior_config_sha256", "prior_tag", "fmri_frame_subjects", "appearance_subjects"):
            if meta[key] != identity[key]:
                raise ValueError(f"{path} does not match the production prior's {key}")
        assert meta["subject"] == SUBJECT[run] and meta["subject"] not in meta["fmri_frame_subjects"]
        expected = dict(run=run, arm=arm, mode=mode, smoke=False, steps=60, sigma_noise=.02, lamb=1.,
                        echo=1, receivers=[1, 2], device_backend=MIG_BACKEND,
                        seed_policy="73 + zero-based raw frame index" if mode == "seed" else "73",
                        boundary="native" if run == "Neutral39" else "reflect",
                        sites_sha256=r.sha(SITE_FILE), frames=expected_frames(run, mode),
                        methods=controls_analysis.METHODS if mode == "injections" else ["diffusion"])
        for key, value in expected.items():
            if meta[key] != value:
                raise ValueError(f"{path} has unexpected {key}")
        original = json.loads((base / "build" / run / "fixed/complete.json").read_text())
        for key in ("calibration_sha256", "observation_sha256", "device_backend", "boundary"):
            if meta[key] != original[key]:
                raise ValueError(f"{path} differs from the frozen comparator in {key}")
        required = ["diffusion.nii"] + (["recovery.csv", "inva.nii", "tikhonov.nii"] if mode == "injections" else [])
        for name in required:
            if r.sha(folder / name) != meta["sha256"][name]:
                raise ValueError(f"Invalid checksum for {folder / name}")
        return folder, meta
    if tag == "rodent" and identities[tag] is not None:
        arm = "per_frame_seed" if mode == "seed" else mode
        meta = legacy_manifest(run, arm)
        if meta is not None:
            if meta["device_backend"] != MIG_BACKEND or meta["frames"] != expected_frames(run, mode):
                raise ValueError(f"Unexpected backend or frames in {run}/{arm}")
            return base / "build" / run / arm, meta
    return None


def paired(left, ref, mask):
    t1, t0 = left["t"][mask], ref["t"][mask]
    s1, s0 = left["tsnr"][mask], ref["tsnr"][mask]
    result = compare_maps((t1, left["active"][mask]), (t0, ref["active"][mask]))
    result.update(t_median_ratio=float(np.median(t1) / np.median(t0)), t_voxel_wins=float(np.mean(t1 > t0)),
                  t_median_paired_diff=float(np.median(t1 - t0)), tsnr_median_ratio=float(np.median(s1) / np.median(s0)),
                  tsnr_voxel_wins=float(np.mean(s1 > s0)), active_diff=result["active"] - result["reference_active"])
    return result


def functional_rows(run, identities, base):
    rows = {key: pending() for key in LABELS}
    tissue = event = ref = None
    for key in rows:
        if key == "poly_inva":
            path = base / "classical" / run / "series.npz"
            if not path.is_file():
                continue
            series = classical.poly_series(run, key)
        else:
            tag, mode = key.split("_")
            tag = s2tag(run) if tag == "s2" else tag
            product = find_product(run, tag, mode, identities, base)
            if product is None:
                continue
            folder, meta = product
            path = folder / "diffusion.nii"
            series = nifti_series(path, run, meta["frames"])
        if tissue is None:
            _, tissue, event = geometry(run)
        metrics, maps, _, fit = measure(run, key, series, tissue, event, path, details=False)
        metrics.update(classical.smoothness(series, tissue, run, fit))
        offset = [0, 1] if run == "Neutral39" else [1, 0]
        metrics["pe_seam_ratio"] = grid_measure(maps["tsnr"], tissue, offset)["pe"]["seam_jump_ratio"]
        metrics.update(status="complete", source_sha256=r.sha(path))
        if key == "poly_inva":
            ref = maps
        else:
            metrics.update(prior_sha256=identities[tag]["prior_sha256"], product_manifest_sha256=r.sha(folder / "complete.json"))
            if ref is not None:
                metrics["paired_vs_poly_inva"] = paired(maps, ref, tissue)
        rows[key] = metrics
    return rows


def injections(identities, base):
    rows = []
    for run, sites in SITES["sites"].items():
        for tag in ("rodent", "s1", s2tag(run)):
            row = dict(run=run, prior=tag, **pending())
            product = find_product(run, tag, "injections", identities, base)
            if product:
                folder, meta = product
                with patch.object(controls_analysis, "ROOT", folder.parents[1]):
                    data = controls_analysis.recoveries(run, folder.name, sites, expected_frames(run, "injections"),
                                                        SITES["fractions"], meta)
                row.update(status="complete", prior_sha256=identities[tag]["prior_sha256"],
                           source=str(folder / "recovery.csv"), source_sha256=r.sha(folder / "recovery.csv"),
                           summaries=controls_analysis.summarize(data, ["method", "fraction"]), measurements=data)
            rows.append(row)
    return rows


def role(tag, subject):
    if tag in ("s2N", "s2T"):
        if subject == {"s2N": "A", "s2T": "B"}[tag]:
            return "evaluation animal"
        return "held-out" if subject == "E" else "in-fold"
    return "evaluation animal" if subject in "AB" else "held-out"


@torch.inference_mode()
def denoise_image(net, image):
    """Same six noise fields, native crop and per-image oracle search as denoise_mismatch.py."""
    clean = 2 * image - 1
    tissue = image > .1
    h, w = clean.shape
    dh, dw = (-h) % 8, (-w) % 8
    top, left = dh // 2, dw // 2
    padded = np.pad(clean, ((top, dh - top), (left, dw - left)), mode="reflect")
    crop = np.s_[top:top + h, left:left + w]
    levels = []
    for sigma in SIGMAS:
        pr, ga = [], []
        for draw in range(6):
            noise = np.random.default_rng(100 * draw + int(sigma * 1000)).standard_normal(padded.shape)
            noisy = padded + sigma * noise
            estimate = net(torch.as_tensor(noisy, dtype=torch.float32)[None, None], sigma)[0, 0].numpy()[crop]
            pr.append(np.sqrt(np.mean((estimate - clean)[tissue] ** 2)))
            ga.append(min(np.sqrt(np.mean((ndimage.gaussian_filter(noisy[crop], width) - clean)[tissue] ** 2))
                          for width in (.4, .6, .8, 1., 1.3, 1.6, 2., 2.5, 3.)))
        levels.append(dict(sigma=sigma, prior=float(np.mean(pr) / sigma), gaussian=float(np.mean(ga) / sigma),
                           ratio=float(np.mean(pr) / np.mean(ga))))
    return levels


def denoising(identities, base):
    rows = []
    for tag, identity in identities.items():
        model = load_prior(identity, torch.device("cpu")) if identity else None
        for subject, runs in MEANS.items():
            for run in runs:
                path = base / "classical" / run / "series.npz"
                row = dict(prior=tag, subject=subject, run=run, role=role(tag, subject),
                           appearance_reference=(tag != "rodent" and subject in "CDE"), **pending())
                if model is not None and path.is_file():
                    with np.load(path) as data:
                        mean = data["poly_inva"].mean(0)
                    image = np.clip(mean / np.quantile(mean, .995), 0, 1)
                    row.update(status="complete", source=str(path), source_sha256=r.sha(path),
                               prior_sha256=identity["prior_sha256"], sigma_levels=denoise_image(model, image))
                rows.append(row)
        if identity:
            print("Evaluated denoising", tag, flush=True)
    return rows


def checks(runs, recoveries):
    det, resp = {}, {}
    for run, rows in runs.items():
        a, b = rows["s2_seed"], rows["poly_inva"]
        if a["status"] == b["status"] == "complete":
            det[run] = a["t_median"] - b["t_median"]
            resp[run] = a["response_pct"] - b["response_pct"]
    nwin = sum(d >= 0 for d in det.values())
    detection = "PASS" if nwin >= 2 else "FAIL" if nwin + 3 - len(det) < 2 else "PENDING"
    response = "FAIL" if any(abs(d) > .15 + 1e-12 for d in resp.values()) else "PASS" if len(resp) == 3 else "PENDING"
    result = {"Median odor t at least PhaseMap + InvA in two of three runs":
              dict(status=detection, runs_at_or_above=nwin, differences=det),
              "Response within ±0.15 percentage points in every run":
              dict(status=response, differences_pp=resp)}
    target = [x for x in recoveries if x["prior"].startswith("s2")]
    for fraction in SITES["fractions"]:
        values = [m["recovery_fraction"] for x in target if x["status"] == "complete"
                  for m in x["measurements"] if m["method"] == "diffusion" and m["fraction"] == fraction]
        complete = len(target) == len(SITES["sites"]) and all(x["status"] == "complete" for x in target)
        mean = float(np.mean(values) * 100) if values else None
        result[f"Mean recovery for {100*fraction:+g}% injections within 90–110%"] = dict(
            status=("PASS" if 90 - 1e-12 <= mean <= 110 + 1e-12 else "FAIL") if complete else "PENDING",
            pooled_mean_pct=mean, n=len(values))
    return result


def table(result, out):
    lines = ["# OB-fMRI prior comparison", "",
             "The primary endpoint uses a new seed for each raw frame. FWHM is in native pixels. "
             "Recovery lists the mean percentages for the −2% and +2% injections at seed 73. "
             "A dash marks an arm without a planned injection measurement.", ""]
    for run, rows in result["runs"].items():
        lines.extend([f"## {run}", "", "| Method | Median t | tSNR | Active voxels | Response (%) | Recovery − / + (%) | FWHM PE / RO | PE seam ratio |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, m in rows.items():
            rec = "—"
            if run in SITES["sites"] and key.endswith("_fixed"):
                tag = key.split("_")[0]
                tag = s2tag(run) if tag == "s2" else tag
                inj = next(i for i in result["injections"] if i["run"] == run and i["prior"] == tag)
                rec = "pending" if inj["status"] == "pending" else " / ".join(
                    f"{v['mean_pct']:.1f}" for v in sorted(inj["summaries"], key=lambda a: a["fraction"])
                    if v["method"] == "diffusion")
            vals = ["pending"] * 4 + [rec, "pending", "pending"]
            if m["status"] == "complete":
                widths = ["—" if m[k] is None else f"{m[k]:.2f}" for k in ("fwhm_pe_px", "fwhm_ro_px")]
                vals = [f"{m['t_median']:.2f}", f"{m['tsnr_median']:.2f}", str(m["active_voxels"]),
                        f"{m['response_pct']:.2f}", rec, " / ".join(widths), f"{m['pe_seam_ratio']:.2f}"]
            lines.append("| " + " | ".join([LABELS[key], *vals]) + " |")
        lines.append("")
    lines.extend(["## Predeclared S2 success criteria", "", "| Criterion | Result |", "|---|---|"])
    for name, criterion in result["criteria"].items():
        lines.append(f"| {name} | {criterion['status']} |")
    lines += ["", "Detection and response use the per-frame seed arm. Signed recovery pools equally weighted "
              "site–frame measurements from the two frozen injection runs.", "",
              "## Single-step denoising", "",
              "Each column gives prior RMSE divided by oracle Gaussian RMSE at the indicated noise level. "
              "Each value averages six fixed noise draws before division. Appearance references contributed only "
              "temporal-mean statistics to stage 1.", "",
              "| Prior | Animal / run | Target role | S1 appearance reference | σ 0.05 | σ 0.1 | σ 0.2 | σ 0.4 |",
              "|---|---|---|---|---:|---:|---:|---:|"]
    for row in result["denoising"]:
        levels = [f"{v['ratio']:.3f}" for v in row["sigma_levels"]] if "sigma_levels" in row else ["pending"] * 4
        lines.append("| " + " | ".join([row["prior"], f"{row['subject']} / {row['run']}", row["role"],
                                        "yes" if row["appearance_reference"] else "no", *levels]) + " |")
    (out / "priors_table.md").write_text("\n".join(lines) + "\n")


def figure(runs, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": .6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(W_IN, 4.15), sharey=True)
    ys = [0, -1.3, -2.3, -3.6, -4.6, -5.9, -6.9]
    for r_idx, (metric, axis_label) in enumerate([("t", "Median odor t"), ("tsnr", "Median tissue tSNR")]):
        for c, (run, rows) in enumerate(runs.items()):
            ax = axes[r_idx, c]
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRID, lw=.45)
            ax.spines[["left", "top", "right"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_yticks(ys, list(LABELS.values()), fontsize=6.8)
            ax.set_ylim(ys[-1] - .6, .65)
            ax.set_xlabel(axis_label, fontsize=7)
            if r_idx == 0:
                ax.set_title(run.replace("_", " "), loc="left")
            ref = rows["poly_inva"]
            if ref["status"] == "complete":
                ax.axvline(ref[f"{metric}_median"], color=COLORS["inva"], lw=.65, ls="--")
            for y, (key, row) in zip(ys, rows.items()):
                if row["status"] != "complete":
                    ax.text(.03, y, "pending", transform=ax.get_yaxis_transform(), va="center", fontsize=6, color=MUTED)
                    continue
                prior = key.split("_")[0]
                color = COLORS["inva" if key == "poly_inva" else "diffusion"]
                marker = {"poly": "o", "rodent": "o", "s1": "s", "s2": "D"}[prior]
                ax.plot([row[f"{metric}_q25"], row[f"{metric}_q75"]], [y, y], color=color, lw=1.6, alpha=.55)
                ax.plot(row[f"{metric}_median"], y, marker, ms=4, mec=color, mfc=color if key.endswith("fixed") else "white")
            ax.set_xlim(left=0)
    fig.subplots_adjust(left=.2, right=.98, top=.94, bottom=.14, wspace=.1, hspace=.48)
    fig.text(.02, .025, "Bars span the tissue interquartile range. Dashed lines mark PhaseMap + InvA medians.", fontsize=6.5, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"priors_summary.{ext}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Render an all-pending evaluation in isolated scratch")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = ROOT / "smoke/evaluation" if args.smoke else HERE / "out"
    out.mkdir(parents=True, exist_ok=True)
    gate_path = BUILD / "gate.json"
    gate = json.loads(gate_path.read_text())["status"]
    if not args.smoke and gate != "pass":
        raise ValueError(f"Frozen functional reproduction gate is {gate}: {gate_path}")
    # The smoke pass points the same discovery and analysis code at an empty tree.
    base = out / "inputs" if args.smoke else BASE
    if args.smoke:
        base.mkdir(parents=True, exist_ok=True)
    identities = {}
    for tag in TAGS:
        if tag == "rodent":
            path = (base if args.smoke else r.SNAP) / RODENT["file"]
        else:
            path = base / "prior_ft/checkpoints" / tag / "ema.safetensors"
        ready = path.is_file() and (tag == "rodent" or (path.parent / "config.json").is_file())
        identities[tag] = prior_identity(path, tag, False) if ready else None
    legacy_manifest.cache_clear()
    with patch.object(analyze_build, "ROOT", base / "build"), patch.object(classical, "CLASSICAL", base / "classical"):
        runs = {run: functional_rows(run, identities, base) for run in RUNS}
        rec = injections(identities, base)
    result = dict(plan_sha256=r.sha(HERE / "PLAN.md"), protocol_sha256=r.sha(BUILD / "protocol.md"),
                  functional_gate=dict(status=gate, sha256=r.sha(gate_path)),
                  priors=identities, runs=runs, injections=rec, denoising=denoising(identities, base), criteria=checks(runs, rec))
    table(result, out)
    figure(runs, out)
    (out / "priors_results.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=float) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
