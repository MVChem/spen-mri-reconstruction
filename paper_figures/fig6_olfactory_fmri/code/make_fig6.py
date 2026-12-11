"""Figure 6: olfactory SPEN fMRI (Neutral39) — image quality, temporal SNR and response fidelity.

Builds the manuscript figure and exports every plotted array/table.

Inputs (``--inputs`` = the ``figure_data`` directory of the Neutral39 bundle):
  analysis/aligned_maps_and_masks.npz      aligned frame-350 images, temporal means, tSNR maps, masks
  analysis/mean_event_curves.csv           nine-event mean ± SD response curves
  analysis/metrics.csv                     summary metrics (cross-checked here, not re-derived)
  analysis/tissue_time_courses.csv         tissue-average traces (used for tissue-mean tSNR check)
  reconstructions/controls/default_lambda_1_results.json        +/-2 % injection, proposed (lambda = 1)
  reconstructions/controls/single_frame_lambda_0p25_results.json +/-2 % injection, matched-phase InvA/Tikhonov

Usage:
  python make_fig6.py --inputs <figure_data> --out <dir> [--stem fig6_olfactory_fmri_261119]
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

# ----------------------------------------------------------------------------- constants
METHODS = ["conventional", "inva", "tikhonov", "diffusion"]
LABELS = {
    "conventional": "Conventional",
    "inva": "InvA",
    "tikhonov": "Tikhonov",
    "diffusion": "Proposed",
}
SUBLABELS = {"conventional": "supplied with scan", "inva": "matched phase",
             "tikhonov": "matched phase", "diffusion": "diffusion, matched phase"}
# Categorical slots 1-3 of the validated reference palette (all-pairs pass) + neutral ink for the reference.
COLORS = {"conventional": "#52514e", "inva": "#2a78d6", "tikhonov": "#1baf7a", "diffusion": "#eb6834"}
LINESTYLES = {"conventional": "-", "inva": (0, (4, 1.6)), "tikhonov": (0, (1.2, 1.4)), "diffusion": "-"}
LINEWIDTHS = {"conventional": 1.1, "inva": 1.0, "tikhonov": 1.1, "diffusion": 1.5}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

CROP_ROWS = slice(3, 61)     # aligned grid (64 x 128); covers every mask pixel (rows 5-58, cols 9-100)
CROP_COLS = slice(6, 106)
PIXEL_MM = 0.125
TSNR_VMAX = 50.0
INJ_CENTER_NATIVE = (29, 53)  # (row, col), zero-based, native reconstruction grid
INJ_RADIUS = 3                # flat-amplitude radius (pixels)
STIM_SECONDS = 25.0

W_IN = 7.16                   # IEEE two-column \textwidth


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------------------- data
def load(inputs):
    A = inputs / "analysis"
    z = np.load(A / "aligned_maps_and_masks.npz")
    d = {k: z[k] for k in z.files}

    curves = {m: {"t": [], "mean": [], "sd": []} for m in METHODS}
    for r in read_csv(A / "mean_event_curves.csv"):
        c = curves[r["method"]]
        c["t"].append(float(r["relative_seconds"]))
        c["mean"].append(float(r["mean_percent_change"]))
        c["sd"].append(float(r["event_sd_percent_change"]))
    curves = {m: {k: np.asarray(v) for k, v in c.items()} for m, c in curves.items()}

    metrics = {r["method"]: {k: (float(v) if k != "method" else v) for k, v in r.items()}
               for r in read_csv(A / "metrics.csv")}

    ctrl = inputs / "reconstructions" / "controls"
    lam1 = json.loads((ctrl / "default_lambda_1_results.json").read_text())
    lam025 = json.loads((ctrl / "single_frame_lambda_0p25_results.json").read_text())
    # Percent change relative to each method's own uninjected ROI mean (fMRI convention; matches
    # report p. 9). For lambda = 1 this equals the stored recovery fraction exactly.
    transfer = {"conventional": None}
    by_frac = {round(r["injected_fraction"], 4): r for r in lam1["results"]}
    transfer["diffusion"] = {
        +2: by_frac[0.02]["observed_roi_change_percent"],
        -2: by_frac[-0.02]["observed_roi_change_percent"],
        "source": "controls/default_lambda_1_results.json",
    }
    for m in ("inva", "tikhonov"):
        trials = {round(t["injected_fraction"], 4): t for t in lam025["method_response"][m]["trials"]}
        transfer[m] = {
            +2: trials[0.02]["observed_change_from_method_baseline_percent"],
            -2: trials[-0.02]["observed_change_from_method_baseline_percent"],
            "source": "controls/single_frame_lambda_0p25_results.json (method_response; lambda-independent comparator)",
        }
    return d, curves, metrics, transfer, lam1


# ----------------------------------------------------------------------------- figure helpers
def axes_in(fig, x, y_top, w, h, H):
    """Add axes with position given in inches from the top-left corner."""
    return fig.add_axes([x / W_IN, (H - y_top - h) / H, w / W_IN, h / H])


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, width=0.6, length=2.5, labelsize=6.8, pad=2)


def panel_title(fig, x, y_base, text, H, inline=None, below=None):
    """Bold panel title at a baseline; optional grey note inline (same baseline) or on the next line."""
    t = fig.text(x / W_IN, 1 - y_base / H, text, ha="left", va="baseline", fontsize=8.6,
                 fontweight="bold", color=INK)
    if inline:
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        fig.text((bb.x1 / fig.dpi + 0.09) / W_IN, 1 - y_base / H, inline, ha="left",
                 va="baseline", fontsize=6.6, color=INK2)
    if below:
        fig.text(x / W_IN, 1 - (y_base + 0.135) / H, below, ha="left", va="baseline",
                 fontsize=6.4, color=INK2)
    return t


def image_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def build_figure(d, curves, metrics, transfer, out_stem):
    rc = {
        "font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "image.composite_image": False, "savefig.dpi": 600,
        "axes.unicode_minus": True, "svg.hashsalt": "fig6-neutral39",
    }
    plt.rcParams.update(rc)

    tissue = d["tissue_mask"]
    nr = CROP_ROWS.stop - CROP_ROWS.start
    nc = CROP_COLS.stop - CROP_COLS.start

    # ---- geometry (inches)
    x0, gap = 0.14, 0.045
    img_w = 1.565
    img_h = img_w * nr / nc
    cols_x = [x0 + i * (img_w + gap) for i in range(4)]
    y_a_title = 0.04
    y_head = 0.26
    y_a = 0.56
    y_b_title = y_a + img_h + 0.09
    y_b = y_b_title + 0.21
    y_c_title = y_b + img_h + 0.20
    y_c = y_c_title + 0.30
    h_c = 1.42
    H = y_c + h_c + 0.36

    fig = plt.figure(figsize=(W_IN, H))

    # ---- (a) single frames, (b) tSNR maps
    panel_title(fig, x0 - 0.10, y_a_title + 0.13, "(a)  Single frame", H,
                inline="main frame 350 of 700, unsmoothed; each column windowed to "
                       "[0, P99 of its tissue temporal mean]")
    panel_title(fig, x0 - 0.10, y_b_title + 0.13, "(b)  Voxelwise temporal SNR", H,
                inline="frames 3–695 (n = 693), unsmoothed, not detrended; "
                       "color inside the fixed 961-voxel tissue mask")

    inj_row, inj_col = INJ_CENTER_NATIVE[0], INJ_CENTER_NATIVE[1] - 1  # aligned grid: native j+1 -> j
    windows = {}
    for i, m in enumerate(METHODS):
        hi = float(np.percentile(d[f"{m}_temporal_mean"][tissue], 99))
        windows[m] = hi
        fx = cols_x[i] + img_w / 2
        fig.text(fx / W_IN, 1 - y_head / H, LABELS[m], ha="center", va="top", fontsize=7.8,
                 fontweight="bold" if m == "diffusion" else "normal", color=INK)
        fig.text(fx / W_IN, 1 - (y_head + 0.145) / H, SUBLABELS[m], ha="center", va="top",
                 fontsize=6.4, color=INK2)

        frame = d[f"{m}_frame350"][CROP_ROWS, CROP_COLS]
        ax = axes_in(fig, cols_x[i], y_a, img_w, img_h, H)
        ax.imshow(frame, cmap="gray", vmin=0, vmax=hi, origin="lower", interpolation="none",
                  aspect="auto")
        image_axes(ax)
        ax.set_gid(f"panel_a_{m}")
        if i == 0:
            bar_px = 2.0 / PIXEL_MM
            ax.add_patch(Rectangle((nc - 4 - bar_px, 3.0), bar_px, 1.3, color="white", lw=0))
            ax.text(nc - 4 - bar_px / 2, 5.4, "2 mm", color="white", ha="center", va="bottom",
                    fontsize=6.4)

        axb = axes_in(fig, cols_x[i], y_b, img_w, img_h, H)
        under = d[f"{m}_temporal_mean"][CROP_ROWS, CROP_COLS]
        axb.imshow(under, cmap="gray", vmin=0, vmax=hi * 1.9, origin="lower",
                   interpolation="none", aspect="auto")
        ts = np.where(tissue, d[f"{m}_tsnr"], np.nan)[CROP_ROWS, CROP_COLS]
        im = axb.imshow(ts, cmap="viridis", vmin=0, vmax=TSNR_VMAX, origin="lower",
                        interpolation="none", aspect="auto")
        image_axes(axb)
        axb.set_gid(f"panel_b_{m}")
        if m != "conventional":
            axb.add_patch(Circle((inj_col - CROP_COLS.start, inj_row - CROP_ROWS.start),
                                 INJ_RADIUS + 0.5, fill=False, ec="white", lw=0.8, ls=(0, (2, 1.5))))

    cax = axes_in(fig, cols_x[3] + img_w + 0.07, y_b + 0.05, 0.075, img_h - 0.10, H)
    cb = fig.colorbar(im, cax=cax, extend="max", extendfrac=0.08)
    cb.set_ticks([0, 25, 50])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.4, width=0.5, length=2, pad=1.5, colors=INK2, labelcolor=INK)
    cb.set_label("tSNR", fontsize=6.8, labelpad=2, color=INK)

    # ---- bottom row: shared method axis for (c) and (d)
    ypos = {m: 3 - k for k, m in enumerate(METHODS)}  # Conventional on top
    x_lab = 0.86
    w_c, w_d = 1.80, 1.12
    x_c = x_lab
    x_d = x_c + w_c + 0.14
    x_e = x_d + w_d + 0.62
    w_e = W_IN - x_e - 0.10

    # (c) tSNR distributions
    panel_title(fig, x0 - 0.10, y_c_title + 0.13, "(c)  Tissue tSNR", H,
                below="961 voxels; dot = median, bar = interquartile range")
    axc = axes_in(fig, x_c, y_c, w_c, h_c, H)
    style_axes(axc)
    tsnr_vox = {m: d[f"{m}_tsnr"][tissue] for m in METHODS}
    for m in METHODS:
        v = tsnr_vox[m]
        parts = axc.violinplot([v], positions=[ypos[m]], vert=False, widths=0.80,
                               showextrema=False, bw_method=0.18)
        for b in parts["bodies"]:
            b.set_facecolor(COLORS[m])
            b.set_edgecolor(COLORS[m])
            b.set_alpha(0.30 if m != "diffusion" else 0.42)
            b.set_linewidth(0.7)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        axc.plot([q1, q3], [ypos[m]] * 2, color=INK, lw=1.6, solid_capstyle="round", zorder=3)
        axc.plot([q2], [ypos[m]], "o", ms=4.6, mfc="white", mec=INK, mew=0.9, zorder=4)
        axc.text(q3 + 1.8, ypos[m] + 0.20, f"{q2:.1f}", fontsize=6.6, color=INK, va="center",
                 ha="left", fontweight="bold" if m == "diffusion" else "normal")
    axc.set_xlim(0, 92)
    axc.set_xticks([0, 20, 40, 60, 80])
    axc.set_ylim(-0.6, 4.05)
    axc.set_yticks([ypos[m] for m in METHODS])
    axc.set_yticklabels([LABELS[m] for m in METHODS])
    for lab, m in zip(axc.get_yticklabels(), METHODS):
        if m == "diffusion":
            lab.set_fontweight("bold")
    axc.tick_params(axis="y", length=0, labelsize=7.2)
    axc.set_xlabel("Voxel tSNR", fontsize=7.0, labelpad=2, color=INK)
    axc.grid(axis="x", color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    axc.spines["left"].set_visible(False)
    axc.set_gid("panel_c")

    # (d) signal-transfer control
    panel_title(fig, x_d - 0.02, y_c_title + 0.13, "(d)  ±2% injection", H,
                below="frame 350, 29-voxel ROI")
    axd = axes_in(fig, x_d, y_c, w_d, h_c, H)
    style_axes(axd)
    axd.axvline(100, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for m in METHODS:
        tr = transfer[m]
        if tr is None:
            axd.text(89.5, ypos[m], "not applicable", ha="center", va="center", fontsize=6.3,
                     color=MUTED, style="italic")
            continue
        up, dn = 100 * tr[+2] / 2.0, 100 * abs(tr[-2]) / 2.0
        axd.plot([min(up, dn), max(up, dn)], [ypos[m]] * 2, color=COLORS[m], lw=0.8, alpha=0.6,
                 zorder=2)
        axd.plot(up, ypos[m] + 0.0, marker="^", ms=5.4, mfc=COLORS[m], mec="white", mew=0.6,
                 ls="none", zorder=3)
        axd.plot(dn, ypos[m] + 0.0, marker="v", ms=5.4, mfc="white", mec=COLORS[m], mew=1.0,
                 ls="none", zorder=3)
        if m == "diffusion":
            axd.text((up + dn) / 2, ypos[m] + 0.36, f"{up:.0f}% / {dn:.0f}%", fontsize=6.4,
                     ha="left", va="center", color=INK, fontweight="bold")
    axd.set_xlim(80, 108)
    axd.set_xticks([80, 90, 100])
    axd.set_ylim(-0.6, 4.05)
    axd.set_yticks([ypos[m] for m in METHODS])
    axd.set_yticklabels([])
    axd.tick_params(axis="y", length=0)
    axd.spines["left"].set_visible(False)
    axd.set_xlabel("Recovered change (% of injected)", fontsize=7.0, labelpad=2, color=INK)
    axd.grid(axis="x", color=GRID, lw=0.5)
    axd.set_axisbelow(True)
    leg_d = [Line2D([], [], marker="^", ls="none", ms=5, mfc=INK2, mec=INK2, mew=1.0, label="+2%"),
             Line2D([], [], marker="v", ls="none", ms=5, mfc="white", mec=INK2, mew=1.0, label="−2%")]
    axd.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False,
               fontsize=6.3, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    axd.set_gid("panel_d")

    # (e) event-averaged response
    panel_title(fig, x_e - 0.46, y_c_title + 0.13, "(e)  Odor-evoked response", H,
                below="9-event mean; band = ±SD (Proposed); smoothed 2.5 px")
    axe = axes_in(fig, x_e, y_c, w_e, h_c, H)
    style_axes(axe)
    axe.axvspan(0, STIM_SECONDS, color="#efeee9", lw=0, zorder=0)
    axe.text(STIM_SECONDS / 2, 3.95, "odor 25 s", ha="center", va="top", fontsize=6.3, color=INK2)
    axe.axhline(0, color=INK2, lw=0.5, zorder=1)
    c = curves["diffusion"]
    axe.fill_between(c["t"], c["mean"] - c["sd"], c["mean"] + c["sd"], color=COLORS["diffusion"],
                     alpha=0.16, lw=0, zorder=1)
    for m in ["conventional", "inva", "tikhonov", "diffusion"]:
        c = curves[m]
        axe.plot(c["t"], c["mean"], color=COLORS[m], ls=LINESTYLES[m], lw=LINEWIDTHS[m],
                 label=LABELS[m], zorder=4 if m == "diffusion" else 3, solid_capstyle="round",
                 dash_capstyle="round")
    axe.set_xlim(-20, 60)
    axe.set_xticks([-20, 0, 20, 40, 60])
    axe.set_ylim(-1.6, 4.0)
    axe.set_yticks([-1, 0, 1, 2, 3, 4])
    axe.set_xlabel("Time from odor onset (s)", fontsize=7.0, labelpad=2, color=INK)
    axe.set_ylabel("Signal change (%)", fontsize=7.0, labelpad=2, color=INK)
    axe.grid(axis="y", color=GRID, lw=0.5)
    axe.set_axisbelow(True)
    handles, labels = axe.get_legend_handles_labels()
    order = [labels.index(LABELS[m]) for m in METHODS]
    handles = [handles[i] for i in order]
    labels = [labels[i] for i in order]
    leg = axe.legend(handles, labels, loc="lower right", frameon=False, fontsize=6.3, ncol=2,
                     handlelength=2.0, handletextpad=0.45, labelspacing=0.25, columnspacing=1.0,
                     borderaxespad=0.15)
    for t, lab in zip(leg.get_texts(), labels):
        if lab == "Proposed":
            t.set_fontweight("bold")
    axe.set_gid("panel_e")

    exports = {}
    title = "Figure 6 - Olfactory SPEN fMRI (Neutral39)"
    meta = {  # no timestamps -> byte-reproducible outputs
        "pdf": {"Title": title, "Creator": "make_fig6.py", "Producer": None, "CreationDate": None},
        "svg": {"Title": title, "Date": None, "Creator": "make_fig6.py"},
        "png": {"Title": title, "Software": "make_fig6.py"},
    }
    for ext in ("pdf", "svg", "png"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=600 if ext == "png" else 300, facecolor="white", metadata=meta[ext])
        exports[ext] = p
    plt.close(fig)
    return exports, windows, tsnr_vox, H


# ----------------------------------------------------------------------------- data export
def export_plot_data(d, curves, metrics, transfer, lam1, windows, tsnr_vox, data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    tissue = d["tissue_mask"]
    inj_row, inj_col = INJ_CENTER_NATIVE[0], INJ_CENTER_NATIVE[1] - 1
    yy, xx = np.mgrid[:64, :128]
    inj_mask = (yy - inj_row) ** 2 + (xx - inj_col) ** 2 <= INJ_RADIUS ** 2

    # Panels a/b: exact displayed arrays (cropped) and the full aligned arrays.
    npz = {"crop_rows_start_stop": np.array([CROP_ROWS.start, CROP_ROWS.stop]),
           "crop_cols_start_stop": np.array([CROP_COLS.start, CROP_COLS.stop]),
           "tissue_mask": tissue, "event_mask": d["event_mask"], "injection_roi_aligned": inj_mask,
           "tsnr_display_max": np.array(TSNR_VMAX)}
    for m in METHODS:
        npz[f"{m}_frame350"] = d[f"{m}_frame350"]
        npz[f"{m}_temporal_mean"] = d[f"{m}_temporal_mean"]
        npz[f"{m}_tsnr"] = d[f"{m}_tsnr"]
        npz[f"{m}_display_max"] = np.array(windows[m])
    np.savez_compressed(data_dir / "panel_ab_images.npz", **npz)

    rows = []
    for r in range(64):
        for c in range(128):
            row = [r, c, int(tissue[r, c]), int(d["event_mask"][r, c]), int(inj_mask[r, c]),
                   int(CROP_ROWS.start <= r < CROP_ROWS.stop and CROP_COLS.start <= c < CROP_COLS.stop)]
            for m in METHODS:
                t = d[f"{m}_tsnr"][r, c]
                row += [f"{d[f'{m}_frame350'][r, c]:.7g}", f"{d[f'{m}_temporal_mean'][r, c]:.9g}",
                        "" if not np.isfinite(t) else f"{t:.6f}"]
            rows.append(row)
    header = ["row", "col", "tissue_mask", "event_mask", "injection_roi", "in_display_crop"]
    for m in METHODS:
        header += [f"{m}_frame350", f"{m}_temporal_mean", f"{m}_tsnr"]
    write_csv(data_dir / "panel_ab_images_long.csv", header, rows)
    write_csv(data_dir / "panel_a_display_windows.csv", ["method", "display_min", "display_max",
                                                         "rule"],
              [[m, 0, f"{windows[m]:.9g}", "99th percentile of method temporal mean in tissue mask"]
               for m in METHODS])

    # Panel c
    rr, cc = np.nonzero(tissue)
    write_csv(data_dir / "panel_c_tissue_tsnr_voxels.csv", ["row", "col", *METHODS],
              [[int(r), int(c), *(f"{d[f'{m}_tsnr'][r, c]:.6f}" for m in METHODS)] for r, c in zip(rr, cc)])
    summ = []
    med_prop = np.median(tsnr_vox["diffusion"])
    for m in METHODS:
        v = tsnr_vox[m]
        q = np.percentile(v, [25, 50, 75])
        summ.append([m, v.size, *(f"{x:.4f}" for x in q),
                     f"{100 * (q[1] / np.median(tsnr_vox['conventional']) - 1):.2f}",
                     f"{100 * (med_prop / q[1] - 1):.2f}" if m != "diffusion" else "",
                     int((tsnr_vox["diffusion"] > v).sum()) if m != "diffusion" else "",
                     f"{metrics[m]['tissue_mean_trace_tsnr']:.4f}"])
    write_csv(data_dir / "panel_c_tsnr_summary.csv",
              ["method", "n_voxels", "p25", "median", "p75", "median_change_vs_conventional_percent",
               "proposed_median_gain_vs_this_method_percent", "voxels_where_proposed_higher_of_961",
               "tissue_mean_trace_tsnr"], summ)

    # Panel d
    trows = []
    for m in METHODS:
        tr = transfer[m]
        if tr is None:
            trows.append([m, "", "", "", "not applicable (supplied conventional reconstruction; no injection run)"])
            continue
        for inj in (+2, -2):
            trows.append([m, inj, f"{tr[inj]:.6f}", f"{100 * abs(tr[inj]) / 2:.4f}", tr["source"]])
    write_csv(data_dir / "panel_d_signal_transfer.csv",
              ["method", "injected_percent", "observed_change_percent_vs_own_baseline",
               "recovered_percent_of_injected", "source"], trows)

    # Panel e
    erows = []
    for m in METHODS:
        c = curves[m]
        for t, mu, sd in zip(c["t"], c["mean"], c["sd"]):
            erows.append([m, int(t), f"{mu:.6f}", f"{sd:.6f}"])
    write_csv(data_dir / "panel_e_mean_event_curves.csv",
              ["method", "relative_seconds", "mean_percent_change", "across_event_sd_percent"], erows)
    write_csv(data_dir / "panel_e_response_summary.csv",
              ["method", "event_response_mean_0_24s_percent", "mean_curve_r_vs_conventional",
               "mean_across_event_sd_0_24s_percent"],
              [[m, f"{metrics[m]['event_response_mean_0_24s_percent']:.4f}",
                f"{metrics[m]['mean_curve_r_vs_conventional']:.5f}",
                f"{curves[m]['sd'][(curves[m]['t'] >= 0) & (curves[m]['t'] <= 24)].mean():.4f}"]
               for m in METHODS])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True, help="figure_data directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="fig6_olfactory_fmri_261119")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    d, curves, metrics, transfer, lam1 = load(a.inputs)

    # Cross-check the stored metrics against the arrays before plotting.
    for m in METHODS:
        med = float(np.median(d[f"{m}_tsnr"][d["tissue_mask"]]))
        assert abs(med - metrics[m]["tissue_tsnr_median"]) < 1e-9, (m, med)
    assert int(d["tissue_mask"].sum()) == 961 and int(d["event_mask"].sum()) == 1292

    exports, windows, tsnr_vox, H = build_figure(d, curves, metrics, transfer, a.out / a.stem)
    export_plot_data(d, curves, metrics, transfer, lam1, windows, tsnr_vox, a.out / "plot_data")

    used = ["analysis/aligned_maps_and_masks.npz", "analysis/mean_event_curves.csv", "analysis/metrics.csv",
            "analysis/events.csv", "analysis/analysis_provenance.json",
            "reconstructions/controls/default_lambda_1_results.json",
            "reconstructions/controls/single_frame_lambda_0p25_results.json"]
    prov = {
        "figure": "Figure 6 - olfactory SPEN fMRI (Neutral39)",
        "script": Path(__file__).name,
        "script_sha256": sha256(Path(__file__)),
        "inputs_sha256": {u: sha256(a.inputs / u) for u in used},
        "outputs_sha256": {p.name: sha256(p) for p in exports.values()},
        "figure_size_in": [W_IN, round(H, 3)],
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "display": {
            "orientation": "origin='lower' (array row 0 at bottom), matching the collaborator report; "
                           "scanner header coordinates are placeholders, not validated anatomy",
            "crop_rows_cols_zero_based_half_open": [[CROP_ROWS.start, CROP_ROWS.stop],
                                                    [CROP_COLS.start, CROP_COLS.stop]],
            "panel_a_window": "per method [0, P99 of temporal mean in 961-voxel tissue mask] (report p.1 rule)",
            "panel_b": f"tSNR in tissue mask, viridis [0, {TSNR_VMAX:g}] with overflow arrow; underlay = temporal mean, "
                       "same per-method window x1.9 (dimmed)",
            "injection_roi": "native (row 29, col 53) -> aligned (row 29, col 52); radius 3 px flat, taper to 6 px",
        },
        "choices": {
            "comparators": "All four reconstructions shown. Matched-phase InvA and Tikhonov share the measured phase "
                           "initialization with the proposed method and isolate the contribution of the diffusion prior "
                           "(as Tikhonov does in the simulation study).",
            "signal_transfer_metric": "Percent change relative to each method's own uninjected ROI mean, divided by the "
                                      "injected 2%. The lambda=0.25 control JSON field 'amplitude_recovery_fraction' for "
                                      "InvA/Tikhonov uses the lambda=1 diffusion baseline as denominator instead; not used.",
            "not_shown": "Inspection-ROI tSNR (viewer-selected ROI), SPM T-maps (not in supplied arrays), "
                         "lambda=0.25 single-frame diffusion control.",
        },
    }
    (a.out / "plot_data" / "fig6_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: str(v) for k, v in exports.items()}, indent=1))
    print("height_in", round(H, 3))


if __name__ == "__main__":
    main()
