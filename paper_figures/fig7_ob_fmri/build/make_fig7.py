#!/usr/bin/env python3
"""Render Fig. 7 from the frozen analysis results, including incomplete runs."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

# Reuse the manuscript's exact colors, ordering, line weights and typographic conventions.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fig6_olfactory_fmri/code"))
from make_fig6_v2 import METHODS, LABELS, COLORS, LINESTYLES, LINEWIDTHS, INK, INK2, GRID, W_IN, style_axes

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "image.composite_image": False, "image.interpolation": "none",
    "savefig.dpi": 600, "svg.hashsalt": "ob-fig7-frozen-v1",
})
MUTED = "#666560"
TEAL = "#46d4c8"
SOFT = "#f4f3ef"
RUN_LABEL = {"Neutral39": "Neutral39", "TMT_E9": "TMT E9", "TMT_E8": "TMT E8"}
RUN_TICKS = ("N39", "E9", "E8")
SHORT = {"conventional": "Conv.", "inva": "InvA", "tikhonov": "Tikh.", "diffusion": "Prop."}


class Sheet:
    """Place equal panel cells in inches, with axes at consistent offsets within a cell."""
    def __init__(self, cols, rows, height, footer=0.30, gap=0.11):
        self.h = height
        self.fig = plt.figure(figsize=(W_IN, height), facecolor="white")
        self.left, self.top, self.gap, self.rowgap = 0.095, 0.085, gap, 0.14
        self.w = (W_IN - 2 * self.left - (cols - 1) * gap) / cols
        self.cell_h = (height - self.top - footer - (rows - 1) * self.rowgap) / rows

    def position(self, row, col):
        return self.left + col * (self.w + self.gap), self.top + row * (self.cell_h + self.rowgap)

    def axes(self, row, col, *, left=0.0, right=0.0, top=0.23, bottom=0.02):
        x, y = self.position(row, col)
        return self.fig.add_axes([(x + left) / W_IN, (self.h - y - self.cell_h + bottom) / self.h,
                                  (self.w - left - right) / W_IN, (self.cell_h - top - bottom) / self.h])

    def text(self, x, y, label, **kw):
        return self.fig.text(x / W_IN, 1 - y / self.h, label, va="top", **kw)

    def title(self, row, col, letter, label):
        x, y = self.position(row, col)
        self.text(x, y, f"({letter})  {label}", fontsize=8.4, color=INK, weight="bold")

    def method(self, row, col, m):
        x, y = self.position(row, col)
        self.text(x + self.w / 2, y + 0.19, LABELS[m], ha="center", fontsize=7.5,
                  color=INK, weight="bold" if m == "diffusion" else "normal")

    def legend(self, injection=False, seed=False):
        handles = [Line2D([], [], color=COLORS[m], ls=LINESTYLES[m], lw=LINEWIDTHS[m], label=LABELS[m])
                   for m in METHODS]
        if seed:
            for label, face in (("Fixed seed", COLORS["diffusion"]), ("Seed/frame", "white")):
                handles.append(Line2D([], [], ls="none", marker="o", mec=COLORS["diffusion"],
                                      mfc=face, ms=4, label=label))
        if injection:
            handles.extend([Line2D([], [], ls="none", marker=marker, color=INK2, mfc=face, ms=4, label=label)
                            for marker, face, label in (("^", INK2, "+2%"), ("v", "white", "−2%"))])
        self.fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.002),
                        ncol=len(handles), frameon=False, handlelength=1.5, handletextpad=0.4,
                        columnspacing=1.1 if seed else 2.0, fontsize=7)

    def chart(self, row, col, **kwargs):
        kw = dict(left=0.30, right=0.04, top=0.28, bottom=0.31)
        kw.update(kwargs)
        ax = self.axes(row, col, **kw)
        style_axes(ax)
        ax.tick_params(labelsize=6.2, length=2, pad=1.5)
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.set_axisbelow(True)
        return ax


def empty(ax, label="pending"):
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=SOFT, edgecolor="none"))
    ax.text(0.5, 0.5, label, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=7.2)


def status(ax, label, x=0.98, y=0.98):
    ax.text(x, y, label, ha="right", va="top", transform=ax.transAxes, color=MUTED,
            fontsize=6.1, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.8), zorder=10)


@lru_cache(maxsize=24)
def arrays(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def methods(results, run):
    return results["runs"].get(run, {}).get("methods", {})


def img(ax, data, size, cmap, lo, hi, **kwargs):
    return ax.imshow(data, cmap=cmap, origin="lower", extent=(0, size[0], 0, size[1]),
                     interpolation="none", aspect="equal", vmin=lo, vmax=hi, **kwargs)


def scale_bar(ax, mm):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xend = x1 - (x1 - x0) * 0.055
    y = y0 + (y1 - y0) * 0.08
    ax.plot([xend - mm, xend], [y, y], lw=1.25, color="white", solid_capstyle="butt")
    ax.text(xend - mm / 2, y + (y1 - y0) * 0.035, f"{mm:g} mm", color="white",
            fontsize=6.2, ha="center", va="bottom")


def color_key(ax, cmap, upper, label):
    # Grayscale anatomy or binary masks remain visible under the small legend.
    key = ax.inset_axes([0.06, 0.05, 0.38, 0.055])
    cb = ax.figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, upper), cmap=cmap),
                            cax=key, orientation="horizontal", ticks=[])
    cb.outline.set_visible(False)
    key.text(0, 1.6, f"{label}  0–{upper:g}+", transform=key.transAxes, color="white", fontsize=6.2,
             va="bottom", ha="left", bbox=dict(facecolor="#222222", edgecolor="none", alpha=0.78, pad=0.4))


def show_map(sheet, row, col, results, run, m, variable, *, top=0.34, bar=False, key=False):
    ax = sheet.axes(row, col, top=top, bottom=0.025)
    info = results["runs"][run]
    records = methods(results, run)
    if "conventional" not in records:
        empty(ax)
        return
    base = arrays(records["conventional"]["maps"])
    mask = base["mask"].astype(bool)
    size = info["fov_mm"]
    ny, nx = mask.shape
    r0, r1, c0, c1 = info["display_crop_pe_ro_start_stop"]
    limits_x = c0 / nx * size[0], c1 / nx * size[0]
    limits_y = r0 / ny * size[1], r1 / ny * size[1]
    display = results["parameters"]
    smin, smax = display["tsnr_display"]
    if variable != "overlay" and m not in records:
        ax.set_box_aspect((limits_y[1] - limits_y[0]) / (limits_x[1] - limits_x[0]))
        empty(ax)
        return
    if variable == "overlay":
        tmin, tmax = display["threshold_t_display"][run]
        rare_file = (info.get("registration") or {}).get("rare_npz")
        if not rare_file:
            empty(ax)
            return
        rare = arrays(rare_file)["rare"]
        lo, hi = info["registration"]["rare_p02"], info["registration"]["rare_p99"]
        img(ax, rare, size, "gray", lo, hi)
        if m in records:
            d = arrays(records[m]["maps"])
            active = d["active"].astype(bool)
            img(ax, np.ma.masked_where(~active, d["t"]), size, "autumn", tmin, tmax, alpha=display["overlay_alpha"])
        else:
            status(ax, "overlay pending")
    else:
        d = arrays(records[m]["maps"])
        hi = records[m]["mean_tissue_p99"]
        img(ax, d["mean"], size, "gray", 0, hi * (display["tsnr_underlay_multiplier"] if variable == "tsnr" else 1.0))
        if variable == "tsnr":
            img(ax, np.ma.masked_where(~mask, d["tsnr"]), size, "viridis", smin, smax)
    ax.set_xlim(*limits_x)
    ax.set_ylim(*limits_y)
    ax.set_axis_off()
    if bar:
        scale_bar(ax, display["scale_bar_mm"])
    if key and (variable != "overlay" or m in records):
        color_key(ax, "autumn" if variable == "overlay" else "viridis",
                  tmax if variable == "overlay" else smax, "t" if variable == "overlay" else "tSNR")


def curve_panel(sheet, row, col, results, run):
    rec = methods(results, run)
    ax = sheet.chart(row, col, left=0.30, top=0.29)
    if not rec:
        empty(ax)
        return
    ax.axvspan(0, results["runs"][run]["duration_s"], color="#efeee9", lw=0)
    ax.axhline(0, color=INK2, lw=0.48)
    # Put the narrow dashed traces above the broad proposed trace where means coincide.
    zorder = {"diffusion": 2, "conventional": 3, "inva": 4, "tikhonov": 5}
    for m in METHODS:
        if m not in rec:
            continue
        curve = rec[m]["curve"]
        t = np.asarray(curve["seconds"])
        mu = np.asarray(curve["mean_pct"])
        if m == "diffusion":
            sd = np.asarray(curve["sd_pct"])
            ax.fill_between(t, mu - sd, mu + sd, color=COLORS[m], lw=0, alpha=0.15)
        ax.plot(t, mu, color=COLORS[m], ls=LINESTYLES[m], lw=LINEWIDTHS[m], zorder=zorder[m])
    ax.set_xlim(t.min(), t.max())
    ax.set_xticks([v for v in (-20, 0, 30, 60) if t.min() <= v <= t.max()])
    ax.set_xlabel("Time from onset (s)", fontsize=6.6, labelpad=1.5)
    ax.set_ylabel("Change (%)", fontsize=6.6, labelpad=1.5)
    if len(rec) < len(METHODS):
        status(ax, f"{len(METHODS) - len(rec)} pending")


def distribution(sheet, row, col, results, run, seed=False):
    ax = sheet.chart(row, col, left=0.70 if seed else 0.38, right=0.055, bottom=0.29, top=0.28)
    rec = methods(results, run)
    entries = [(SHORT[m], COLORS[m], rec.get(m)) for m in METHODS]
    if seed:
        per_frame = next((r for r in results["controls"]["seed"]
                          if r["run"] == run and r["arm"] == "per_frame_seed"), None)
        entries.append(("Prop., seed/frame", COLORS["diffusion"], per_frame))
    for y, (_, color, entry) in enumerate(reversed(entries)):
        if not entry or entry.get("status", "complete") != "complete":
            ax.text(0.04, y, (entry or {}).get("status", "pending"), color=MUTED, va="center", fontsize=6.0,
                    transform=ax.get_yaxis_transform())
            continue
        quantiles = ["tsnr_q05", "tsnr_q25", "tsnr_median", "tsnr_q75", "tsnr_q95"]
        lo, q1, med, q3, hi = (entry[k] for k in quantiles)
        ax.plot([lo, hi], [y, y], lw=0.85, color=color)
        ax.plot([q1, q3], [y, y], lw=3.8, solid_capstyle="butt", color=color, alpha=0.7)
        ax.plot(med, y, marker="o", mfc="white" if seed and y == 0 else color,
                mec=color if seed and y == 0 else "white", mew=0.6, ms=4.4)
    ax.set_ylim(-0.72 if seed else -0.55, len(entries) - 0.35)
    ax.set_yticks(range(len(entries)), [e[0] for e in reversed(entries)], fontsize=6.1)
    ax.set_xlim(left=0)
    ax.set_xlabel("Voxel tSNR", fontsize=6.6, labelpad=1.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.grid(axis="x", color=GRID, lw=0.45)


def detection_power(sheet, row, col, results):
    ax = sheet.chart(row, col, left=0.29, right=0.03, top=0.29)
    records = {(r["run"], r["method"]): r for r in results["power"] if r["arm"] == "fixed"}
    for i, run in enumerate(RUN_LABEL):
        for j, m in enumerate(METHODS):
            item = records.get((run, m), {})
            if item.get("status") != "complete":
                continue
            x = i + (j - 1.5) * 0.16
            ax.vlines(x, item["t_q25"], item["t_q75"], color=COLORS[m], lw=1)
            ax.plot(x, item["t_median"], marker="o", ms=3.3, color=COLORS[m], mew=0)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.set_xticks(range(3), RUN_TICKS)
    ax.set_ylabel("Tissue GLM t", fontsize=6.6, labelpad=1.3)
    if sum(r.get("status") == "complete" for r in records.values()) < len(RUN_LABEL) * len(METHODS):
        status(ax, "partial · pending")


def seed_control(sheet, row, col, results):
    seed = {(r["run"], r["arm"]): r for r in results["controls"]["seed"]}
    inva = {r["run"]: r for r in results["power"] if r["method"] == "inva" and r["arm"] == "fixed"}
    runs = ("Neutral39", "TMT_E9")
    h = sheet.cell_h
    for index, (metric, label) in enumerate((("tsnr_median", "tSNR"), ("t_median", "GLM t"))):
        ax = sheet.chart(row, col, left=0.33, right=0.04,
                         top=0.27 if index == 0 else h * 0.53,
                         bottom=h * 0.52 if index == 0 else 0.30)
        for i, run in enumerate(runs):
            reference = (methods(results, run).get("inva", {}) if index == 0 else inva.get(run, {}))
            if reference.get(metric) is not None:
                ax.hlines(reference[metric], i - 0.33, i + 0.33, color=COLORS["inva"], lw=1,
                          ls=LINESTYLES["inva"])
            for arm, offset, face in (("fixed", -0.12, COLORS["diffusion"]),
                                      ("per_frame_seed", 0.12, "white")):
                item = seed.get((run, arm), {})
                if item.get("status") == "complete":
                    ax.plot(i + offset, item[metric], marker="o", mec=COLORS["diffusion"],
                            mfc=face, mew=0.9, ms=3.8)
        ax.set_xlim(-0.50, 1.50)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=2, integer=True))
        ax.margins(y=0.19)
        ax.set_ylabel(label, fontsize=6.4, labelpad=1.2)
        labels = []
        for run, lab in zip(runs, RUN_TICKS):
            state = seed.get((run, "per_frame_seed"), {}).get("status", "pending")
            labels.append(lab if state == "complete" else f"{lab}\nframe {state}")
        ax.set_xticks([0, 1], labels)
        ax.tick_params(axis="x", bottom=index == 1, labelbottom=index == 1)


def shorter_panel(sheet, row, col, results, run):
    records = [r for r in results["shorter"] if r["run"] == run and r["comparison"] == "prefix"]
    h = sheet.cell_h
    if not records:
        empty(sheet.axes(row, col))
        return
    for idx, key in enumerate(("dice", "tmap_r")):
        ax = sheet.chart(row, col, left=0.32, right=0.07,
                         top=0.28 if idx == 0 else h * 0.54,
                         bottom=h * 0.51 if idx == 0 else 0.27)
        for m in METHODS:
            items = sorted((r for r in records if r["method"] == m), key=lambda r: r["events"])
            if items:
                ax.plot([r["events"] for r in items], [r[key] for r in items],
                        color=COLORS[m], ls=LINESTYLES[m], lw=LINEWIDTHS[m])
        # Offset the marker positions along the same measured curves to expose close traces.
        for j, m in enumerate(METHODS):
            items = sorted((r for r in records if r["method"] == m), key=lambda r: r["events"])
            if items:
                selected = items[j::4]
                ax.plot([r["events"] for r in selected], [r[key] for r in selected],
                        marker="o", ms=2.0, ls="none", color=COLORS[m], mew=0, zorder=5)
        vals = np.array([r[key] for r in records], dtype=float)
        valid = vals[np.isfinite(vals)]
        low = min(0.5, np.floor(4 * valid.min()) / 4) if valid.size else 0
        ax.set_ylim(low - 0.035, 1.035)
        ax.set_yticks([low, 1.0], [f"{low:g}", "1"])
        ax.set_ylabel("Dice" if idx == 0 else "t-map r", fontsize=6.1, labelpad=0.9)
        last = max(r["events"] for r in records)
        ax.set_xticks([2, last])
        ax.set_xlim(1.9, last + 0.1)
        if idx == 0:
            ax.tick_params(axis="x", labelbottom=False)
            n = len({r["method"] for r in records})
            if n < 4:
                status(ax, f"{4-n} pending", y=0.55)
        else:
            ax.set_xlabel("Events retained", fontsize=6.6, labelpad=1)


def multi_recovery(sheet, row, col, results, run):
    records = [r for r in results["controls"]["injections"] if r["run"] == run]
    if not records:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.36, top=0.29)
    ax.axhline(100, ls=":", color=INK2, lw=0.8)
    for j, m in enumerate(METHODS[1:]):
        for sign, marker, dx in ((1, "^", -0.12), (-1, "v", 0.12)):
            vals = [100*r["recovery_fraction"] for r in records if r["method"] == m and np.sign(r["fraction"]) == sign]
            if vals:
                mu = np.mean(vals)
                ax.vlines(j + dx, min(vals), max(vals), color=COLORS[m], lw=0.85)
                ax.plot(j + dx, mu, marker=marker, color=COLORS[m], ms=3.6,
                        markerfacecolor=COLORS[m] if sign > 0 else "white", mew=0.8)
    ax.set_ylabel("Recovery (%)", fontsize=6.5, labelpad=1.5)
    ax.set_xlim(-0.52, 2.52)
    ax.set_xticks(range(3), [SHORT[m] for m in METHODS[1:]], fontsize=6)
    if len(records) < 5 * 3 * 2 * 3:
        status(ax, "partial · pending")


def disjoint(sheet, row, col, results, key):
    ax = sheet.chart(row, col, left=0.30, top=0.30, bottom=0.32)
    any_pending = False
    observed = []
    for run, marker, offset in (("Neutral39", "o", -0.12), ("TMT_E9", "s", 0.12)):
        rows = {r["method"]: r for r in results["shorter"] if r["comparison"] == "disjoint" and r["run"] == run}
        any_pending |= len(rows) < 4
        for i, m in enumerate(METHODS):
            if m in rows and rows[m][key] is not None:
                value = rows[m][key]
                observed.append(value)
                ax.plot(i + offset, value, ls="none", marker=marker, mec=COLORS[m], mew=1.0,
                        mfc=COLORS[m] if run == "Neutral39" else "white", ms=4.3)
    ax.set_ylim(min(0, min(observed, default=0)) - 0.03, 1.06)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(range(4), [SHORT[m] for m in METHODS], fontsize=6)
    ax.set_xlabel("First vs. second half", fontsize=6.6, labelpad=2)
    if key == "dice":
        handles = [Line2D([], [], ls="none", marker=mk, mfc=face, mec=INK2, ms=3.6, label=lab)
                   for mk, face, lab in (("o", INK2, "Neutral39"), ("s", "white", "TMT E9"))]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.02, 0.50), ncol=2, frameon=False,
                  fontsize=6.0, handlelength=0.8, handletextpad=0.2, columnspacing=0.5)
    if any_pending:
        status(ax, "E9 partial · pending", y=0.20)


def draft_a(results):
    s = Sheet(5, 3, 4.48, gap=0.10)
    s.title(0, 0, "a", "TMT E9 temporal mean")
    for j, m in enumerate(METHODS):
        s.method(0, j, m)
        show_map(s, 0, j, results, "TMT_E9", m, "mean", bar=(j == 0))
    s.title(0, 4, "b", "RARE overlay")
    s.method(0, 4, "diffusion")
    show_map(s, 0, 4, results, "TMT_E9", "diffusion", "overlay", key=True)
    s.title(1, 0, "c", "Voxelwise temporal SNR")
    for j, m in enumerate(METHODS):
        show_map(s, 1, j, results, "TMT_E9", m, "tsnr", top=0.34, key=(j == 0))
    s.title(1, 4, "d", "Tissue tSNR")
    distribution(s, 1, 4, results, "TMT_E9", seed=True)
    s.title(2, 0, "e", "E9 response")
    curve_panel(s, 2, 0, results, "TMT_E9")
    s.title(2, 1, "f", "Detection power")
    detection_power(s, 2, 1, results)
    s.title(2, 2, "g", "Seed control")
    seed_control(s, 2, 2, results)
    for j, run in enumerate(("Neutral39", "TMT_E9")):
        s.title(2, 3 + j, "hi"[j], "Neutral39 ±2%" if j == 0 else "E9 ±2%")
        multi_recovery(s, 2, 3 + j, results, run)
    s.legend(injection=True, seed=True)
    return s.fig


def draft_b(results):
    s = Sheet(4, 2, 3.47, gap=0.13)
    s.title(0, 0, "a", "TMT E9 temporal mean")
    s.title(0, 2, "b", "Odor t on E12 RARE")
    for col, (m, var) in enumerate((("conventional", "mean"), ("diffusion", "mean"),
                                     ("conventional", "overlay"), ("diffusion", "overlay"))):
        s.method(0, col, m)
        show_map(s, 0, col, results, "TMT_E9", m, var, key=(col == 2), bar=(col == 0))
    s.title(1, 0, "c", "E9 tissue tSNR")
    distribution(s, 1, 0, results, "TMT_E9")
    s.title(1, 1, "d", "E9 event response")
    curve_panel(s, 1, 1, results, "TMT_E9")
    s.title(1, 2, "e", "Detection power")
    s.title(1, 3, "f", "Seed control")
    detection_power(s, 1, 2, results)
    seed_control(s, 1, 3, results)
    s.legend(seed=True)
    return s.fig


def site_recovery(sheet, row, col, results, run):
    records = [r for r in results["controls"]["injections"] if r["run"] == run]
    if not records:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.35)
    sites = ("row_low", "row_high", "col_low", "col_high", "centre")
    ax.axhline(100, lw=0.65, ls=":", color=INK2)
    for i, site in enumerate(sites):
        for j, m in enumerate(METHODS[1:]):
            for sign, mk in ((1, "^"), (-1, "v")):
                vals = [100*r["recovery_fraction"] for r in records if r["site"] == site and
                        r["method"] == m and np.sign(r["fraction"]) == sign]
                if vals:
                    x = i + (j - 1) * 0.19 - sign * 0.04
                    ax.vlines(x, min(vals), max(vals), color=COLORS[m], lw=0.65)
                    ax.plot(x, np.mean(vals), marker=mk, ms=2.8, mew=0.65,
                            color=COLORS[m], mfc=COLORS[m] if sign > 0 else "white")
    ax.set_ylabel("Recovery (%)", fontsize=6.5, labelpad=1.5)
    ax.set_xticks(range(5), ["PE−", "PE+", "RO−", "RO+", "Ctr."], fontsize=6)
    if len(records) < 90:
        status(ax, "partial · pending")


def boundary_recovery(sheet, row, col, results):
    rows = [r for r in results["controls"]["boundary"] if r["method"] == "diffusion"]
    if not rows:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.35)
    ax.axhline(100, ls=":", color=INK2, lw=0.65)
    treatments = ("reflect", "replicate", "zero")
    for j, boundary in enumerate(treatments):
        for i, site in enumerate(("interior", "pe_edge")):
            for s, marker in ((1, "^"), (-1, "v")):
                vals = [100*r["recovery_fraction"] for r in rows if r["boundary"] == boundary and
                        r["site"] == site and np.sign(r["fraction"]) == s]
                if vals:
                    x = j + (i - 0.5) * 0.28 - s * 0.05
                    color = COLORS["diffusion"] if i else INK2
                    ax.vlines(x, min(vals), max(vals), color=color, lw=0.8)
                    ax.plot(x, np.mean(vals), marker=marker, ms=3.3, color=color,
                            mfc=color if s > 0 else "white", mew=0.8)
    ax.set_xticks(range(3), ["Reflect", "Repl.", "Zero"], fontsize=6)
    ax.set_ylabel("Recovery (%)", fontsize=6.5, labelpad=1.5)
    ax.text(0.03, 1.02, "Interior", transform=ax.transAxes, color=INK2, fontsize=6, va="bottom")
    ax.text(0.52, 1.02, "PE edge", transform=ax.transAxes, color=COLORS["diffusion"], fontsize=6, va="bottom")
    if len(rows) < 24:
        status(ax, "partial · pending")


def boundary_sensitivity(sheet, row, col, results):
    rows = results["controls"]["boundary_differences"]
    if not rows:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.35)
    for i, b in enumerate(("replicate", "zero")):
        vals = [100 * r["all_relative_l2"] for r in rows if r["boundary"] == b and r["all_relative_l2"] is not None]
        if vals:
            x = i + np.linspace(-0.13, 0.13, len(vals))
            ax.scatter(x, vals, s=5.0, color=COLORS["diffusion"], alpha=0.6, edgecolors="none")
            ax.plot([i-0.23, i+0.23], [np.median(vals)]*2, color=INK2, lw=1)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], ["Replicate", "Zero"], fontsize=6.1)
    ax.set_ylabel("Relative L2 (%)", fontsize=6.5, labelpad=1.5)
    ax.set_xlabel("Compared with reflection", fontsize=6.3, labelpad=1.5)
    if len({(r["frame"], r["boundary"]) for r in rows if r["boundary"] != "reflect"}) < 40:
        status(ax, "partial · pending")


def seed_summary(sheet, row, col, results):
    ax = sheet.axes(row, col, top=0.21, bottom=0.03)
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    rows = {(r["run"], r["arm"]): r for r in results["controls"]["seed"]}
    metrics = [("tSNR", "tsnr_median", ".1f"), ("Median t", "t_median", ".2f"),
               ("Lag-1 r", "residual_lag1", ".2f"), ("Δ (%)", "response_pct", ".2f"),
               ("t-map r", "tmap_r_vs_fixed", ".2f")]
    for j, (label, _, _) in enumerate(metrics):
        ax.text(0.01, 0.60 - 0.13*j, label, va="center", fontsize=6.4)
    for i, run in enumerate(("Neutral39", "TMT_E9")):
        x = 0.43 + i * 0.39
        ax.text(x, 0.93, RUN_LABEL[run], ha="center", va="center", fontsize=6.7, weight="bold")
        for arm, dx, label in (("fixed", -0.09, "Fixed"), ("per_frame_seed", 0.09, "Frame")):
            ax.text(x + dx, 0.78, label, ha="center", va="center", fontsize=6.4)
            item = rows.get((run, arm), {})
            if item.get("status") != "complete":
                ax.text(x + dx, 0.34, item.get("status", "pending"), ha="center", va="center", fontsize=6.2,
                        rotation=90, color=MUTED)
                continue
            for j, (_, key, fmt) in enumerate(metrics):
                value = format(item[key], fmt)
                ax.text(x + dx, 0.60 - 0.13*j, value, ha="center", va="center", fontsize=6.4)
    ax.axhline(0.69, color=GRID, lw=0.7)


def shifted_panel(sheet, row, col, results, run):
    rows = [r for r in results["shifted"] if r["run"] == run and r["shift_s"] != 40]
    if not rows:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.35)
    # The hiatus around the true design stays empty. Each tested offset has a marker.
    for m in METHODS:
        for sign in (-1, 1):
            rr = sorted((r for r in rows if r["method"] == m and np.sign(r["shift_s"]) == sign),
                        key=lambda r: r["shift_s"])
            if rr:
                ax.plot([r["shift_s"] for r in rr], [r["active_voxels"] for r in rr],
                        lw=LINEWIDTHS[m], ls=LINESTYLES[m], marker=".", ms=2.4, color=COLORS[m])
    ax.set_ylabel("Active voxels", fontsize=6.5, labelpad=1.4)
    ax.set_xlabel("Onset shift (s)", fontsize=6.5, labelpad=1.4)
    ax.set_xticks([-50, 0, 50])
    ax.set_ylim(bottom=-0.5)
    n = len({r["method"] for r in rows})
    if n < 4:
        status(ax, f"{4-n} pending")


def tail_panel(sheet, row, col, results):
    rows = [r for r in results["shifted"] if r["shift_s"] == 40]
    if not rows:
        empty(sheet.axes(row, col))
        return
    ax = sheet.chart(row, col, left=0.35)
    for i, run in enumerate(("Neutral39", "TMT_E9", "TMT_E8")):
        if not any(r["run"] == run for r in rows):
            continue
        for j, m in enumerate(METHODS):
            rr = [r for r in rows if r["run"] == run and r["method"] == m]
            if rr:
                ax.plot(i + (j - 1.5) * 0.10, rr[0]["active_voxels"], marker="o",
                        ms=3.3, mec=COLORS[m], color=COLORS[m], mew=0.4)
    runs = [r for r in ("Neutral39", "TMT_E9", "TMT_E8") if any(x["run"] == r for x in rows)]
    ax.set_xticks(range(len(runs)), [RUN_LABEL[r].replace("TMT ", "") for r in runs], fontsize=6)
    ax.set_xlim(-0.45, len(runs) - 0.55)
    ax.set_ylim(bottom=-max(1.0, 0.05 * max(r["active_voxels"] for r in rows)))
    ax.set_ylabel("Active voxels", fontsize=6.5, labelpad=1.4)
    ax.set_xlabel("Response-tail overlap", fontsize=6.5, labelpad=1.4)
    if any(sum(r["run"] == run for r in rows) < 4 for run in runs):
        status(ax, "TMT partial · pending")


def supplement(results):
    s = Sheet(4, 3, 4.48, gap=0.15)
    for j, title in enumerate(("Neutral39 sites", "E9 sites", "Boundary recovery", "Padding sensitivity")):
        s.title(0, j, "abcd"[j], title)
    site_recovery(s, 0, 0, results, "Neutral39")
    site_recovery(s, 0, 1, results, "TMT_E9")
    boundary_recovery(s, 0, 2, results)
    boundary_sensitivity(s, 0, 3, results)
    for j, title in enumerate(("Seed control", "Neutral39 shifts", "E9 shifts", "+40 s shift")):
        s.title(1, j, "efgh"[j], title)
    seed_summary(s, 1, 0, results)
    shifted_panel(s, 1, 1, results, "Neutral39")
    shifted_panel(s, 1, 2, results, "TMT_E9")
    tail_panel(s, 1, 3, results)
    s.title(2, 0, "i", "E8 on E12 RARE")
    for j, m in enumerate(("conventional", "diffusion")):
        s.method(2, j, m)
        show_map(s, 2, j, results, "TMT_E8", m, "overlay", key=(j == 0), bar=(j == 0))
    s.title(2, 2, "j", "E8 event response")
    curve_panel(s, 2, 2, results, "TMT_E8")
    s.title(2, 3, "k", "E8 tissue tSNR")
    distribution(s, 2, 3, results, "TMT_E8")
    s.legend(injection=True)
    return s.fig


def residual_tsnr(sheet, row, col, results):
    ax = sheet.chart(row, col, left=0.45, top=0.30, bottom=0.35)
    for i, run in enumerate(RUN_LABEL):
        rows = [r for r in results["power"] if r["run"] == run]
        for item in rows:
            if item["status"] != "complete":
                continue
            m = item["method"]
            seed = item["arm"] == "per_frame_seed"
            x = i + ((4 if seed else METHODS.index(m)) - 2) * 0.14
            ax.plot(x, item["residual_tsnr_median"], ls="none", marker="o",
                    mec=COLORS[m], mfc="white" if seed else COLORS[m], mew=1, ms=4.2)
    ax.set_xlim(-0.5, 2.5)
    ax.margins(y=0.12)
    ax.set_ylim(bottom=0)
    labels = [RUN_LABEL[r] for r in RUN_LABEL]
    for i, run in enumerate(RUN_LABEL):
        for r in results["power"]:
            if r["run"] == run and r["arm"] == "per_frame_seed" and r["status"] != "complete":
                labels[i] += "\nframe " + r["status"]
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("Median residual tSNR", fontsize=6.6, labelpad=1.5)


def supplement2(results):
    s = Sheet(3, 2, 3.88, gap=0.17)
    for j, run in enumerate(("Neutral39", "TMT_E9")):
        s.title(0, j, "ab"[j], RUN_LABEL[run] + " prefix")
        shorter_panel(s, 0, j, results, run)
    s.title(0, 2, "c", "Residual tSNR")
    residual_tsnr(s, 0, 2, results)
    panels = (("Disjoint Dice", "dice"), ("Count-based expected Dice", "expected_dice"),
              ("Disjoint t-map r", "tmap_r"))
    for j, (label, key) in enumerate(panels):
        s.title(1, j, "def"[j], label)
        disjoint(s, 1, j, results, key)
    s.legend(seed=True)
    return s.fig


def female_sheet(results):
    s = Sheet(4, 2, 3.28, footer=0.33, gap=0.12)
    s.title(0, 0, "a", "Female temporal mean")
    s.title(1, 0, "c", "Female temporal SNR")
    dataset = results["female"]
    geometry = dataset["runs"]
    labels = ("E26 SPEN", "E28 SPEN", "E36 SE-EPI")
    upper = dataset["scale"]["tsnr_max"]
    for col, run in enumerate(("female_E26", "female_E28", "female_E36")):
        item = geometry[run]
        d = arrays(item["maps"])
        fov = item["fov_mm"]
        ny, nx = d["mask"].shape
        x, y = s.position(0, col)
        s.text(x + s.w / 2, y+0.19, labels[col], fontsize=7.4, ha="center")
        for row in (0, 1):
            ax = s.axes(row, col, top=0.35 if row == 0 else 0.22, bottom=0.02)
            hi = item["tissue_median_intensity"] * dataset["scale"]["mean_relative_to_own_tissue_median_max"]
            img(ax, d["mean"], fov, "gray", 0, hi * (1.9 if row else 1))
            if row == 0:
                xs = (np.arange(nx) + .5) * fov[0] / nx
                ys = (np.arange(ny) + .5) * fov[1] / ny
                ax.contour(xs, ys, d["translated"], levels=[0.5], colors=TEAL, linewidths=0.65)
            else:
                img(ax, np.ma.masked_where(~d["mask"], d["tsnr"]), fov, "viridis", 0, upper)
            # Same physical crop for all three scans, retain the full PE field including the EPI offset.
            y0, y1, x0, x1 = dataset["display_crop_pe_ro_start_stop"]
            ax.set_xlim(x0 * fov[0] / nx, x1 * fov[0] / nx)
            ax.set_ylim(y0 * fov[1] / ny, y1 * fov[1] / ny)
            ax.set_axis_off()
            if col == 0:
                if row == 0:
                    scale_bar(ax, dataset["scale_bar_mm"])
                else:
                    color_key(ax, "viridis", upper, "tSNR")
    s.title(0, 3, "b", "Centroid shift")
    s.title(1, 3, "d", "Median tSNR")
    for row in (0, 1):
        ax = s.chart(row, 3, left=0.28, top=0.34, bottom=0.29)
        x = np.arange(3)
        if row == 0:
            k1, k2, labs = "shift_pe_mm", "shift_ro_mm", ("PE", "RO")
            ax.axhline(0, color=INK2, lw=0.5)
            ax.set_ylabel("Shift (mm)", fontsize=6.6, labelpad=1.5)
        else:
            k1, k2, labs = "own_median_tsnr", "translated_median_tsnr", ("Own", "E26")
            ax.set_ylim(bottom=0, top=25)
            ax.set_ylabel("Voxel tSNR", fontsize=6.6, labelpad=1.5)
        for i, run in enumerate(("female_E26", "female_E28", "female_E36")):
            a, b = geometry[run][k1], geometry[run][k2]
            if row == 1:
                ax.plot([i-0.10, i+0.10], [a, b], color="#aeada9", lw=0.9)
            ax.plot(i-0.10, a, ls="none", marker="o", ms=4.0, mfc=INK2, mec=INK2, mew=0.75,
                    label=labs[0] if i == 0 else None)
            ax.plot(i+0.10, b, ls="none", marker="s", ms=3.8, mfc="white", mec=INK2, mew=0.8,
                    label=labs[1] if i == 0 else None)
        ax.set_xticks(x, ["E26","E28","E36"], fontsize=6.3)
        ax.set_xlim(-0.4,2.4)
        ax.legend(frameon=False, loc="lower left" if row == 0 else "lower center", fontsize=6.2,
                  ncol=2, handlelength=0.7, columnspacing=0.7, handletextpad=0.3)
    handles = [Line2D([], [], color=TEAL, lw=1.4, label="E26 tissue outline translated to each centroid")]
    s.fig.legend(handles=handles, frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.48, 0.005))
    return s.fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draft", type=str.lower, choices=("a", "b", "supp", "supp2", "female"))
    args = p.parse_args()
    draft = args.draft
    if draft is None:
        match = re.fullmatch(r"fig7_(a|b|supp2?|female)(?:_\d{6})?", args.out.name, flags=re.I)
        if not match:
            p.error("Specify --draft a, b, supp, supp2 or female, or use --out fig7_<draft>_<yymmdd>/")
        draft = match[1].lower()
    results = json.loads(args.results.read_text())
    renderer = {"a": draft_a, "b": draft_b, "supp": supplement, "supp2": supplement2, "female": female_sheet}[draft]
    fig = renderer(results)
    args.out.mkdir(parents=True, exist_ok=True)
    title = {"a": "Olfactory SPEN fMRI", "b": "Olfactory SPEN fMRI, compact layout",
             "supp": "Olfactory fMRI controls and TMT E8", "supp2": "Shorter scans and residual tSNR",
             "female": "Female SPEN and EPI geometry"}[draft]
    meta = {"pdf": {"Title": title, "Creator": "make_fig7.py", "Producer": None, "CreationDate": None},
            "svg": {"Title": title, "Creator": "make_fig7.py", "Date": None},
            "png": {"Title": title, "Software": "make_fig7.py"}}
    for ext in ("pdf", "svg", "png"):
        path = args.out / f"fig7_{draft}.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300, metadata=meta[ext], facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
