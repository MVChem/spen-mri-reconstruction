#!/usr/bin/env python3
"""Fig. 7 v3: real OB fMRI, conventional vs classical PhaseMap + InvA vs proposed.

Story: (1) single frames, the proposed reconstruction is cleaner at unchanged edge sharpness, and
classical reaches the same noise level by spatial smoothing, which blurs; (2) the odor response is
preserved; (3) both phase-corrected reconstructions beat the scanner's conventional reconstruction.

All numbers come from the frozen protocol (build/functional.measure) or from the image-domain
metrics defined here. Every plotted number is written to numbers.json.
"""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
sys.path[:0] = [str(FIG / "build")]
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/cache/matplotlib"))
import numpy as np
from scipy import ndimage
import make_fig7 as v2  # rcParams, Sheet, helpers, paper palette
from make_fig7 import Sheet, img, scale_bar, color_key, INK, INK2, GRID, W_IN
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from functional import FRAMES, geometry, measure, REL
from build_plot_inputs import spm_kernel
from analyze_build import product, archive

CLASSICAL = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical"))
CACHE = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/v3cache")); CACHE.mkdir(parents=True, exist_ok=True)
OUT = HERE / "fig7_v3_261211"
RESULTS = json.loads((FIG / "build/results.json").read_text())
RUNS = ("Neutral39", "TMT_E9", "TMT_E8")
RUN_LABEL = {"Neutral39": "Neutral39", "TMT_E9": "TMT E9", "TMT_E8": "TMT E8"}
KERNELS = [0, 0.5, 1, 1.5, 2, 2.5]
SMOOTH = 2.5  # frozen analysis kernel (FWHM, px)

M = ["conventional", "poly", "proposed"]
LAB = {"conventional": "Conventional", "poly": "PhaseMap + InvA", "poly_s": "PhaseMap + InvA, smoothed",
       "proposed": "Proposed"}
COL = {"conventional": v2.COLORS["conventional"], "poly": v2.COLORS["inva"], "poly_s": v2.COLORS["inva"],
       "proposed": v2.COLORS["diffusion"]}
LS = {"conventional": "-", "poly": (0, (4, 1.6)), "proposed": "-"}
LW = {"conventional": 1.1, "poly": 1.0, "proposed": 1.5}
SHORT = {"conventional": "Conv.", "poly": "PhaseMap\n+ InvA", "proposed": "Prop."}


def poly_series(run):
    with np.load(CLASSICAL / run / "series.npz") as z:
        frames = list(z["frames"]); data = z["poly_inva"]
    first, last = FRAMES[run]
    i = frames.index(first)
    assert frames[i:i + last - first + 1] == list(range(first, last + 1))
    s = data[i:i + last - first + 1]
    if run == "Neutral39":  # same fixed one-column shift onto the conventional grid as every method
        s = np.pad(s[:, :, 1:], ((0, 0), (0, 0), (0, 1)))
    return s


def smooth(s, fwhm):
    if not fwhm:
        return np.asarray(s, np.float64)
    k = spm_kernel(fwhm)
    out = ndimage.convolve1d(np.asarray(s, np.float64), k, axis=-2, mode="constant")
    ndimage.convolve1d(out, k, axis=-1, mode="constant", output=out)
    return out


def image_metrics(s, tissue, band):
    mean = s.mean(0); sd = s.std(0, ddof=1)
    tsnr = mean / np.where(sd > 0, sd, np.nan)
    gy, gx = np.gradient(mean)
    return dict(tsnr=float(np.median(tsnr[tissue])),
                sharpness=float(np.mean(np.hypot(gy, gx)[band]) / np.median(mean[tissue]))), mean, tsnr


def compute(run):
    cache = CACHE / f"{run}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return json.loads((CACHE / f"{run}.json").read_text()), arrays
    con, tissue, event = geometry(run)
    prop = (archive(run, "diffusion") if run == "Neutral39" else product(run, "fixed", "diffusion"))[1]
    series = {"conventional": np.asarray(con, np.float32), "poly": poly_series(run).astype(np.float32),
              "proposed": np.asarray(prop, np.float32)}
    band = ndimage.binary_dilation(tissue & ~ndimage.binary_erosion(tissue))
    rec, arrays = {}, {"tissue": tissue, "event": event}
    mid = len(series["poly"]) // 2  # display frame: middle of the analysed interval (fixed rule)
    for m, s in series.items():
        met, maps, curves, _ = measure(run, m, s, tissue, event, m, details=False)
        amp = curves[:, (REL >= 0) & (REL <= 24)].mean(1)
        r = dict(t_median=met["t_median"], t_q25=met["t_q25"], t_q75=met["t_q75"],
                 active=met["active_voxels"], mask=met["mask_voxels"], response_pct=met["response_pct"],
                 tsnr_median=met["tsnr_median"], tsnr_q25=met["tsnr_q25"], tsnr_q75=met["tsnr_q75"],
                 curve_mean=curves.mean(0).tolist(), curve_sd=curves.std(0, ddof=1).tolist(),
                 n_events=int(len(curves)), event_amplitudes_pct=amp.tolist(), frontier={})
        for f in KERNELS:
            sm = smooth(s, f)
            fm, mean, tsnr = image_metrics(sm, tissue, band)
            r["frontier"][str(f)] = fm
            if f == 0 or (m == "poly" and f == SMOOTH):
                key = m if f == 0 else "poly_s"
                arrays[f"{key}_frame"] = sm[mid]; arrays[f"{key}_mean"] = mean; arrays[f"{key}_tsnr"] = tsnr
        rec[m] = r
    rec["display_frame_index0"] = int(mid)
    rec["display_frame_acquired"] = int(FRAMES[run][0] + mid)
    (CACHE / f"{run}.json").write_text(json.dumps(rec))
    np.savez_compressed(cache, **arrays)
    return rec, arrays


# ---------------------------------------------------------------- panels
def crop_limits(run, shape):
    info = RESULTS["runs"][run]
    size = info["fov_mm"]; ny, nx = shape
    r0, r1, c0, c1 = info["display_crop_pe_ro_start_stop"]
    return size, (c0 / nx * size[0], c1 / nx * size[0]), (r0 / ny * size[1], r1 / ny * size[1])


def image_cell(s, row, col, run, arrays, key, kind, *, bar=False, ckey=False, tmax=60):
    ax = s.axes(row, col, top=0.34, bottom=0.025)
    tissue = arrays["tissue"].astype(bool)
    size, lx, ly = crop_limits(run, tissue.shape)
    mean = arrays[f"{key}_mean"]
    hi = np.percentile(mean[tissue], 99)
    if kind == "frame":
        img(ax, arrays[f"{key}_frame"], size, "gray", 0, hi)
    else:
        img(ax, mean, size, "gray", 0, hi * RESULTS["parameters"]["tsnr_underlay_multiplier"])
        img(ax, np.ma.masked_where(~tissue, arrays[f"{key}_tsnr"]), size, "viridis", 0, tmax)
    ax.set_xlim(*lx); ax.set_ylim(*ly); ax.set_axis_off()
    if bar:
        scale_bar(ax, RESULTS["parameters"]["scale_bar_mm"])
    if ckey:
        color_key(ax, "viridis", tmax, "tSNR")
    return ax


def head(s, row, col, key):
    x, y = s.position(row, col)
    s.text(x + s.w / 2, y + 0.19, LAB[key], ha="center", fontsize=7.0 if key == "poly_s" else 7.5,
           color=INK, weight="bold" if key == "proposed" else "normal")


def frontier(s, row, col, rec, run, zero_label=True):
    ax = s.chart(row, col, left=0.36, right=0.05, top=0.29, bottom=0.31)
    for m in ("conventional", "poly", "proposed"):
        f = rec[m]["frontier"]
        xs = [f[str(k)]["sharpness"] for k in KERNELS]; ys = [f[str(k)]["tsnr"] for k in KERNELS]
        ax.plot(xs, ys, color=COL[m], ls=LS[m], lw=0.9, alpha=1 if m == "poly" else 0.45, zorder=2)
        ax.plot(xs[1:], ys[1:], ls="none", marker="o", ms=2.4, color=COL[m],
                alpha=1 if m == "poly" else 0.45, zorder=3)
        ax.plot(xs[0], ys[0], ls="none", marker="o", ms=5, mfc="white" if m == "poly" else COL[m],
                mec=COL[m], mew=1.1, zorder=4)
    c = rec["conventional"]["frontier"]["0"]
    p = rec["poly"]["frontier"]
    if zero_label:
        ax.annotate("0 px", (p["0"]["sharpness"], p["0"]["tsnr"]), xytext=(-5, 0), textcoords="offset points",
                    fontsize=5.8, color=COL["poly"], ha="right", va="center")
    ax.annotate(f"{SMOOTH:g} px", (p[str(SMOOTH)]["sharpness"], p[str(SMOOTH)]["tsnr"]), xytext=(-4, 0),
                textcoords="offset points", fontsize=5.8, color=COL["poly"], ha="right", va="center")
    xs = [rec[m]["frontier"][str(k)]["sharpness"] for m in M for k in KERNELS]
    ys = [rec[m]["frontier"][str(k)]["tsnr"] for m in M for k in KERNELS]
    dx, dy = max(xs) - min(xs), max(ys) - min(ys)
    ax.set_xlim(min(xs) - 0.42 * dx, max(xs) + 0.06 * dx); ax.set_ylim(min(ys) - 0.10 * dy, max(ys) + 0.08 * dy)
    ax.set_xlabel("Edge sharpness", fontsize=6.6, labelpad=1.5)
    ax.set_ylabel("Tissue tSNR", fontsize=6.6, labelpad=1.5)
    ax.grid(axis="x", color=GRID, lw=0.45)
    return ax


def dots(s, row, col, rec_all, field, ylabel, *, pct=False):
    ax = s.chart(row, col, left=0.30, right=0.04, top=0.29, bottom=0.31)
    off = {"conventional": -0.22, "poly": 0.0, "proposed": 0.22}
    for i, run in enumerate(RUNS):
        for m in M:
            r = rec_all[run][m]
            if pct:
                v = 100 * r["active"] / r["mask"]
                ax.plot(i + off[m], v, ls="none", marker="o", ms=4.2, color=COL[m],
                        mfc="white" if m == "poly" else COL[m], mew=1.0)
            else:
                lo, mid, hi = (r[f"{field}_q25"], r[f"{field}_median"], r[f"{field}_q75"])
                ax.plot([i + off[m]] * 2, [lo, hi], color=COL[m], lw=1.1, solid_capstyle="butt")
                ax.plot(i + off[m], mid, ls="none", marker="o", ms=4.2, color=COL[m],
                        mfc="white" if m == "poly" else COL[m], mew=1.0)
    ax.set_xticks(range(3)); ax.set_xticklabels(["N39", "E9", "E8"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(ylabel, fontsize=6.6, labelpad=1.5)
    return ax


def response(s, row, col, rec, run):
    ax = s.chart(row, col, left=0.30, right=0.04, top=0.29, bottom=0.31)
    t = REL
    ax.axvspan(0, RESULTS["runs"][run]["duration_s"], color="#efeee9", lw=0)
    ax.axhline(0, color=INK2, lw=0.48)
    mu = np.asarray(rec["proposed"]["curve_mean"]); sd = np.asarray(rec["proposed"]["curve_sd"])
    ax.fill_between(t, mu - sd, mu + sd, color=COL["proposed"], lw=0, alpha=0.15)
    for m, z in (("proposed", 2), ("conventional", 3), ("poly", 4)):
        ax.plot(t, rec[m]["curve_mean"], color=COL[m], ls=LS[m], lw=LW[m], zorder=z)
    ax.set_xlim(t.min(), t.max()); ax.set_xticks([-20, 0, 30, 60])
    ax.set_xlabel("Time from onset (s)", fontsize=6.6, labelpad=1.5)
    ax.set_ylabel("Change (%)", fontsize=6.6, labelpad=1.5)
    return ax


def main_sheet(rec_all, arr_all, feature="TMT_E9"):
    s = Sheet(5, 3, 4.48, gap=0.10)
    rec, arr = rec_all[feature], arr_all[feature]
    lab = RUN_LABEL[feature]
    cols = ("conventional", "poly", "poly_s", "proposed")
    s.title(0, 0, "a", f"{lab} single frame")
    for j, key in enumerate(cols):
        head(s, 0, j, key)
        image_cell(s, 0, j, feature, arr, key, "frame", bar=(j == 0))
    s.title(0, 4, "b", "Noise vs edge")
    frontier(s, 0, 4, rec, feature, zero_label=False)
    s.title(1, 0, "c", "Voxelwise temporal SNR")
    for j, key in enumerate(cols):
        image_cell(s, 1, j, feature, arr, key, "tsnr", ckey=(j == 0))
    s.title(1, 4, "d", "Tissue tSNR")
    dots(s, 1, 4, rec_all, "tsnr", "Tissue tSNR")
    for j, run in enumerate(RUNS):
        s.title(2, j, "efg"[j], f"{('N39', 'E9', 'E8')[j]} response")
        response(s, 2, j, rec_all[run], run)
    s.title(2, 3, "h", "Detection power")
    dots(s, 2, 3, rec_all, "t", "Tissue GLM t")
    s.title(2, 4, "i", "Bulb detected")
    dots(s, 2, 4, rec_all, None, "Active tissue (%)", pct=True)
    handles = [Line2D([], [], color=COL[m], ls=LS[m], lw=LW[m], label=LAB[m]) for m in M]
    handles.append(Line2D([], [], color=COL["poly"], ls="none", marker="o", ms=2.4,
                          label=f"Gaussian smoothing 0.5–{SMOOTH:g} px"))
    s.fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=len(handles),
                 frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.6, fontsize=7)
    return s.fig


def frontier_sheet(rec_all):
    s = Sheet(3, 1, 1.75, gap=0.30)
    for j, run in enumerate(RUNS):
        s.title(0, j, "abc"[j], RUN_LABEL[run])
        frontier(s, 0, j, rec_all[run], run)
    handles = [Line2D([], [], color=COL[m], ls=LS[m], lw=LW[m], marker="o", ms=4,
                      mfc="white" if m == "poly" else COL[m], label=LAB[m]) for m in M]
    s.fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=3, frameon=False,
                 fontsize=7)
    return s.fig


def numbers(rec_all):
    out = {}
    for run in RUNS:
        r = rec_all[run]
        out[run] = {m: {k: r[m][k] for k in ("t_median", "t_q25", "t_q75", "active", "mask", "response_pct",
                                              "tsnr_median", "n_events", "frontier")} for m in M}
        out[run]["display_frame_acquired"] = r["display_frame_acquired"]
        p, q, c = r["proposed"], r["poly"], r["conventional"]
        out[run]["summary"] = dict(
            t_gain_vs_conventional_pct=100 * (p["t_median"] / c["t_median"] - 1),
            t_ratio_vs_phasemap=p["t_median"] / q["t_median"],
            tsnr_gain_vs_phasemap_pct=100 * (p["frontier"]["0"]["tsnr"] / q["frontier"]["0"]["tsnr"] - 1),
            sharpness_ratio_vs_phasemap=p["frontier"]["0"]["sharpness"] / q["frontier"]["0"]["sharpness"],
            phasemap_sharpness_loss_at_2p5_pct=100 * (1 - q["frontier"]["2.5"]["sharpness"] / q["frontier"]["0"]["sharpness"]),
            response_diff_vs_phasemap_pp=p["response_pct"] - q["response_pct"],
            active_pct={m: 100 * r[m]["active"] / r[m]["mask"] for m in M})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feature", default="TMT_E9"); a = ap.parse_args()
    rec_all, arr_all = {}, {}
    for run in RUNS:
        rec_all[run], arr_all[run] = compute(run)
        print("computed", run, flush=True)
    OUT.mkdir(exist_ok=True)
    fig = main_sheet(rec_all, arr_all, a.feature)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"fig7_v3.{ext}", dpi=300 if ext == "png" else None)
    fig = frontier_sheet(rec_all)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig7_v3_supp_frontier.{ext}", dpi=300 if ext == "png" else None)
    (OUT / "numbers.json").write_text(json.dumps(numbers(rec_all), indent=1) + "\n")
    print(json.dumps({r: v["summary"] for r, v in numbers(rec_all).items()}, indent=1))
