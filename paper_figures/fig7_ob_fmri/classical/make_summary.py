"""Draft panel: classical baselines vs ours-without-prior vs proposed, all three runs, frozen protocol.
Colour = inversion (InvA blue, Tikhonov green, diffusion prior orange, supplied grey);
hollow = traditional polynomial PhaseMap, filled = our neural phase calibration."""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "fig6_olfactory_fmri/code"))
from make_fig6_v2 import COLORS, INK, INK2, MUTED, GRID, W_IN
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
d = json.loads((HERE / "out/classical_results.json").read_text())["runs"]
ROWS = [  # key, label, colour, filled, group
    ("conventional", "Supplied conventional", COLORS["conventional"], True, "Classical"),
    ("poly_inva", "PhaseMap + InvA", COLORS["inva"], False, "Classical"),
    ("poly_tikhonov_nc", "PhaseMap + Tikhonov", COLORS["tikhonov"], False, "Classical"),
    ("inva", "Neural phase + InvA", COLORS["inva"], True, "Ours w/o prior"),
    ("tikhonov", "Neural phase + Tikhonov", COLORS["tikhonov"], True, "Ours w/o prior"),
    ("diffusion", "Proposed, seed 73", COLORS["diffusion"], True, "Ours"),
    ("diffusion_seed", "Proposed, seed per frame", COLORS["diffusion"], "D", "Ours"),
]
RUNS = [("Neutral39", "Neutral39 (isoamyl acetate)"), ("TMT_E9", "TMT E9 (mouse 2)"), ("TMT_E8", "TMT E8 (mouse 2, repeat)")]
METRICS = [("t", "Median odor t (tissue)"), ("tsnr", "Median tSNR (tissue)")]
GAP = {0: 0, 1: 0, 2: 0, 3: .6, 4: .6, 5: 1.2, 6: 1.2}
ypos = [-(i + GAP[i]) for i in range(len(ROWS))]
fig, axes = plt.subplots(2, 3, figsize=(W_IN, 3.9), sharey=True, gridspec_kw=dict(wspace=.08, hspace=.55))
for r, (metric, mlabel) in enumerate(METRICS):
    for c, (run, rlabel) in enumerate(RUNS):
        ax = axes[r, c]
        rec = d[run]
        ref = rec["poly_inva"][f"{metric}_median"]
        ax.axvline(ref, color=COLORS["inva"], lw=.6, ls=(0, (2, 2)), zorder=0)
        for (key, label, col, filled, _), y in zip(ROWS, ypos):
            if key not in rec:
                ax.text(.02, y, "no seed control", va="center", ha="left", fontsize=6, color=MUTED, transform=ax.get_yaxis_transform()); continue
            m = rec[key]
            lo, med, hi = m[f"{metric}_q25"], m[f"{metric}_median"], m[f"{metric}_q75"]
            ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", alpha=.55, zorder=1)
            mk = filled if isinstance(filled, str) else "o"
            ax.plot(med, y, mk, ms=5.2 if mk == "o" else 4.4, mec=col, mfc=col if filled else "white", mew=1.2, zorder=3)
            ax.text(hi, y + .02, f"  {med:.2f}" if metric == "t" else f"  {med:.1f}", va="center", fontsize=6.2, color=INK2)
        ax.grid(axis="x", color=GRID, lw=.45); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=INK2, labelsize=6.5)
        ax.set_title(rlabel if r == 0 else "", fontsize=7.4, color=INK, loc="left")
        ax.set_xlabel(mlabel + ("; bar = IQR" if c == 1 else ""), fontsize=6.8, color=INK2)
        xmax = max(rec[k][f"{metric}_q75"] for k, *_ in ROWS if k in rec)
        ax.set_xlim(left=0, right=xmax * 1.18)
axes[0, 0].set_yticks(ypos, [x[1] for x in ROWS], fontsize=7, color=INK)
axes[1, 0].set_yticks(ypos, [x[1] for x in ROWS], fontsize=7, color=INK)
for r in range(2):
    for g, y in (("Classical", ypos[0]), ("Ours w/o prior", ypos[3]), ("Ours", ypos[5])):
        axes[r, 0].text(-.62, y + .55, g, transform=axes[r, 0].get_yaxis_transform(), fontsize=6.6, color=MUTED,
                        weight="bold", ha="left")
fig.text(.01, .005, "Hollow = polynomial PhaseMap (as Figs. 3-5).  Filled = neural phase.  "
         "Diamond = new sampler seed per frame.  Dashed = PhaseMap + InvA median.", fontsize=6.2, color=MUTED)
fig.subplots_adjust(left=.2, right=.99, top=.93, bottom=.13)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"out/fig7_v3_detection_summary_draft.{ext}", dpi=220)
# Table
with open(HERE / "out/summary_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "group", "method", "median_t", "t_q25", "t_q75", "active_voxels", "median_tsnr", "response_pct",
                "event_cnr", "residual_tsnr", "fwhm_pe_px", "fwhm_ro_px"])
    for run, _ in RUNS:
        for key, label, _, _, group in ROWS + [("poly_inva_run", "PhaseMap (run-wide map) + InvA", 0, 0, "Classical, sensitivity"),
                                               ("poly_inva_gain", "PhaseMap + InvA, per-frame gain", 0, 0, "Classical, sensitivity"),
                                               ("poly_common_inva", "PhaseMap + common stage + InvA", 0, 0, "Classical, sensitivity"),
                                               ("poly_tikhonov", "PhaseMap + common stage + Tikhonov", 0, 0, "Classical, sensitivity")]:
            if key not in d[run]: continue
            m = d[run][key]
            w.writerow([run, group, label, f"{m['t_median']:.2f}", f"{m['t_q25']:.2f}", f"{m['t_q75']:.2f}", m["active_voxels"],
                        f"{m['tsnr_median']:.1f}", f"{m['response_pct']:.2f}", f"{m['event_cnr']:.2f}",
                        f"{m['residual_tsnr_median']:.1f}", f"{m['fwhm_pe_px']:.2f}", f"{m['fwhm_ro_px']:.2f}"])
print("ok")
