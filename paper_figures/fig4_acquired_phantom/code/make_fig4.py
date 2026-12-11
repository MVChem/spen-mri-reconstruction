"""Figure 4: acquired fruit and phantom SPEN reconstruction (v2, 2026-11-19).

Full-width (7.16 in) grid for the IEEE two-column layout. Rows are methods, as in the
rodent figure (Fig. 5); each case (a)-(d) is a pair of equal tiles: the full field of
view and a 32 x 32 SPEN-pixel region enlarged three times. The amber box in the full
view marks the enlarged region; the RARE crop covers the same fraction of the field of
view (the references are not registered to SPEN).

Nothing is resampled or re-windowed: every array is shown on its native pixel grid with
the saved [0, 1] grayscale window. Each tile is pixel-replicated by an integer factor and
embedded as-is (``interpolation="none"``), so one stored value stays one square block in
the PDF.

Input (``--data``): ``figure4_data.npz`` from ``spen_phantom_figure4_minimal.zip``
(16 display arrays, keys ``case{00..03}_{rare,tikhonov,phase_inva,diffusion}``).

Usage:
  python make_fig4.py --data ../inputs/figure4_data.npz --out ../v2_261119
  python make_fig4.py ... --tikhonov      # also draw the archived Tikhonov row (not in the paper)
"""

import argparse
import hashlib
import json
import platform
from math import ceil, gcd
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

# ----------------------------------------------------------------------------- content
STEM = "fig4_acquired_phantom_v2_261119"
SPEN_N = 96                     # SPEN grid; regions are given in these pixel units
ROI_SIZE = 32                   # enlarged region, SPEN pixels (3x at equal tile size)

# (name, zero-based (x0, y0) of the enlarged region's upper-left corner on the SPEN grid)
CASES = (
    ("Cucumber", (36, 28)),      # seed chambers around the central junction
    ("Orange", (52, 8)),         # upper-right segment, its membranes and the peel
    ("Water tubes", (32, 34)),   # junction of the three compartments
    ("LEGO", (22, 16)),          # outer ring and upper-left stud
)
METHODS = (
    ("rare", "RARE\nreference", False),
    ("phase_inva", "PhaseMap\n+ InvA", False),
    ("diffusion", "Proposed", True),
)
TIKHONOV = ("tikhonov", "Tikhonov", False)

# ----------------------------------------------------------------------------- layout (inches)
W_IN = 7.16                     # IEEE two-column \textwidth
TILE = 0.80                     # every tile; 96 px -> 5 device px per pixel at 600 dpi
LABEL_W = 0.27                  # rotated row labels (0.01 in is left free at the right edge)
PAIR_GAP = 0.03                 # full view | enlarged region
CASE_GAP = 0.12                 # between cases
ROW_GAP = 0.03
HEAD_H = 0.185                  # case headers
MIN_TILE_PX = 480               # stored pixels per tile side (600 dpi at 0.80 in)

INK = "#0b0b0b"
ACCENT = "#dda634"              # amber used for the region boxes in Fig. 3(a)
RC = {
    "font.family": "DejaVu Sans", "font.size": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- pixels
def to_uint8(a):
    """Saved display array -> 8-bit gray with the fixed [0, 1] window."""
    return np.rint(np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)


def replicate(a, k):
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def full_tile(a):
    """Whole array, pixel-replicated by the smallest integer factor reaching MIN_TILE_PX."""
    k = ceil(MIN_TILE_PX / a.shape[0])
    return replicate(to_uint8(a), k), k


def zoom_tile(a, x0, y0):
    """Region [x0, x0+ROI) x [y0, y0+ROI) in SPEN pixel units, cut at the exact field-of-view
    fraction on this array's own grid (RARE pixels at the border may be cut part-way)."""
    n = a.shape[0]
    k = SPEN_N // gcd(n, SPEN_N)            # smallest factor that puts SPEN pixel edges on sample edges
    per_px = n * k // SPEN_N                # stored samples per SPEN pixel
    k *= ceil(MIN_TILE_PX / (ROI_SIZE * per_px))
    per_px = n * k // SPEN_N
    up = replicate(to_uint8(a), k)
    return up[y0 * per_px:(y0 + ROI_SIZE) * per_px, x0 * per_px:(x0 + ROI_SIZE) * per_px], k


def show(ax, tile):
    ax.imshow(np.dstack([tile] * 3), interpolation="none", aspect="auto",
              extent=(0, SPEN_N, SPEN_N, 0))
    ax.set_xticks([])
    ax.set_yticks([])


# ----------------------------------------------------------------------------- figure
def build(arrays, methods):
    n_rows = len(methods)
    H = HEAD_H + n_rows * TILE + (n_rows - 1) * ROW_GAP + 0.01
    fig = plt.figure(figsize=(W_IN, H))
    record = {"tiles": []}

    def axes_in(x, y_top):
        return fig.add_axes([x / W_IN, (H - y_top - TILE) / H, TILE / W_IN, TILE / H])

    x_case = [LABEL_W + c * (2 * TILE + PAIR_GAP + CASE_GAP) for c in range(len(CASES))]
    y_row = [HEAD_H + r * (TILE + ROW_GAP) for r in range(n_rows)]

    # case headers: bold tag + name, centred over the pair of tiles
    renderer = fig.canvas.get_renderer()
    for c, (name, _) in enumerate(CASES):
        y = 1 - (HEAD_H - 0.062) / H
        tag = fig.text(0, y, f"({chr(97 + c)})", ha="left", va="baseline", fontsize=8,
                       fontweight="bold", color=INK)
        lab = fig.text(0, y, name, ha="left", va="baseline", fontsize=8, color=INK)
        w_tag = tag.get_window_extent(renderer).width / fig.dpi
        w_lab = lab.get_window_extent(renderer).width / fig.dpi
        sep = 0.045
        x0 = x_case[c] + TILE + PAIR_GAP / 2 - (w_tag + sep + w_lab) / 2
        tag.set_x(x0 / W_IN)
        lab.set_x((x0 + w_tag + sep) / W_IN)

    # row labels
    for r, (_, label, bold) in enumerate(methods):
        fig.text((LABEL_W - 0.045) / W_IN, 1 - (y_row[r] + TILE / 2) / H, label, rotation=90,
                 ha="right", va="center", multialignment="center", linespacing=1.05,
                 fontsize=7.5, fontweight="bold" if bold else "normal", color=INK)

    for r, (key, _, _) in enumerate(methods):
        for c, (name, (x0, y0)) in enumerate(CASES):
            a = arrays[f"case{c:02d}_{key}"]

            tile, k_full = full_tile(a)
            ax = axes_in(x_case[c], y_row[r])
            show(ax, tile)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.add_patch(Rectangle((x0, y0), ROI_SIZE, ROI_SIZE, fill=False, edgecolor=ACCENT,
                                   linewidth=0.7, joinstyle="miter"))

            crop, k_zoom = zoom_tile(a, x0, y0)
            ax = axes_in(x_case[c] + TILE + PAIR_GAP, y_row[r])
            show(ax, crop)
            for s in ax.spines.values():
                s.set_edgecolor(ACCENT)
                s.set_linewidth(0.9)

            record["tiles"].append({
                "case": name, "method": key, "array_shape": list(a.shape),
                "full_view_replication": k_full, "full_view_pixels": list(tile.shape),
                "enlarged_replication": k_zoom, "enlarged_pixels": list(crop.shape),
            })
    record["figure_inches"] = [W_IN, round(H, 4)]
    return fig, record


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=here.parent / "inputs" / "figure4_data.npz")
    p.add_argument("--out", type=Path, default=here.parent / "v2_261119")
    p.add_argument("--stem", default=STEM)
    p.add_argument("--tikhonov", action="store_true",
                   help="add the archived Tikhonov row between RARE and PhaseMap + InvA (not in the paper)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    methods = METHODS[:1] + ((TIKHONOV,) if args.tikhonov else ()) + METHODS[1:]
    with np.load(args.data, allow_pickle=False) as z, plt.rc_context(RC):
        arrays = {k: z[k] for k in z.files}
        fig, record = build(arrays, methods)
        meta = {"Title": "Acquired fruit and phantom SPEN reconstruction", "Creator": "make_fig4.py",
                "Producer": None, "CreationDate": None}
        fig.savefig(args.out / f"{args.stem}.pdf", metadata=meta)
        fig.savefig(args.out / f"{args.stem}.png", dpi=600, metadata={"Software": None})
        plt.close(fig)

    record.update({
        "figure": args.stem,
        "data": {"file": args.data.name, "sha256": sha256(args.data)},
        "methods": [m[0] for m in methods],
        "grayscale_window": [0, 1],
        "spen_grid": SPEN_N,
        "enlarged_region": {
            "size_spen_pixels": ROI_SIZE, "magnification": SPEN_N // ROI_SIZE,
            "upper_left_xy_zero_based": {name: list(xy) for name, xy in CASES},
            "reference_crop": "same fraction of the field of view on the RARE grid; no registration",
        },
        "resampling": "none (integer pixel replication only)",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
    })
    (args.out / f"{args.stem}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.out / args.stem}.pdf/.png/.json  ({record['figure_inches'][0]} x "
          f"{record['figure_inches'][1]} in)")


if __name__ == "__main__":
    main()
