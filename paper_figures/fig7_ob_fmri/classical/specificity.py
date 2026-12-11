"""Whole-FOV check: temporal means, ghost level and activation outside the bulb, per method.

Same GLM as the frozen protocol (functional.measure) but fitted at every FOV voxel. BH runs over the
whole FOV. 'Outside' = voxels farther than 3 px from the frozen tissue mask (ghosts, background, other
tissue); counted as off-target detections. Ghost ratio = median temporal mean in the FOV/2-shifted
copy of the tissue mask (PE direction), outside the dilated mask, divided by the tissue median.
"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage, stats
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("OB_ANALYSIS_OUT", str(HERE / "out"))
os.environ.setdefault("OB_ANALYSIS_ARRAYS", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical/analysis"))
from functional import FRAMES, geometry, KERNEL, timing
from analyze import glm
from analyze_build import product, archive
from evaluate import poly_series
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SHOW = ["conventional", "poly_inva", "poly_tikhonov_nc", "inva", "tikhonov", "diffusion", "diffusion_seed"]


def load(run, name):
    if name == "conventional": return geometry(run)[0]
    if name.startswith("poly"): return poly_series(run, name)
    if name == "diffusion_seed": return product(run, "per_frame_seed", "diffusion")[1]
    return (archive(run, name) if run == "Neutral39" else product(run, "fixed", name))[1]


def main():
  rows = []
  for run in FRAMES:
      con, tissue, _ = geometry(run)
      near = ndimage.binary_dilation(tissue, iterations=3)
      ghost = np.roll(tissue, tissue.shape[0] // 2, axis=0) & ~near
      start, end = FRAMES[run]; t = np.arange(start - 1, end, dtype=float) * 2
      names = [n for n in SHOW if not (n == "diffusion_seed" and run == "TMT_E8")]
      fig, ax = plt.subplots(2, len(names), figsize=(2.6 * len(names), 4.6))
      for j, n in enumerate(names):
          s = np.asarray(load(run, n), np.float64)
          mean = s.mean(0)
          sm = ndimage.convolve1d(s, KERNEL, axis=1, mode="constant"); ndimage.convolve1d(sm, KERNEL, axis=2, mode="constant", output=sm)
          fov = mean > 0
          tv, hits, *_ = glm(sm[:, fov], t, timing(run))
          tmap = np.zeros(mean.shape); tmap[fov] = tv
          act = np.zeros(mean.shape, bool); act[fov] = hits
          rows.append(dict(run=run, method=n, active_inside=int((act & tissue).sum()), active_outside=int((act & ~near).sum()),
                           ghost_ratio=float(np.median(mean[ghost]) / np.median(mean[tissue])),
                           background_ratio=float(np.median(mean[~near & ~ghost]) / np.median(mean[tissue]))))
          ax[0, j].imshow(mean, cmap="gray", vmin=0, vmax=np.percentile(mean[tissue], 99)); ax[0, j].set_title(n, fontsize=8)
          ax[0, j].contour(tissue, [.5], colors="c", linewidths=.4)
          ax[1, j].imshow(np.where(act, tmap, np.nan), cmap="hot", vmin=0, vmax=12); ax[1, j].contour(tissue, [.5], colors="c", linewidths=.4)
          ax[1, j].set_title(f"in {rows[-1]['active_inside']} / out {rows[-1]['active_outside']}", fontsize=8)
          for a in ax[:, j]: a.axis("off")
          print(rows[-1], flush=True)
      fig.suptitle(run); fig.tight_layout(); fig.savefig(HERE / "out" / f"specificity_{run}.png", dpi=90); plt.close(fig)
  (HERE / "out" / "specificity.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
