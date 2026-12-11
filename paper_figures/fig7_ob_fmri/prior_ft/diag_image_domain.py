"""Image-domain check (exploratory): noise vs sharpness on the real fMRI series.

Classical PhaseMap + InvA is traced across Gaussian smoothing kernels; ours is the frozen
seed-73 diffusion reconstruction (rodent prior), also traced. Noise = median tissue tSNR of the
(smoothed) series. Sharpness = mean gradient magnitude of the temporal-mean image on the bulb
boundary band, divided by the median tissue intensity (higher = sharper edge).
"""
import json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_priors as ep
import functional
from build_plot_inputs import spm_kernel

FWHMS = [0, 0.5, 1, 1.5, 2, 2.5]
run = sys.argv[1]
ids = {"rodent": ep.prior_identity(ep.r.SNAP / ep.RODENT["file"], "rodent", False)}
_, tissue, _ = functional.geometry(run)
series = {"PhaseMap + InvA": ep.classical.poly_series(run, "poly_inva").astype(np.float64)}
with patch.object(ep.analyze_build, "ROOT", ep.BASE / "build"):
    for mode, label in (("fixed", "Ours, seed 73"), ("seed", "Ours, per frame")):
        folder, meta = ep.find_product(run, "rodent", mode, ids, ep.BASE)
        series[label] = ep.nifti_series(folder / "diffusion.nii", run, meta["frames"]).astype(np.float64)
band = tissue & ~ndimage.binary_erosion(tissue)
band = ndimage.binary_dilation(band) # 3-px band straddling the boundary
out = {}
for name, s in series.items():
    for f in FWHMS:
        if f:
            k = spm_kernel(f)
            s2 = ndimage.convolve1d(s, k, axis=1, mode="constant"); ndimage.convolve1d(s2, k, axis=2, mode="constant", output=s2)
        else:
            s2 = s
        mean = s2.mean(0); sd = s2.std(0, ddof=1)
        tsnr = float(np.median(mean[tissue] / sd[tissue]))
        gy, gx = np.gradient(mean)
        sharp = float(np.mean(np.hypot(gy, gx)[band]) / np.median(mean[tissue]))
        out.setdefault(name, {})[str(f)] = dict(tsnr=tsnr, sharpness=sharp)
    print(run, name, {f: (round(v["tsnr"], 1), round(v["sharpness"], 3)) for f, v in out[name].items()}, flush=True)
(HERE / "out" / f"diag_image_{run}.json").write_text(json.dumps(out, indent=1))
