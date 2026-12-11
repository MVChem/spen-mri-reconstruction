"""Diagnostic (post hoc, secondary): how the frozen 2.5-px spatial smoothing shapes the method ranking.

Same frozen GLM/masks as functional.measure, smoothing FWHM swept. Not a primary endpoint.
"""
import json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_priors as ep
import functional
from build_plot_inputs import spm_kernel

FWHMS = [0, 1, 1.5, 2, 2.5, 3.5]
run = sys.argv[1]
identities = {}
for tag in ep.TAGS:
    path = ep.r.SNAP / ep.RODENT["file"] if tag == "rodent" else ep.BASE / "prior_ft/checkpoints" / tag / "ema.safetensors"
    identities[tag] = ep.prior_identity(path, tag, False)
_, tissue, event = functional.geometry(run)
series = {"poly_inva": ep.classical.poly_series(run, "poly_inva"),
          "poly_tikhonov_nc": ep.classical.poly_series(run, "poly_tikhonov_nc")}
with patch.object(ep.analyze_build, "ROOT", ep.BASE / "build"):
    for tag in ("rodent", ep.s2tag(run)):
        for mode in ("fixed", "seed"):
            folder, meta = ep.find_product(run, tag, mode, identities, ep.BASE)
            series[f"{tag}_{mode}"] = ep.nifti_series(folder / "diffusion.nii", run, meta["frames"])
out = {}
for f in FWHMS:
    functional.KERNEL = np.array([1.0]) if f == 0 else spm_kernel(f)
    for name, s in series.items():
        m, mp, curves, fit = functional.measure(run, name, np.asarray(s, np.float32), tissue, event, name, details=False)
        y = fit[0]
        out.setdefault(name, {})[str(f)] = dict(t=m["t_median"], active=m["active_voxels"], resp=m["response_pct"],
                                                 resid_tsnr=m["residual_tsnr_median"])
    print(run, f, {k: round(v[str(f)]["t"], 2) for k, v in out.items()}, flush=True)
(HERE / "out" / f"diag_smoothing_{run}.json").write_text(json.dumps(out, indent=1))
