"""Sub-pixel offset of each method's temporal mean relative to the supplied conventional mean (the
image the frozen tissue mask was drawn on). Upsampled cross-correlation within a box around tissue."""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("OB_ANALYSIS_OUT", str(HERE / "out"))
os.environ.setdefault("OB_ANALYSIS_ARRAYS", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical/analysis"))
from functional import FRAMES, geometry
from specificity import load
from skimage.registration import phase_cross_correlation

rows = []
for run in FRAMES:
    con, tissue, _ = geometry(run)
    box = ndimage.binary_dilation(tissue, iterations=6)
    ref = con.mean(0) * box
    for n in ["poly_inva", "poly_common_inva", "poly_tikhonov", "poly_tikhonov_nc", "inva", "tikhonov", "diffusion"]:
        m = np.asarray(load(run, n), np.float64).mean(0) * box
        shift, err, _ = phase_cross_correlation(ref / ref.max(), m / m.max(), upsample_factor=20)
        rows.append(dict(run=run, method=n, shift_pe_px=float(shift[0]), shift_ro_px=float(shift[1])))
        print(rows[-1], flush=True)
(HERE / "out" / "alignment.json").write_text(json.dumps(rows, indent=1) + "\n")
