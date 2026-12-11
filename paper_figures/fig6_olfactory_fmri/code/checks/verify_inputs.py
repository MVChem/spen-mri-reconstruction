import sys, csv
from pathlib import Path
import numpy as np, nibabel as nib
from scipy.ndimage import convolve1d
root = Path(sys.argv[1]); A = root/"analysis"; R = root/"reconstructions"
z = np.load(A/"aligned_maps_and_masks.npz")
for k in z.files: print(f"{k:34s} {str(z[k].shape):14s} {z[k].dtype}")
M = {"conventional":"reference/conventional_primary_695.nii","inva":"exports/matched_phase_InvA_original_scale_700.nii",
     "tikhonov":"exports/matched_phase_Tikhonov_original_scale_700.nii","diffusion":"exports/DL_default_original_scale_700.nii"}
tissue = z["tissue_mask"]; print("mask sums", {k:int(z[k].sum()) for k in ["tissue_mask","event_mask","four_method_model_mask"]})
print("mask bounds", z["mask_bounds_rc_start_stop_0_based"].tolist())
ref = {r["method"]: r for r in csv.DictReader(open(A/"metrics.csv"))}
for m, p in M.items():
    img = nib.load(R/p); v = img.get_fdata(dtype=np.float32)
    print(m, "shape", v.shape, "zooms", img.header.get_zooms(), "range", float(v.min()), float(v.max()))
    s = v[:, :, 0, :693] if m=="conventional" else np.pad(v[:, 1:, 0, 2:695], ((0,0),(0,1),(0,0)))
    mean = s.mean(-1, dtype=np.float64); sd = s.std(-1, ddof=1, dtype=np.float64)
    t = np.where(sd>0, mean/np.where(sd>0,sd,1), np.nan)
    q = np.percentile(t[tissue], [25,50,75])
    print("   tsnr quartiles recomputed", np.round(q,4), " csv", [round(float(ref[m][c]),4) for c in ["tissue_tsnr_p25","tissue_tsnr_median","tissue_tsnr_p75"]])
    print("   npz tsnr max abs diff", float(np.nanmax(np.abs(t - z[f"{m}_tsnr"]))), " mean max diff", float(np.abs(mean - z[f"{m}_temporal_mean"]).max()/np.abs(mean).max()))
    print("   frame350 equal:", np.allclose(s[..., 350-3], z[f"{m}_frame350"]))
    if m != "conventional":
        # check claimed one-column shift: correlation of temporal means vs conventional for shifts
        pass
# check alignment claim: correlation of tissue-region temporal mean with conventional for column shift 0 vs 1 vs 2
conv = nib.load(R/M["conventional"]).get_fdata(dtype=np.float32)[:, :, 0, :693].mean(-1)
for m in ["inva","tikhonov","diffusion"]:
    v = nib.load(R/M[m]).get_fdata(dtype=np.float32)[:, :, 0, 2:695].mean(-1)
    out=[]
    for sh in [-1,0,1,2]:
        w = np.roll(v, -sh, axis=1)
        out.append((sh, round(float(np.corrcoef(w[tissue], conv[tissue])[0,1]),4)))
    print("shift corr", m, out)
