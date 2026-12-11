import sys, csv, numpy as np, nibabel as nib
from pathlib import Path
root=Path(sys.argv[1]); z=np.load(root/"analysis/aligned_maps_and_masks.npz")
R=root/"reconstructions"
M={"inva":"exports/matched_phase_InvA_original_scale_700.nii","tikhonov":"exports/matched_phase_Tikhonov_original_scale_700.nii","diffusion":"exports/DL_default_original_scale_700.nii"}
yy,xx=np.mgrid[:64,:128]; disk=(yy-29)**2+(xx-53)**2<=9
print("disk pixels", disk.sum())
for m,p in M.items():
    v=nib.load(R/p).get_fdata(dtype=np.float32)[:,:,0,2:697]  # native grid, main frames 3-697
    t=v.mean(-1)/v.std(-1,ddof=1)
    print(m,"native ROI median tSNR (rows=axis0)",round(float(np.median(t[disk])),2), " transposed-convention:", round(float(np.median(t.T[disk.T[:128,:64]] if False else np.nan)),2))
# aligned-grid ROI center col 52
da=(yy-29)**2+(xx-52)**2<=9
print("aligned ROI in tissue mask:", int((da&z['tissue_mask']).sum()), "of", int(da.sum()))
for m in ["conventional","inva","tikhonov","diffusion"]:
    print(f"  aligned ROI median tSNR {m}: {np.median(z[m+'_tsnr'][da]):.2f}")
# across-event SD
rows=list(csv.DictReader(open(root/"analysis/mean_event_curves.csv")))
for m in ["conventional","inva","tikhonov","diffusion"]:
    r=[x for x in rows if x["method"]==m]
    sd=np.array([float(x["event_sd_percent_change"]) for x in r]); mu=np.array([float(x["mean_percent_change"]) for x in r]); t=np.array([float(x["relative_seconds"]) for x in r])
    print(f"{m:13s} mean SD {sd.mean():.3f} SD at 0-24s {sd[(t>=0)&(t<=24)].mean():.3f}; curve at t=-20,0,10,20,30,40,50,60: {[round(float(mu[t==k][0]),2) for k in [-20,0,10,20,30,40,50,60]]}")
# per-event paired differences vs conventional
ind=list(csv.DictReader(open(root/"analysis/individual_event_curves.csv")))
def ev(m):
    a=np.array([[float(x["percent_change"]) for x in ind if x["method"]==m and int(x["event_number"])==e] for e in range(1,10)])
    return a
c=ev("conventional")
for m in ["inva","tikhonov","diffusion"]:
    a=ev(m); d=a[:,10:23].mean(1)-c[:,10:23].mean(1)
    r=[np.corrcoef(a[e],c[e])[0,1] for e in range(9)]
    print(f"{m}: per-event 0-24s diff vs conv mean {d.mean():+.3f} range [{d.min():+.3f},{d.max():+.3f}] ; per-event r range [{min(r):.3f},{max(r):.3f}]")
# tSNR summary
tm=z["tissue_mask"]
for m in ["conventional","inva","tikhonov","diffusion"]:
    t=z[m+"_tsnr"][tm]; print(f"{m:13s} median {np.median(t):.2f} IQR {np.percentile(t,25):.1f}-{np.percentile(t,75):.1f} mean {t.mean():.2f} min {t.min():.2f} max {t.max():.1f}")
