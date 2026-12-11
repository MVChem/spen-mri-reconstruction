import sys, csv
from pathlib import Path
import numpy as np, nibabel as nib
from scipy.ndimage import convolve1d
from scipy.special import erf
root = Path(sys.argv[1]); A = root/"analysis"; R = root/"reconstructions"
z = np.load(A/"aligned_maps_and_masks.npz")
M = {"conventional":"reference/conventional_primary_695.nii","inva":"exports/matched_phase_InvA_original_scale_700.nii",
     "tikhonov":"exports/matched_phase_Tikhonov_original_scale_700.nii","diffusion":"exports/DL_default_original_scale_700.nii"}
def spm_kernel(f):
    var=f**2/(8*np.log(2)); r=round(6*np.sqrt(var)); x=np.arange(-r,r+1,dtype=float); d=np.sqrt(2*var); u,l=x+1,x-1
    I=(u*erf(u/d)+l*erf(l/d)-2*x*erf(x/d))/2; D=(np.exp(-u**2/(2*var))+np.exp(-l**2/(2*var))-2*np.exp(-x**2/(2*var)))*np.sqrt(var/(2*np.pi))
    w=(I+D).clip(min=0); return w/w.sum()
onsets=np.array([int(r["onset_seconds_from_analysis_start"]) for r in csv.DictReader(open(A/"events.csv"))])
rel=np.arange(-20,61,2); off=onsets[:,None]//2+rel//2
k=spm_kernel(2.5); w=convolve1d(z["event_mask"].astype(float),k,axis=0,mode="constant"); w=convolve1d(w,k,axis=1,mode="constant"); w/=w.sum()
mc={}
for r in csv.DictReader(open(A/"mean_event_curves.csv")): mc.setdefault(r["method"],[]).append(float(r["mean_percent_change"]))
ic={}
for r in csv.DictReader(open(A/"individual_event_curves.csv")): ic.setdefault(r["method"],[]).append(float(r["percent_change"]))
tc={m:[] for m in M}
for r in csv.DictReader(open(A/"tissue_time_courses.csv")):
    for m in M: tc[m].append(float(r[m]))
series={}
for m,p in M.items():
    v=nib.load(R/p).get_fdata(dtype=np.float32)
    s=v[:,:,0,:693] if m=="conventional" else np.pad(v[:,1:,0,2:695],((0,0),(0,1),(0,0)))
    series[m]=s
    tr=np.einsum("ij,ijt->t",w,s); e=tr[off]; resp=100*(e/e[:,:10].mean(1,keepdims=True)-1)
    tt=s[z["tissue_mask"]].mean(0,dtype=np.float64); tt=100*(tt/tt.mean()-1)
    print(f"{m:13s} mean-curve maxdiff {np.abs(resp.mean(0)-mc[m]).max():.2e}  indiv maxdiff {np.abs(resp.ravel()-ic[m]).max():.2e}  tissue maxdiff {np.abs(tt-tc[m]).max():.2e}")
    print(f"   per-event 0-24s means: {np.round(resp[:,10:23].mean(1),3).tolist()}  all positive: {bool((resp[:,10:23].mean(1)>0).all())}")
# report claims
t={m:z[f"{m}_tsnr"][z["tissue_mask"]] for m in M}
print("DL>conv voxels", int((t["diffusion"]>t["conventional"]).sum()), " DL>InvA", int((t["diffusion"]>t["inva"]).sum()), " DL>Tikh", int((t["diffusion"]>t["tikhonov"]).sum()), "of", t["diffusion"].size)
for b in ["conventional","inva","tikhonov"]:
    ratio=t["diffusion"]/t[b]; print(f"  median per-voxel ratio DL/{b}: {np.median(ratio):.3f}; median gain {100*(np.median(t['diffusion'])/np.median(t[b])-1):.1f}%")
# where are the DL gains concentrated?
d=z["diffusion_tsnr"]-z["inva_tsnr"]; tm=z["tissue_mask"]
print("DL-InvA tsnr diff in tissue pct [5,25,50,75,95]:", np.round(np.percentile(d[tm],[5,25,50,75,95]),2).tolist())
print("tsnr max in tissue:", {m: round(float(np.nanmax(z[f'{m}_tsnr'][tm])),1) for m in M}, " p95:", {m: round(float(np.percentile(z[f'{m}_tsnr'][tm],95)),1) for m in M})
# temporal noise std (residual) vs mean: background noise level in single frames: outside tissue
bg = ~(z["tissue_mask"]|z["event_mask"]|z["four_method_model_mask"])
for m in M:
    s=series[m]; mean=z[f"{m}_temporal_mean"]; scale=np.percentile(mean[tm],99)
    print(f"{m:13s} 99th pct tissue mean {scale:.4g}; bg temporal-mean/scale median {np.median(mean[bg])/scale:.3f}; bg temporal SD/scale median {np.median(s[bg].std(-1))/scale:.4f}; tissue temporal SD/scale median {np.median(s[tm].std(-1))/scale:.4f}")
