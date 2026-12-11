import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z=np.load(sys.argv[1]); out=sys.argv[2]
M=["conventional","inva","tikhonov","diffusion"]; tm=z["tissue_mask"]
fig,ax=plt.subplots(4,4,figsize=(14,6.5))
for j,m in enumerate(M):
    hi=np.percentile(z[f"{m}_temporal_mean"][tm],99)
    for i,(key,orig) in enumerate([("frame350","upper"),("frame350","lower"),("tsnr","lower"),("temporal_mean","lower")]):
        a=z[f"{m}_{key}"]
        if key=="tsnr": ax[i,j].imshow(np.where(tm,a,np.nan),origin=orig,cmap="magma",vmin=0,vmax=60)
        else: ax[i,j].imshow(a,origin=orig,cmap="gray",vmin=0,vmax=hi)
        ax[i,j].set_title(f"{m} {key} origin={orig}",fontsize=7); ax[i,j].tick_params(labelsize=5)
    # injection ROI (native col53,row29 -> aligned col52)
    ax[2,j].add_patch(plt.Circle((52,29),3,fill=False,ec="c",lw=0.8))
for i,c in enumerate(["tissue_mask","event_mask","four_method_model_mask"]): pass
fig.tight_layout(); fig.savefig(out,dpi=110)
