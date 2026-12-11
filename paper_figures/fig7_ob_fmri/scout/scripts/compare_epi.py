"""Conventional SPEN and EPI on common scanner axes with explicit image-space proxies."""
import csv
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from series import SCOUT, SCRATCH, folder, pdata, tissue_mask, nums


def load(run):
    h=folder(run)/'pdata/1/visu_pars'
    ny,nx=nums(h,'VisuCoreSize').astype(int)[::-1]
    spacing=nums(h,'VisuCoreExtent')[::-1]/[ny,nx]
    if run=='SessionR_E16':
        img=pdata(folder(run))[0]
        mask=tissue_mask(run,img)
        return dict(mean=img,mask=mask,tsnr=None,t=None),spacing
    with np.load(SCRATCH/'analysis'/f'{run}_conventional.npz') as a:
        maps={k:a[k].copy() for k in ('mean','mask','tsnr','t')}
    if run in ('female_E26','female_E28','SessionR_E14'):
        for k,im in list(maps.items()):
            # Equal recorded FOV, diagnosed against the independent scanner preview.
            maps[k]=ndimage.zoom(im[::-1],(ny/im.shape[0],nx/im.shape[1]),
                order=1 if k in ('mean','tsnr') else 0)
    return maps,spacing


def compare(group,runs):
    fig,axes=plt.subplots(3,3,figsize=(11,8),layout='constrained')
    ref=None
    results=[]
    colors={'t':'RdBu_r','mean':'gray','tsnr':'viridis'}
    for j,run in enumerate(runs):
        a,spacing=load(run);mask=a['mask']; mean=a['mean']
        ctr=np.array(ndimage.center_of_mass(mask))
        if ref is None: ref=mask; ref_ctr=ctr
        # Translation only for outline/rim comparisons. Main image panels stay on scanner axes.
        shift=ctr-ref_ctr
        aligned=ndimage.shift(ref.astype('u1'),shift,order=0,mode='constant').astype(bool)
        rim=aligned & ~ndimage.binary_erosion(aligned,iterations=2)
        core=ndimage.binary_erosion(aligned,iterations=3)
        low=float(np.mean(mean[rim]<.5*np.median(mean[core])))
        overlap=2*(mask & aligned).sum()/(mask.sum()+aligned.sum())
        paired_tsnr = np.median(a['tsnr'][aligned]) if a['tsnr'] is not None else None
        results.append((run,*(shift*spacing),low,overlap,paired_tsnr))
        for i,k in enumerate(('mean','tsnr','t')):
            ax=axes[i,j];arr=a[k]
            if arr is None:
                ax.text(.5,.5,'Single preview only',ha='center',va='center',transform=ax.transAxes)
            else:
                if k=='mean':
                    arr=arr/np.median(mean[mask])
                    limits=(0,2.)
                elif k=='tsnr':
                    arr=np.where(mask,arr,np.nan)
                    limits=(0,40)
                else:
                    limits=(-6,6)
                im=ax.imshow(arr,origin='lower',cmap=colors[k],vmin=limits[0],vmax=limits[1],interpolation='nearest')
                if k=='mean':
                    ax.contour(aligned,[.5],colors='#ffac40',linewidths=.65)
                if j==2:fig.colorbar(im,ax=ax,shrink=.65)
            if i==0:
                ax.set_title(run.replace('_',' ') + (' (preview)' if run=='SessionR_E16' else ''))
            if j==0:ax.set_ylabel(['Mean / OB median','tSNR','Odor t'][i])
            ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'{group}  ·  common scanner axes and field of view')
    out=SCOUT/'spen_vs_epi'
    fig.savefig(out/f'{group}.png',dpi=145);plt.close(fig)
    return results


def main():
    out=SCOUT/'spen_vs_epi'
    res=compare('female',['female_E26','female_E28','female_E36'])
    res+=compare('SessionR',['SessionR_E14','SessionR_E16','SessionR_E15'])
    with (SCOUT/'usability/metrics.csv').open() as f:
        rows={r['run']:r for r in csv.DictReader(f) if r['method']=='conventional'}
    txt=['# Conventional SPEN and EPI in the same session','',
         'Female E26 and E28 had median tissue tSNRs of 22.1 and 18.3. Spin-echo EPI E36 had 5.8. '
         'E36 showed a reproducible change at the archived odor times, a broad baseline excursion, and large apparent bulb displacement. Its odor map is confounded by motion, signal drift and possible valve artifacts. '
         'Only E36 has supported timing in this comparison. [Female images and maps](female.png)','',
         'SessionR E14 had median tSNR 11.2 and E15 had 18.8. The archive calls E15 SE_EPI_sat. Its pulseprogram skips the refocusing pulse with the recorded SignalType_Fid, so this is gradient-echo EPI. '
         'E14 and E15 have different durations and unsupported inferred timing. E15’s map is dominated by a single held-out candidate exposure. E16 supplies one scanner repetition with two echo previews. '
         'The first echo is shown. [SessionR images and maps](SessionR.png)','',
         '| Run | Bulb centroid shift, PE / RO (mm) | Shape Dice after translation | Low rim signal (%) | Median tSNR, own / translated mask | Positive voxels / mask |',
         '|---|---:|---:|---:|---:|---:|']
    for run,dy,dx,low,dice,paired in res:
        r=rows.get(run)
        tail=(f"{float(r['tsnr']):.1f} / {paired:.1f} | {r['active']} / {r['voxels']}" if r else '— | —')
        txt.append(f'| {run} | {dy:+.2f} / {dx:+.2f} | {dice:.2f} | {100*low:.1f} | {tail} |')
    txt+=['','Each group uses the first SPEN image as its geometric reference. The SPEN collaborator images were reversed along PE and, when needed, resampled from 100 to 96 readout columns at fixed FOV. On seven SPEN runs, the conventional mean matches the independent scanner preview at whole-image r = 0.935–0.976. [Orientation and time-order checks](../usability/series_checks.md) EPI and the E16 preview use scanner axes directly. The display divides each mean by its own tissue median. Mean panels share the interval 0–2, tSNR 0–40, and t −6 to +6. T-maps from fitted timing use only the held-out half.','',
        'Bulb centroid shifts use fixed anatomical mask centers on the scanner grid. For shape comparison, the reference outline (orange) is translated to the comparison centroid with no rotation or deformation. Low rim signal is the percentage of the inner two-pixel rim below half the median three-pixel-eroded core signal, in the translated reference region. These image-space proxies depend on contrast, segmentation and animal position. The low-rim percentage includes partial volume with air or other neighboring structures. The three measures cannot by themselves assign displacement to off-resonance or establish absolute signal loss. Both paired groups have matching recorded image positions, orientations and extents. Sequence-specific image formation, the intervening acquisitions and motion are possible sources of mismatch. Using the translated first-SPEN mask narrows the female tSNR gap. The female EPI PE shift is close to half the 8 mm FOV. Bulk offsets and phase wrapping are plausible contributors. SessionR E15 has a comparatively dim rim despite its higher tSNR. No independent anatomy is staged in either paired session.','',
        'A separate male field map provides off-resonance context. [Field-map magnitude, region and range](fieldmap.md)']
    (out/'comparison.md').write_text('\n'.join(txt)+'\n')


if __name__=='__main__':
    main()
