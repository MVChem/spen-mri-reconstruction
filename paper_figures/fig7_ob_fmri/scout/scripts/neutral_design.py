"""Neutral39 archived four-method pilot of shorter scans and shifted designs."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from analyze import glm, odor_regressor, timing
from series import N39, SCOUT, conventional, inva_neutral, tissue_mask

OUT = SCOUT / 'usability'
SHIFTS = [-56, -52, -48, -44, -40, 40, 44, 48, 52, 56]
METHODS = ['Conventional', 'InvA', 'Tikhonov', 'Diffusion']


def archived(method):
    if method == 'Conventional':
        return conventional('Neutral39')
    if method == 'InvA':
        return inva_neutral()
    filename = {'Tikhonov':'matched_phase_Tikhonov_original_scale_700.nii',
                'Diffusion':'DL_default_original_scale_700.nii'}[method]
    volume = nib.load(N39 / 'reconstructions/exports' / filename).get_fdata(dtype=np.float32)
    aligned = np.pad(volume[:,1:,0,2:697], ((0,0), (0,1), (0,0)))
    return np.moveaxis(aligned,-1,0)


def compare(fit, ref):
    t, active = fit[:2]
    reference_t, reference_active = ref[:2]
    denominator = active.sum() + reference_active.sum()
    dice = 2 * np.count_nonzero(active & reference_active)/denominator if denominator else np.nan
    corr = np.corrcoef(t,reference_t)[0,1]
    return float(dice),float(corr),int(active.sum())


def whitened_acf(y,t,events,rho):
    # Repeat the common GLM's spatially varying whitening and final residual fit.
    x = np.linspace(-1,1,len(t))
    design = np.column_stack((odor_regressor(t,events), np.ones(len(x)), x, x*x))
    wX = design[None,1:,:] - rho[:,None,None]*design[None,:-1,:]
    wy = (y[1:] - rho*y[:-1]).T
    xt = wX.transpose(0,2,1)
    beta = np.linalg.solve(xt @ wX, xt @ wy[:,:,None])
    wr = wy - (wX @ beta)[:,:,0]
    ac = []
    for lag in [1,2,5,10]:
        a,b = wr[:,lag:].copy(),wr[:,:-lag].copy()
        a -= a.mean(axis=1,keepdims=True)
        b -= b.mean(axis=1,keepdims=True)
        r = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        ac.append(float(np.median(r)))
    return ac


def write_table(path,rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(prefix, null):
    fig,axes=plt.subplots(1,3,figsize=(11.3,3.9),layout='constrained')
    colors=['#41566b','#b75924','#29836d','#7f5298']
    for method,color in zip(METHODS,colors):
        rr=[r for r in prefix if r['method']==method]
        for ax,key in zip(axes[:2],['dice_vs_nine','tmap_r_vs_nine']):
            ax.plot([r['events'] for r in rr],[r[key] for r in rr],
                    marker='o',ms=3,label=method,color=color)
        rr=[r for r in null if r['method']==method]
        for sign in [-1,1]:
            selected=[r for r in rr if np.sign(r['shift_s'])==sign]
            axes[2].plot([r['shift_s'] for r in selected],[r['active_mask_pct'] for r in selected],
                         marker='.',ms=4,color=color)
    axes[0].set(ylabel='Dice vs nine-event map',xlabel='First events included',ylim=(-.02,1.02))
    axes[1].set(ylabel='Signed t-map correlation vs nine events',xlabel='First events included',ylim=(-.02,1.02))
    axes[2].set(ylabel='Positive BH voxels (% of mask)',xlabel='Timing shift (s)',xticks=[-56,-40,40,56])
    for ax in axes[:2]: ax.set_xticks(range(2,10))
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/'neutral_design.png',dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    events=timing('Neutral39')
    starts=np.array([float(e['onset_s']) for e in events])
    durations=np.array([float(e['duration_s']) for e in events])
    lo,hi=float(events[0]['model_start_s']),float(events[0]['model_end_s'])
    times=np.arange(lo,hi,2.)
    assert len(events)==9 and len(times)==693
    # Split inactive intervals halfway between odor offset and the next odor onset.
    stops=(starts[:-1]+durations[:-1]+starts[1:])/2
    mask=tissue_mask('Neutral39',conventional('Neutral39'))
    result,prefix,null,auto=[],[],[],[]
    for method in METHODS:
        y=archived(method)[:len(times),mask].astype(np.float64)
        full=glm(y,times,events)
        count=int(full[1].sum())
        for k in range(2,10):
            end=hi if k==9 else stops[k-1]
            keep=times < end
            fit=full if k==9 else glm(y[keep],times[keep],events[:k])
            if k==4:
                early=fit
            dice,r,n=compare(fit,full)
            prefix.append(dict(method=method,events=k,seconds_exclusive=end,nframes=int(keep.sum()),
                               active=n,dice_vs_nine=dice,tmap_r_vs_nine=r))
        keep=times >= stops[3]
        late=glm(y[keep],times[keep],events[4:])
        disjoint_dice,disjoint_r,_=compare(early,late)
        n_early,n_late=int(early[1].sum()),int(late[1].sum())
        expected_dice=2*n_early*n_late/(mask.sum()*(n_early+n_late))
        for shift in SHIFTS:
            shifted=[dict(e,onset_s=float(e['onset_s'])+shift) for e in events]
            assert all(lo<=e['onset_s'] and e['onset_s']+float(e['duration_s'])<=hi for e in shifted)
            test=glm(y,times,shifted)
            n=int(test[1].sum())
            null.append(dict(method=method,shift_s=shift,active=n,mask_voxels=int(mask.sum()),
                             active_mask_pct=100*n/mask.sum()))
        ac=whitened_acf(y,times,events,full[2])
        auto.append(dict(method=method,median_ols_lag1=float(np.median(full[2])),
                         **{f'median_whitened_lag{k}':r for k,r in zip([1,2,5,10],ac)}))
        counts=[r['active'] for r in null if r['method']==method]
        result.append(f'| {method} | {count} | {early[1].sum()} / {late[1].sum()} | {disjoint_dice:.2f} / {expected_dice:.2f} | {disjoint_r:.2f} | {min(counts)}–{max(counts)} | {sum(x>0 for x in counts)}/10 | {np.median(full[2]):.2f} / {ac[0]:.2f} |')
    write_table(OUT/'neutral_prefix.csv',prefix)
    write_table(OUT/'neutral_shifts.csv',null)
    write_table(OUT/'neutral_autocorrelation.csv',auto)
    plot(prefix,null)
    caption=f"""# Fewer odor events and shifted-onset controls in Neutral39

The four archived methods use identical frames 3–695, {mask.sum()} mask voxels and nine recorded 25 s events. Each fit uses the shared 3 s peak gamma HRF, quadratic drift and voxelwise AR(1) whitening. Active voxels have positive t and two-sided Benjamini–Hochberg q ≤ 0.05 within the common OB mask. Reconstruction was already complete for this run.

| Method | Active, nine events | Active, first 4 / last 5 | Disjoint Dice, observed / expected from counts | Disjoint t-map r | Shifted active range | Shifts with any positive | Median residual lag 1, before / after whitening |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    note="""

![Shortened scan comparisons and shifted designs](neutral_design.png)

**Shortened scans.** The first k events include the air period through the midpoint between odor offset k and onset k+1. The nine-event fit includes all 693 frames. Dice compares the positive FDR masks. Pearson r compares signed t across every mask voxel. A prefix shares data with the full run, and the nine-event point is identical by construction. Nonoverlapping temporal data are available for the first four versus last five, split at 639.5 s on the raw clock. The two segments come from the same animal and acquisition. Dense active masks yield substantial Dice even under independent random placement. The expected-count reference is 2ab/[N(a+b)] for active counts a and b within N mask voxels. This descriptive reference ignores spatial structure. [Prefix metrics](neutral_prefix.csv)

**Shifted designs.** All nine windows moved together by ±40, 44, 48, 52 or 56 s. The ten resulting schedules preserve the event spacings, keep complete events inside the run and avoid overlap with recorded odor windows. Each design was fitted over the same full series, including actual odor responses. Nearby shifts are correlated. These counts quantify off-schedule positives for one run. A biological null false-positive rate requires independent null runs or a design that establishes exchangeability. [Shift-by-shift counts](neutral_shifts.csv)

**Residuals.** The before-whitening coefficient is the voxelwise initial OLS residual AR(1) estimate. The after-whitening statistic is the per-voxel lag-1 Pearson correlation of the final feasible-GLS residuals in whitened coordinates, summarized by its median. Lags 2, 5 and 10 are also tabulated. [Temporal autocorrelation](neutral_autocorrelation.csv)
"""
    (OUT/'neutral_design.md').write_text(caption+'\n'.join(result)+note)
    print('\n'.join(result))


if __name__=='__main__':
    main()
