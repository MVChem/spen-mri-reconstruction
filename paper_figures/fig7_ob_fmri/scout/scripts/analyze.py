"""Motion, unsmoothed voxel tSNR, odor GLMs and stimulus-locked traces."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal, stats
from series import (RUNS, SCOUT, SCRATCH, conventional, folder, inva_neutral,
                    nums, start_frame0, tissue_mask)

ANALYSIS = SCRATCH / 'analysis'
PLOTS = SCOUT / 'usability'
TR = 2.0


def timing(run):
    path = SCOUT / 'onsets' / f'{run}.csv'
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def odor_regressor(t, events):
    # Causal single gamma HRF, shape 4 and scale 1 s. Peak at 3 s, integral 1.
    dt = 0.25
    u = np.arange(0, t[-1] + TR, dt)
    box = np.zeros(len(u))
    for row in events:
        start, dur = float(row['onset_s']), float(row['duration_s'])
        box[(u >= start) & (u < start + dur)] = 1.
    kernel = stats.gamma.pdf(np.arange(0, 24, dt), a=4)
    kernel /= kernel.sum()
    return np.interp(t, u, signal.convolve(box, kernel)[:len(u)])


def glm(y, t, events, *, return_ols_residuals=False):
    """Per-voxel feasible GLS with one AR(1) estimate from initial OLS residuals."""
    x = np.linspace(-1, 1, len(t))
    X = np.column_stack([odor_regressor(t, events), np.ones(len(x)), x, x**2])
    if np.linalg.matrix_rank(X) < 4:
        raise ValueError('No estimable stimulus contrast')
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rho = (resid[:-1]*resid[1:]).sum(0) / np.maximum((resid[:-1]**2).sum(0), 1e-15)
    rho = np.clip(rho, -.95, .95)
    # Batched, voxel-specific whitening and four-parameter fits. Drop the first observation.
    wX = X[None,1:,:] - rho[:,None,None] * X[None,:-1,:]
    wy = (y[1:] - rho*y[:-1]).T
    precision = np.linalg.inv(wX.transpose(0,2,1) @ wX)
    beta = (precision @ (wX.transpose(0,2,1) @ wy[:,:,None]))[:,:,0]
    wr = wy - (wX @ beta[:,:,None])[:,:,0]
    df = len(t)-1-X.shape[1]-1  # residual df, allowing one estimated AR parameter
    se = np.sqrt((wr**2).sum(1)/df * precision[:,0,0])
    tv = np.divide(beta[:,0], se, out=np.zeros_like(se), where=se>0)
    pv = 2 * stats.t.sf(abs(tv), df)
    active = (stats.false_discovery_control(pv,method='bh') <= .05) & (tv>0)
    fit = tv,active,rho,beta[:,0],df
    return (*fit, resid) if return_ols_residuals else fit


def event_curves(trace, times, events, lo=-20, hi=50):
    rel = np.arange(lo, hi+1, TR)
    curves = []
    for event in events:
        points = float(event['onset_s']) + rel
        if points[0] < times[0] or points[-1] > times[-1]: continue
        val = np.interp(points, times, trace)
        curves.append(100 * (val / val[rel<0].mean() - 1))
    return rel, np.array(curves).reshape(-1,len(rel))


def run_analysis(run, method, images, mask):
    times0 = TR * (np.arange(len(images)) + start_frame0(run))
    keep = times0 >= 4  # scanner stabilization, identical for both methods
    times, imgs = times0[keep], images[keep]
    mean = imgs.mean(0)
    y = imgs[:,mask].astype('f8')
    trace = y.mean(axis=1)
    cv = 100*trace/np.median(trace)
    coords = np.column_stack(np.where(mask))
    weights = y / y.sum(axis=1,keepdims=True)
    xy = weights @ coords
    if run == 'Neutral39':
        px = np.array([.125,.125])
    else:
        h = folder(run) / 'pdata/1/visu_pars'
        px = nums(h, 'VisuCoreExtent')[::-1] / np.array(mean.shape)
    displacement = np.linalg.norm((xy-np.median(xy,axis=0))*px,axis=1)
    rim = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
    edge = np.r_[np.nan,100*np.mean(np.abs(np.diff(imgs[:,rim],axis=0)),axis=1)/np.median(trace)]
    tsnr = np.divide(mean, imgs.std(axis=0,ddof=1),out=np.zeros_like(mean),
                     where=imgs.std(axis=0,ddof=1)>0)
    events = timing(run)
    tmap = np.full(mean.shape,np.nan)
    significance = np.zeros(mean.shape,bool)
    desc = 'no estimable schedule'
    nmodel, df, nfit = 0, 0, 0
    rho_med = psc = np.nan
    if events:
        inferred = 'infer' in (events[0]['source']+' '+events[0]['confidence']).lower()
        start = float(events[0].get('model_start_s') or times[0])
        end = float(events[0].get('model_end_s') or times[-1]+TR)
        hold = events[0].get('holdout_start_s')
        if inferred and hold and hold.lower()!='nan':
            start=max(start,float(hold))
        use = (times >= start) & (times < end)
        et = [e for e in events if start <= float(e['onset_s']) < end]
        if use.sum()>12 and et:
            fit_y = y[use]
            tmap[mask], significance[mask], rho, _, df = glm(fit_y,times[use],events)
            rho_med=float(np.median(rho))
            nfit=len(et)
            nmodel=int(use.sum())
            desc = 'inferred, held-out segment' if inferred and hold else ('inferred, exploratory' if inferred else 'archived design')
        rel, curves = event_curves(trace[use],times[use],et) if use.any() else event_curves(trace,times,[])
    else:
        rel, curves = event_curves(trace,times,[])
    if len(curves):
        psc=float(curves[:,(rel>=0)&(rel<=24)].mean())
    drift=float(100*np.polyfit(np.linspace(0,1,len(trace)),trace,1)[0]/np.median(trace))
    stem=f'{run}_{method}'
    np.savez_compressed(ANALYSIS / (stem+'.npz'),mask=mask,mean=mean,tsnr=tsnr,t=tmap,
                        active=significance,times=times,relative_s=rel,curves_pct=curves,
                        tissue_pct=cv-100,com_mm=(xy-np.median(xy,axis=0))*px,
                        edge_pct=edge,px_yx_mm=px)
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
    for ax,img,title,cmap,lim in zip(axes[0],[mean,np.where(mask,tsnr,np.nan),tmap],
            ['Temporal mean and OB mask','Voxel tSNR','Odor t and positive FDR contour'],
            ['gray','viridis','RdBu_r'],[(0,np.percentile(mean,99)),
            (0,np.percentile(tsnr[mask],98)),(-6,6)]):
        im=ax.imshow(img,cmap=cmap,vmin=lim[0],vmax=lim[1],origin='lower')
        if title.startswith('Temporal'): ax.contour(mask,[.5],colors=['#7de1d0'],linewidths=.8,origin=None)
        if title.startswith('Odor') and significance.any(): ax.contour(significance,[.5],colors='black',linewidths=.55)
        if title.startswith('Odor') and not nmodel: ax.text(.5,.5,'Timing unavailable',ha='center',transform=ax.transAxes)
        ax.set_title(title);ax.axis('off')
        if not title.startswith('Temporal'): fig.colorbar(im,ax=ax,shrink=.65)
    ax=axes[1,0];ax.plot(times,cv-100,lw=.75,color='#24577a')
    for e in events: ax.axvspan(float(e['onset_s']),float(e['onset_s'])+float(e['duration_s']),color='#faaf42',alpha=.25,lw=0)
    ax.set(xlabel='Raw acquisition time (s)',ylabel='OB mean vs median (%)')
    ax=axes[1,1];ax.plot(times,displacement,color='#71428c',lw=.7)
    ax.set(xlabel='Raw acquisition time (s)',ylabel='COM displacement (mm)')
    ax2=ax.twinx();ax2.plot(times,edge,color='0.55',lw=.4,alpha=.65);ax2.set_ylabel('Edge change (%)',color='0.4')
    ax=axes[1,2];ax.axhline(0,color='0.6',lw=.6);ax.axvline(0,color='0.6',lw=.6)
    for curve in curves:ax.plot(rel,curve,color='#8aaaac',lw=.7)
    if len(curves):ax.plot(rel,curves.mean(0),color='#105253',lw=2)
    ax.set(xlabel='Time from odor onset (s)',ylabel='OB signal change (%)',title=f'{len(curves)} complete event windows')
    fig.suptitle(f'{run}  ·  {method}  ·  {desc}',fontsize=14)
    fig.savefig(PLOTS/(stem+'.png'),dpi=120);plt.close(fig)
    return dict(run=run,method=method,n_qc=len(times),voxels=int(mask.sum()),
                tsnr=float(np.median(tsnr[mask])),com95_mm=float(np.percentile(displacement,95)),
                com_max_mm=float(displacement.max()),edge95_pct=float(np.nanpercentile(edge,95)),
                drift_pct=drift,glm_frames=nmodel,events_modeled=nfit,events_complete=len(curves),
                psc_pct=psc,active=int(significance.sum()) if nmodel else None,
                median_ar1=rho_med,df_glm=df or None,timing_use=desc)


def main():
    ANALYSIS.mkdir(parents=True,exist_ok=True);PLOTS.mkdir(exist_ok=True)
    results=[]
    for run in RUNS:
        if run=='SessionR_E16': continue  # actual pdata contains two preview planes
        images=conventional(run)
        mask=tissue_mask(run,images)
        results.append(run_analysis(run,'conventional',images,mask))
        if run=='Neutral39':results.append(run_analysis(run,'InvA',inva_neutral(),mask))
    with (PLOTS/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)


if __name__=='__main__':
    main()
