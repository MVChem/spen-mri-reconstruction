"""Frozen native-grid fMRI measurements for the olfactory runs."""
import csv
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
SCOUT = HERE.parent / 'scout'
FIG6 = HERE.parents[1] / 'fig6_olfactory_fmri'
sys.path.insert(0, str(FIG6 / 'code'))
from build_plot_inputs import METHODS, spm_kernel
sys.path.insert(0, str(SCOUT / 'scripts'))
from analyze import glm, timing
from neutral_design import whitened_acf
from series import N39, SCRATCH, conventional, folder, nums, pdata, tissue_mask
from localization import anatomy_in_functional_plane

ROOT = Path(os.environ.get('OB_PRODUCT_ROOT', SCRATCH / 'build')).resolve()
OUT = Path(os.environ.get('OB_ANALYSIS_OUT', HERE)).resolve()
ARR = Path(os.environ.get('OB_ANALYSIS_ARRAYS', SCRATCH / 'analysis_brief3')).resolve()
FRAMES = {'Neutral39':(3,695), 'TMT_E9':(1,600), 'TMT_E8':(2,361)}
SHAPES = {'Neutral39':(64,128), 'TMT_E9':(70,96), 'TMT_E8':(70,96)}
REL = np.arange(-20, 61, 2)
KERNEL = spm_kernel(2.5)


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def native_columns():
    # ndimage.zoom with order=0, grid_mode=False maps the two outer pixel centres.
    return np.floor(np.linspace(0, 99, 96) + .5).astype(int)


def geometry(run):
    first, last = FRAMES[run]
    if run == 'Neutral39':
        with np.load(N39 / 'analysis/aligned_maps_and_masks.npz') as d:
            tissue, event = d['tissue_mask'], d['event_mask']
        if (tissue.sum(),event.sum()) != (961,1292):
            raise ValueError('Unexpected Fig. 6 archive masks')
        con = conventional(run)[:last - first + 1]
    else:
        selected = conventional(run)[first - 1:last]
        mask = tissue_mask(run,selected)
        columns = native_columns()
        tissue = mask[:,columns].copy()
        event = tissue
        con = np.take(selected, columns, axis=2)
    with np.load(HERE/'frozen_masks.npz') as fixed:
        for key,current in [('tissue',tissue),('event',event)]:
            if not np.array_equal(current,fixed[run+'_'+key]):
                raise ValueError(f'{run} {key} mask differs from the frozen protocol')
    return con, tissue, event


def nifti_series(path, run, frame_ids):
    img = nib.load(path)
    shape = SHAPES[run]
    if img.shape != (*shape,1,len(frame_ids)):
        raise ValueError(f'{path}: shape {img.shape} disagrees with manifest or native grid')
    first,last = FRAMES[run]
    # Work in raw one-based IDs, including E8 where the file begins at raw frame 2.
    start = frame_ids.index(first)
    if frame_ids[start:start + last - first + 1] != list(range(first,last+1)):
        raise ValueError(f'{path}: discontinuous or incomplete frame IDs')
    data = np.asarray(img.dataobj[:,:,0,start:start + last-first+1], dtype=np.float32)
    if run == 'Neutral39':
        data = np.pad(data[:,1:], ((0,0),(0,1),(0,0)))
    return np.moveaxis(data, -1, 0)


def correlation(x,y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def measure(run, method, series, tissue, event_mask, source, details=True):
    if not np.isfinite(series).all():
        raise ValueError(f'Nonfinite series for {run} {method}')
    start, end = FRAMES[run]
    times = np.arange(start-1,end,dtype=float)*2
    if series.shape != (len(times),*tissue.shape):
        raise ValueError(f'{run}: incompatible functional data {series.shape}')
    mean = series.mean(axis=0, dtype=np.float64)
    sd = series.std(axis=0, dtype=np.float64, ddof=1)
    tsnr = np.divide(mean, sd, out=np.full_like(mean,np.nan), where=sd > 0)
    if not np.isfinite(tsnr[tissue]).all():
        raise ValueError(f'Undefined tissue tSNR in {run} {method}')
    smooth = ndimage.convolve1d(series, KERNEL, axis=1, mode='constant', output=np.float64)
    ndimage.convolve1d(smooth, KERNEL, axis=2, mode='constant', output=smooth)
    events = timing(run)
    y = smooth[:,tissue]
    tv, hits, rho, _, df, ols_residual = glm(y,times,events,return_ols_residuals=True)
    residual_sd = ols_residual.std(axis=0, ddof=1)
    if not np.all(residual_sd > 0):
        raise ValueError(f'Undefined tissue residual tSNR in {run} {method}')
    residual_tsnr = y.mean(axis=0) / residual_sd
    t_q25, t_median, t_q75 = np.percentile(tv, [25, 50, 75])
    tmap = np.full(mean.shape,np.nan)
    tmap[tissue] = tv
    active = np.zeros(mean.shape,bool)
    active[tissue] = hits
    trace = smooth[:,event_mask].mean(axis=1)
    curves, included = [], []
    for event in events:
        absolute = float(event['onset_s']) + REL
        if times[0] <= absolute[0] and absolute[-1] <= times[-1]:
            segment = np.interp(absolute,times,trace)
            curves.append(100*(segment/segment[REL<0].mean()-1))
            included.append(int(event['event']))
    curves = np.asarray(curves)
    if len(curves) == 0:
        raise ValueError(f'No complete event windows for {run}')
    q05,q1,med,q3,q95 = np.percentile(tsnr[tissue],[5,25,50,75,95])
    metrics = dict(source=str(source),tsnr_median=float(med),tsnr_q25=float(q1),tsnr_q75=float(q3),
                   tsnr_q05=float(q05),tsnr_q95=float(q95),mean_tissue_p99=float(np.percentile(mean[tissue],99)),
                   mask_voxels=int(tissue.sum()),event_mask_voxels=int(event_mask.sum()),
                   active_voxels=int(hits.sum()), df=df, included_events=included,
                   t_median=float(t_median), t_q25=float(t_q25), t_q75=float(t_q75),
                   residual_tsnr_median=float(np.median(residual_tsnr)),
                   response_pct=float(curves[:,(REL>=0)&(REL<=24)].mean()),
                   curve=dict(seconds=REL.tolist(),mean_pct=curves.mean(0).tolist(),
                              sd_pct=curves.std(0,ddof=1).tolist()),
                   ols_residual_ar1=float(np.median(rho)),
                   residual_lag1=whitened_acf(y,times,events,rho)[0] if details else None)
    maps = dict(mean=mean,tsnr=tsnr,t=tmap,active=active,mask=tissue,event_mask=event_mask)
    return metrics,maps,curves,(y,times,events,tv,hits)


def compare_maps(left, right):
    tv,a = left
    ref,b = right
    n1,n2 = int(a.sum()),int(b.sum())
    denom = n1+n2
    return dict(active=n1,reference_active=n2,mask_voxels=len(a),
                dice=2*int((a & b).sum())/denom if denom else None,
                expected_dice=2*n1*n2/(len(a)*denom) if denom else None,
                tmap_r=correlation(tv,ref))


def shortened(run, method, fit):
    y,times,events,tv,hits = fit
    full = tv,hits
    starts = np.array([float(e['onset_s']) for e in events])
    ends = starts+np.array([float(e['duration_s']) for e in events])
    boundaries = (ends[:-1]+starts[1:])/2
    half = len(events)//2
    rows = []
    for k in range(2,len(events)+1):
        end = boundaries[k-1] if k < len(events) else times[-1]+2
        which = times < end
        left = glm(y[which],times[which],events[:k])[:2] if k < len(events) else full
        rows.append(dict(run=run,method=method,comparison='prefix',events=k,reference_events=len(events),
                         first_frames=int(which.sum()),reference_frames=len(times),
                         split_s=float(end),**compare_maps(left,full)))
        if k == half:
            tail = ~which
            right = glm(y[tail],times[tail],events[k:])[:2]
            rows.append(dict(run=run,method=method,comparison='disjoint',events=k,reference_events=len(events)-k,
                             first_frames=int(which.sum()),reference_frames=int(tail.sum()),
                             split_s=float(end),**compare_maps(left,right)))
    return rows


def off_schedule(run,method,fit):
    y,times,events,_,_ = fit
    rows = []
    for shift in [-56,-52,-48,-44,-40,40,44,48,52,56]:
        changed = [dict(e,onset_s=float(e['onset_s'])+shift) for e in events]
        ok = all(times[0]<=e['onset_s'] and e['onset_s']+float(e['duration_s'])<=times[-1]+2 for e in changed)
        count = int(glm(y,times,changed)[1].sum()) if ok else None
        rows.append(dict(run=run,method=method,shift_s=shift,active_voxels=count,mask_voxels=y.shape[1],
                         status='complete' if ok else 'outside documented span',
                         response_tail_check=shift==40))
    return rows


def registration(run, con_mean, tissue):
    scan, rare_dir = folder(run), folder('TMT_E12')
    rare, depth = anatomy_in_functional_plane(scan,rare_dir,pdata(rare_dir),tissue.shape)
    rare,depth = rare[::-1],depth[::-1]+1
    common = np.isfinite(rare)
    path = ARR / f'{run}_registration.npz'
    np.savez_compressed(path,rare=rare,mask=tissue,mean=con_mean,depth_1based=depth)
    table = OUT / 'csv' / f'{run}_registration.csv'
    with table.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pe','ro','rare_intensity','rare_plane_1based','conventional_mean','tissue'])
        for i,j in np.ndindex(tissue.shape):
            writer.writerow([i,j,rare[i,j] if common[i,j] else '',depth[i,j],con_mean[i,j],int(tissue[i,j])])
    rare_hdr = rare_dir/'pdata/1/visu_pars'
    positions = nums(rare_hdr,'VisuCorePosition').reshape(-1,3)
    return dict(rare_npz=str(path),csv=str(table),type='Fixed Bruker scanner-coordinate rigid pose',
                space='native PE x RO, array row zero at bottom in display',
                source=str(rare_dir),rank_r=float(stats.spearmanr(rare[common],con_mean[common]).statistic),
                plane_range_1based=[float(depth[tissue].min()),float(depth[tissue].max())],
                rare_p02=float(np.nanpercentile(rare,2)),rare_p99=float(np.nanpercentile(rare,99)),
                rare_slice_thickness_mm=float(nums(rare_hdr,'VisuCoreFrameThickness')[0]),
                rare_slice_center_spacing_mm=float(np.linalg.norm(positions[1]-positions[0])),
                functional_orientation=nums(scan/'pdata/1/visu_pars','VisuCoreOrientation')[:9].reshape(3,3).tolist(),
                functional_origin_mm=nums(scan/'pdata/1/visu_pars','VisuCorePosition')[:3].tolist())
