"""Evaluate the functional reproduction gate and available olfactory fMRI products."""
import argparse
import csv
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from functional import (ARR, FRAMES, HERE, METHODS, N39, OUT, ROOT, SCOUT, SHAPES, correlation,
                        folder, geometry, measure, nifti_series, nums, off_schedule, read_csv,
                        registration, shortened, timing)

RECONS = ('inva','tikhonov','diffusion')
CHECKS = {'tsnr_relative_error':('<=',.02),'response_difference_pp':('<=',.1),
          'event_curve_r':('>=',.99),'tmap_r':('>=',.95)}


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as tmp:
        json.dump(value,tmp,indent=2,allow_nan=False)
        tmp.write('\n')
    os.replace(tmp.name,path)


def write_csv(name, rows, fields=None):
    path = OUT/'csv'/f'{name}.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    return str(path)


@lru_cache(maxsize=None)
def read_manifest(run, arm):
    path = ROOT/run/arm/'complete.json'
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    methods = ['diffusion'] if arm=='per_frame_seed' or arm.startswith('pilot_') else list(RECONS)
    expected = dict(run=run,arm=arm,steps=60,lamb=1.,sigma_noise=.02,echo=1,receivers=[1,2],
                    smoke=False,calibration_frame_count=700 if run=='Neutral39' else 600,
                    seed_policy='73 + zero-based raw frame index' if arm=='per_frame_seed' else '73')
    for field, value in expected.items():
        if data[field]!=value:
            raise ValueError(f'{path}: incompatible {field}')
    if sorted(data['methods'])!=sorted(methods) or data['shape']!=[*SHAPES[run],1,len(data['frames'])]:
        raise ValueError(f'{path}: methods or geometry mismatch')
    rules = ['native'] if run=='Neutral39' else ['reflect','replicate','zero']
    if data['boundary'] not in rules or (arm.startswith('pilot_') and arm!='pilot_'+data['boundary']):
        raise ValueError(f'{path}: incompatible boundary')
    required = {m+'.nii' for m in methods}
    if arm.startswith('pilot_') or arm=='injections':
        required.add('recovery.csv')
    if data['files']!={m:m+'.nii' for m in methods} or not required.issubset(data['sha256']):
        raise ValueError(f'{path}: missing method exports or checksums')
    for name, digest in data['sha256'].items():
        if Path(name).name!=name:
            raise ValueError(f'{path}: unexpected file name {name}')
        with (path.parent/name).open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=digest:
                raise ValueError(f'{path}: checksum mismatch for {name}')
    return data


def product(run,arm,method):
    data = read_manifest(run,arm)
    if data is None:
        return None
    frames = list(range(2,362)) if run=='TMT_E8' else list(range(1,701 if run=='Neutral39' else 601))
    if frames != data['frames'] or method not in data['methods']:
        raise ValueError(f'{run}/{arm}: manifest disagrees with required frames or method {method}')
    path = ROOT/run/arm/f'{method}.nii'
    return path,nifti_series(path,run,frames)


def archive(run,method):
    path = N39/'reconstructions'/METHODS[method]
    return path,nifti_series(path,run,list(range(1,701)))


def verify_archive(method, record):
    source = N39/'analysis'
    row = next(x for x in read_csv(source/'metrics.csv') if x['method']==method)
    for key, column in [('tsnr_median','tissue_tsnr_median'),('response_pct','event_response_mean_0_24s_percent')]:
        np.testing.assert_allclose(record[key],float(row[column]),rtol=2e-6,atol=2e-6)
    curve = [r for r in read_csv(source/'mean_event_curves.csv') if r['method']==method]
    np.testing.assert_allclose(record['curve']['seconds'],[int(r['relative_seconds']) for r in curve])
    np.testing.assert_allclose(record['curve']['mean_pct'],[float(r['mean_percent_change']) for r in curve],atol=2e-6)


def gate(reference,tissue,event_mask):
    run = 'Neutral39'
    archive_metrics = {method:ref[0] for method,ref in reference.items()}
    rows, diagnoses, rerun = [],[],{}
    status = 'pending'
    for method in RECONS:
        ref,rm = reference[method][:2]
        verdict = 'pending'
        observed = {}
        vals = {}
        try:
            found = product(run,'fixed',method)
            if found:
                path,series = found
                new,nm = measure(run,method,series,tissue,event_mask,path)[:2]
                rerun[method] = new,nm
                vals = dict(tsnr_relative_error=abs(new['tsnr_median']/ref['tsnr_median']-1),
                            response_difference_pp=abs(new['response_pct']-ref['response_pct']),
                            event_curve_r=correlation(ref['curve']['mean_pct'],new['curve']['mean_pct']),
                            tmap_r=correlation(rm['t'][tissue],nm['t'][tissue]))
                observed = dict(tsnr_median=new['tsnr_median'],response_pct=new['response_pct'])
                verdict = 'measured'
                if any(x is None for x in vals.values()):
                    diagnoses.append(f'{method}: constant map or curve. Verify the complete series and time order.')
        except (OSError, ValueError, KeyError, TypeError, nib.filebasedimages.ImageFileError) as exc:
            verdict = 'fail'
            diagnoses.append(f'{method}: {exc}')
        for key,(op,threshold) in CHECKS.items():
            value = vals.get(key)
            measured = verdict=='measured'
            passed = value is not None and (value<=threshold if op=='<=' else value>=threshold)
            state = ('pass' if passed else 'fail') if measured else verdict
            rows.append(dict(method=method,item=key,operator=op,limit=threshold,value=value,status=state,
                             archive_tsnr_median=ref['tsnr_median'],archive_response_pct=ref['response_pct'],
                             rerun_tsnr_median=observed.get('tsnr_median'),rerun_response_pct=observed.get('response_pct')))
            if measured and state=='fail':
                focus = ('sample variance, seed and shared phase fit' if key=='tsnr_relative_error'
                         else 'raw-frame order, SPM onset clock, alignment and mask')
                diagnoses.append(f'{method}: {key} = {value}, limit {op} {threshold}. Check {focus}.')
        if method in rerun and any(r['status']=='fail' for r in rows if r['method']==method):
            new,nm = rerun[method]
            r = correlation(rm['mean'][tissue],nm['mean'][tissue])
            scale = float(np.median(nm['mean'][tissue]/rm['mean'][tissue]))
            diagnoses.append(f'{method}: aligned tissue mean-image r = {r}, median rerun/archive intensity ratio = {scale:.5g}.')
    if any(r['status']=='fail' for r in rows):
        status = 'fail'
    elif all(r['status']=='pass' for r in rows):
        status = 'pass'
    gate_result = dict(status=status,items=rows,diagnostics=diagnoses,
                       archive_reference={m:{k:v for k,v in a.items() if k in ('tsnr_median','response_pct')}
                                          for m,a in archive_metrics.items()},
                       required_manifest=str(ROOT/run/'fixed/complete.json'))
    write_json(OUT/'gate.json',gate_result)
    write_csv('gate',rows)
    print(f'Functional gate {status.upper()}. Report: {OUT/"gate.json"}',flush=True)
    for d in diagnoses:
        print(d)
    return gate_result,rerun


def t_display_range(methods, percentile):
    positive = []
    for record in methods.values():
        with np.load(record['maps']) as maps:
            tissue_t = maps['t'][maps['mask']]
            positive.append(tissue_t[tissue_t > 0])
    pooled = np.concatenate(positive)
    return [0, int(np.ceil(np.percentile(pooled, percentile))) if pooled.size else 1]


def overlay_sheet(run,registration_info, methods, t_range):
    with np.load(registration_info['rare_npz']) as data:
        rare,mean,mask = [data[k] for k in ('rare','mean','mask')]
    fig, axes = plt.subplots(1,4,figsize=(9.8,2.6),layout='constrained')
    for ax,back,title in zip(axes,[mean,rare,rare,rare],
                             ['Conventional mean','E12 RARE','Conventional','Proposed']):
        ax.imshow(back,origin='lower',interpolation='nearest',cmap='gray',
                  vmin=np.nanpercentile(back,1),vmax=np.nanpercentile(back,99))
        ax.set(title=title,xticks=[],yticks=[])
    for ax in axes[:2]:
        ax.contour(mask.astype(int),levels=[.5],colors=['#65d2bc'],linewidths=.7)
    for ax,method in zip(axes[2:],['conventional','diffusion']):
        if method not in methods:
            ax.text(.5,.08,'pending',color='white',ha='center',transform=ax.transAxes,
                    bbox=dict(facecolor='black',edgecolor='none',pad=2))
        else:
            with np.load(methods[method]['maps']) as mm:
                t = np.ma.masked_where(~mm['active'],mm['t'])
            ax.imshow(t,cmap='autumn',vmin=t_range[0],vmax=t_range[1],origin='lower',interpolation='nearest',alpha=.82)
    fig.suptitle(f'{run.replace("_"," ")} · prescribed functional plane')
    folder_out = OUT/'registration'
    folder_out.mkdir(exist_ok=True)
    path = folder_out/f'{run}.png'
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return str(path)


def add_record(result, run, method, measured, pixel_writer, curve_rows, event_rows):
    metrics,maps,curves,fit = measured
    path = ARR/f'{run}_{method}.npz'
    np.savez_compressed(path,**maps)
    metrics['maps'] = str(path)
    result['runs'][run]['methods'][method] = metrics
    for i,j in np.ndindex(maps['mean'].shape):
        inside = bool(maps['mask'][i,j])
        pixel_writer.writerow((run,method,i,j,maps['mean'][i,j],maps['tsnr'][i,j] if np.isfinite(maps['tsnr'][i,j]) else '',
                               maps['t'][i,j] if inside else '',int(maps['active'][i,j]),int(inside)))
    for idx,s in enumerate(metrics['curve']['seconds']):
        curve_rows.append(dict(run=run,method=method,relative_s=s,mean_pct=metrics['curve']['mean_pct'][idx],
                               sd_pct=metrics['curve']['sd_pct'][idx]))
        for n,row in zip(metrics['included_events'],curves):
            event_rows.append(dict(run=run,method=method,event=n,relative_s=s,change_pct=float(row[idx])))
    if run in ('Neutral39','TMT_E9'):
        result['shorter'].extend(shortened(run,method,fit))
    result['shifted'].extend(off_schedule(run,method,fit))


def wins(methods):
    for rec in methods.values():
        with np.load(rec['maps']) as maps:
            ts = maps['tsnr'][maps['mask']]
        rec['voxel_wins'] = {}
        for key in ('conventional','inva'):
            if key not in methods:
                rec['voxel_wins'][key] = None
                continue
            with np.load(methods[key]['maps']) as ref:
                baseline = ref['tsnr'][ref['mask']]
            rec['voxel_wins'][key] = dict(wins=int(np.sum(ts>baseline)),ties=int(np.sum(ts==baseline)),n=len(ts))


def new_run(run,tissue):
    start,end = FRAMES[run]
    events = [dict(onset_s=float(e['onset_s']),duration_s=float(e['duration_s'])) for e in timing(run)]
    fov = [16.,8.] if run=='Neutral39' else nums(folder(run)/'pdata/1/visu_pars','VisuCoreExtent').tolist()
    y,x = np.nonzero(tissue)
    crop = [max(0,int(y.min())-4),min(tissue.shape[0],int(y.max())+5),
            max(0,int(x.min())-4),min(tissue.shape[1],int(x.max())+5)]
    return dict(frame_range_1based=[start,end],frames=end-start+1,frame_interval_s=2,
                display_crop_pe_ro_start_stop=crop,
                fov_mm=fov,native_shape_pe_ro=list(tissue.shape),mask_voxels=int(tissue.sum()),
                events=events,duration_s=events[0]['duration_s'],methods={})


def power_rows(runs, seed):
    from controls_analysis import POWER, T_METRICS, t_ratios
    rows = []
    for run,data in runs.items():
        methods = data['methods']
        for method in METHODS:
            row = dict.fromkeys(POWER)
            row.update(run=run,method=method,arm='fixed',status='pending')
            if method in methods:
                record = methods[method]
                row.update(status='complete',source=record['source'],**{k:record[k] for k in T_METRICS},
                           **t_ratios(record,methods))
            rows.append(row)
        for arm in seed:
            if arm['run'] == run and arm['arm'] == 'per_frame_seed':
                row = {key:arm.get(key) for key in POWER}
                row['method'] = 'diffusion'
                rows.append(row)
    return rows


def main(gate_only):
    (OUT/'csv').mkdir(parents=True,exist_ok=True)
    ARR.mkdir(parents=True,exist_ok=True)
    con, tissue, event_mask = geometry('Neutral39')
    reference = {}
    for method in METHODS:
        path,series = ((N39/'reconstructions'/METHODS[method],con) if method=='conventional' else archive('Neutral39',method))
        reference[method] = measure('Neutral39',method,series,tissue,event_mask,path,details=not gate_only)
        verify_archive(method,reference[method][0])
    gate_data, rerun = gate(reference,tissue,event_mask)
    if gate_only:
        return 0 if gate_data['status']=='pass' else 2
    result = dict(protocol='protocol.md',gate=gate_data,runs={},shorter=[],shifted=[],missing=[],
                  parameters=dict(smoothing_fwhm_px=2.5,tsnr_ddof=1,bh_q=.05,test='two-sided, positive t',
                                  event_window_s=[-20,60],baseline_s=[-20,-2],response_window_s=[0,24],
                                  hrf_gamma_shape=4,hrf_scale_s=1,hrf_peak_s=3,hrf_dt_s=.25,
                                  drift_order=2,ar1_clip=[-.95,.95],threshold_t_display={},
                                  threshold_t_display_percentile=99,
                                  threshold_t_display_pool='Positive unthresholded tissue t across the primary methods in each run',
                                  residual_tsnr='Smoothed voxel mean divided by sample SD of initial task-and-drift OLS residuals, before prewhitening',
                                  residual_tsnr_ddof=1, fixed_seed=73, denoiser_grid_multiple=8,
                                  tsnr_display=[0,50],crop_margin_px=4,mean_window_percentile=99,
                                  rare_window_percentiles=[2,99],distribution_percentiles=[5,25,50,75,95],
                                  tsnr_underlay_multiplier=1.9,overlay_alpha=.78,scale_bar_mm=1),
                  acquisition=json.loads((HERE/'acquisition.json').read_text()),
                  prior_regression=json.loads((HERE/'prior_regression.json').read_text()))
    if gate_data['status']!='pending':
        try:
            manifest = read_manifest('Neutral39','fixed')
        except (KeyError,TypeError,ValueError,OSError):
            manifest = None  # Diagnostics already retain the failed J1 validation.
        if manifest and 'frame_comparison.csv' in manifest['sha256']:
            rows = read_csv(ROOT/'Neutral39/fixed/frame_comparison.csv')
            result['j1_frame_comparison'] = [dict(frame=int(r['frame']),method=r['method'],
                max_abs=float(r['max_abs']),relative_l2=float(r['relative_l2'])) for r in rows]
            write_csv('j1_frame_comparison',result['j1_frame_comparison'])
    if gate_data['status'] != 'pass':
        result['missing'].append('J1 functional gate '+gate_data['status']+'. New reconstruction results are withheld.')
    curve_rows,event_rows = [],[]
    with (OUT/'csv/maps.csv').open('w',newline='') as f:
        pixel_writer = csv.writer(f)
        pixel_writer.writerow(['run','method','pe','ro','mean','tsnr','t','active','mask'])
        for run in FRAMES:
            print(f'Analyzing {run}',flush=True)
            if run!='Neutral39':
                con,tissue,event_mask = geometry(run)
            rd = result['runs'][run] = new_run(run,tissue)
            for method in METHODS:
                if run=='Neutral39':
                    m = reference[method]
                elif method=='conventional':
                    m = measure(run,method,con,tissue,event_mask,folder(run)/'ProcessImag_withMask0.mat')
                elif gate_data['status']!='pass':
                    continue
                else:
                    try:
                        found = product(run,'fixed',method)
                        if found is None:
                            continue
                        path,series = found
                        m = measure(run,method,series,tissue,event_mask,path)
                    except (OSError,KeyError,TypeError,ValueError,nib.filebasedimages.ImageFileError) as exc:
                        result['missing'].append(f'{run} {method}: unusable export: {exc}')
                        continue
                    rd['boundary'] = read_manifest(run,'fixed')['boundary']
                add_record(result,run,method,m,pixel_writer,curve_rows,event_rows)
            wins(rd['methods'])
            display = result['parameters']
            t_range = t_display_range(rd['methods'],display['threshold_t_display_percentile'])
            display['threshold_t_display'][run] = t_range
            if run!='Neutral39':
                if len(rd['methods'])!=4:
                    if not (ROOT/run/'fixed/complete.json').is_file():
                        result['missing'].append(f'{run} InvA, Tikhonov and diffusion: awaiting J3.')
                    elif gate_data['status']!='pass':
                        result['missing'].append(f'{run} reconstructed methods: withheld by J1 gate.')
                rd['registration'] = registration(run,con.mean(0,dtype=float),tissue)
                rd['registration']['qc_png'] = overlay_sheet(run,rd['registration'],rd['methods'],t_range)
    result['event_samples'] = event_rows
    summary_rows,win_rows = [],[]
    for run,data in result['runs'].items():
        for method,rec in data['methods'].items():
            summary_rows.append(dict(run=run,method=method,**{k:v for k,v in rec.items() if isinstance(v,(int,float))}))
            for ref,w in rec['voxel_wins'].items():
                if w is not None:
                    win_rows.append(dict(run=run,method=method,reference=ref,**w))
    from controls_analysis import controls
    result['controls'] = controls(gate_data,rerun,result['runs'],result['missing'],product,read_manifest,write_csv)
    result['power'] = power_rows(result['runs'],result['controls']['seed'])
    import female_data
    result['female'] = female_data.collect(OUT)
    result['csv'] = {k:write_csv(k,r) for k,r in dict(functional=summary_rows,voxel_wins=win_rows,
                       event_curves=curve_rows,event_samples=event_rows,shorter=result['shorter'],
                       shifted=result['shifted'],power=result['power']).items()}
    result['csv']['maps'] = str(OUT/'csv/maps.csv')
    for name in ('female_maps','female_geometry','gate'):
        result['csv'][name] = str(OUT/'csv'/f'{name}.csv')
    for k in result['controls']['csv']:
        result['csv'][k] = result['controls']['csv'][k]
    from brief3_report import update_report
    update_report(result, OUT)
    write_json(OUT/'results.json',result)
    print(f'Results: {OUT/"results.json"}')
    for reason in result['missing']:
        print(reason)
    return 2 if gate_data['status']=='fail' else 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate-only',action='store_true')
    raise SystemExit(main(p.parse_args().gate_only))
