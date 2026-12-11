"""Summarize completed perturbation and per-frame-seed manifests."""
import hashlib
import itertools
import json

import nibabel as nib
import numpy as np

from functional import ARR, HERE, ROOT, correlation, measure, read_csv

METHODS = ['inva','tikhonov','diffusion']
BOUNDARIES = ['reflect','replicate','zero']
REC_FIELDS = ['run','boundary','site','frame','method','fraction','baseline_mean','perturbed_mean',
              'injected_mean_delta','recovery_fraction']
SUMMARY = ['run','method','fraction','n','mean_pct','min_pct','max_pct']
T_METRICS = ['t_median','t_q25','t_q75','residual_tsnr_median','active_voxels']
T_RATIOS = ['t_ratio_vs_inva','t_ratio_vs_conventional']
POWER = ['run','method','arm','status','source',*T_METRICS,*T_RATIOS]
SEED_METRICS = ['tsnr_median','tsnr_q25','tsnr_q75','tsnr_q05','tsnr_q95','response_pct',
                'residual_lag1','ols_residual_ar1',*T_METRICS]
LOG_RATIO = ['log_tsnr_ratio_q05','log_tsnr_ratio_median','log_tsnr_ratio_q95']
SEED = ['run','arm','status','reason','source','maps',*SEED_METRICS,*T_RATIOS,'tmap_r_vs_fixed',*LOG_RATIO]
DIFF = ['run','frame','boundary','all_relative_l2','edge_relative_l2','interior_relative_l2']
OLD_WORKER = '9ca78c7e688b92d167676c26a6b1470a2f2f84750260d9d0e0698842b0927302'
NEW_WORKER = 'df5825131f7dd3eaf2950bd3f3d082602289e68f58f324de15e44a9657627f4d'


def recoveries(run,arm,sites,frames,fractions,manifest):
    rows = read_csv(ROOT/run/arm/'recovery.csv')
    keys = set(itertools.product(sites,frames,METHODS,fractions))
    for row in rows:
        if row['run'] != run or row['boundary'] != manifest['boundary']:
            raise ValueError(f'{run}/{arm}: recovery table does not match manifest')
        row['frame'] = int(row['frame'])
        for key in REC_FIELDS[5:]:
            row[key] = float(row[key])
            if not np.isfinite(row[key]):
                raise ValueError(f'{run}/{arm}: invalid {key}')
        item = row['site'],row['frame'],row['method'],row['fraction']
        if item not in keys:
            raise ValueError(f'{run}/{arm}: duplicate or unexpected recovery {item}')
        keys.remove(item)
        expected = (row['perturbed_mean']-row['baseline_mean']) / row['injected_mean_delta']
        if not np.isclose(expected,row['recovery_fraction'],rtol=1e-5,atol=1e-6):
            raise ValueError(f'{run}/{arm}: recovery mismatch {item}')
    if keys:
        raise ValueError(f'{run}/{arm}: incomplete recovery, {len(keys)} records missing')
    return rows


def summarize(rows,group_keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key,[]).append(100*row['recovery_fraction'])
    return [dict(zip(group_keys,k),n=len(vals),mean_pct=float(np.mean(vals)),min_pct=min(vals),max_pct=max(vals))
            for k,vals in groups.items()]


def audit_worker_sources():
    archive = HERE/'archive/recon_jobs_9ca78c7e.py'
    current = HERE/'recon_jobs.py'
    old, new = archive.read_bytes(), current.read_bytes()
    old_sha, new_sha = (hashlib.sha256(code).hexdigest() for code in (old,new))
    guard = b'    if mode == "pilot" and run != "TMT_E9" or mode == "seed" and run != "Neutral39":\n'
    revised = guard.replace(b'run != "Neutral39"', b'run not in ("Neutral39", "TMT_E9")')
    single_change = old.count(guard) == 1 and old.replace(guard,revised) == new
    verified = (old_sha,new_sha) == (OLD_WORKER,NEW_WORKER) and single_change
    return dict(archived_worker=str(archive), archived_sha256=old_sha, current_worker=str(current),
                current_sha256=new_sha, guard_line=old[:old.index(guard)].count(b'\n')+1 if guard in old else None,
                archived_guard=guard.decode().strip(), current_guard=revised.decode().strip(),
                sole_change_is_guard=single_change, verified=verified,
                allowed_different_worker=dict(fixed=OLD_WORKER,per_frame_seed=NEW_WORKER))


def check_seed_pair(fixed, varied, audit):
    for key in ('device_backend','observation_sha256','calibration_sha256','boundary'):
        if not varied.get(key) or varied[key] != fixed.get(key):
            raise ValueError(f'unmatched {key} between fixed and per-frame seed')
    key = 'worker_code_sha256'
    pair = fixed.get(key), varied.get(key)
    if pair[0] and pair[0] == pair[1]:
        return 'identical'
    if pair == (OLD_WORKER,NEW_WORKER) and audit['verified']:
        return 'verified run-guard change'
    raise ValueError(f'unmatched {key} between fixed and per-frame seed')


def t_ratios(record, methods):
    ratios = {}
    for method in ('inva','conventional'):
        baseline = methods.get(method,{}).get('t_median')
        ratios['t_ratio_vs_'+method] = record['t_median']/baseline if baseline else None
    return ratios


def seed_controls(runs, rerun, permitted, missing, product, read_manifest):
    audit = audit_worker_sources()
    audit['runs'] = {}
    rows = []
    for run in ('Neutral39','TMT_E9'):
        methods = runs[run]['methods']
        fixed_row, varied_row = dict.fromkeys(SEED), dict.fromkeys(SEED)
        for row,arm in [(fixed_row,'fixed'), (varied_row,'per_frame_seed')]:
            row.update(run=run,arm=arm,status='pending')
            rows.append(row)
        comparison = audit['runs'][run] = dict(status='pending')
        if not permitted:
            fixed_row['reason'] = varied_row['reason'] = 'withheld by J1 functional gate'
            comparison['reason'] = fixed_row['reason']
            continue
        if run=='Neutral39':
            # J1 and J4 are backend matched. The main Neutral39 panel uses the Fig. 6 archive.
            rec, fixed_maps = rerun['diffusion']
            fixed_path = ARR/'Neutral39_diffusion_fixed_rerun.npz'
            np.savez_compressed(fixed_path, **fixed_maps)
        elif 'diffusion' in methods:
            rec = methods['diffusion']
            fixed_path = rec['maps']
            with np.load(fixed_path) as maps:
                fixed_maps = {key:maps[key] for key in ('tsnr','t','mask','event_mask')}
        else:
            fixed_row['reason'] = varied_row['reason'] = 'awaiting usable fixed product'
            comparison['reason'] = fixed_row['reason']
            continue
        tissue = fixed_maps['mask']
        fixed_row.update(status='complete',source=rec['source'],maps=str(fixed_path),
                         **{k:rec[k] for k in SEED_METRICS},
                         **t_ratios(rec,methods),tmap_r_vs_fixed=correlation(fixed_maps['t'][tissue],fixed_maps['t'][tissue]))
        try:
            fixed = read_manifest(run,'fixed')
            varied = read_manifest(run,'per_frame_seed')
            if varied is None:
                raise FileNotFoundError(ROOT/run/'per_frame_seed/complete.json')
            comparison.update(fixed_worker_sha256=fixed.get('worker_code_sha256'),
                              per_frame_worker_sha256=varied.get('worker_code_sha256'))
            comparison['worker_match'] = check_seed_pair(fixed, varied, audit)
            comparison.update({key:fixed[key] for key in ('observation_sha256','calibration_sha256','device_backend','boundary')})
            path,series = product(run,'per_frame_seed','diffusion')
            varied_rec,maps = measure(run,'diffusion',series,tissue,fixed_maps['event_mask'],path)[:2]
            ts_fixed,ts_varied = fixed_maps['tsnr'][tissue],maps['tsnr'][tissue]
            if not np.all((ts_fixed > 0) & (ts_varied > 0)):
                raise ValueError('nonpositive tissue tSNR in paired log ratio')
            ratios = dict(zip(LOG_RATIO,np.percentile(np.log(ts_varied/ts_fixed),[5,50,95]).tolist()))
            varied_path = ARR/f'{run}_diffusion_per_frame_seed.npz'
            np.savez_compressed(varied_path, **maps)
            fixed_row.update(ratios)
            varied_row.update(status='complete',source=str(path),maps=str(varied_path),**ratios,
                              **{k:varied_rec[k] for k in SEED_METRICS},
                              **t_ratios(varied_rec,methods),
                              tmap_r_vs_fixed=correlation(fixed_maps['t'][tissue],maps['t'][tissue]))
            comparison['status'] = 'complete'
        except (OSError,ValueError,KeyError,TypeError,nib.filebasedimages.ImageFileError) as exc:
            pending = isinstance(exc,FileNotFoundError)
            reason = f'awaiting product: {exc}' if pending else f'unusable export: {exc}'
            varied_row.update(status='pending' if pending else 'unusable',reason=reason)
            comparison.update(status=varied_row['status'],reason=reason)
            missing.append(f'{run}/per_frame_seed: {reason}')
    return rows,audit


def controls(gate,rerun,runs,missing,product,read_manifest,write_csv):
    sites = json.loads((HERE/'controls_sites.json').read_text())
    results = dict(injections=[],boundary=[],boundary_differences=[],seed=[],sites=sites,
                   conventional_injection='not available for the supplied conventional series')
    permitted = gate['status']=='pass'
    def available(run,arm,reader):
        path = ROOT/run/arm/'complete.json'
        if not path.is_file():
            missing.append(f'{run}/{arm}: awaiting completed product at {path}.')
        elif not permitted:
            missing.append(f'{run}/{arm}: withheld by J1 functional gate.')
        else:
            try:
                return reader(read_manifest(run,arm))
            except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError,nib.filebasedimages.ImageFileError) as exc:
                missing.append(f'{run}/{arm}: unusable export: {exc}')

    def injection_arm(manifest):
        run = manifest['run']
        frames = sites['controls_frames'][run]
        if sorted(manifest['frames']) != sorted(frames):
            raise ValueError('injection frames differ from frozen plan')
        if run=='TMT_E9':
            fixed = read_manifest(run,'fixed')
            if fixed and manifest['boundary'] != fixed['boundary']:
                raise ValueError('injection boundary differs from full series')
        return recoveries(run,'injections',sites['sites'][run],frames,sites['fractions'],manifest)

    for run in sites['sites']:
        rows = available(run,'injections',injection_arm)
        results['injections'].extend(rows or [])
    results['injection_summary'] = summarize(results['injections'],['run','method','fraction'])
    frames = sorted(sites['pilot_frames']['rest']+sites['pilot_frames']['odor'])
    images = {}
    run = 'TMT_E9'

    def pilot_arm(manifest):
        arm = manifest['arm']
        if sorted(manifest['frames']) != frames:
            raise ValueError('pilot frames differ from frozen plan')
        rows = recoveries(run,arm,sites['pilot_sites'],sites['pilot_injection_frames'],sites['fractions'],manifest)
        a = nib.load(ROOT/run/arm/'diffusion.nii').get_fdata(dtype=np.float32)
        if a.shape!=(70,96,1,20) or not np.isfinite(a).all():
            raise ValueError('incomplete or nonfinite boundary series')
        order = np.argsort(manifest['frames'])
        return rows,a[:,:,0,:][:,:,order].astype(np.float64)

    for boundary in BOUNDARIES:
        output = available(run,f'pilot_{boundary}',pilot_arm)
        if output:
            rows,images[boundary] = output
            results['boundary'].extend(rows)
    if 'reflect' in images:
        ref = images['reflect']
        pe_edges = np.r_[0:2,68:70]
        for boundary,a in images.items():
            for i,frame in enumerate(frames):
                delta = (a-ref)[:,:,i]
                b = ref[:,:,i]
                def l2(x,y):
                    norm = np.linalg.norm(y)
                    return float(np.linalg.norm(x)/norm) if norm else None
                results['boundary_differences'].append(dict(run=run,frame=frame,boundary=boundary,
                    all_relative_l2=l2(delta,b),edge_relative_l2=l2(delta[pe_edges],b[pe_edges]),
                    interior_relative_l2=l2(delta[2:-2],b[2:-2])))
    results['boundary_summary'] = summarize(results['boundary'],['run','boundary','site','method','fraction'])
    results['seed'],results['seed_provenance'] = seed_controls(runs,rerun,permitted,missing,product,read_manifest)
    results['csv'] = {k:write_csv(k,results[k],fields) for k,fields in [
        ('injections',REC_FIELDS),('injection_summary',SUMMARY),('boundary',REC_FIELDS),
        ('boundary_summary',['run','boundary','site',*SUMMARY[1:]]),('boundary_differences',DIFF),('seed',SEED)]}
    return results
