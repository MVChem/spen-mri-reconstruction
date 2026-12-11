"""Audit stimulus records and check or infer schedules using conventional OB traces."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.io import loadmat
from scipy.signal import detrend
from scipy.stats import gamma

from series import N39, RUNS, SCOUT, conventional, folder, start_frame0, tissue_mask

TR = 2.
COLUMNS = ('event', 'onset_s', 'duration_s', 'onset_frame0', 'source', 'confidence',
           'validated', 'coverage_end_s', 'model_start_s', 'model_end_s', 'holdout_start_s')
LAGS = np.arange(-20., 41., TR)
ON = (LAGS >= 4) & (LAGS <= 24)
OUTPUT = SCOUT / 'onsets'


def write_csv(path, columns, rows):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def spm_record(path):
    m = loadmat(path, simplify_cells=True)['SPM']
    units = m['xBF']['UNITS']
    assert units in ('secs', 'scans')
    rt = float(m['xY']['RT'])
    assert rt == TR
    u = m['Sess']['U']
    if len(u) == 0:
        return None
    scale = rt if units == 'scans' else 1.
    return (np.atleast_1d(u['ons']).astype(float) * scale,
            np.atleast_1d(u['dur']).astype(float) * scale,
            int(m['nscan']), units)


def batch_match(path, record):
    spec = loadmat(path, simplify_cells=True)['matlabbatch'][0]['spm']['stats']['fmri_spec']
    assert spec['timing']['units'] == record[3] == 'secs'
    cond = spec['sess']['cond']
    np.testing.assert_allclose(cond['onset'], record[0])
    np.testing.assert_allclose(cond['duration'], record[1])


def recorded(run, data):
    """Return raw-relative seconds for the recorded analysis design and its valid span."""
    if run == 'Neutral39':
        d = np.genfromtxt(N39 / 'analysis/events.csv', delimiter=',', names=True)
        return (d['onset_seconds_from_analysis_start'] + 4, d['stimulus_duration_seconds'],
                'archived Fig. 6 design', 4., 1390.)
    scan = folder(run)
    if run in ('TMT_E8', 'TMT_E9'):
        rec = spm_record(scan / 'func/SPM.mat')
        batch_match(scan / ('func/batch.mat' if run == 'TMT_E8' else 'batch.mat'), rec)
        # Locate the SPM input using a whole-image temporal fingerprint.
        img = nib.load(scan / 's8moreSlice.nii')
        sig = np.asarray(img.dataobj[:, :, 2, :]).mean(axis=(0, 1))
        assert len(sig) == rec[2]
        a = np.diff(sig)
        b = np.diff(data.mean(axis=(1, 2), dtype=np.float64))
        fits = np.array([np.corrcoef(a, b[k:k+len(a)])[0, 1]
                         for k in range(len(b)-len(a)+1)])
        index = int(fits.argmax())
        if fits[index] < .99:
            raise ValueError(f'Uncertain SPM to raw-frame mapping in {run}')
        return rec[0]+index*TR, rec[1], 'SPM and batch', index*TR, (rec[2]+index)*TR
    if run == 'female_E36':
        rec = spm_record(scan / 'fun/SPM.mat')
        other = spm_record(scan / 'fun2/SPM.mat')
        for a, b in zip(rec, other):
            assert np.array_equal(a, b)
        batch_match(scan / 'fun/fun_1.mat', rec)
        scanner_diff = np.diff(data.mean(axis=(1,2), dtype=float))
        unsmoothed = np.asarray(nib.load(scan / 'X36P1.nii').dataobj).mean(axis=(0,1))
        assert np.corrcoef(scanner_diff, np.diff(unsmoothed))[0,1] > .999
        for spm_input in ('fun', 'fun2'):
            img = nib.load(scan / spm_input / 's1_X36P1_moreSlice.nii')
            smooth_diff = np.diff(np.asarray(img.dataobj[:,:,2,:]).mean(axis=(0,1)))
            assert np.corrcoef(scanner_diff, smooth_diff)[0,1] > .9
        assert spm_record(scan / 'fun_3/SPM.mat') is None
        return rec[0], rec[1], 'SPM fun and fun2 plus batch', 0., rec[2]*TR
    return None


def model(times, starts, duration):
    # Fine grid retains odd-second onsets. The positive gamma kernel peaks at 3 s.
    t = np.arange(-32., times[-1] + 2.)
    box = np.zeros(t.size)
    for onset in starts:
        box[(t >= onset) & (t < onset + duration)] = 1.
    kernel = gamma.pdf(np.arange(0., 25.), a=4)
    smooth = np.convolve(box, kernel / kernel.sum(), mode='full')[:len(box)]
    return np.interp(times, t, smooth)


def correlation(trace, design, keep):
    a, b = detrend(trace[keep]), detrend(design[keep])
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / scale) if scale > 0 else 0.


def infer(times, trace, split):
    end = times[-1] + TR
    train = (times >= times[0] + 10) & (times < split)
    best = (-np.inf, None, None)
    periods = np.arange(136., 157., 2.) if split-times[0] >= 2*146 else [146.]
    for period in sorted(periods, key=lambda p: abs(p-146.)):
        for first in sorted(np.arange(60., 151., 2.), key=lambda t: abs(t-120.)):
            starts = np.arange(first, end, period)
            reg = model(times, starts, 26.)
            r = correlation(trace, reg, train)
            if r > best[0]:
                best = (r, first, period)
    _, first, period = best
    starts = np.arange(first, end, period)
    held = times >= split
    r = correlation(trace, model(times, starts, 26.), held)
    shift_rs = []
    for shift in np.arange(0., period, TR):
        all_events = np.arange(first - 2*period + shift, end + period, period)
        shift_rs.append(correlation(trace, model(times, all_events, 26.), held))
    rank = np.mean(np.asarray(shift_rs) <= r + 1e-12)
    return starts, period, r, rank, len(periods) > 1


def event_curves(trace, times, starts, lo, hi):
    curves, ids = [], []
    for k, onset in enumerate(starts):
        if onset + LAGS[0] < max(lo, times[0]) or onset + LAGS[-1] > min(hi-TR, times[-1]):
            continue
        signal = np.interp(onset + LAGS, times, trace)
        baseline = signal[LAGS < 0].mean()
        if baseline > 0:
            curves.append(100 * (signal / baseline - 1))
            ids.append(k)
    return np.array(curves).reshape(-1, len(LAGS)), np.array(ids, dtype=int)


def mean_effect(curves):
    return float(curves[:, ON].mean()) if len(curves) else np.nan


def finite_text(value):
    return f'{value:+.2f}' if np.isfinite(value) else '—'


def plot(run, trace, times, starts, durations, curves, ids, split, source, lo, hi):
    fig, (a,b) = plt.subplots(2, 1, figsize=(8.5, 4.7), constrained_layout=True)
    a.plot(times, 100 * (trace / np.median(trace) - 1), color='#45545b', lw=.75)
    for s,d in zip(starts, durations):
        a.axvspan(s,s+d, color='#dca144', alpha=.30, lw=0)
    if split is not None:
        a.axvline(split, color='#3b6eab', ls='--', lw=1, label='held-out segment begins')
        a.legend(fontsize=8)
    for left,right in [(times[0],lo), (hi,times[-1]+TR)]:
        if left < right:
            a.axvspan(left,right,color='gray',alpha=.22)
    a.set(xlabel='Seconds from first main acquisition', ylabel='Change from run median (%)',
          title=f'{run}   |   {source}')
    for curve in curves:
        b.plot(LAGS,curve,color='gray',alpha=.32, lw=.65)
    if split is None:
        b.plot(LAGS,curves.mean(0),color='#224e63',lw=2,label=f'mean, {len(curves)} events')
    else:
        for keep,color,name in [(starts[ids]+LAGS[-1]<split,'#94723d','fit half'),
                                (starts[ids]+LAGS[0]>=split,'#2275a7','held-out half')]:
            if keep.any():
                b.plot(LAGS,curves[keep].mean(0),color=color,lw=2,label=f'{name}, {keep.sum()} events')
    b.axvspan(0,durations[0],color='#dca144',alpha=.23,lw=0)
    b.axhline(0,color='black',alpha=.4,lw=.6)
    b.set(xlabel='Seconds from listed onset',ylabel='OB mean change (%)')
    b.legend(fontsize=8)
    fig.savefig(OUTPUT / f'{run}.png', dpi=145)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    curve_rows = []
    for run in RUNS:
        if run == 'SessionR_E16':
            write_csv(OUTPUT / f'{run}.csv', COLUMNS, [])
            rows.append('| SessionR_E16 | No design or conventional time series | — | — | — | — | Unresolved |')
            continue
        data = conventional(run)
        mask = tissue_mask(run, data)
        trace = data[:,mask].mean(axis=1, dtype=np.float64)
        times = (np.arange(len(data)) + start_frame0(run)) * TR
        info = recorded(run, data)
        split = None
        if info is not None:
            starts, durations, source, lo, hi = info
            desc = source
        else:
            lo, hi = float(times[0]), float(times[-1] + TR)
            split = (hi + lo) / 2
            starts, period, r, rank, free_period = infer(times, trace, split)
            durations = np.full(len(starts),26.)
            source = 'inferred periodic fit'
            tag = '' if free_period else ' fixed'
            desc = f'Inferred, first {starts[0]:g} s, cycle {period:g} s{tag}'
        curves, ids = event_curves(trace, times, starts, lo, hi)
        effects = curves[:, ON].mean(axis=1)
        all_effect = mean_effect(curves)
        if split is not None:
            keep = starts[ids] + LAGS[0] >= split
            held = curves[keep]
            ne = len(held)
            usable = ne >= 2 and mean_effect(held) > 0 and (effects[keep] > 0).mean() > .5 and r > 0 and rank >= .8
            confidence = 'inferred provisional' if usable else 'inferred weak'
            validated = 'held-out support' if usable else 'unsupported'
            status = f'{validated}, r={r:+.2f}, phase rank {rank:.0%}'
            held_effect = finite_text(mean_effect(held))
            evidence_count = f'{len(starts)} / {ne}'
        else:
            usable = len(effects) > 0 and all_effect > 0 and (effects > 0).mean() > .5
            confidence = 'archived analysis design'
            validated = 'positive conventional check' if usable else 'weak conventional check'
            status = validated
            held_effect = '—'
            evidence_count = f'{len(starts)} / —'
        plot(run, trace, times, starts, durations, curves, ids, split, source, lo, hi)
        write_csv(OUTPUT / f'{run}.csv', COLUMNS,
                  [(k + 1, f'{s:g}', f'{d:g}', f'{s/TR:g}', source, confidence, validated,
                    f'{hi:g}', f'{lo:g}', f'{hi:g}', '' if split is None else f'{split:g}')
                   for k, (s,d) in enumerate(zip(starts,durations))])
        rows.append(f'| [{run}](onsets/{run}.png) | {desc} | {evidence_count} | {finite_text(all_effect)} | {held_effect} | {sum(effects>0)}/{len(effects)} | {status} |')
        for curve, k in zip(curves,ids):
            piece = 'recorded' if split is None else ('held out' if starts[k]+LAGS[0]>=split else ('fit' if starts[k]+LAGS[-1]<split else 'crosses split'))
            curve_rows.extend((run, k+1, piece, int(l), float(x)) for l,x in zip(LAGS,curve))
        if run == 'female_E36':
            alt = spm_record(folder(run) / 'SPM.mat')
            alt_curves,_ = event_curves(trace, times, alt[0], lo, hi)
            alt_effect = mean_effect(alt_curves)
            alt_pos = sum(alt_curves[:, ON].mean(1) > 0)
            alt_check = f'{alt_effect:+.2f}% over 4–24 s, {alt_pos} of {len(alt_curves)} positive'
    write_csv(OUTPUT / 'event_curves.csv',
              ['run','event','partition','relative_s','ob_change_percent'], curve_rows)
    header = """# Odor timing and conventional-image checks

All CSV times use seconds from the first raw main frame, numbered zero. Fractional frames retain recorded onsets between acquisitions. The model interval is half-open. No staged file provided valve TTL times. The plot links show the continuous conventional OB signal, stimulus windows and individual baseline-normalized events.

| Run and check plot | Design | Listed / held-out complete events | All events, % | Held out, % | Positive / complete | Check |
|---|---|---:|---:|---:|---:|---|
"""
    details = (SCOUT/'scripts/onset_methods.txt').read_text().replace('{alternate}',alt_check)
    (SCOUT / 'onsets.md').write_text(header + '\n'.join(rows) + '\n' + details)
    print('\n'.join(rows))


if __name__ == '__main__':
    main()
