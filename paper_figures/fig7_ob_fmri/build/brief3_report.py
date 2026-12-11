"""Report the eight-pixel grid diagnostic, detection endpoints and Brief 2 regression."""
import csv
from itertools import zip_longest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
BASELINE = HERE / 'archive/drafts_v1_261210/csv'
METHOD = dict(conventional='Conventional', inva='InvA', tikhonov='Tikhonov', diffusion='Proposed')
ARM = dict(fixed='fixed', per_frame_seed='seed/frame')


def grid_measure(tsnr, mask, offset):
    """Fold native voxels into denoiser coordinates and examine the two axial frequencies."""
    grid = 8
    pe, ro = np.nonzero(mask)
    values = tsnr[mask]
    phase = (pe + offset[0]) % grid * grid + (ro + offset[1]) % grid
    counts = np.bincount(phase, minlength=grid**2).reshape(grid, grid)
    sums = np.bincount(phase, weights=values, minlength=grid**2).reshape(grid, grid)
    means = np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan))
    # Normalize the local background estimate by mask support to avoid a dark rim.
    weighted = np.where(mask, tsnr, 0)
    weight = gaussian_filter(mask.astype(float), sigma=4, mode='constant')
    local_mean = gaussian_filter(weighted, sigma=4, mode='constant')[mask] / weight[mask]
    highpass = values - local_mean
    field = np.zeros_like(weighted)
    field[mask] = highpass - highpass.mean()
    fft_shape = tuple((n + grid - 1) // grid * grid for n in mask.shape)
    power = abs(np.fft.fft2(field, s=fft_shape, axes=(0, 1)) / len(values)) ** 2
    result = dict(input_offset_pe_ro=offset, tissue_mean=float(values.mean()),
                  phase_counts=counts.tolist(), fft_shape_pe_ro=fft_shape,
                  phase_mean_tsnr=[[float(x) if np.isfinite(x) else None for x in row] for row in means])
    for axis, name in enumerate(('pe', 'ro')):
        # Edge phase is the denoiser index of the second voxel in an adjacent pair.
        arr, inside = np.moveaxis(tsnr, axis, 0), np.moveaxis(mask, axis, 0)
        pair = inside[1:] & inside[:-1]
        seam = ((np.arange(1, len(arr)) + offset[axis]) % grid == 0)[:, None]
        jumps = abs(np.diff(arr, axis=0))
        seam_mean, interior_mean = jumps[pair & seam].mean(), jumps[pair & ~seam].mean()
        line = power[:, 0] if name == 'pe' else power[0, :]
        k = fft_shape[axis] // grid
        flank = max(line[k-1], line[k+1])
        result[name] = dict(seam_mean_jump=float(seam_mean), interior_mean_jump=float(interior_mean),
                            seam_jump_ratio=float(seam_mean/interior_mean) if interior_mean else None,
                            power_below=float(line[k-1]), power_at_eighth=float(line[k]),
                            power_above=float(line[k+1]),
                            ratio_to_stronger_neighbor=float(line[k]/flank) if flank else None)
    return result


def grid_diagnostic(rows, folder):
    details = []
    maps = {}
    for row in rows:
        run, arm = row['run'], row['arm']
        record = dict(run=run, arm=arm, status=row['status'])
        if row['status'] == 'complete':
            with np.load(row['maps']) as d:
                mask, tsnr = d['mask'], d['tsnr']
            maps[run, arm] = mask, tsnr
            # Neutral39 display column j comes from native column j+1.
            # TMT native row i comes from padded denoiser row i+1.
            offset = [0, 1] if run == 'Neutral39' else [1, 0]
            record.update(grid_measure(tsnr, mask, offset))
        details.append(record)
    png = folder / 'tsnr_grid.png'
    draw_grid(details, maps, png)
    return dict(period_px=8, background_sigma_px=4, png=str(png), rows=details)


def draw_grid(details, maps, png):
    order = [(run, arm) for run in ('TMT_E9', 'Neutral39') for arm in ARM]
    index = {(r['run'], r['arm']): r for r in details}
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 3.4), layout='constrained',
                            gridspec_kw=dict(height_ratios=[1.15, 1]))
    folded = {k: 100 * (np.asarray(index[k]['phase_mean_tsnr'], dtype=float) / index[k]['tissue_mean'] - 1)
              for k in maps}
    limit = max(5, 5 * np.ceil(max((np.nanmax(np.abs(m)) for m in folded.values()), default=0) / 5))
    last = [None, None]
    for col, key in enumerate(order):
        run, arm = key
        top, bottom = axes[:, col]
        top.set_title(f"{run.replace('_', ' ')} · {ARM[arm]}", fontsize=9)
        for ax in (top, bottom):
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        if key not in maps:
            state = index.get(key, {}).get('status', 'pending')
            for ax in (top, bottom):
                ax.set_facecolor('#f4f3ef')
                ax.text(.5, .5, state, transform=ax.transAxes, ha='center', va='center',
                        color='#635f59', fontsize=9)
            continue
        mask, tsnr = maps[key]
        py, px = np.where(mask)
        dy, dx = index[key]['input_offset_pe_ro']
        last[0] = top.imshow(np.ma.masked_where(~mask, tsnr), cmap='viridis', vmin=0, vmax=50,
                             interpolation='nearest', origin='lower')
        for start, end, delta, line in ((py.min(), py.max(), dy, top.axhline),
                                       (px.min(), px.max(), dx, top.axvline)):
            for edge in range(start - (start + delta) % 8, end + 1, 8):
                line(edge - .5, color='0.35', lw=.5, ls=':', alpha=.85)
        top.set(xlim=(px.min()-1.5, px.max()+1.5), ylim=(py.min()-1.5, py.max()+1.5))
        last[1] = bottom.imshow(folded[key], origin='lower', cmap='RdBu_r', vmin=-limit,
                                vmax=limit, interpolation='nearest')
        bottom.set(xticks=[0, 7], yticks=[0, 7], xlabel='RO phase')
        bottom.tick_params(length=0, labelsize=7, pad=1)
        bottom.xaxis.label.set_size(8)
    axes[1, 0].set_ylabel('PE phase', fontsize=8)
    for row, label in enumerate(('Tissue tSNR', 'Deviation (%)')):
        if last[row] is not None:
            bar = fig.colorbar(last[row], ax=list(axes[row]), shrink=.87, aspect=16, pad=.016)
            bar.set_label(label, fontsize=8)
            bar.ax.tick_params(labelsize=7)
    fig.savefig(png, dpi=150)
    plt.close(fig)


def compare_tables(folder):
    """Check every original column, including maps, event samples and historical seed rows."""
    summary = {}
    for prior in sorted(BASELINE.glob('*.csv')):
        path = folder / 'csv' / prior.name
        if not path.exists():
            summary[prior.stem] = dict(differences=['Current table missing'])
            continue
        with prior.open(newline='') as old, path.open(newline='') as new:
            expected, observed = csv.DictReader(old), csv.DictReader(new)
            fields = expected.fieldnames
            if prior.stem == 'seed':
                observed = (r for r in observed if r['run'] == 'Neutral39')
            bad, first, n = 0, [], 0
            for n, (a, b) in enumerate(zip_longest(expected, observed), 1):
                changed = (['row count'] if a is None or b is None else
                           [f for f in fields if a[f] != b.get(f)])
                if changed:
                    bad += 1
                    if bad <= 3:
                        first.append(f"row {n} ({', '.join(changed)})")
            summary[prior.stem] = dict(rows=n, differing_rows=bad, differences=first)
    return summary


def display(x, digits=2):
    return '—' if x is None else f'{x:.{digits}f}'


def update_report(result, folder):
    grid = grid_diagnostic(result['controls']['seed'], folder)
    result['grid_diagnostic'] = grid
    checks = compare_tables(folder)
    result['brief2_regression'] = dict(reference='archive/drafts_v1_261210/csv', tables=checks)
    mismatches = [f"{k} ({', '.join(v['differences'])})" for k, v in checks.items() if v['differences']]
    state = result['gate']['status']
    passed = sum(r['status'] == 'pass' for r in result['gate']['items'])
    ranges = ', '.join(f"{k.replace('_',' ')} 0–{v[1]}"
                       for k, v in result['parameters']['threshold_t_display'].items())
    power = result['power']
    e9 = {r['method']: r for r in power if r['run'] == 'TMT_E9'
          and r['arm'] == 'fixed' and r['status'] == 'complete'}
    takeaway = ''
    if 'diffusion' in e9 and 'inva' in e9 and 'conventional' in e9:
        metrics = result['runs']['TMT_E9']['methods']
        snr_ratio = metrics['diffusion']['tsnr_median'] / metrics['inva']['tsnr_median']
        takeaway = (f"In E9, median tissue t increased from {e9['conventional']['t_median']:.2f} "
                    f"with conventional reconstruction to {e9['inva']['t_median']:.2f} with InvA "
                    f"and {e9['diffusion']['t_median']:.2f} with the proposed method. The proposed "
                    f"gain over InvA was {e9['diffusion']['t_ratio_vs_inva']-1:.1%} in median t "
                    f"and {snr_ratio-1:.0%} in median tSNR.")
    lines = [
        '# Figure 7 · seed control and detection power',
        f"Functional reproduction gate **{state.upper()}** ({passed}/{len(result['gate']['items'])} checks). "
        "Both main drafts now show the signed tissue odor t statistic and the seed comparison. "
        f"The BH overlays share a range within each run ({ranges}). "
        "The prefix curves and residual tSNR appear on the second supplementary page.",
        '## Detection endpoints',
        takeaway,
        'Signed t summaries include every frozen tissue voxel. Ratios divide median t by the '
        'indicated method’s median in the same run. Residual tSNR uses the temporal mean of the '
        'smoothed GLM input divided by its sample SD after OLS removal of task and drift, before '
        'AR(1) whitening. Counts are positive voxels at two-sided BH q ≤ 0.05. '
        'The primary Neutral39 rows use the Fig. 6 archive. Its seed comparison uses the '
        'backend-matched J1 fixed arm. [Power table](csv/power.csv) · [Paired seed controls](csv/seed.csv)',
        '| Run | Method | Median t [Q1, Q3] | / InvA | / conv. | Residual tSNR | Active |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for run in result['runs']:
        for r in (x for x in power if x['run'] == run):
            method = METHOD[r['method']] + (' · seed/frame' if r['arm'] == 'per_frame_seed' else '')
            cells = ([f"{r['t_median']:.2f} [{r['t_q25']:.2f}, {r['t_q75']:.2f}]",
                      display(r['t_ratio_vs_inva']), display(r['t_ratio_vs_conventional']),
                      display(r['residual_tsnr_median'], 1), str(r['active_voxels'])]
                     if r['status'] == 'complete' else [r['status'], '—', '—', '—', '—'])
            lines.append('| ' + ' | '.join([run.replace('_', ' '), method, *cells]) + ' |')
    lines += [
        '## Eight-pixel grid',
        'The upper row shows tissue tSNR with dotted lines at denoiser cell boundaries. The lower '
        'row averages tSNR by the two denoiser coordinates modulo eight and gives its percent '
        'deviation from the mean across tissue. E9 includes the mirrored '
        'PE row in its phase origin. Neutral39 accounts for the one-column RO alignment shift.',
        '![Tissue tSNR and eight-by-eight phase averages](tsnr_grid.png)',
        'Fourier values compare axial power at exactly 1/8 cycle per pixel with the stronger of its '
        'two adjacent bins. A ratio above one marks a local maximum. Before the 2-D transform, '
        'we subtracted a mask-normalized Gaussian background (σ = 4 px), centered within tissue, '
        'set the exterior to zero and extended each dimension to the next multiple of eight if needed. '
        'Seam ratios compare the mean absolute difference between adjacent tissue voxels across '
        'cell boundaries with the mean across the remaining pairs.',
        '| Run | Proposed arm | Fourier PE / neighbor | Fourier RO / neighbor | PE seam ratio | RO seam ratio |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for r in grid['rows']:
        values = ([display(r[a][field]) for field in ('ratio_to_stronger_neighbor','seam_jump_ratio')
                   for a in ('pe','ro')] if r['status'] == 'complete' else [r['status'], '—', '—', '—'])
        lines.append('| ' + ' | '.join([r['run'].replace('_',' '), ARM[r['arm']], *values]) + ' |')
    fixed = next((r for r in grid['rows'] if (r['run'],r['arm'],r['status']) ==
                  ('TMT_E9','fixed','complete')), None)
    if fixed:
        evidence = [nm.upper() for nm in ('pe','ro') if fixed[nm]['ratio_to_stronger_neighbor'] > 1
                    and fixed[nm]['seam_jump_ratio'] > 1]
        if evidence:
            lines.append('In fixed-seed E9, ' + ' and '.join(evidence) +
                         ' shows both a spectral peak at the grid frequency and larger steps across '
                         'cell boundaries. The evidence for a grid component is directional.')
    neutral = [r for r in grid['rows'] if r['run'] == 'Neutral39' and r['status'] == 'complete']
    if len(neutral) == 2 and all(r[a]['ratio_to_stronger_neighbor'] > 1 and
                                r[a]['seam_jump_ratio'] > 1 for r in neutral for a in ('pe','ro')):
        lines.append('Neutral39 shows the grid signature in both directions with either seed policy. '
                     'These whole-tissue measurements cannot assign a cause to individual patches.')
    audit = result['controls']['seed_provenance']
    verification = (f"Both source digests and the single guard change on line {audit['guard_line']} "
                    "were verified." if audit['verified'] else "Source verification failed.")
    lines += ['## Provenance and regression',
              'The seed comparison requires matching backend, observation, calibration and boundary. '
              'Worker hashes must match or form the directed fixed-to-seed pair '
              f"`9ca78c7e…` → `df582513…`. {verification} [Verification and full hashes](results.json)",
              (f"All existing columns of the {len(checks)} archived CSV tables matched exactly, including "
               'the gate, tSNR, responses, active voxels, injection and boundary controls, shifted '
               'onsets and both original Neutral39 seed rows.' if not mismatches else
               'Differences from the archived columns: ' + ', '.join(mismatches) + '.'),
              'An isolated CPU fixture used identical E9 images in both arms to test the completed '
              'comparison, figures and text. The allowed worker update passed, the signed maps '
              'correlated at 1 and all paired log-ratio quantiles were zero. Separate checks '
              'rejected reversed or unrecognized worker pairs and mismatched acquisition provenance.',
              '## Open items']
    e9_missing = any(r['run'] == 'TMT_E9' and r['arm'] == 'per_frame_seed'
                     and r['status'] == 'pending' for r in grid['rows'])
    if e9_missing:
        lines.append('The TMT E9 per-frame seed export is pending. Its measurements, plots and '
                     'manuscript sentence will fill in when the completed product passes the provenance checks.')
    other = [msg for msg in result['missing'] if not (e9_missing and msg.startswith('TMT_E9/per_frame_seed: awaiting product'))]
    lines.extend(other)
    if not result['missing']:
        lines.append('All requested product arms have completed.')
    lines += ['After the E9 seed job, regenerate the analysis, figures, manuscript text and this report.',
              f'```bash\ncd {HERE} && ./analyze_all.sh\n```']
    # Keep Markdown table rows together and separate all prose paragraphs.
    body = ''
    for line in filter(None, lines):
        body += ('\n' if line.startswith('|') and body.rstrip().endswith('|') else '\n\n') + line
    (folder / 'report_brief3.md').write_text(body.lstrip() + '\n')
