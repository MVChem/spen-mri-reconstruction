"""Build the matched-simulation prior dataset on CPU.

Largest-component Otsu foreground estimates the head-containing extent without
an atlas or anatomical labels. Along world A, count back from its most anterior
voxel centre: 0..4.5 mm by 0.25 mm (frontal), then 5 mm onward by 0.5 mm
(anchor). A fixed midline from the foreground's R bounds centres each volume.
The dorsal surface is the largest S of foreground voxels intersecting the
prescribed coronal plane. We use the full NIfTI affine for oblique source data.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from zipfile import BadZipFile

# Keep independent dataset builders and smoke processes within the CPU budget.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.environ.get("SPEN_DATA", "spen_data"), 'ob_fmri/prior_ft/.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

ROOT = Path(os.environ.get("SPEN_DATA", "spen_data"))
PUBLIC = ROOT / 'data/public_mouse'
CLASSICAL = ROOT / 'ob_fmri/classical'
OUT = ROOT / 'ob_fmri/prior_ft/data/stage1'
SOURCES = {'ds002868': 16, 'ds005186': 16, 'ds005236': 59, 'ds006663': 138}
APPEARANCE = {'female_E26': 'C', 'female_E28': 'C', 'PEA_E29': 'D',
              'PEA_E30': 'D', 'SessionR_E14': 'E', 'SessionR_E16': 'E'}
GRIDS = {'N': (64, 128, .125, .125), 'T': (70, 96, .1071, .1083),
         'T_E': (70, 96, .1071, .125)}
QUANTILES = np.linspace(0., 1., 257)


def sha256(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def normalize(data):
    p995 = np.quantile(data, .995)
    assert np.isfinite(p995) and p995 > 0
    return np.clip(data / p995, 0, 1)


def foreground(image):
    labels, count = ndimage.label(image > threshold_otsu(image))
    assert count
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return ndimage.binary_fill_holes(labels == largest)


def appearance_pool():
    pool, fits = {}, {}
    assert set(APPEARANCE.values()) == {'C', 'D', 'E'}
    for run, subject in APPEARANCE.items():
        path = CLASSICAL / run / 'series.npz'
        while True:
            try:
                # The producer writes this manifest after closing the run archive.
                source = json.loads((path.parent / 'manifest.json').read_text())
                assert source['run'] == run and not source['diffusion_prior_used']
                with np.load(path) as z:
                    mean = z['poly_tikhonov_nc'].mean(axis=0, dtype=np.float64)
                break
            except (FileNotFoundError, BadZipFile, EOFError, json.JSONDecodeError):
                print('Awaiting classical input', path, flush=True)
                time.sleep(30)
        tissue = foreground(mean)
        rows = np.flatnonzero(tissue.sum(axis=1) >= 5)
        upper = np.array([np.quantile(mean[i, tissue[i]], .90) for i in rows])
        pe_mm = GRIDS['N' if subject == 'C' else 'T'][2]
        slope = np.polyfit(rows * pe_mm, np.log(upper), 1)[0]
        # d increases away from the coil. This fit determines its native PE edge.
        assert np.isfinite(slope) and slope != 0
        histogram = np.quantile(mean[tissue], QUANTILES)
        fits[run] = dict(subject=subject, file=str(path), file_sha256=sha256(path),
                         mean_sha256=hashlib.sha256(mean.tobytes()).hexdigest(),
                         L_mm=float(1 / abs(slope)), log_slope_per_mm=float(slope),
                         coil_edge='low' if slope < 0 else 'high', fit_pe_rows=rows.tolist(),
                         row_p90=upper.tolist(), tissue_quantiles=histogram.tolist())
        pool[run] = mean
    assert len({f['coil_edge'] for f in fits.values()}) == 1, 'Inconsistent native PE convention'
    return pool, fits


def anatomy_files():
    files = []
    for dataset, expected in SOURCES.items():
        paths = sorted((PUBLIC / dataset).glob('sub-*/**/anat/*_T2w.nii.gz'))
        if dataset in ('ds002868', 'ds006663'):
            paths = [p for p in paths if '_acq-RARE_' in p.name]
        assert len(paths) == expected, (dataset, len(paths), expected)
        for path in paths:
            label = path.name.split('_')[0]
            group = 'ds005186+ds005236' if dataset in ('ds005186', 'ds005236') else dataset
            files.append((dataset, group + '/' + label, path))
    return files


def load_anatomy(path):
    img = nib.as_closest_canonical(nib.load(path))
    assert nib.aff2axcodes(img.affine) == ('R', 'A', 'S')
    # Claude fix (QC banding): drop the oblique rotation so world-coronal planes are the
    # acquired planes, as the original rodent-prior builder did. Interpolating across
    # 0.9-mm slices along a tilted plane produced horizontal stripes.
    deoblique = np.diag([*nib.affines.voxel_sizes(img.affine), 1.])
    deoblique[:3, 3] = img.affine[:3, 3]
    img = nib.Nifti1Image(np.asanyarray(img.dataobj), deoblique, img.header)
    assert img.header.get_xyzt_units()[0] == 'mm'
    mag = np.maximum(img.get_fdata(dtype=np.float32), 0)
    assert mag.ndim == 3 and np.isfinite(mag).all()
    mask = foreground(mag)
    xyz = nib.affines.apply_affine(img.affine, np.column_stack(np.where(mask)))
    xyz = xyz[np.argsort(xyz[:, 1])]
    return mag, mask, img.affine, xyz


def plane_positions(xyz, slice_centres=None):
    anterior = xyz[-1, 1]
    span = anterior - xyz[0, 1]
    if slice_centres is not None:
        # Thick acquired slices (>= 0.8 mm): use each acquired slice once, no inter-slice mixing.
        for a in sorted(slice_centres, reverse=True):
            dist = anterior - a
            if -1e-6 <= dist <= span + 1e-6:
                yield a, 'frontal' if dist <= 4.5 else 'anchor'
        return
    for dist in np.arange(0, span + 1e-8, .25):
        if dist <= 4.5:
            yield anterior - dist, 'frontal'
        elif (dist * 2).is_integer():
            yield anterior - dist, 'anchor'


def shape_and_spacing(variant):
    h, w, pe, ro = GRIDS[variant]
    return (h, w), (pe, ro)


def render(mag, mask, inv_affine, world_a, midline, dorsal, variant, fits, rng, slab_half=.35):
    (h, w), (pe, ro) = shape_and_spacing(variant)
    centre = midline + rng.uniform(-.5, .5)
    clearance = rng.uniform(.5, 1.5)
    first_r = centre - (w - 1) * ro / 2
    # Render low-PE coil first, in world R/A/S. Pixel centres lie half a
    # pixel inside the outer FOV. Slab quadrature uses 8 equal midpoints.
    origin = np.array([first_r, world_a - slab_half, dorsal + clearance - pe / 2])
    axes = np.array([[0., 0., ro], [0., 2 * slab_half / 7, 0.], [-pe, 0., 0.]])
    matrix = inv_affine[:3, :3] @ axes
    offset = nib.affines.apply_affine(inv_affine, origin)
    if slab_half == 0:
        # Acquired-slice sampling: snap to the exact slice index (float error put the
        # last slice just outside the volume and rendered it blank).
        offset[1] = np.round(offset[1])
    samples = ndimage.affine_transform(mag, matrix, offset, (h, 8, w),
                                       order=1, mode='constant', prefilter=False)
    slab = samples.mean(axis=1)
    ref_run = None
    decay = rng.uniform(.7 * min(f['L_mm'] for f in fits.values()),
                        1.4 * max(f['L_mm'] for f in fits.values()))
    depth = (np.arange(h) + .5) * pe
    slab *= np.exp(-depth[:, None] / decay)
    if rng.random() < .5:
        ref_run = rng.choice(list(fits))
        # Match tissue in the slab. Keep the surrounding magnitude on the same
        # intensity scale without extrapolating a tissue quantile into air.
        sampled_mask = ndimage.affine_transform(mask, matrix, offset, (h, 8, w),
                                                order=0, mode='constant', prefilter=False)
        tissue = sampled_mask.any(axis=1) & (slab > 0)
        if not tissue.any():
            # An oblique tip may contribute intensity via interpolation without a
            # foreground voxel centre landing on the coarser destination grid.
            tissue = foreground(slab)
        source = np.quantile(slab[tissue], QUANTILES)
        target = np.asarray(fits[ref_run]['tissue_quantiles'])
        gain = target[len(target) // 2] / source[len(source) // 2]
        source, unique = np.unique(source, return_index=True)
        matched = np.interp(slab, source, target[unique])
        # Feather the inner one-pixel rim to avoid a contrast step at the mask edge.
        blend = np.minimum(1., ndimage.distance_transform_edt(tissue) / 2.)
        slab = blend * matched + (1. - blend) * slab * gain
    slab = normalize(slab)
    if next(iter(fits.values()))['coil_edge'] == 'high':
        slab = slab[::-1]
    if variant != 'N':
        slab = np.pad(slab, ((1, 1), (0, 0)), mode='reflect')
    return slab.astype(np.float16), dict(ro_centre_mm=float(centre), dorsal_mm=float(dorsal),
        clearance_mm=float(clearance), pe_spacing_mm=pe, ro_spacing_mm=ro, L_mm=float(decay),
        histogram_reference=ref_run)


def sagittal_qc(mag, affine, midline, xyz, positions, ax, title):
    amin, smin = xyz[:, 1:].min(0) - .8
    amax, smax = xyz[:, 1:].max(0) + .8
    av, sv = np.meshgrid(np.linspace(amin, amax, 200), np.linspace(smin, smax, 180))
    world = np.stack([np.full_like(av, midline), av, sv], axis=-1)
    coords = nib.affines.apply_affine(np.linalg.inv(affine), world)
    view = ndimage.map_coordinates(mag, coords.transpose(2, 0, 1), order=1)
    ax.imshow(normalize(view), origin='lower', cmap='gray', extent=[amin, amax, smin, smax])
    for a, name in positions:
        ax.axvline(a, color='#ff7447' if name == 'frontal' else '#44bccc', alpha=.55, lw=.55)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('A (mm)')
    ax.set_ylabel('S (mm)')


def reference_for_qc(mean, source, geom):
    if geom == 'T':
        return np.pad(normalize(mean), ((1, 1), (0, 0)), mode='reflect')
    if mean.shape == GRIDS['N'][:2]:
        return normalize(mean)
    # Geometry N exists only in C. Resample D and E references for the QC panel,
    # centering both physical FOVs, and label the changed grids explicitly.
    h, w, pe, ro = GRIDS['N']
    src = GRIDS['T_E' if source.startswith('SessionR') else 'T']
    scale = np.array([pe / src[2], ro / src[3]])
    offset = (np.array(mean.shape) - 1 - scale * (np.array([h, w]) - 1)) / 2
    return normalize(ndimage.affine_transform(mean, np.diag(scale), offset, (h, w), order=1))


def example_qc(out, geom, means, records, rng):
    data = np.load(out / f'geom{geom}_train.npy', mmap_mode='r')
    rows = [rec for rec in records if rec['geometry'] == geom and rec['split'] == 'train']
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(8, 8, hspace=.40, wspace=.04)
    for i, index in enumerate(rng.choice(len(data), 48, replace=False)):
        rec = rows[index]
        ax = fig.add_subplot(gs[i // 8, i % 8])
        ax.imshow(data[index], cmap='gray', origin='lower', vmin=0, vmax=1)
        ax.set_title(f"{rec['dataset']} · {rec['set']}", fontsize=6)
        ax.axis('off')
    names = (['female_E26', 'female_E28', 'PEA_E29', 'SessionR_E14'] if geom == 'N'
             else ['PEA_E29', 'PEA_E30', 'SessionR_E14', 'SessionR_E16'])
    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[6:, 2*i:2*i+2])
        ax.imshow(reference_for_qc(means[name], name, geom), origin='lower', cmap='gray', vmin=0, vmax=1)
        label = ' · resliced to N' if geom == 'N' and means[name].shape[0] != 64 else ' · native'
        ax.set_title(name + label, fontsize=9)
        ax.axis('off')
    fig.suptitle(f'Geometry {geom} · training examples and classical temporal means · low PE at bottom')
    fig.savefig(out / f'qc_examples_{geom}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def build(out, seed):
    rng = np.random.default_rng(seed)
    files = anatomy_files()
    subjects = sorted({subject for _, subject, _ in files})
    val = set(rng.permutation(subjects)[:round(.1 * len(subjects))])
    train = set(subjects) - val
    assert not train & val and {'A', 'B', 'C', 'D', 'E'}.isdisjoint(subjects)
    means, fits = appearance_pool()
    fig, axs = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
    qc_files = set()
    for dataset, n in zip(SOURCES, [1, 1, 2, 2]):
        available = [p for ds, _, p in files if ds == dataset]
        qc_files.update(available[len(available) * i // (n + 1)] for i in range(1, n + 1))
    qc_axes = iter(axs.flat)
    counts, totals, records = Counter(), Counter(), []
    shapes = {'N': (64, 128), 'T': (72, 96)}
    sources = []
    with ExitStack() as stack:
        streams = {(g, part): stack.enter_context((out / f'{g}_{part}.raw').open('wb'))
                   for g in shapes for part in ('train', 'val')}
        for num, (dataset, subject, path) in enumerate(files):
            part = 'val' if subject in val else 'train'
            mag, mask, affine, xyz = load_anatomy(path)
            inv_affine = np.linalg.inv(affine)
            midline = (xyz[:, 0].min() + xyz[:, 0].max()) / 2
            half_a = abs(affine[1, :3]).sum() / 2
            thick = nib.affines.voxel_sizes(affine)[1] >= .8
            centres = nib.affines.apply_affine(affine, np.column_stack(
                [np.zeros(mag.shape[1]), np.arange(mag.shape[1]), np.zeros(mag.shape[1])]))[:, 1] if thick else None
            if thick:
                per_slice = mask.sum(axis=(0, 2))
                centres = centres[per_slice >= .05 * per_slice.max()]
            positions = list(plane_positions(xyz, centres))
            file_sha = sha256(path)
            source = dict(dataset=dataset, subject=subject, file=str(path.relative_to(PUBLIC)),
                          file_sha256=file_sha, split=part, a_extent_mm=xyz[[0, -1], 1].tolist())
            sources.append(source)
            if path in qc_files:
                sagittal_qc(mag, affine, midline, xyz, positions, next(qc_axes),
                            dataset + ' · ' + path.name.split('_T2w')[0])
            src_ro, _, src_pe = nib.affines.voxel_sizes(affine)
            filtered = {}
            for variant, (_, _, pe, ro) in GRIDS.items():
                sigma = (.4 * max(0., ro / src_ro - 1), 0., .4 * max(0., pe / src_pe - 1))
                filtered[variant] = ndimage.gaussian_filter(mag, sigma) if any(sigma) else mag
            for a, region in positions:
                lo, hi = np.searchsorted(xyz[:, 1], [a - half_a - 1e-8, a + half_a + 1e-8])
                assert hi > lo, (source, a)
                dorsal = xyz[lo:hi, 2].max()
                for geom in shapes:
                    variant = 'T_E' if geom == 'T' and rng.random() < .25 else geom
                    img, settings = render(filtered[variant], mask, inv_affine, a, midline,
                                           dorsal, variant, fits, rng, slab_half=0. if thick else .35)
                    img.tofile(streams[geom, part])
                    weight = 3 if region == 'frontal' else 1
                    records.append(dict(dataset=dataset, subject=subject, file=source['file'],
                                        file_sha256=file_sha, a_mm=float(a), set=region,
                                        geometry=geom, split=part, index=counts[geom, part],
                                        weight=weight, **settings))
                    totals[subject, geom] += weight
                    counts[geom, part] += 1
            if (num + 1) % 20 == 0:
                print(f'Built {num+1}/{len(files)} volumes', flush=True)
    for rec in records:
        rec['weight'] /= totals[rec['subject'], rec['geometry']]
    arr_meta = {}
    for (geom, part), count in counts.items():
        raw_file = out / f'{geom}_{part}.raw'
        vals = np.memmap(raw_file, mode='r', dtype='float16', shape=(count, *shapes[geom]))
        dest = out / f'geom{geom}_{part}.npy'
        np.save(dest, vals, allow_pickle=False)
        arr_meta[dest.name] = dict(shape=list(vals.shape), dtype='float16', sha256=sha256(dest))
        del vals
        raw_file.unlink()
    for geom in shapes:
        for part, expected in [('train', train), ('val', val)]:
            weights = defaultdict(float)
            for rec in records:
                if (rec['geometry'], rec['split']) == (geom, part):
                    weights[rec['subject']] += rec['weight']
            assert set(weights) == expected and np.allclose(list(weights.values()), 1)
    fig.suptitle('World-coronal sampling across the foreground extent · orange = frontal, blue = anchor')
    fig.savefig(out / 'qc_planes.png', dpi=135)
    plt.close(fig)
    for geom in shapes:
        example_qc(out, geom, means, records, rng)
    manifest = dict(stage=1, seed=seed, subjects=subjects, train_subjects=sorted(train),
                    val_subjects=sorted(val), fmri_frame_subjects=[],
                    appearance_subjects=sorted({f['subject'] for f in fits.values()}),
                    appearance_key='poly_tikhonov_nc temporal mean',
                    appearance_quantile_probabilities=QUANTILES.tolist(), appearance=fits,
                    coil_edge=next(iter(fits.values()))['coil_edge'],
                    native_display='row zero at bottom; functional.registration reverses scanner PE',
                    subject_grouping='ds005186 and ds005236 use the shared BIDS subject label',
                    source_root=str(PUBLIC), sources=sources, arrays=arr_meta, records=records)
    assert not manifest['fmri_frame_subjects'] and set(manifest['appearance_subjects']) == {'C', 'D', 'E'}
    (out / 'manifest.json').write_text(json.dumps(manifest, allow_nan=False, separators=(',', ':'))+'\n')
    print(json.dumps(dict(arrays=arr_meta, coil_edge=manifest['coil_edge'],
                          L_mm={k: f['L_mm'] for k, f in fits.items()}), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seed', type=int, default=73)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.stage1-') as staging:
        temp = Path(staging)
        build(temp, args.seed)
        for path in sorted(temp.iterdir(), key=lambda p: p.name == 'manifest.json'):
            path.replace(args.out / path.name)


if __name__ == '__main__':
    main()
