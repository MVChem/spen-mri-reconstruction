"""Load the staged OB series in time, PE-row, RO-column order."""
import os
from pathlib import Path
import re

import nibabel as nib
import numpy as np
from scipy.io import loadmat

SCOUT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.path.join(os.environ.get("SPEN_DATA", "spen_data"), 'ob_fmri'))
DATA = SCRATCH.parent / 'data'
OB = DATA / 'ob_raw/01_OB_fMRI'
N39 = DATA / 'neutral39_bundle/extracted/figure_data'
FOLDERS = dict(female='femaledata', TMT='TMT_20210620', PEA='PEA_20210803',
               SessionR='SessionR_20230501', B0='B0_20200625')
RUNS = ('female_E26', 'female_E28', 'female_E36', 'TMT_E8', 'TMT_E9',
        'PEA_E29', 'PEA_E30', 'SessionR_E14', 'SessionR_E15', 'SessionR_E16',
        'SessionR_E18', 'Neutral39')


def folder(run):
    group, scan = run.split('_E')
    return OB / FOLDERS[group] / scan


def param(path, key):
    match = re.search(r'^##\$' + re.escape(key) + r'=(.*?)(?=^##|^\$\$|\Z)',
                      path.read_text(errors='replace'), re.M | re.S)
    if not match:
        raise KeyError((path, key))
    value = match[1].strip()
    return re.sub(r'^\(.*?\)\s*', '', value, count=1)


def nums(path, key):
    return np.fromstring(param(path, key), sep=' ')


def pdata(scan):
    """Read actual physical frames. SPEN preview files often contain only one repetition."""
    d = scan / 'pdata/1'
    h = d / 'visu_pars'
    shape = tuple(nums(h, 'VisuCoreSize').astype(int)[::-1])
    types = {'_16BIT_SGN_INT':'i2', '_32BIT_SGN_INT':'i4', '_32BIT_FLOAT':'f4'}
    endian = {'littleEndian':'<', 'bigEndian':'>'}[param(h, 'VisuCoreByteOrder')]
    a = np.fromfile(d / '2dseq', dtype=endian + types[param(h, 'VisuCoreWordType')]).reshape(-1, *shape)
    frames = len(a)
    broadcast = (-1,) + (1,) * len(shape)
    scale = nums(h, 'VisuCoreDataSlope')[:frames].reshape(broadcast)
    offset = nums(h, 'VisuCoreDataOffs')[:frames].reshape(broadcast)
    return a.astype(np.float32) * scale.astype(np.float32) + offset.astype(np.float32)


def start_frame0(run):
    return 2 if run == 'Neutral39' else 0


def conventional(run):
    if run == 'Neutral39':
        p = N39 / 'reconstructions/reference/conventional_primary_695.nii'
        return np.moveaxis(nib.load(p).get_fdata(dtype=np.float32)[:,:,0,:], -1, 0)
    d = folder(run)
    reps = int(param(d / 'method', 'PVM_NRepetitions'))
    mat = d / 'ProcessImag_withMask0.mat'
    if mat.exists():
        a = loadmat(mat, variable_names=['TempSRdata0'])['TempSRdata0']
        if a.shape[-1] != 2 * reps:
            raise ValueError(f'Unexpected collaborator time dimension: {mat} {a.shape}')
        return np.ascontiguousarray(abs(a[:,:,0,:reps]).transpose(2,0,1), dtype=np.float32)
    a = pdata(d)
    if len(a) != reps:
        raise ValueError(f'{run} has {len(a)} stored planes for {reps} repetitions; no conventional time series')
    return a


def inva_neutral():
    p = N39 / 'reconstructions/exports/matched_phase_InvA_original_scale_700.nii'
    img = nib.load(p).get_fdata(dtype=np.float32)
    # The collaborator's fixed integer shift. Match all 695 available conventional frames.
    aligned = np.pad(img[:,1:,0,2:697], ((0,0),(0,1),(0,0)))
    return np.moveaxis(aligned, -1, 0)


# Generous OB boxes placed on conventional temporal means before inspecting time courses.
# Coordinates are inclusive in the delivered (row, column) arrays.
BOXES = {'female_E26':(9,37,41,77), 'female_E28':(8,37,42,77),
         'female_E36':(0,31,41,78), 'TMT_E8':(17,50,29,70), 'TMT_E9':(18,51,29,70),
         'PEA_E29':(11,45,21,62), 'PEA_E30':(11,45,21,62),
         'SessionR_E14':(18,56,21,56), 'SessionR_E15':(15,51,24,56),
         'SessionR_E16':(16,53,23,58), 'SessionR_E18':(4,22,1,19),
         'Neutral39':(20,48,40,76)}


def tissue_mask(run, series):
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    mean = series.mean(axis=0) if series.ndim == 3 else series
    y0, y1, x0, x1 = BOXES[run]
    crop = ndimage.gaussian_filter(mean, 0.8)[y0:y1+1,x0:x1+1]
    cut = threshold_otsu(crop) * 0.78
    regions, n = ndimage.label(crop > cut)
    if not n:
        raise ValueError(f'Empty anatomical mask in {run}')
    inside = regions == (1 + np.argmax(np.bincount(regions.ravel())[1:]))
    mask = np.zeros(mean.shape, bool)
    mask[y0:y1+1,x0:x1+1] = ndimage.binary_fill_holes(inside)
    return mask
