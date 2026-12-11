"""Map conventional GLM results to the scanner grid and the same-animal TMT anatomy."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy import ndimage, stats
from series import SCOUT, SCRATCH, folder, nums, pdata, conventional

RUNS = ('TMT_E8', 'TMT_E9', 'PEA_E29', 'PEA_E30')
OUT = SCOUT / 'usability'


def anatomy_in_functional_plane(scan, anatomy, volume, shape):
    """Reslice the 3D Bruker stack at the native SPEN plane, retaining the physical FOV."""
    spen = scan / 'pdata/1/visu_pars'
    rare = anatomy / 'pdata/1/visu_pars'
    axes = nums(spen, 'VisuCoreOrientation').reshape(-1, 3, 3)[0]
    anchor = nums(spen, 'VisuCorePosition').reshape(-1, 3)[0]
    fov = nums(spen, 'VisuCoreExtent')
    source_shape = nums(spen, 'VisuCoreSize')
    y, x = np.indices(shape)
    # Bruker VisuCorePosition identifies the center of the first voxel.
    # Match the outer FOV boundaries when using a different in-plane grid.
    X = ((x + .5) / shape[1] - .5 / source_shape[0]) * fov[0]
    Y = ((y + .5) / shape[0] - .5 / source_shape[1]) * fov[1]
    world = anchor + X[..., None] * axes[0] + Y[..., None] * axes[1]
    planes = nums(rare, 'VisuCorePosition').reshape(-1, 3)
    orient = nums(rare, 'VisuCoreOrientation').reshape(-1, 3, 3)
    np.testing.assert_allclose(orient, np.broadcast_to(orient[0], orient.shape), atol=1e-7)
    steps = np.diff(planes, axis=0)
    np.testing.assert_allclose(steps, np.broadcast_to(steps[0], steps.shape), atol=1e-7)
    pixel = nums(rare, 'VisuCoreExtent') / nums(rare, 'VisuCoreSize')
    mapping = np.stack([steps[0], orient[0,1] * pixel[1], orient[0,0] * pixel[0]])
    coord = (world - planes[0]) @ np.linalg.inv(mapping)
    return ndimage.map_coordinates(volume, np.moveaxis(coord,-1,0), order=1, mode='constant', cval=np.nan), coord[...,0]


def laterality(mask, active):
    """Location relative to the tissue envelope, described without atlas labels."""
    _, x = np.indices(mask.shape)
    xmin, xmax = x[mask].min(), x[mask].max()
    thirds = (x <= xmin+(xmax-xmin)/3) | (x >= xmax-(xmax-xmin)/3)
    return (int(np.sum(active & thirds)), int(np.sum(mask & thirds)), int(active.sum()), int(mask.sum()))


def main():
    OUT.mkdir(exist_ok=True)
    rare = folder('TMT_E12')
    rare_volume = pdata(rare)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.55), layout='constrained', gridspec_kw={'hspace': .10})
    tnorm = Normalize(0, 6, clip=True)
    palette = plt.get_cmap('autumn')
    rows = []
    tmt_active = []
    for i, run in enumerate(RUNS):
        scan = folder(run)
        result = np.load(SCRATCH / f'analysis/{run}_conventional.npz')
        mask, active, tmap, mean = [result[key][::-1] for key in ['mask', 'active', 't', 'mean']]
        # Match the archived scanner echo-1 preview to the first collaborator frame.
        preview = pdata(scan)[0]
        frame = conventional(run)[0][::-1]
        check = ndimage.zoom(frame, np.array(preview.shape) / frame.shape, order=1)
        corr = np.corrcoef(preview.ravel(), check.ravel())[0, 1]
        fov = nums(scan / 'pdata/1/visu_pars', 'VisuCoreExtent')
        extent = [0, fov[0], 0, fov[1]]
        for ax in axes[:, i]:
            ax.set_aspect('equal')
            ax.set_axis_off()
        top, bottom = axes[:, i]
        top.imshow(mean, cmap='gray', origin='lower', extent=extent,
                   vmin=np.percentile(mean, 2), vmax=np.percentile(mean, 99))
        top.contour(mask, [.5], colors='#2ec4b6', linewidths=.8, origin='lower', extent=extent)
        timing_label = 'Archived timing' if run.startswith('TMT') else 'Inferred timing, held out'
        top.set_title(run.replace('_', ' ') + ('  ·  PR' if i % 2 == 0 else '  ·  FR') + '\n' + timing_label, fontsize=11)
        stride = np.array(mask.shape) * 4
        if run.startswith('TMT'):
            tmt_active.append(active)
            background, slice_coords = anatomy_in_functional_plane(scan, rare, rare_volume, stride)
            coarse, _ = anatomy_in_functional_plane(scan, rare, rare_volume, mask.shape)
            finite = np.isfinite(coarse)
            align = stats.spearmanr(mean[finite], coarse[finite]).statistic
            fine_mask = np.repeat(np.repeat(mask, 4, axis=0), 4, axis=1)
            depth = (slice_coords[fine_mask].min() + 1, slice_coords[fine_mask].max() + 1)
            caption = 'T2 RARE E12'
        else:
            background = mean
            align = np.nan
            depth = None
            caption = 'Functional mean'
        bottom.imshow(background, cmap='gray', origin='lower', extent=extent,
                      vmin=np.nanpercentile(background, 2), vmax=np.nanpercentile(background, 99))
        if active.any():
            shown = np.ma.masked_where(~active, tmap)
            bottom.imshow(shown, cmap=palette, norm=tnorm, origin='lower', extent=extent,
                          interpolation='nearest', alpha=.82)
        bottom.set_title(f'{caption} · {active.sum()} active voxels', fontsize=10)
        if i == 0:
            for ax in (top, bottom):
                ax.plot([.45, 1.45], [.45, .45], color='white', linewidth=2)
                ax.text(.45, .6, '1 mm', color='white', fontsize=8)
        lat = laterality(mask, active)
        rows.append((run, corr, align, depth, lat))
    fig.suptitle('Conventional odor GLM in the olfactory bulb', fontsize=15)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=tnorm, cmap=palette), ax=list(axes[1]),
                            location='bottom', fraction=.09, aspect=45, shrink=.5, extend='max')
    colorbar.set_label('Positive odor t, two-sided BH FDR q ≤ 0.05', size=10)
    fig.savefig(OUT / 'odor_anatomy.png', dpi=155)
    plt.close(fig)
    text = ['# Odor response and anatomy', '',
            'The top row shows the conventional temporal mean and analysis mask. The lower row shows positive t-values passing the common two-sided Benjamini–Hochberg threshold at q ≤ 0.05. PR and FR denote partially and fully refocused SPEN. E8/E9 share one TMT animal, and E29/E30 share one PEA animal.', '',
            '![Conventional odor GLM on the same-animal RARE or functional mean](odor_anatomy.png)', '',
            '| Run | Positive voxels | Positive voxels in outer RO thirds | Mask voxels in outer RO thirds | Scanner-preview r | SPEN/RARE intensity rank r | RARE plane range in mask |',
            '|---|---:|---:|---:|---:|---:|---|']
    for run, corr, align, depth, (hits, possible, total, size) in rows:
        alignment = f'{align:.2f}' if depth else '—'
        planes = f'{depth[0]:.2f}–{depth[1]:.2f}' if depth else '—'
        outer = f'{hits}/{total}' if total else '—'
        text.append(f'| {run} | {total}/{size} | {outer} | {possible}/{size} | {corr:.3f} | {alignment} | {planes} |')
    intersection = int(np.sum(tmt_active[0] & tmt_active[1]))
    dice = 2 * intersection / sum(int(a.sum()) for a in tmt_active)
    text += ['', f'The two TMT maps share {intersection} active voxels on their common prescribed grid (Dice {dice:.2f}). Signal extends around the bulb margin and into its interior. PEA E29 and E30 have {rows[2][4][2]} and {rows[3][4][2]} active voxels, respectively. Together they provide no reproducible lateral cluster.', '', 'The TMT overlays use the E12 RARE from the same session. Bruker VisuCoreOrientation, VisuCorePosition and VisuCoreExtent map each displayed location into the stack. The nine 0.5 mm slices have 0.7 mm center spacing. Trilinear interpolation reformats their intensities onto the central plane of the 0.8 mm functional slice. Reformatting interpolates across the 0.2 mm gaps. Plane numbers above are one-based. No intensity-driven alignment or spatial fit to activation was applied.', '',
             'The collaborator images have 100 × 70 samples and the scanner previews have 96 × 70. Both span the prescribed readout FOV. The phase-encode axis is reversed in the collaborator product. Flipping it and resampling to scanner width gives the preview correlations above for the first echo and repetition. SPEN/RARE rank correlations compare the temporal mean with the reformatted anatomical image over their common field. Different contrasts, motion, thickness and partial volume limit anatomical precision.', '',
             'The published TMT localization is the external plexiform layer. These runs provide repeated activation measurements from one TMT animal. The E12 anatomical contrast and slice thickness do not independently identify that layer in the functional plane. The TMT SPM batch labels the contrast 200 ppm, whereas the published between-odor comparison used 60 ppm.', '',
             'The published PEA localization is lateral glomeruli. The outer-thirds counts describe the extremes of the left–right readout axis within the mask bounding box, with both sides pooled. This region includes several anatomical structures. The PEA session records anatomical scans, but its RARE images and layer labels are absent. The PEA fits use inferred onsets without held-out timing support. These data cannot establish lateral glomerular activation or a TMT-versus-PEA layer difference. See [the timing checks](../onsets.md).']
    (OUT / 'localization.md').write_text('\n'.join(text) + '\n')


if __name__ == '__main__':
    main()
