"""Validate collaborator MAT axes, offsets and spatial display using independent exports."""
import nibabel as nib
import numpy as np
from scipy import ndimage
from series import conventional, folder, pdata, SCOUT


def corr(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]


def main():
    refs={'female_E26':('26cropped.nii',2),'TMT_E8':('8.nii',1),
          'TMT_E9':('9.nii',0),'SessionR_E14':('14full.nii',2)}
    lines=['# Conventional reconstruction checks','',
           'The analysis reads abs(TempSRdata0[:, :, 0, :repetitions]) from the full collaborator MAT file. '
           'For each independent NIfTI below, five time points (indices 0, 3, 20, 200 and 240) were matched against the complete selected block. '
           'The table gives the exact offset from exported NIfTI frame zero and the smallest voxel-profile correlation. '
           'Both magnitude images and time order constrain this choice. PEA E29/E30 and female E28 share their respective MAT layouts. '
           'Their scanner previews provide an additional spatial check.','',
           '| Run | Independent NIfTI | NIfTI start in raw frames (0-based) | Minimum matched r | MAT mean vs 2dseq preview r |',
           '|---|---|---:|---:|---:|']
    for r in ('female_E26','female_E28','TMT_E8','TMT_E9','PEA_E29','PEA_E30','SessionR_E14'):
        full=conventional(r)
        prev=pdata(folder(r))[0]
        im=ndimage.zoom(full.mean(0)[::-1],np.array(prev.shape)/full.shape[1:],order=1)
        spatial=corr(im,prev)
        filename='—';offset='—';score='—'
        if r in refs:
            filename,offset=refs[r]
            ref=nib.load(folder(r)/filename).get_fdata(dtype=np.float32)
            vox=full.reshape(len(full),-1)
            vox=vox-vox.mean(1)[:,None]
            norm=np.linalg.norm(vox,axis=1)
            matches=[]
            for j in (0,3,20,200,240):
                target=ref[:,:,0,j].ravel()
                target-=target.mean()
                rs=(vox@target)/(norm*np.linalg.norm(target))
                if np.argmax(rs)!=j+offset: raise ValueError(f'{r} alignment inconsistent at {j}')
                matches.append(rs[j+offset])
            score=f'{min(matches):.6f}'
        lines.append(f'| {r} | {filename} | {offset} | {score} | {spatial:.3f} |')
    lines+=['','For the MAT-to-preview check, the mean is reversed on PE and resampled to the preview width with constant physical FOV. '
            'The TMT/PEA/SessionR collaborator array has 100 readout columns. The scanner reconstruction has 96. '
            'Scanner EPI and xSPEN time series use stored byte order, integer type, per-plane slope and intercept. '
            'SessionR E16 has two preview planes despite its header declaring 600. '
            'Neutral39 uses the supplied NIfTI grid, the saved two-frame temporal offset, and the archived one-column alignment for InvA.']
    (SCOUT/'usability/series_checks.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
