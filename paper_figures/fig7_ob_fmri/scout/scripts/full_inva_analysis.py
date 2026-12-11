"""Analyze a completed matched-phase GPU series using a fixed pilot-derived spatial mapping."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage
from analyze import run_analysis
from series import SCOUT, SCRATCH, conventional, folder, nums, pdata, tissue_mask


def transform(im, shape, pose, order):
    fy,fx,dy,dx=pose
    base=ndimage.zoom(im[::fy,::fx],np.array(shape)/im.shape,order=order,prefilter=False)
    return ndimage.shift(base,(dy,dx),order=0,mode='constant',cval=0)


def similarity(target,source):
    return float(np.corrcoef(target[4:-4,4:-4].ravel(),source[4:-4,4:-4].ravel())[0,1])


def lookup(run):
    with (SCOUT/'pilots/frames.csv').open() as f:
        ids=[int(r['frame_1based']) for r in csv.DictReader(f) if r['run']==run and r['cpu_pilot']=='1']
    if len(ids)!=2:
        raise ValueError(f'Need two staged pilot frames for {run}')
    d=folder(run)
    root=SCRATCH/'recon'/f'{d.parent.name}_E{d.name}'/'echo1_coils12/cpu'
    inv=[]
    for i in ids:
        with np.load(next(root.glob(f'inva_tikhonov_diffusion*/{i:04d}.npz'))) as data:
            inv.append(data['inva'].copy())
    if run=='SessionR_E16':
        preview=pdata(d)[0]
        references=[preview,preview]
        series=None
        mask=tissue_mask(run,preview)
    else:
        series=conventional(run)
        references=series[np.array(ids)-1]
        mask=tissue_mask(run,series)
    shape=inv[0].shape
    best=-np.inf
    for fy in (1,-1):
        for fx in (1,-1):
            base=transform(references[0],shape,(fy,fx,0,0),1)
            for dy in range(-2,3):
                for dx in range(-3,4):
                    # The scored window excludes all wrapped edges.
                    score=similarity(inv[0],np.roll(base,(dy,dx),(0,1)))
                    if score>best:
                        pose=(fy,fx,dy,dx)
                        best=score
    other=similarity(inv[1],transform(references[1],shape,pose,1))
    return shape,pose,best,other,mask,series


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True)
    p.add_argument('--series',type=Path,help='Completed time × PE × RO matched_phase_inva_t_pe_ro.npy')
    args=p.parse_args()
    shape,pose,train,check,mask,con=lookup(args.run)
    print(f'{args.run}: MAT/preview -> native flips y,x and shifts y,x {pose}; pilot r={train:.3f}, {check:.3f}')
    if args.series is None:
        return
    inv=np.load(args.series,mmap_mode='r')
    n=int(nums(folder(args.run)/'method','PVM_NRepetitions')[0])
    if inv.shape!=(n,*shape) or not np.isfinite(inv).all():
        raise ValueError('Incomplete or incompatible InvA series')
    transferred=transform(mask.astype('u1'),shape,pose,0).astype(bool)
    rows=[run_analysis(args.run,'InvA_full',inv,transferred)]
    if con is not None:
        # Reuse the very same nearest-neighbor correspondence for the intensities and tissue.
        # Distinct acquired time points are never mixed.
        y,x=np.indices(con.shape[1:])
        iy,ix=(transform(axis,shape,pose,0) for axis in (y,x))
        mapped=con[:,iy,ix]
        support=transform(np.ones(con.shape[1:],'u1'),shape,pose,0).astype(bool)
        mapped[:,~support]=0
        rows.append(run_analysis(args.run,'conventional_paired_native',mapped,transferred))
    out=SCOUT/'usability'/f'{args.run}_paired_metrics.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(out)


if __name__=='__main__':
    main()
