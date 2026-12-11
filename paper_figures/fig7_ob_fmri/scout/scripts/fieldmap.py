"""Locate a conservative OB core in a dual-echo magnitude image and sample the supplied Hz map."""
from itertools import permutations, product
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from series import folder, pdata, SCOUT


def main():
    d=folder('B0_E5')
    hz=pdata(d)[0]
    # FID axes: phase2, phase1, echo, receiver, readout, real/imaginary.
    raw=np.fromfile(d/'fid','<i4').reshape(64,64,2,2,64,2)
    im=np.fft.fftshift(np.fft.fftn(raw[...,0]+1j*raw[...,1],axes=(0,1,4)),axes=(0,1,4))
    mag=np.linalg.norm(im[:,:,0],axis=2)
    diff=(im[:,:,1]*im[:,:,0].conj()).sum(2)
    diff/=abs(diff)+1e-10
    coords=np.where(ndimage.binary_erosion(hz!=0))
    indices=np.random.default_rng(12).permutation(len(coords[0]))
    coords=tuple(c[indices] for c in coords)
    truth=np.exp(2j*np.pi*.003955*hz[coords])
    fit=tuple(c[:3000] for c in coords)
    def sample(arr,points,offset):
        return arr[tuple((c+o)%64 for c,o in zip(points,offset))]
    best=-1
    for perm in permutations(range(3)):
        for signs in product([1,-1],repeat=3):
            slices=tuple(slice(None,None,sg) for sg in signs)
            arr=diff.transpose(perm)[slices]
            for off in product(range(-1,2),repeat=3):
                val=sample(arr,fit,off)
                for sign in (1,-1):
                    corr=abs((truth[:3000]*(val.conj() if sign==1 else val)).mean())
                    if corr>best:
                        best=corr
                        pose=perm,slices,off,sign
    perm,slices,off,sign=pose
    test=sample(diff.transpose(perm)[slices],tuple(c[3000:] for c in coords),off)
    corr=abs((truth[3000:]*(test.conj() if sign==1 else test)).mean())
    magnitude=np.roll(mag.transpose(perm)[slices],tuple(-o for o in off),(0,1,2))
    # Slice index 31 is near the E12 scan-program target. Place an interior ellipse
    # on the first-echo magnitude, before sampling the field values.
    z,x=np.indices((64,64))
    roi=(((x-45)/2.7)**2+((z-35)/4.7)**2)<=1
    b=hz[:,31,:]
    mask=roi & (b!=0)
    values=b[mask]
    fig,axes=plt.subplots(1,2,figsize=(8,4),layout='constrained')
    axes[0].imshow(magnitude[:,31,:],origin='lower',cmap='gray',vmin=0,vmax=np.percentile(magnitude,99))
    axes[0].set_title('Short-echo RSS magnitude')
    imap=axes[1].imshow(np.ma.masked_where(b==0,b),origin='lower',cmap='RdBu_r',vmin=-850,vmax=850)
    fig.colorbar(imap,ax=axes[1],label='Off-resonance (Hz)',shrink=.8)
    axes[1].set_title('Supplied ParaVision field map')
    for a in axes:
        a.contour(mask,[.5],colors='lime',linewidths=1)
        a.set(xlim=(10,56),ylim=(12,54),xlabel='Column (0.3125 mm)',ylabel='Row (0.3125 mm)')
    fig.suptitle('B0 male_1 E5  ·  conservative OB core on one slice')
    out=SCOUT/'spen_vs_epi'
    fig.savefig(out/'fieldmap.png',dpi=145);plt.close(fig)
    lo,p5,med,p95,hi=np.percentile(values,[0,5,50,95,100])
    (out/'fieldmap.md').write_text(f"""# Off-resonance in the separate B0 session

B0 male_1 E5 stores a 64 × 64 × 64 field map over 20 mm per side. Its ParaVision unit is Hz. The figure uses the signed 32-bit image, multiplied by the stored slope. In a conservative {len(values)}-voxel central OB region the range was **{lo:.0f} to {hi:.0f} Hz**, the median was {med:.0f} Hz, and the 5th to 95th percentile range was {p5:.0f} to {p95:.0f} Hz. These describe one core in one separate animal. They cannot predict voxel shifts for the female or SessionR comparisons.

The overlay uses a short-echo, two-receiver RSS magnitude reconstructed from the same E5 FID. Geometry was checked by matching the measured inter-echo phase to the scanner field times 2π × 0.003955 s. Axis permutations, reversals and shifts up to one voxel were tested on 3,000 interior samples. Held-out circular agreement had magnitude {corr:.3f} (1 is perfect). The OB-targeted E12 prescription in this session places the slice near array index 31. A conservative ellipse was drawn inside the paired bulbs on the magnitude image at this level. The map does not supply an anatomical segmentation. The ROI placement and field extremes are approximate.

[Field map and ROI](fieldmap.png)
""")


if __name__=='__main__':
    main()
