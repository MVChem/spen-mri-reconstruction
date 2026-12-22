"""Procedural fruit structure priors, with independent objects and replayable seeds.

Only mathematical primitives and random fields are used. No real/test images are
read. These are grayscale magnitude structure priors, not scanner simulations.
Previous 4+12 real examples informed qualitative model development and therefore
must not be described as untouched blind tests in subsequent experiments.

Generate: --out RUN/data --train 73728 --val 2304 --test 2304 --workers 8
Replay:   --replay-records RUN/data/test_records.jsonl --replay-index 0 --out DIR
The exact source is copied into each dataset as generator_snapshot.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates


VERSION = 2
KINDS = ("cucumber_cross", "cucumber_oblique", "cucumber_cluster", "citrus_whole",
         "citrus_open_core", "mixed_fruit", "cylinder_tubes", "resolution_array",
         "annular", "compartment_water", "mixed_geometric", "lego_blocks")
SPLITS = ("train", "val", "test")
TWO_PI = 2*np.pi
_GRIDS = {}


def uniform(rng, lo, hi):
    return float(rng.uniform(lo,hi))


def normalized_field(rng,shape,sigma):
    field=gaussian_filter(rng.standard_normal(shape).astype(np.float32),sigma,mode="reflect")
    return field/max(float(field.std()),1e-6)


def grid(size):
    if size not in _GRIDS:
        axis=(np.arange(size*2,dtype=np.float32)+.5)/size-1
        _GRIDS[size]=np.meshgrid(axis,axis)
    return _GRIDS[size]


def coordinates(x,y,cx,cy,rx,ry,angle):
    c,s=np.cos(angle),np.sin(angle)
    return (c*(x-cx)+s*(y-cy))/rx,(-s*(x-cx)+c*(y-cy))/ry


def bounded_wave(rng,theta,amplitude,orders=(2,3,5)):
    weights=rng.uniform(.25,1,len(orders));weights=weights/weights.sum()*amplitude
    return sum(w*np.sin(k*theta+uniform(rng,0,TWO_PI)) for k,w in zip(orders,weights))


def deform_grid(rng,x,y):
    amp=uniform(rng,.003,.031)
    phases=rng.uniform(0,TWO_PI,4)
    # A smooth common coordinate warp changes shape, never adds intensity bands.
    dx=amp*(np.sin(2.1*x+1.7*y+phases[0])+.40*np.sin(4.3*y+phases[1]))
    dy=amp*(np.sin(1.8*x-2.5*y+phases[2])+.40*np.sin(4.1*x+phases[3]))
    return x+dx,y+dy,dict(amplitude=amp,phases=phases.tolist())


def object_texture(base,fields,amplitude):
    coarse,medium,fine=fields
    # Multiplicative tissue texture leaves true holes and background dark.
    return base*(1+amplitude*(.52*coarse+.35*medium+.13*fine))


def citrus(rng,x,y,placement,fields,open_core=False):
    u,v=coordinates(x,y,**placement)
    r,theta=np.hypot(u,v),np.arctan2(v,u)
    outer=1+bounded_wave(rng,theta,uniform(rng,.025,.09))
    rind=uniform(rng,.025,.10)*(1+bounded_wave(rng,theta,uniform(rng,.10,.58),(1,2,3)))
    pith=uniform(rng,.035,.13)*(1+bounded_wave(rng,theta,uniform(rng,.15,.72),(1,2,4)))
    body=r<outer
    skinmask=body&(r>=outer-rind)
    flesh_limit=outer-rind-pith
    n=int(rng.integers(7,13))
    widths=rng.uniform(.65,1.35,n);widths=widths/widths.sum()*TWO_PI
    edges=np.r_[0,np.cumsum(widths)]
    angle_shift=uniform(rng,0,TWO_PI)
    curve=uniform(rng,-.17,.17)
    # A shared monotonic angular map preserves segment order; no crossing walls.
    bent=theta+curve*(r-.45)+.020*np.sin(3*theta+uniform(rng,0,TWO_PI))*(r-.25)
    phase=(bent-angle_shift)%TWO_PI
    sector=np.clip(np.searchsorted(edges,phase,side="right")-1,0,n-1)
    frac=(phase-edges[sector])/widths[sector]
    distance=np.minimum(frac,1-frac)*widths[sector]*r
    cx,cy=rng.uniform(-.12,.12,2)
    cr=np.hypot(u-cx,v-cy)
    ca=np.arctan2(v-cy,u-cx)
    core=uniform(rng,.23,.46) if open_core else uniform(rng,.025,.17)
    core_edge=core*(1+bounded_wave(rng,ca,uniform(rng,.12,.37),(2,3,4)))
    core_edge+=.015*np.sin(n*ca+angle_shift)
    gap=uniform(rng,.006,.023)*(1+.35*np.sin(theta*2+angle_shift))
    inner_extensions=rng.uniform(.015,.090,n)[sector]
    inner=core_edge+inner_extensions+.035*(1-np.sin(np.pi*frac))
    pulp=(cr>inner)&(r<flesh_limit-.025*(1-np.sin(np.pi*frac)))&(distance>gap)
    pulp &= body
    flesh_level=uniform(rng,.48,.87)
    # Correlated segment variation, much subtler than independent pie-chart shades.
    levels=np.clip(flesh_level+rng.normal(0,.07,n),.27,.97).astype(np.float32)
    pith_level=uniform(rng,.15,.52)
    skin_level=uniform(rng,.055,.37)
    im=np.zeros(r.shape,np.float32)
    im[body]=object_texture(pith_level,fields,uniform(rng,.055,.14))[body]
    im[skinmask]=object_texture(skin_level,fields,uniform(rng,.08,.20))[skinmask]
    # Polar random fields have long radial correlation and short angular correlation.
    polar=normalized_field(rng,(64,256),(uniform(rng,2.3,5.3),uniform(rng,.7,1.4)))
    radial_texture=map_coordinates(polar,[np.clip(r*52,0,63),((theta+np.pi)/TWO_PI*255)],order=1,mode="wrap")
    signal=levels[sector]*(1+uniform(rng,.025,.075)*radial_texture)
    signal*=1+uniform(rng,.025,.095)*(.55*fields[0]+.45*fields[1])
    im[pulp]=signal[pulp]
    core_mask=(cr<core_edge)&body
    if open_core:
        im[core_mask]=uniform(rng,0,.035)
    else:
        im[core_mask]=uniform(rng,.08,.62)
    # Irregular radially oriented seeds remain inside pulp, never in air or rind.
    seed_count=int(rng.integers(0,9))
    for _ in range(seed_count):
        a=uniform(rng,0,TWO_PI);rho=uniform(rng,max(core+.08,.20),.74)
        su,sv=coordinates(u,v,rho*np.cos(a),rho*np.sin(a),uniform(rng,.035,.075),uniform(rng,.012,.032),a+uniform(rng,-.3,.3))
        seed=(su*su+sv*sv<1)&pulp
        im[seed]=uniform(rng,.03,.31)
    p=dict(type="citrus_open_core" if open_core else "citrus_whole",placement=placement,
           segments=n,widths=np.round(widths,4).tolist(),core_radius=core,core_offset=[float(cx),float(cy)],
           flesh_level=flesh_level,pith_level=pith_level,skin_level=skin_level,curve=curve,seed_count=seed_count)
    return im,body,p


def cucumber(rng,x,y,placement,fields,oblique=False):
    u,v=coordinates(x,y,**placement)
    alpha=uniform(rng,.50,1.48) if oblique else uniform(rng,0,.30)
    length=uniform(rng,2.5,4.3)
    z0=uniform(rng,-.35,.35)*length
    plane_scale=1/np.sqrt(np.cos(alpha)**2+np.sin(alpha)**2/length**2)
    # Analytic 3-D elongated fruit intersected by a 2-D plane (no volume allocation).
    X=u*plane_scale*np.cos(alpha)
    Y=v
    Z=z0+u*plane_scale*np.sin(alpha)
    taper=np.sqrt(np.maximum(.01,1-(Z/length)**2))
    theta=np.arctan2(Y,X)
    radius=np.hypot(X,Y)/taper
    contour=1+bounded_wave(rng,theta,uniform(rng,.015,.055),(3,5,7))
    body=(radius<contour)&(np.abs(Z)<length)
    skin=uniform(rng,.024,.10)*(1+bounded_wave(rng,theta,uniform(rng,.12,.40),(1,2,3)))
    flesh=body&(radius<contour-skin)
    flesh_level=uniform(rng,.38,.78);skin_level=uniform(rng,.05,.34)
    im=np.zeros(radius.shape,np.float32)
    im[body]=object_texture(skin_level,fields,uniform(rng,.055,.14))[body]
    im[flesh]=object_texture(flesh_level,fields,uniform(rng,.045,.12))[flesh]
    lobes=int(rng.choice([3,3,3,3,4,5]))
    phase=uniform(rng,0,TWO_PI)
    twist=uniform(rng,-.18,.18)
    core_radius=uniform(rng,.075,.17)
    cavity_level=uniform(rng,.48,.92)
    cavity_union=(radius<core_radius)&flesh
    lobe_specs=[]
    for i in range(lobes):
        a=phase+TWO_PI*i/lobes+uniform(rng,-.095,.095)+twist*Z
        ca,sa=np.cos(a),np.sin(a)
        radial=(X*ca+Y*sa)/taper
        tangent=(-X*sa+Y*ca)/taper
        center=uniform(rng,.29,.38);lr=uniform(rng,.27,.37);lw=uniform(rng,.135,.215)
        # Plump pear-shaped cavities connect at the central placental tissue.
        width=lw*(1+.30*np.clip((radial-center)/lr,-1,1))
        q=((radial-center)/lr)**2+(tangent/width)**2
        chamber=(q<1)&flesh
        cavity_union|=chamber
        im[chamber]=object_texture(cavity_level*uniform(rng,.88,1.08),fields,uniform(rng,.04,.095))[chamber]
        # Two irregular seed rails along each 3-D chamber; the oblique plane cuts
        # different seeds instead of merely stretching a pre-rendered cross-section.
        pitch=uniform(rng,.28,.48);offset=uniform(rng,-pitch,pitch)
        layer=np.floor((Z+offset)/pitch)
        dz=(Z+offset)%pitch-pitch/2
        seed_phase=uniform(rng,0,TWO_PI)
        for rail in (-1,1):
            seed_r=center+uniform(rng,-.06,.11)+.030*np.sin(layer*1.73+seed_phase)
            seed_t=rail*lw*.35+.018*np.cos(layer*2.1+seed_phase)
            sr=uniform(rng,.035,.085);st=uniform(rng,.014,.037);sz=pitch*uniform(rng,.45,.70)
            sq=((radial-seed_r)/sr)**2+((tangent-seed_t)/st)**2+(dz/sz)**2
            sm=(sq<1)&chamber
            im[sm]=uniform(rng,.04,.38)
        lobe_specs.append([center,lr,lw,pitch])
    center=(radius<core_radius)&flesh
    im[center]=object_texture(uniform(rng,.25,.72),fields,.065)[center]
    # Sparse longitudinal vascular tracks, localized in flesh rather than stripes.
    vascular=np.exp(-((radius-.76)/.025)**2)*(.5+.5*np.sin(7*theta+phase))**12
    im[flesh]*=(1-uniform(rng,.04,.15)*vascular[flesh])
    p=dict(type="cucumber_oblique" if oblique else "cucumber_cross",placement=placement,
           cut_angle=alpha,fruit_length=length,z_offset=z0,lobes=lobes,lobe_specs=lobe_specs,
           cavity_level=cavity_level,flesh_level=flesh_level,twist=twist)
    return im,body,p


def place_single(rng,kind):
    if kind=="cucumber_oblique":
        rx=uniform(rng,.68,.91);ry=uniform(rng,.27,.56)
    else:
        rx=uniform(rng,.55,.89);ry=rx*uniform(rng,.73,1.03)
    return dict(cx=uniform(rng,-.10,.10),cy=uniform(rng,-.10,.10),rx=rx,ry=ry,angle=uniform(rng,0,TWO_PI))


def compound(rng,x,y,fields,kind):
    count=int(rng.integers(2,5))
    im=np.zeros(x.shape,np.float32);body=np.zeros(x.shape,bool);objects=[];circles=[]
    for _ in range(count):
        for attempt in range(80):
            radius=uniform(rng,.22,.43)
            cx,cy=rng.uniform(-.95+radius,.95-radius,2)
            if all(np.hypot(cx-px,cy-py)>radius+pr+.015 for px,py,pr in circles):
                break
        else:
            continue
        citrus_kind=kind=="mixed_fruit" and rng.random()<.60
        oblique=(not citrus_kind) and rng.random()<.38
        placement=dict(cx=float(cx),cy=float(cy),rx=radius,ry=radius*uniform(rng,.50 if oblique else .72,.99),angle=uniform(rng,0,TWO_PI))
        if citrus_kind:
            child,mask,p=citrus(rng,x,y,placement,fields,open_core=bool(rng.random()<.55))
        else:
            child,mask,p=cucumber(rng,x,y,placement,fields,oblique)
        if kind=="mixed_fruit" and rng.random()<.40:
            u,v=coordinates(x,y,**placement)
            chord=uniform(rng,-.65,.22)
            cut=u>chord
            mask&=cut;child*=cut
            p["cut_chord"]=chord
        im[mask]=child[mask];body|=mask
        circles.append((cx,cy,radius));objects.append(p)
    return im,body,dict(objects=objects)


def controls(rng,x,y,fields,kind):
    im=np.zeros(x.shape,np.float32);body=np.zeros(x.shape,bool);p=dict(objects=[])
    if kind=="cylinder_tubes":
        placement=place_single(rng,"citrus_whole");u,v=coordinates(x,y,**placement)
        r=np.hypot(u,v);body=r<1;wall=uniform(rng,.025,.065)
        im[body]=uniform(rng,.04,.28)
        bath=r<1-wall;im[bath]=object_texture(uniform(rng,.25,.83),fields,uniform(rng,.02,.08))[bath]
        centers=[]
        for _ in range(int(rng.choice([3,3,3,4,5,7,9]))):
            for attempt in range(70):
                radius=uniform(rng,.065,.21);a=uniform(rng,0,TWO_PI);rho=np.sqrt(rng.random())*(.88-radius)
                cx,cy=rho*np.cos(a),rho*np.sin(a)
                if all(np.hypot(cx-tx,cy-ty)>radius+tr+.018 for tx,ty,tr in centers):break
            else:continue
            tr=np.hypot(u-cx,v-cy)/radius
            im[tr<1]=uniform(rng,.015,.19)
            fill=tr<uniform(rng,.68,.90);im[fill]=object_texture(uniform(rng,.03,.96),fields,.04)[fill]
            centers.append((cx,cy,radius))
        p.update(placement=placement,tubes=[[float(t) for t in c] for c in centers])
    elif kind=="resolution_array":
        placement=place_single(rng,"citrus_whole");u,v=coordinates(x,y,**placement)
        r=np.hypot(u,v);body=r<1
        im[body]=uniform(rng,.02,.24)
        bath=(r<uniform(rng,.93,.97));level=uniform(rng,.30,.78)
        im[bath]=object_texture(level,fields,.04)[bath]
        holes=bool(rng.random()<.65)
        p.update(placement=placement,holes=holes,groups=[])
        centers=[(-.34,-.33),(.35,-.31),(0,.40)]
        rng.shuffle(centers)
        for j,(cx,cy) in enumerate(centers):
            radius=uniform(rng,.025,.035)*(1+j*.45)
            spacing=radius*2+uniform(rng,.025,.065)
            n=int(rng.integers(3,5))
            a=(u-cx)/spacing+(n-1)/2;b=(v-cy)/spacing+(n-1)/2
            ia=np.clip(np.rint(a),0,n-1);ib=np.clip(np.rint(b),0,n-1)
            d=((a-ia)*spacing)**2+((b-ib)*spacing)**2
            mask=(d<radius*radius)&bath
            im[mask]=uniform(rng,.015,.12) if holes else uniform(rng,.72,.98)
            p["groups"].append(dict(center=[cx,cy],radius=radius,spacing=spacing,count=n*n))
    elif kind=="annular":
        placement=place_single(rng,"citrus_whole");u,v=coordinates(x,y,**placement)
        r=np.hypot(u,v);theta=np.arctan2(v,u)
        r=r/(1+bounded_wave(rng,theta,uniform(rng,0,.022),(2,3)))
        body=r<1
        count=int(rng.integers(2,6))
        edges=np.r_[0,np.sort(rng.uniform(.12,.90,count*2)),1.]
        levels=rng.uniform(.25,.93,len(edges)-1)
        levels[::2]=rng.uniform(.01,.17,len(levels[::2]))
        ring=np.clip(np.searchsorted(edges,r,side="right")-1,0,len(levels)-1)
        signal=object_texture(levels[ring],fields,.045)
        im[body]=signal[body]
        p.update(placement=placement,ring_edges=edges.tolist(),ring_intensities=levels.tolist())
    elif kind=="compartment_water":
        placement=place_single(rng,"citrus_whole");u,v=coordinates(x,y,**placement)
        r=np.hypot(u,v);body=r<1;inside=r<uniform(rng,.92,.97)
        im[body]=uniform(rng,.015,.22)
        count=int(rng.integers(3,8));angles=np.arange(count)*TWO_PI/count+uniform(rng,0,TWO_PI)
        centers=np.c_[np.cos(angles),np.sin(angles)]*rng.uniform(.30,.66,(count,1))
        d=np.stack([(u-cx)**2+(v-cy)**2 for cx,cy in centers])
        nearest=np.argmin(d,axis=0);two=np.partition(d,1,axis=0)[:2]
        levels=rng.uniform(.20,.94,count)
        walls=(two[1]-two[0])<uniform(rng,.014,.040)
        signal=object_texture(levels[nearest],fields,uniform(rng,.035,.075))
        cells=inside&~walls;im[cells]=signal[cells]
        p.update(placement=placement,compartment_centers=centers.tolist(),compartment_levels=levels.tolist())
    elif kind=="lego_blocks":
        placement=place_single(rng,"citrus_whole");u,v=coordinates(x,y,**placement)
        r=np.hypot(u,v);body=r<1
        water=uniform(rng,.30,.80)
        im[body]=object_texture(water,fields,.035)[body]
        # Dark solid pieces in water, with stepped outlines and water-filled holes.
        p.update(placement=placement,water_intensity=water,blocks=[])
        count=int(rng.integers(2,5))
        for i in range(count):
            a=uniform(rng,0,TWO_PI);rho=uniform(rng,.15,.55)
            bx,by=rho*np.cos(a),rho*np.sin(a)
            w,h=uniform(rng,.15,.31),uniform(rng,.12,.26)
            bu,bv=coordinates(u,v,bx,by,w,h,uniform(rng,0,TWO_PI))
            rect=(np.abs(bu)<1)&(np.abs(bv)<1)
            step=(bu>-.85)&(bu<.18)&(bv>-.1)&(bv<1.8)
            mask=(rect|step)&body
            im[mask]=uniform(rng,.015,.16)
            for sx in (-.48,.48):
                hole=((bu-sx)**2+(bv*.85)**2)<uniform(rng,.13,.27)**2
                im[hole&mask]=water*uniform(rng,.75,1.05)
            p["blocks"].append(dict(center=[bx,by],halfwidth=w,halfheight=h))
    else:
        count=int(rng.integers(1,6));centers=[]
        for _ in range(count):
            for attempt in range(70):
                radius=uniform(rng,.30 if count==1 else .18,.62 if count==1 else .34)
                cx,cy=rng.uniform(-.88+radius,.88-radius,2)
                if all(np.hypot(cx-tx,cy-ty)>radius+tr+.01 for tx,ty,tr in centers):break
            else:continue
            placement=dict(cx=float(cx),cy=float(cy),rx=radius,ry=radius*uniform(rng,.60,1),angle=uniform(rng,0,TWO_PI))
            u,v=coordinates(x,y,**placement);power=uniform(rng,1.5,7)
            r=(np.abs(u)**power+np.abs(v)**power)**(1/power)
            shape=r<1;body|=shape
            im[shape]=object_texture(uniform(rng,.20,.91),fields,uniform(rng,.03,.12))[shape]
            hole=bool(rng.random()<.45)
            if hole:im[r<uniform(rng,.23,.73)]=uniform(rng,0,.22)
            centers.append((cx,cy,radius));p["objects"].append(dict(placement=placement,power=power,hole=hole))
    return im,body,p


def make_example(task):
    split,index,master_seed,size=task
    seed=int(np.random.SeedSequence([VERSION,master_seed,SPLITS.index(split),index]).generate_state(1,dtype=np.uint64)[0])
    rng=np.random.default_rng(seed)
    kind=KINDS[index%len(KINDS)]
    x,y=grid(size);xx,yy,deformation=deform_grid(rng,x,y)
    fields=(normalized_field(rng,x.shape,uniform(rng,6,11)),
            normalized_field(rng,x.shape,uniform(rng,1.6,3.8)),
            normalized_field(rng,x.shape,uniform(rng,.5,1.2)))
    if kind in ("citrus_whole","citrus_open_core"):
        im,body,p=citrus(rng,xx,yy,place_single(rng,kind),fields,kind=="citrus_open_core")
    elif kind in ("cucumber_cross","cucumber_oblique"):
        im,body,p=cucumber(rng,xx,yy,place_single(rng,kind),fields,kind=="cucumber_oblique")
    elif kind in ("cucumber_cluster","mixed_fruit"):
        im,body,p=compound(rng,xx,yy,fields,kind)
    else:
        im,body,p=controls(rng,xx,yy,fields,kind)
    appearance=dict(bias_x=uniform(rng,-.20,.20),bias_y=uniform(rng,-.20,.20),bias_xy=uniform(rng,-.07,.07),
                    bias_quad=uniform(rng,-.10,.10),partial_volume_sigma=uniform(rng,.16,.60),gain=uniform(rng,.88,1.13),gamma=uniform(rng,.90,1.10))
    bias=np.exp(appearance["bias_x"]*x+appearance["bias_y"]*y+appearance["bias_xy"]*x*y+appearance["bias_quad"]*(x*x+y*y))
    im=np.maximum(im,0)*bias
    im=gaussian_filter(im,appearance["partial_volume_sigma"]*2)
    im=im.reshape(size,2,size,2).mean(axis=(1,3))
    im=(np.maximum(im,0)*appearance["gain"])**appearance["gamma"]
    # A single scene-wide linear peak guard retains tissue detail instead of
    # flattening bright cavities/compartments by clipping a large saturated area.
    appearance["peak_guard"]=max(1.0,float(im.max()))
    im/=appearance["peak_guard"]
    im=np.ascontiguousarray(np.clip(im,0,1)[None],dtype=np.float32)
    record=dict(id=f"fruit-v{VERSION}-{master_seed}-{split}-{index:06d}",object_id=f"fruit-v{VERSION}-object-{seed}",
                seed=seed,master_seed=master_seed,split=split,index=index,kind=kind,size=size,source="synthetic",
                parameters=dict(structure=p,appearance=appearance,deformation=deformation,supersampling=2),
                image_sha256=hashlib.sha256(im.tobytes()).hexdigest())
    return im,record


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()


def preview(out,size,count=6):
    arr=np.load(out/"train.npy",mmap_mode="r")
    tile=192;pad=12;left=190;top=85
    canvas=Image.new("RGB",(left+count*(tile+pad)+pad,top+len(KINDS)*(tile+36)),"#141a23")
    draw=ImageDraw.Draw(canvas)
    font_path=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font=ImageFont.truetype(str(font_path),15) if font_path.exists() else ImageFont.load_default()
    draw.text((15,12),"FRUIT + GENERAL PHANTOM V2 | 50% fruit / 50% controls | independent objects",fill="white",font=font)
    draw.text((15,39),"Grayscale mathematical priors. Not acquired MRI, not a scanner simulator. Previous real examples are development references.",fill="#b7c5d5",font=font)
    png_dir=out/"preview16";png_dir.mkdir(exist_ok=True)
    for row,kind in enumerate(KINDS):
        y=top+row*(tile+36)
        draw.multiline_text((12,y+14),kind.replace("_","\n"),fill="white",font=font,spacing=5)
        for col in range(count):
            index=row+len(KINDS)*col
            if index>=len(arr):continue
            im=arr[index,0]
            picture=Image.fromarray(np.rint(im*255).astype(np.uint8)).resize((tile,tile),Image.Resampling.NEAREST)
            x=left+col*(tile+pad);canvas.paste(picture,(x,y))
            draw.text((x,y+tile+5),f"train #{index}",fill="#b7c5d5",font=font)
            if col<2:
                Image.fromarray(np.rint(im*65535).astype(np.uint16)).save(png_dir/f"{kind}_{index:06d}.png")
    canvas.save(out/"dataset_preview.png")


def replay(args):
    record=None
    with args.replay_records.open() as f:
        for i,line in enumerate(f):
            if i==args.replay_index:record=json.loads(line);break
    if record is None:raise IndexError(args.replay_index)
    manifest= json.loads((args.replay_records.parent/"manifest.json").read_text())
    if sha(__file__)!=manifest["generator_sha256"]:
        raise ValueError("Generator source changed; replay with dataset/generator_snapshot.py")
    image,again=make_example((record["split"],record["index"],record["master_seed"],record["size"]))
    if again!=record:raise AssertionError("Replay did not match recorded image and parameters")
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(args.out/"replayed.npy",image)
    Image.fromarray(np.rint(image[0]*65535).astype(np.uint16)).save(args.out/"replayed16.png")
    (args.out/"replayed_record.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(dict(replay_verified=True,id=record["id"],out=str(args.out))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--size",type=int,default=96)
    parser.add_argument("--train",type=int,default=73728)
    parser.add_argument("--val",type=int,default=2304)
    parser.add_argument("--test",type=int,default=2304)
    parser.add_argument("--seed",type=int,default=2026092302)
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--replay-records",type=Path)
    parser.add_argument("--replay-index",type=int,default=0)
    args=parser.parse_args();args.out=args.out.resolve()
    if args.replay_records:
        replay(args);return
    counts={s:getattr(args,s) for s in SPLITS}
    if args.size<32 or args.seed<0 or not 1<=args.workers<=8 or any(n<len(KINDS) or n%len(KINDS) for n in counts.values()):
        parser.error("size>=32, seed>=0, 1<=workers<=8, split counts positive multiples of 12")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    if any((out/f"{s}.npy").exists() for s in SPLITS) or (out/"manifest.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    source=Path(__file__).resolve();shutil.copyfile(source,out/"generator_snapshot.py")
    manifest=dict(version=VERSION,source="synthetic",generator=str(source),generator_sha256=sha(source),
                  generator_snapshot="generator_snapshot.py",created_utc=datetime.now(timezone.utc).isoformat(),
                  description="Mathematical grayscale fruit morphology and control phantoms. Not photographs, acquired MRI or sequence-faithful simulations.",
                  real_data_used=False,real_test_pixels_read=False,real_test_data_used_for_training=False,
                  development_reference="Qualitative overall structure of the previous 4+12 visible real examples informed generator design; those 16 examples are development comparisons, not untouched blind tests. No real image pixels, fitting, copying or reconstruction artifact templates are used.",
                  old_real_examples_are_untouched_blind_test=False,previous_real_development_reference_count=16,
                  no_acquisition_artifacts_in_clean_targets=True,
                  size=args.size,shape_convention="[N,1,H,W]",dtype="float32",range=[0,1],master_seed=args.seed,
                  counts=counts,classes=list(KINDS),class_order=list(KINDS),interleaved=True,
                  class_assignment="class_order[index % 12]",fruit_fraction=.50,
                  records_files={s:f"{s}_records.jsonl" for s in SPLITS},
                  record_files={s:f"{s}_records.jsonl" for s in SPLITS},
                  split_policy="Every image is a fresh independent object or independently sampled compound-object scene; no slices or augmentations shared between splits.",
                  split_seed_scheme="uint64 SeedSequence([version,master_seed,split_index,image_index]); train:0,val:1,test:2",
                  record_note="Seed plus frozen source exactly reproduces image; compact parameters summarize semantic geometry and appearance.",
                  files={},checks={},versions=dict(numpy=np.__version__))
    seeds=set();objects=set();hashes=set();replay_records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split,n in counts.items():
            path=out/f"{split}.npy"
            data=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(n,1,args.size,args.size))
            means=[];stds=[];foreground=[];saturation=[];classes=Counter()
            with (out/f"{split}_records.jsonl").open("w") as records:
                tasks=((split,i,args.seed,args.size) for i in range(n))
                for i,(im,record) in enumerate(pool.map(make_example,tasks,chunksize=16)):
                    if im.shape!=(1,args.size,args.size) or im.dtype!=np.float32 or not np.isfinite(im).all() or im.min()<0 or im.max()>1:
                        raise ValueError(f"Invalid tensor {split}/{i}")
                    if im.std()<.020 or (im>.1).mean()<.012:
                        raise ValueError(f"Degenerate phantom {split}/{i}")
                    if record["seed"] in seeds or record["object_id"] in objects or record["image_sha256"] in hashes:
                        raise ValueError("Duplicate object, seed or exact image across dataset")
                    seeds.add(record["seed"]);objects.add(record["object_id"]);hashes.add(record["image_sha256"])
                    data[i]=im;records.write(json.dumps(record,separators=(",",":"))+"\n")
                    if i<len(KINDS):replay_records.append(record)
                    classes[record["kind"]]+=1
                    means.append(float(im.mean()));stds.append(float(im.std()));foreground.append(float((im>.1).mean()));saturation.append(float((im>=1).mean()))
                    if (i+1)%1024==0 or i+1==n:print(f"{split}: {i+1}/{n}",flush=True)
            data.flush();del data
            manifest["files"][split]=dict(path=path.name,sha256=sha(path),shape=[n,1,args.size,args.size],class_counts=dict(classes),
                                            records_path=f"{split}_records.jsonl",records_sha256=sha(out/f"{split}_records.jsonl"))
            manifest["checks"][split]=dict(finite=True,bounded_0_1=True,mean=float(np.mean(means)),
                    minimum_image_std=min(stds),foreground_fraction_range=[min(foreground),max(foreground)],
                    mean_saturation_fraction=float(np.mean(saturation)),max_saturation_fraction=max(saturation))
            if any(classes[k]!=n//len(KINDS) for k in KINDS):raise AssertionError("Unbalanced class counts")
    for record in replay_records:
        _,again=make_example((record["split"],record["index"],record["master_seed"],record["size"]))
        if again!=record:raise AssertionError("Deterministic replay failed")
    manifest["checks"].update(unique_object_ids=True,unique_seeds=True,no_exact_image_overlap=True,
                              deterministic_replay_all_families_all_splits=True,
                              total_unique_objects=len(objects),all_classes_balanced=True)
    preview(out,args.size)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(dict(out=str(out),counts=counts,generator_sha256=manifest["generator_sha256"],checks=manifest["checks"]),indent=2),flush=True)


if __name__=="__main__":
    main()
