"""Sensitivity of a 70-row scout frame to the denoiser-only boundary convention."""
import json
import sys

sys.dont_write_bytecode = True
import runner as r
import numpy as np
import torch
from src.refinement import IterativePhaseConfig


class RepeatedEdge(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self,x,sigma):
        # This test is restricted to PE=70, RO=96.
        padded = torch.nn.functional.pad(x,(0,0,1,1),mode="replicate")
        return self.net(padded,sigma)[...,1:-1,:]


def main():
    torch.set_num_threads(8)
    path = r.WORK/"TMT_20210620_E8/echo1_coils12"
    meta=json.loads((path/"cpu/calibration.json").read_text())
    area=path/"cpu/inva_tikhonov_diffusion_reflect"
    import csv
    from pathlib import Path
    with (Path(__file__).resolve().parents[2]/"pilots/frames.csv").open() as f:
        frame=next(int(x["frame_1based"]) for x in csv.DictReader(f)
                   if x["run"]=="TMT_E8" and x["cpu_pilot"]=="1" and x["group"]=="1")
    d={k:torch.as_tensor(v) for k,v in np.load(path/"cpu/calibration.npz").items()}
    y=torch.tensor(np.load(path/"observation.npy",mmap_mode="r")[frame-1:frame])/(meta["magnitude_scale"]*meta["encoding_smax"])
    cal=r.phase_fit(y,d,d["amplitudes"])
    initial=torch.randn(1,1,70,96,generator=torch.Generator().manual_seed(73))*80
    prior=r.load_prior("cpu")
    values=[]
    for wrapped in [r.ReflectedPrior(prior),RepeatedEdge(prior)]:
        image,*_,report=r.reconstruct_hybrid_phase(wrapped,d["encoding"],cal,initial,
                    refinement=IterativePhaseConfig(learning_rate=.0003),steps=60,sigma_noise=.02,lamb=1.,seed=73)
        values.append(((image[0,0]+1)/2).numpy()*meta["magnitude_scale"])
    a,b=values
    with np.load(area/f"{frame:04d}.npz") as stored:
        rerun=np.linalg.norm(a-stored["diffusion"])/np.linalg.norm(stored["diffusion"])
    def comparison(slice_):
        return float(np.linalg.norm((b-a)[slice_])/np.linalg.norm(a[slice_]))
    result=dict(run="TMT_E8",frame_1based=frame,PE=70,RO=96,duplicate_reflect_relative_l2=float(rerun),
                reflect_vs_replicate_relative_l2=comparison(np.s_[:,:]),
                relative_l2_excluding_8_outer_PE_rows_each_end=comparison(np.s_[8:-8,:]),
                normalized_max_abs=float(abs(a-b).max()/meta["magnitude_scale"]))
    r.write(r.WORK/"boundary_audit.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
