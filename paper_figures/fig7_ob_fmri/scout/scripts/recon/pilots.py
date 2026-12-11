"""Choose technical pilot frames, run candidate scans and render native-grid sheets."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import runner as r
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from series import SCOUT, conventional, folder, start_frame0

RUNS = ("female_E26","female_E28","TMT_E8","TMT_E9","PEA_E29","PEA_E30","SessionR_E14","SessionR_E16")
PILOTS = SCOUT/"pilots"
METHODS = ("inva","tikhonov","diffusion")


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def choose():
    curves = records(SCOUT/"onsets/event_curves.csv")
    plan = []
    for run in RUNS:
        scan = folder(run)
        n = int(r._scalar(scan,"PVM_NRepetitions"))
        starts = records(SCOUT/f"onsets/{run}.csv")
        if starts:
            t = [float(row["onset_s"]) for row in starts]
            durations = [float(row["duration_s"]) for row in starts]
            lo, hi = float(starts[0]["model_start_s"]), float(starts[0]["model_end_s"])
            usable = [(a,b) for a,b in zip(t,durations) if a-20 >= lo and a+24 < hi and a+24 < 2*n]
            if not usable:
                raise ValueError(f"No complete event in {run}")
            a, dur = usable[len(usable)//2]
            lags = np.arange(4.,min(dur,24.)+0.1,2.)
            mean_curve = [np.mean([float(x["ob_change_percent"]) for x in curves
                           if x["run"]==run and float(x["relative_s"])==lag]) for lag in lags]
            lag = lags[int(np.nanargmax(mean_curve))]
            def frame(seconds):
                return int(np.floor(seconds/2+.5))+1
            cpu = [frame(a-10.),frame(a+lag)]
            # Round-robin across events before taking extra frames from one event.
            def pool(offsets, odor):
                frames = []
                for offset in offsets:
                    for onset,duration in usable:
                        if odor and offset >= duration:
                            continue
                        val = frame(onset+offset)
                        if val not in frames:
                            frames.append(val)
                return frames
            rest = pool([-10,-16,-6,-20,-12,-8,-14,-18,-4,-2], False)
            odor = pool([8,12,4,16,6,10,14,18,20,22], True)
            selected = [[v] + [i for i in arr if i != v] for v,arr in zip(cpu,[rest,odor])]
            labels = ["Rest","Response peak"] if starts[0]["validated"]=="positive conventional check" else ["Candidate rest","Candidate peak"]
            origin = f'{starts[0]["source"]}, {starts[0]["validated"]}'
        else:
            cpu = [n//4,3*n//4]
            selected = [[base] + [int(i) for i in np.linspace(lo,hi,10) if int(i)!=base]
                        for base,lo,hi in [(cpu[0],n//10,n*4//10),(cpu[1],n*6//10,n*9//10)]]
            labels = ["Untimed early","Untimed late"]
            origin = "No onset record or full conventional series"
            lag = None
        for group,(frms,label) in enumerate(zip(selected,labels)):
            assert len(frms)>=10
            for idx,fr in enumerate(frms[:10]):
                plan.append(dict(run=run,scan=str(scan),group=group+1,frame_1based=fr,cpu_pilot=int(idx==0),
                            label=label,source=origin,peak_lag_s=lag if group==1 and lag is not None else ""))
    write_rows(PILOTS/"frames.csv", plan)
    return plan


def invoke(run, device, frames, methods, threads):
    scan = folder(run)
    args = [sys.executable,"-B",str(Path(r.__file__).resolve()),"--scan",str(scan),"--device",device,
            "--threads",str(threads),"--frames",",".join(map(str,frames)), "--methods",methods,"--prior-boundary","reflect"]
    print(" ".join(args),flush=True)
    return subprocess.call(args)


def image_sheet(run, cpu_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scan = folder(run)
    root = r.WORK/f"{scan.parent.name}_E{scan.name}"/"echo1_coils12"
    ny = int(r._param(scan,"PVM_Matrix")[1])
    ext = ny%8 != 0
    outputs = root / "cpu" / ("inva_tikhonov_diffusion"+("_reflect" if ext else ""))
    frames = [int(row["frame_1based"]) for row in cpu_rows]
    notes = []
    try:
        conv = conventional(run)
        images = {"conventional": [conv[f-1-start_frame0(run)] for f in frames]}
    except (FileNotFoundError, ValueError) as exc:
        images = {"conventional": [None,None]}
        notes.append(str(exc))
    perf = []
    for i,frame in enumerate(frames):
        path = outputs/f"{frame:04d}"
        for name in METHODS:
            images.setdefault(name, [None,None])
        if path.with_suffix(".json").exists():
            stats = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as arrays:
                for name in METHODS:
                    if name in arrays:
                        images[name][i] = arrays[name]
                        perf.append(dict(run=run, frame_1based=frame, method=name, shared_phase_s=stats["seconds_shared_phase"],
                                    incremental_s=stats["seconds_incremental"][name], peak_process_mib=stats["peak_process_rss_mib"],
                                    prior_boundary="reflect" if name=="diffusion" and ext else "native"))
                    else:
                        notes.append(stats["errors"].get(name,"unavailable"))
        else:
            notes.append(f"Frame {frame} absent")
    # Conventional values use collaborator units. Put conventional into display units
    # with one fixed two-frame factor. All three model panels retain the same raw scale.
    present = [im for im in images["inva"] if im is not None]
    upper = np.percentile(present,99.5) if present else 1.
    conv_present = [im for im in images["conventional"] if im is not None]
    conv_scale = upper / max(np.percentile(conv_present,99.5),1e-12) if conv_present else 1.
    fig,axes = plt.subplots(2,4,figsize=(10.2,4.7))
    for j,(key,title) in enumerate(zip(images,["Conventional","InvA","Tikhonov","Diffusion" + (" · reflected" if ext else "")])):
        axes[0,j].set_title(title, fontsize=12)
        for i,ax in enumerate(axes[:,j]):
            im = images[key][i]
            if im is None:
                ax.set_facecolor("#e5e5e5")
                ax.text(.5,.5,"Unavailable",ha="center",va="center",transform=ax.transAxes,color="#555")
            else:
                ax.imshow(im*(conv_scale if key=="conventional" else 1.),cmap="gray",vmin=0,vmax=upper,origin="lower",interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0:
                ax.set_ylabel(f'{cpu_rows[i]["label"]}\nFrame {frames[i]}',fontsize=10)
    fig.suptitle(f'{run}   |   provisional CPU pilot',x=.085,ha="left",fontsize=15)
    convention = f'Conventional display factor {conv_scale:.3g}.' if conv_present else 'Conventional time series unavailable.'
    fig.text(.085,.055,f'Shared window 0–{upper:,.0f} reconstruction units. {convention}',fontsize=9)
    fig.text(.085,.013,cpu_rows[0]["source"]+'. Native array orientation. No registration.',fontsize=9)
    fig.subplots_adjust(left=.087,right=.992,top=.83,bottom=.14,wspace=.07,hspace=.09)
    fig.savefig(PILOTS/f"{run}_sheet.png",dpi=145)
    plt.close(fig)
    return perf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan","cpu","gpu","sheets","full-inva"])
    p.add_argument("--run", choices=RUNS)
    args=p.parse_args()
    if args.action=="plan":
        choose()
        return
    plan=records(PILOTS/"frames.csv")
    runs = [args.run] if args.run else RUNS
    perf=[]
    for run in runs:
        rows = [r for r in plan if r["run"]==run]
        cpu = [r for r in rows if int(r["cpu_pilot"])]
        if args.action=="sheets":
            perf.extend(image_sheet(run,cpu))
        elif args.action=="full-inva":
            # Two concurrent workers on one GPU. One run per job. Calibrate once before spawning.
            if not args.run:
                raise SystemExit("Pass --run to specify one complete acquisition")
            scan = folder(run)
            cmd = [sys.executable,"-B",str(Path(r.__file__).resolve()),"--scan",str(scan),"--device","cuda:0","--threads","2"]
            subprocess.run(cmd + ["--prepare-only"],check=True)
            n = int(r._scalar(scan,"PVM_NRepetitions"))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as workers:
                futures=[workers.submit(invoke,run,"cuda:0",range(1+i,n+1,2),"inva",2) for i in range(2)]
                codes=[f.result() for f in futures]
            if any(codes):
                raise SystemExit(f"Worker status {codes}")
            root = r.WORK/f"{scan.parent.name}_E{scan.name}"/"echo1_coils12"/r.backend_directory("cuda:0",2)
            with np.load(root/"inva/0001.npz") as a:
                shape = a["inva"].shape
            tmp = root/"matched_phase_inva_t_pe_ro.partial.npy"
            series = np.lib.format.open_memmap(tmp,mode="w+",dtype="<f4",shape=(n,*shape))
            for i in range(1,n+1):
                with np.load(root/f"inva/{i:04d}.npz") as a:
                    series[i-1] = a["inva"]
            del series
            tmp.replace(root/"matched_phase_inva_t_pe_ro.npy")
            print(root/"matched_phase_inva_t_pe_ro.npy")
        else:
            gpu = args.action=="gpu"
            selected = rows if gpu else cpu
            code=invoke(run,"cuda:0" if gpu else "cpu",[x["frame_1based"] for x in selected],
                        ",".join(METHODS),2 if gpu else 8)
            if code:
                raise SystemExit(f"{run} failed with status {code}")
    if args.action=="sheets" and not args.run:
        write_rows(PILOTS/"timings.csv",perf)


if __name__=="__main__":
    main()
