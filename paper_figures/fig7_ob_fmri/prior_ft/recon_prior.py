"""Run the frozen fMRI reconstructions with an explicitly identified denoiser."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
SCOUT = BUILD.parent / "scout"
sys.path.insert(0, str(SCOUT / "scripts/recon"))
import runner as r
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = r.BASE / "ob_fmri/prior_ft/products"
SMOKE = r.BASE / "ob_fmri/prior_ft/smoke/products"
MIG_BACKEND = "cuda/NVIDIA_H100_80GB_HBM3_MIG_1g.20gb_20096MiB_threads2"
SITE_FILE = BUILD / "controls_sites.json"
SITES = json.loads(SITE_FILE.read_text())
METHODS = ["inva", "tikhonov", "diffusion"]
SCAN = {"Neutral39": r.NEUTRAL, "TMT_E9": r.RAW/"TMT_20210620/9", "TMT_E8": r.RAW/"TMT_20210620/8"}
GEOMETRY = {"Neutral39": (64, 128), "TMT_E8": (70, 96), "TMT_E9": (70, 96)}
REF_NAMES = dict(inva="matched_phase_InvA", tikhonov="matched_phase_Tikhonov", diffusion="DL_default")
SUBJECT = {"Neutral39": "A", "TMT_E9": "B", "TMT_E8": "B"}
RODENT = json.loads((r.SNAP / "checkpoints.json").read_text())["rodent"]


def check_protocol(config, tag):
    if tag == "s1":
        expected = dict(stage=1, fold=None, steps=15000, lr=5e-5, init_sha256=RODENT["sha256"])
    else:
        expected = dict(stage=2, fold=tag[-1], steps=4000, lr=2e-5, mix=.5)
    for key, value in {**expected, "batch": 32, "smoke": False, "prior_tag": tag}.items():
        if config[key] != value:
            raise ValueError(f"Production {tag} requires {key}={value}; recorded {config[key]}")


def prior_identity(path, tag, smoke, subject=None):
    """Verify the checkpoint and training cohort. Supply subject for a reconstruction."""
    digest = r.sha(path)
    if tag == "rodent":
        metadata = r.SNAP / "checkpoints.json"
        archive = json.loads((r.REFERENCE / "run_manifest.json").read_text())
        if digest != RODENT["sha256"] or archive["checkpoint_sha256"] != RODENT["original_archive_sha256"]:
            raise ValueError("Frozen rodent prior does not match the archived identity")
        frame_subjects, appearance_subjects = [], []
    else:
        metadata = path.parent / "config.json"
        config = json.loads(metadata.read_text())
        if config["prior_tag"] != tag or config["ema_sha256"] != digest:
            raise ValueError(f"{path} does not match the {tag} EMA in {metadata}")
        frame_subjects, appearance_subjects = config["fmri_frame_subjects"], config["appearance_subjects"]
        expected = {"s1": set(), "s2N": set("BCD"), "s2T": set("ACD")}[tag]
        assert set(frame_subjects) == expected and set(appearance_subjects) == set("CDE")
        if not smoke:
            check_protocol(config, tag)
            if tag != "s1":
                init = Path(config["args"]["init"])
                s1 = prior_identity(init, "s1", False)
                if s1["prior_sha256"] != config["init_sha256"]:
                    raise ValueError(f"{tag} initialization does not match the fixed S1 checkpoint")
    if subject is not None:
        assert subject not in frame_subjects and subject not in appearance_subjects
    return dict(prior_path=str(path), prior_tag=tag, prior_sha256=digest, prior_config_sha256=r.sha(metadata),
                subject=subject, fmri_frame_subjects=frame_subjects, appearance_subjects=appearance_subjects)


def load_prior(plan, device):
    prior = r.StrongPrior(**RODENT["model_config"])
    prior.load_state_dict(load_file(plan["prior_path"]), strict=True)
    assert sum(p.numel() for p in prior.parameters()) == RODENT["parameter_count"]
    return prior.to(device).eval().requires_grad_(False)


@contextmanager
def locked(path):
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic(path):
    # A different name per writer, on the same filesystem as the result.
    fd, name = tempfile.mkstemp(prefix=".partial-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with atomic(path) as tmp, tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BoundaryPrior(torch.nn.Module):
    """Pad the noisy denoiser input, then trim. The inverse problem uses native samples."""
    def __init__(self, prior, rule):
        super().__init__()
        self.prior = prior
        self.mode = "constant" if rule == "zero" else rule

    def forward(self, x, sigma):
        h, w = x.shape[-2:]
        dh, dw = (-h) % 8, (-w) % 8
        y, x0 = dh // 2, dw // 2
        padded = F.pad(x, (x0, dw-x0, y, dh-y), mode=self.mode)
        return self.prior(padded, sigma)[..., y:y+h, x0:x0+w]


def settings(args):
    run, mode, tag = args.run, args.mode, args.prior_tag
    if (tag == "s2N" and SUBJECT[run] != "A") or (tag == "s2T" and SUBJECT[run] != "B"):
        raise ValueError(f"Fold guard: {tag} cannot reconstruct {run}")
    if mode == "injections" and run not in SITES["sites"]:
        raise ValueError("No frozen sites for this run")
    identity = prior_identity(args.prior.absolute(), tag, args.smoke, SUBJECT[run])
    methods = METHODS if mode == "injections" else ["diffusion"]
    if mode == "injections":
        frames = SITES["controls_frames"][run]
    else:
        frames = {"Neutral39":list(range(1,701)), "TMT_E8":list(range(2,362)),
                  "TMT_E9":list(range(1,601))}[run]
    if args.smoke:
        frames = [frames[0]]
    boundary = "native" if run == "Neutral39" else "reflect"
    return dict(**identity, run=run, arm=f"{tag}_{mode}", mode=mode, boundary=boundary, frames=frames, methods=methods,
                seed_policy="73 + zero-based raw frame index" if mode=="seed" else "73",
                smoke=bool(args.smoke), echo=1, receivers=[1,2], steps=60, lamb=1., sigma_noise=.02,
                worker_code_sha256=r.sha(Path(__file__)), sites_sha256=r.sha(SITE_FILE),
                calibration_frame_count=700 if run=="Neutral39" else 600)


def injection_sites(plan, frame):
    if plan["mode"] == "injections":
        sites = SITES["sites"][plan["run"]]
        return {"centre":sites["centre"]} if plan["smoke"] else sites
    return {}


class Solver:
    def __init__(self, plan, dest):
        threads = 1 if plan["smoke"] else 2
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.device = torch.device("cpu" if plan["smoke"] else "cuda:0")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.backend = str(r.backend_directory(self.device, threads))
        if not plan["smoke"] and self.backend != MIG_BACKEND:
            raise ValueError(f"Calibration requires {MIG_BACKEND}; allocated {self.backend}")
        run = plan["run"]
        scan = SCAN[run]
        key = run if run=="Neutral39" else f"{scan.parent.name}_E{scan.name}"
        readout = r.WORK / key / "echo1_coils12"
        info = json.loads((readout / "preparation.json").read_text())
        if (info["scan"] != str(scan) or info["echo"] != 1 or info["physical_coils_1based"] != [1,2]
                or info["frame_count"] != plan["calibration_frame_count"]):
            raise ValueError("Unexpected readout cache")
        self.obs = np.load(readout / "observation.npy", mmap_mode="r")
        if self.obs.shape != (info["frame_count"], 2, *GEOMETRY[run]):
            raise ValueError("Observation has wrong shape or calibration scope")
        # The original fixed arm identifies its exact calibration, including TMT's
        # cached build calibration when no scout calibration existed for that MIG.
        baseline = "build_cpu_smoke" if plan["smoke"] else "build"
        fixed = json.loads((r.BASE / "ob_fmri" / baseline / run / "fixed/complete.json").read_text())
        if (fixed["run"] != run or fixed["boundary"] != plan["boundary"] or
                fixed["device_backend"] != self.backend or fixed["observation_sha256"] != info["observation_sha256"]):
            raise ValueError(f"Frozen {run} acquisition, boundary or calibration backend mismatch")
        calibration = Path(fixed["calibration_path"])
        prep = dest.parent / "_calibration" / self.backend
        prep.mkdir(parents=True, exist_ok=True)
        with locked(prep / "prepare.lock"):
            observation = readout / "observation.npy"
            signature = [str(observation), observation.stat().st_size, observation.stat().st_mtime_ns,
                         info["observation_sha256"]]
            verification = prep / "readout_verified.json"
            if not verification.exists() or json.loads(verification.read_text()) != signature:
                if r.sha(observation) != info["observation_sha256"]:
                    raise ValueError("Staged observation checksum mismatch")
                save_json(verification, signature)
            self.calibration_hash = r.sha(calibration / "calibration.npz")
            if self.calibration_hash != fixed["calibration_sha256"]:
                raise ValueError("Cached calibration checksum changed")
            with np.load(calibration / "calibration.npz") as arrays:
                self.d = {k:torch.as_tensor(arrays[k], device=self.device) for k in arrays}
            info_cal = json.loads((calibration / "calibration.json").read_text())
            self.scale, self.smax = info_cal["magnitude_scale"], info_cal["encoding_smax"]
            if (self.scale, self.smax) != (fixed["magnitude_scale"], fixed["encoding_smax"]):
                raise ValueError("Cached calibration scale changed")
        self.prior = load_prior(plan, self.device)
        self.plan = plan
        self.rule = plan["boundary"]
        self.net = self.prior if self.rule=="native" else BoundaryPrior(self.prior, self.rule)
        self.provenance = dict(device_backend=self.backend, calibration_sha256=self.calibration_hash,
                               magnitude_scale=self.scale, encoding_smax=self.smax,
                               observation_sha256=info["observation_sha256"], calibration_path=str(calibration))
        with locked(dest/"settings.lock"):
            path = dest/"settings.json"
            config = {**plan, **self.provenance}
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError(f"Incompatible arm or backend in {dest}. Resume with the recorded settings and GPU.")
            if not path.exists():
                save_json(path, config)
        self.config_hash = r.sha(dest/"settings.json")

    def calibrate(self, measured):
        return r.phase_fit(measured, self.d, self.d["amplitudes"])

    @torch.no_grad()
    def solve(self, c, seed, net, methods):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        initial = torch.randn(1,1,*self.obs.shape[-2:], device=self.device, generator=rng)*80
        images = {}
        if "inva" in methods:
            _, z, _ = r.inva_carrier(c["corrected"], self.d["encoding"], self.d["inva"])
            images["inva"] = z.abs().square().sum(1).sqrt()[0]
        if "tikhonov" in methods:
            tikh = c["operator"].proximal(torch.full_like(initial,-1), c["corrected"], .003)
            images["tikhonov"] = (tikh[0,0]+1)/2
        image, phase, residual, _, _ = r.reconstruct_hybrid_phase(
            net, self.d["encoding"], c, initial, refinement=r.IterativePhaseConfig(learning_rate=.0003),
            steps=60, sigma_noise=.02, lamb=1., seed=seed)
        images["diffusion"] = (image[0,0]+1)/2
        return images, phase, residual

    def frame(self, frame):
        started = time.monotonic()
        measured = torch.as_tensor(np.array(self.obs[frame-1:frame]), device=self.device)/(self.scale*self.smax)
        c = self.calibrate(measured)
        sites = injection_sites(self.plan, frame)
        methods = METHODS if sites else self.plan["methods"]
        seed = 73 + frame-1 if self.plan["mode"]=="seed" else 73
        baseline, phase, residual = self.solve(c, seed, self.net, methods)
        source = baseline["diffusion"]
        rows = []
        if sites:
            fields = c["magnitudes"]*c["carrier"]*torch.exp(1j*residual)[None]
            for site, (row,col) in sites.items():
                yy, xx = np.indices(self.obs.shape[-2:])
                radius = np.hypot(xx-col, yy-row)
                disk = torch.as_tensor(radius<=3, device=self.device)
                taper = .5*(1+np.cos(np.pi*np.clip((radius-3)/3,0,1)))
                support = torch.as_tensor(taper, dtype=torch.float32, device=self.device)
                delta = torch.einsum("mh,bchw->bcmw", self.d["encoding"], fields*(source*support)[None,None])
                delta[:,:,1::2] *= torch.exp(1j*phase)[None,None]
                physical = delta[:,:2]*torch.exp(1j*c["common_phase"])[None]
                for fraction in SITES["fractions"]:
                    refit = self.calibrate(measured + fraction*physical)
                    output, _, _ = self.solve(refit, seed, self.net, METHODS)
                    known = float(source[disk].mean())*fraction*self.scale
                    for method in METHODS:
                        original = float(baseline[method][disk].mean())*self.scale
                        perturbed = float(output[method][disk].mean())*self.scale
                        rows.append(dict(run=self.plan["run"], boundary=self.rule, site=site, frame=frame,
                                         method=method, fraction=fraction, baseline_mean=original,
                                         perturbed_mean=perturbed, injected_mean_delta=known,
                                         recovery_fraction=(perturbed-original)/known))
        planes = {k:(baseline[k]*self.scale).cpu().numpy() for k in self.plan["methods"]}
        resources = {"seconds":time.monotonic()-started}
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            resources.update(peak_reserved_bytes=torch.cuda.max_memory_reserved(), free_bytes=free, total_bytes=total)
        plane_hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in planes.items()}
        return planes, dict(frame=frame, config_sha256=self.config_hash, seed=seed, recovery=rows,
                            plane_sha256=plane_hashes, **resources)


def validate_frame(path, plan, frame, config_hash):
    try:
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {*plan["methods"], "record"}:
                return None
            record = json.loads(data["record"].tobytes())
            for method in plan["methods"]:
                a = data[method]
                if a.dtype != np.float32 or a.shape != GEOMETRY[plan["run"]] or not np.isfinite(a).all():
                    return None
                if hashlib.sha256(a.tobytes()).hexdigest() != record["plane_sha256"][method]:
                    return None
        expected = {(s,m,f) for s in injection_sites(plan, frame) for m in METHODS for f in SITES["fractions"]}
        observed = {(v["site"],v["method"],v["fraction"]) for v in record["recovery"]}
        if record["frame"]!=frame or record["config_sha256"]!=config_hash or observed!=expected or len(observed)!=len(record["recovery"]):
            return None
        for row in record["recovery"]:
            if not np.isfinite([row[k] for k in ("baseline_mean","perturbed_mean","injected_mean_delta","recovery_fraction")]).all():
                return None
        return record
    except (ValueError, EOFError, OSError, KeyError, TypeError, zipfile.BadZipFile):
        return None


def work(plan, dest, frames):
    solver = Solver(plan, dest)
    for frame in frames:
        path = dest / "frames" / f"{frame:04d}.npz"
        with locked(path.with_suffix(".lock")):
            if validate_frame(path, plan, frame, solver.config_hash):
                continue
            planes, record = solver.frame(frame)
            data = json.dumps(record, allow_nan=False).encode()
            with atomic(path) as tmp:
                np.savez(tmp, **planes, record=np.frombuffer(data,dtype="u1"))
                if not validate_frame(tmp, plan, frame, solver.config_hash):
                    raise ValueError(f"Failed validation at {path}")
            print(f"{plan['run']} {plan['arm']} frame {frame}  {record['seconds']:.2f} s", flush=True)


def export(plan, dest):
    shape = (*GEOMETRY[plan["run"]],1,len(plan["frames"]))
    config = json.loads((dest/"settings.json").read_text())
    digest = r.sha(dest/"settings.json")
    files, hashes, rows, performance = {}, {}, [], []
    for frame in plan["frames"]:
        p = dest / "frames" / f"{frame:04d}.npz"
        record = validate_frame(p, plan, frame, digest)
        if not record:
            raise ValueError(f"Missing or corrupt reconstructed frame {p}")
        rows.extend(record["recovery"])
        hashes[str(p.relative_to(dest))] = r.sha(p)
        performance.append({k:v for k,v in record.items() if k not in ("recovery","config_sha256","plane_sha256")})
    # Write compact time series in native order. Template NIfTI uses array-index
    # coordinates rather than scanner world coordinates. Anatomy uses Bruker headers.
    refdir = r.REFERENCE/"exports"
    for method in plan["methods"]:
        fname = method+".nii"
        volume = np.empty(shape, dtype=np.float32, order="F")
        for j, frame in enumerate(plan["frames"]):
            with np.load(dest / "frames" / f"{frame:04d}.npz") as data:
                volume[:,:,0,j] = data[method]
        template = nib.load(refdir/f"{REF_NAMES[method]}_original_scale_700.nii")
        header = template.header.copy()
        image = nib.Nifti1Image(volume, template.affine, header=header)
        # Non-contiguous injection frames use the frame list for acquisition times.
        image.header.set_data_dtype(np.float32)
        image.header["toffset"] = (plan["frames"][0]-1)*2
        with atomic(dest/fname) as tmp:
            nib.save(image, tmp)
            check = nib.load(tmp)
            if not np.array_equal(np.asarray(check.dataobj), volume):
                raise IOError(f"NIfTI verification failed: {tmp}")
        files[method] = fname
        hashes[fname] = r.sha(dest/fname)
    if rows:
        write_rows(dest/"recovery.csv", rows)
        hashes["recovery.csv"] = r.sha(dest/"recovery.csv")
    write_rows(dest/"performance.csv",performance)
    hashes["performance.csv"] = r.sha(dest/"performance.csv")
    if plan["run"]=="Neutral39" and plan["mode"]=="fixed" and plan["prior_tag"]=="rodent" and not plan["smoke"]:
        differences = []
        for method, fname in files.items():
            series = nib.load(dest/fname)
            archive = nib.load(refdir/f"{REF_NAMES[method]}_original_scale_700.nii")
            for frame in [3,100,350,600,697]:
                a = np.asarray(archive.dataobj[:,:,0,frame-1], dtype=np.float64)
                diff = np.asarray(series.dataobj[:,:,0,frame-1], dtype=np.float64)-a
                differences.append(dict(frame=frame, method=method, max_abs=float(abs(diff).max()),
                                        relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(a))))
        write_rows(dest/"frame_comparison.csv",differences)
        hashes["frame_comparison.csv"] = r.sha(dest/"frame_comparison.csv")
    save_json(dest/"complete.json", {**config,"shape":list(shape),"files":files,"sha256":hashes,
              "axis_order":"PE,RO,singleton,frame list", "output_units":"original run-wide magnitude scale"})
    print("Verified and published", dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior_tag", choices=["rodent","s1","s2N","s2T"])
    p.add_argument("run",choices=SCAN)
    p.add_argument("mode",choices=["fixed","injections","seed"])
    p.add_argument("--prior", required=True, type=Path, help="Rodent weights or a trained EMA beside its config.json")
    p.add_argument("--smoke",action="store_true",help="One CPU frame in isolated scratch with one representative J4 site")
    p.add_argument("--worker-frames",help=argparse.SUPPRESS)
    args = p.parse_args()
    plan = settings(args)
    dest = (SMOKE if args.smoke else ROOT)/args.run/plan["arm"]
    (dest/"frames").mkdir(exist_ok=True, parents=True)
    if args.worker_frames:
        selection = list(map(int,args.worker_frames.split(",")))
        if not set(selection).issubset(plan["frames"]):
            raise ValueError("Frame outside the frozen plan")
        work(plan, dest, selection)
        return
    with locked(dest/"job.lock"):
        if args.smoke:
            work(plan, dest, plan["frames"])
        else:
            cmd = [sys.executable,"-B",__file__,args.prior_tag,args.run,args.mode,"--prior",plan["prior_path"],"--worker-frames"]
            # Measure a real frame with the target geometry and network before packing.
            probe, *remaining = plan["frames"]
            subprocess.run(cmd+[str(probe)], check=True)
            with np.load(dest/"frames"/f"{probe:04d}.npz") as f:
                measured = json.loads(f["record"].tobytes())
            # The free count is measured with a loaded worker. Allow 1 GiB extra
            # per additional CUDA context and retain 1 GiB of device-wide slack.
            gib = 2**30
            cap = int(os.environ.get("GPU_WORKERS","4"))
            if cap < 1 or cap > 4:
                raise ValueError("GPU_WORKERS must be 1..4")
            packed = min(cap, 1+max(0,measured["free_bytes"]-gib)//(measured["peak_reserved_bytes"]+gib))
            print(f"GPU packing: {packed} workers, peak PyTorch reserve {measured['peak_reserved_bytes']/gib:.2f} GiB, free {measured['free_bytes']/gib:.2f} GiB after probe", flush=True)
            workers = [subprocess.Popen(cmd+[",".join(map(str,remaining[i::packed]))])
                       for i in range(packed) if remaining[i::packed]]
            status = [worker.wait() for worker in workers]
            if any(status):
                raise RuntimeError(f"Worker exit codes {status}. Verified frames can resume.")
        export(plan,dest)


if __name__ == "__main__":
    main()
