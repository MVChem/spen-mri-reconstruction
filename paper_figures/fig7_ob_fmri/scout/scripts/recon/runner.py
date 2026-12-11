"""Native SPEN scout. Physical receivers, main frames and echo flags are one-based."""
import argparse
import hashlib
import fcntl
import json
import os
import resource
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/cache/matplotlib"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.sparse import csr_matrix

BASE = Path(os.environ.get("SPEN_DATA", "spen_data"))
BUNDLE = BASE / "data/neutral39_bundle/extracted"
ARCH = BUNDLE / "reconstruction_code"
REFERENCE = BUNDLE / "figure_data/reconstructions"
NEUTRAL = BUNDLE / "figure_data/raw_acquisition/neutral39_dl_input/raw_scan"
RAW = BASE / "data/ob_raw/01_OB_fMRI"
LEGACY = BASE / "code_legacy/spen_xspen/code"
WORK = BASE / "ob_fmri/recon"
SNAP = BASE / "hf_cache/models--txz32102--spen-mri-diffusion-priors/snapshots/2c3540043675ee6221dda7e3847cb86dfe59efbd"
sys.path[:0] = list(map(str, [ARCH, ARCH/"scripts/neutral39", LEGACY/"spen_scanner_data_recons/scripts", LEGACY/"spenpy"]))
from raw_frame_core import _param, _scalar, _matrices
from spenpy._legacy.fft.transform import fft_kspace_to_xspace
from calibrate_readout import fit_operator
from adapter import calibrate
from src.pipeline import inva_carrier, reconstruct_hybrid_phase, calibrate_hybrid_phase
from src.prior import StrongPrior
from src.refinement import IterativePhaseConfig


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_prior(device):
    row = json.loads((SNAP/"checkpoints.json").read_text())["rodent"]
    weight = SNAP / row["file"]
    archive = json.loads((REFERENCE/"run_manifest.json").read_text())
    if sha(weight) != row["sha256"] or row["original_archive_sha256"] != archive["checkpoint_sha256"]:
        raise ValueError("Frozen prior identity mismatch")
    net = StrongPrior(**row["model_config"])
    net.load_state_dict(load_file(str(weight)), strict=True)
    assert sum(p.numel() for p in net.parameters()) == row["parameter_count"]
    return net.to(device).eval().requires_grad_(False)


def prepare(scan, folder, echo, selected):
    """Port the verified native packet decoder and the unchanged eight-tap fit."""
    ro, pe = map(int, _param(scan, "PVM_Matrix"))
    nc = int(_scalar(scan, "PVM_EncNReceivers"))
    ne = int(_scalar(scan, "PVM_NEchoImages"))
    nt = int(_scalar(scan, "PVM_NRepetitions"))
    if not 0 <= echo < ne or len(set(selected)) != len(selected) or any(c < 0 or c >= nc for c in selected):
        raise ValueError("Invalid echo or receiver selection")
    if _scalar(scan, "NSegments", 1) != 1 or sum(np.atleast_1d(_param(scan, "PVM_SPackArrNSlices"))) != 1 or pe % 2:
        raise ValueError("Requires single-slice, single-shot, even-PE SPEN")
    method = str(_param(scan, "Method")).lower()
    if "spen" not in method or "xspen" in method:
        raise ValueError("Requires a quadratic SPEN sequence")
    if str(_param(scan, "BYTORDA")).lower() != "little" or str(_param(scan, "GO_raw_data_format")).lower() != "go_32bit_sgn_int":
        raise ValueError("Requires little-endian signed 32-bit FID packets")
    # Single-slice FID packing is independently verified by the archived verify_native_input.py.
    raw = np.memmap(scan/"fid", dtype="<i4", mode="r")
    packed = raw.reshape(2, ro, pe, nc, ne, 1, nt, order="F")
    flat = np.memmap(scan/"fidRegrid", dtype="<f8", mode="r").reshape(nt, ne, pe, -1, 2)
    width = flat.shape[-2]
    trajectory = np.asarray(_param(scan, "PVM_EpiTrajAdjkx"), dtype=float)
    if len(trajectory) != ro or width > ro:
        raise ValueError("Unrecognized raw trajectory or diagnostic dimensions")

    def sorted_adc(t, c):
        bits = packed[:, :, :, c, echo, 0, t]
        a = bits[0] + 1j*bits[1]
        a[:, 1::2] = a[::-1, 1::2].copy()
        return a

    def target(t):
        pair = flat[t, echo].transpose(1, 0, 2)
        a = pair[..., 0] + 1j*pair[..., 1]
        a[:, 1::2] = a[::-1, 1::2].copy()
        return a

    train = np.arange(5)*nt//5
    held = list((2*np.arange(5)+1)*nt//10) + [nt-1]
    filt = fit_operator([sorted_adc(t, nc-1) for t in train], [target(t) for t in train], trajectory)
    checks = []
    for t in held:
        adc = sorted_adc(t, nc-1)
        prediction = np.empty((width, pe), complex)
        for parity in range(2):
            prediction[:, parity::2] = filt[parity] @ adc[:, parity::2]
        truth = target(t)
        checks.append(dict(main_frame=int(t+1), relative_error=float(np.linalg.norm(prediction-truth)/np.linalg.norm(truth)),
                           correlation=float(abs(np.vdot(prediction, truth))/(np.linalg.norm(prediction)*np.linalg.norm(truth)))))
    info = dict(scan=str(scan), matrix_ro_pe=[ro, pe], fov_mm=_param(scan,"PVM_Fov"),
                frame_count=nt, echo=echo+1, physical_coils_1based=[x+1 for x in selected],
                fitted_filter_frames=(train+1).tolist(), diagnostic_width=width, held_out=checks,
                readout_start=(ro-width)//2)
    write(folder/"readout_check.json", info)
    if min(c["correlation"] for c in checks) < .999:
        raise ValueError("Held-out filter correlation below archived 0.999 gate; see readout_check.json")
    observation = np.empty((nt, len(selected), pe, ro), np.complex64)
    left = (ro-width)//2
    sparse = [csr_matrix(m) for m in filt]
    for start in range(0, nt, 20):
        stop = min(start+20, nt)
        k = np.zeros((ro, pe, stop-start, len(selected)), np.complex128)
        for j, c in enumerate(selected):
            adc = sorted_adc(slice(start, stop), c)
            for parity in range(2):
                a = adc[:, parity::2]
                k[left:left+width, parity::2, :, j] = (sparse[parity] @ a.reshape(ro, -1)).reshape(width, pe//2, stop-start)
        if echo % 2:
            k = k[:, ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(k.transpose(1, 0, 2, 3)))
        obs = fft_kspace_to_xspace(tensor, dim=1).permute(2, 3, 0, 1)
        observation[start:stop] = obs.numpy().astype(np.complex64)
    np.save(folder/"observation.npy", observation)
    params = dict(fov_mm=info["fov_mm"], spen_gy_gauss_cm=_scalar(scan,"SpenGyGaussStren"),
                  spatial_encoding_duration_ms=_scalar(scan,"SpatEncDuration"),
                  phase1_offset_mm=_scalar(scan,"PVM_SPackArrPhase1Offset",0.))
    context = dict(sorted_samples=packed[0], parameters=params, _matrix_cache={})
    inv, a, odd, even = _matrices(context, echo)
    np.savez(folder/"physics.npz", encoding=a.resolve_conj().numpy(), inva=inv.resolve_conj().numpy(),
             odd=odd.resolve_conj().numpy(), even=even.resolve_conj().numpy())
    info["observation_sha256"] = sha(folder/"observation.npy")
    write(folder/"preparation.json", info)


class ReflectedPrior(torch.nn.Module):
    """Extend only a denoiser call to a multiple of eight. All physics stays native."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, sigma):
        h, w = x.shape[-2:]
        dh, dw = (-h) % 8, (-w) % 8
        top, left = dh//2, dw//2
        padded = torch.nn.functional.pad(x, (left, dw-left, top, dh-top), mode="reflect")
        return self.net(padded, sigma)[..., top:top+h, left:left+w]


def phase_fit(measured, d, amplitudes):
    matrices = [d[k] for k in ("encoding","inva","odd","even")]
    if measured.shape[1] == 2:
        return calibrate(measured, *matrices, amplitudes)
    return calibrate_hybrid_phase(measured, *matrices, amplitudes, common_phase_enabled=True)


def run_calibration(output, folder, device):
    start = time.monotonic()
    observation = np.load(folder/"observation.npy", mmap_mode="r")
    mean = torch.as_tensor(observation.mean(axis=0, keepdims=True), device=device)
    with np.load(folder/"physics.npz") as saved:
        d = {k:torch.as_tensor(saved[k], device=device, dtype=torch.complex64) for k in saved}
    count = mean.shape[1]
    dummy = torch.full_like(mean.real, 1/np.sqrt(count))
    calibration = phase_fit(mean, d, dummy)
    _, z, _ = inva_carrier(calibration["corrected"], d["encoding"], d["inva"])
    rss = z.abs().square().sum(1, keepdim=True).sqrt()
    scale = float(torch.quantile(rss.flatten(), .995))
    amplitudes = z[:, :count].abs()/rss.clamp_min(scale*1e-8)
    smax = float(torch.linalg.svdvals(d["encoding"]).max())
    d["encoding"] = d["encoding"]/smax
    np.savez(output/"calibration.npz", amplitudes=amplitudes.cpu().numpy(), **{k:v.cpu().numpy() for k,v in d.items()})
    write(output/"calibration.json", dict(magnitude_scale=scale, encoding_smax=smax, phase=calibration["report"],
                                         seconds=time.monotonic()-start))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reconstruct(frame, dest, obs, d, scale, smax, device, prior, methods):
    start = time.monotonic()
    measured = torch.as_tensor(np.array(obs[frame-1:frame]), device=device)/(scale*smax)
    calibration = phase_fit(measured, d, d["amplitudes"])
    sync(device)
    shared = time.monotonic()-start
    initial = torch.randn(1, 1, *measured.shape[-2:], device=device,
                          generator=torch.Generator(device=device).manual_seed(73))*80
    timing, results, errors = {}, {}, {}
    sampler_report = {}
    with torch.no_grad():
        for method in methods:
            clock = time.monotonic()
            if method == "inva":
                _, z, _ = inva_carrier(calibration["corrected"], d["encoding"], d["inva"])
                image = z.abs().square().sum(1).sqrt()[0]
            elif method == "tikhonov":
                tikh = calibration["operator"].proximal(torch.full_like(initial, -1), calibration["corrected"], .003)
                image = (tikh[0,0]+1)/2
            else:
                try:
                    image, _, _, _, sampler_report = reconstruct_hybrid_phase(
                        prior, d["encoding"], calibration, initial,
                        refinement=IterativePhaseConfig(learning_rate=.0003), steps=60, sigma_noise=.02, lamb=1., seed=73)
                except RuntimeError as exc:
                    if "skip shape" not in str(exc):
                        raise
                    errors["diffusion"] = str(exc)
                    continue
                image = (image[0,0]+1)/2
            results[method] = image.cpu().numpy()*scale
            if not np.isfinite(results[method]).all():
                raise FloatingPointError(f"Nonfinite {method}")
            sync(device)
            timing[method] = time.monotonic()-clock
    np.savez(dest.with_suffix(".npz"), **results)
    write(dest.with_suffix(".json"), dict(main_frame=frame, errors=errors, phase=calibration["report"],
          seconds_shared_phase=shared, seconds_incremental=timing, seconds_frame=time.monotonic()-start,
          peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
          torch_threads=torch.get_num_threads(), device=str(device), sampler=sampler_report,
          output_units="original run-wide magnitude scale", seed=73, pad_prior=isinstance(prior, ReflectedPrior)))
    print(f"Frame {frame}: {shared:.2f} s shared phase, incremental {timing}, errors {errors}", flush=True)


def backend_directory(device, threads):
    device = torch.device(device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        name = re.sub(r"[^a-zA-Z0-9.-]+", "_", props.name).strip("_")
        return Path("cuda") / f"{name}_{props.total_memory//2**20}MiB_threads{threads}"
    return Path("cpu" if threads == 8 else f"cpu_threads{threads}")


def parse_frames(selection, count):
    if selection == "all":
        return range(1,count+1)
    frames = []
    for item in selection.split(","):
        ends = [int(x) for x in item.split("-")]
        if len(ends) > 2 or ends[-1] < ends[0]:
            raise ValueError(f"Invalid frame range {item}")
        frames.extend(range(ends[0], ends[-1]+1))
    if not frames or min(frames)<1 or max(frames)>count:
        raise ValueError("Invalid one-based frame selection")
    return list(dict.fromkeys(frames))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scan", type=Path, default=NEUTRAL)
    p.add_argument("--echo", type=int, default=1)
    p.add_argument("--coils", default="all")
    p.add_argument("--frames", default="350")
    p.add_argument("--methods", default="inva,tikhonov,diffusion")
    p.add_argument("--device", default="cpu")
    p.add_argument("--prior-boundary", default="native", choices=("native","reflect"))
    p.add_argument("--threads", default=8, type=int, choices=range(1,9))
    p.add_argument("--readout-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    scan = args.scan.resolve()
    name = "Neutral39" if scan == NEUTRAL else f"{scan.parent.name}_E{scan.name}"
    nc = int(_scalar(scan, "PVM_EncNReceivers"))
    selected = list(range(nc)) if args.coils == "all" else [int(x)-1 for x in args.coils.split(",")]
    if len(selected) not in (1,2,4):
        raise ValueError("Supported numbers of physical coils are 1, 2 and 4")
    folder = WORK/name/f"echo{args.echo}_coils{''.join(str(c+1) for c in selected)}"
    folder.mkdir(parents=True, exist_ok=True)
    # Shared scratch caches can be reached by both workers on a single card.
    with (folder/"preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        metadata_path = folder/"preparation.json"
        if not metadata_path.exists():
            prepare(scan, folder, args.echo-1, selected)
        metadata = json.loads(metadata_path.read_text())
        if (metadata["scan"] != str(scan) or metadata["echo"] != args.echo or
                metadata["physical_coils_1based"] != [c+1 for c in selected]):
            raise ValueError(f"Preparation cache belongs to a different acquisition: {folder}")
    if args.readout_only:
        return
    output = folder/backend_directory(device, args.threads)
    output.mkdir(exist_ok=True, parents=True)
    with (output/"calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (output/"calibration.json").exists():
            print("Calibrating run mean", flush=True)
            run_calibration(output, folder, device)
    if args.prepare_only:
        return
    d = {k:torch.as_tensor(v, device=device) for k,v in np.load(output/"calibration.npz").items()}
    meta = json.loads((output/"calibration.json").read_text())
    obs = np.load(folder/"observation.npy", mmap_mode="r")
    methods = list(dict.fromkeys(args.methods.split(",")))
    if not methods or set(methods) - {"inva","tikhonov","diffusion"}:
        raise ValueError("Unknown method selection")
    prior = load_prior(device) if "diffusion" in methods else None
    geometry_extension = prior is not None and any(i % 8 for i in obs.shape[-2:]) and args.prior_boundary == "reflect"
    if geometry_extension:
        prior = ReflectedPrior(prior)
    suffix = "_reflect" if geometry_extension else ""
    frames_dir = output/("_".join(methods) + suffix)
    frames_dir.mkdir(exist_ok=True)
    for frame in parse_frames(args.frames, len(obs)):
        dest = frames_dir/f"{frame:04d}"
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if dest.with_suffix(".json").exists() and dest.with_suffix(".npz").exists():
                continue
            reconstruct(frame, dest, obs, d, meta["magnitude_scale"], meta["encoding_smax"], device, prior, methods)
    if prior is not None:
        assert not any(p.requires_grad or p.grad is not None for p in prior.parameters())


if __name__ == "__main__":
    main()
