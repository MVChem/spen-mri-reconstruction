"""Classical SPEN fMRI baselines with traditional polynomial (notebook 09) phase calibration.

No neural network, no diffusion prior. Every variant fits its phase from the frame (or run mean)
with the six-coefficient quadratic PhaseMap of Figs. 3-5 (spenpy reconstruct_even_odd_inva,
estimator="quadratic", the paper's simulation baseline).

Variants (all per frame unless stated):
  poly_inva         notebook-09 PhaseMap + full InvA + RSS, one fixed run-wide intensity scale (Figs. 3-5 row)
  poly_inva_gain    same, with a per-frame complex gain fitted as in Eq. (gain) (sensitivity)
  poly_inva_run     one PhaseMap fitted on the run's complex temporal mean, applied to every frame
                    (reference-scan practice, removes per-frame phase-fit noise) (sensitivity)
  poly_common_inva  PhaseMap + the scanner per-receiver common phase stage retained by our rodent
                    protocol + InvA + RSS (sensitivity)
  poly_tikhonov     PhaseMap + common stage + magnitude-domain Tikhonov, rho=0.003, InvA carriers and
                    run-wide coil amplitudes: the matched-phase Tikhonov ablation with the neural odd/even
                    fit swapped for the polynomial one
  poly_tikhonov_nc  same without the common stage (sensitivity)
"""
import argparse, hashlib, json, os, sys, time
import multiprocessing as mp
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scout/scripts/recon"))
import runner as r  # sets sys.path for the frozen bundle src/ and legacy spenpy
import numpy as np
import torch
from spenpy.recon.even_odd import reconstruct_even_odd_inva
from src.pipeline import inva_carrier, common_scanner_phase
from src.operators import SpenMagnitudeOperator

OUT = Path(os.environ.get("OB_CLASSICAL_OUT", os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "ob_fmri/classical")))
RUNS = {"Neutral39": ("Neutral39", list(range(1, 701))),
        "TMT_E9": ("TMT_20210620_E9", list(range(1, 601))),
        "TMT_E8": ("TMT_20210620_E8", list(range(2, 362))),
        # Prior fine-tuning pool (stage 2): every frame of every prepared run, including other animals.
        "TMT_E8_all": ("TMT_20210620_E8", list(range(1, 601))),
        "female_E26": ("femaledata_E26", list(range(1, 701))),
        "female_E28": ("femaledata_E28", list(range(1, 701))),
        "PEA_E29": ("PEA_20210803_E29", list(range(1, 601))),
        "PEA_E30": ("PEA_20210803_E30", list(range(1, 601))),
        "SessionR_E14": ("SessionR_20230501_E14", list(range(1, 301))),
        "SessionR_E16": ("SessionR_20230501_E16", list(range(1, 301)))}
VARIANTS = ["poly_inva", "poly_inva_gain", "poly_inva_run", "poly_common_inva", "poly_tikhonov", "poly_tikhonov_nc"]
RHO = .003
G = {}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rss(z):
    return z.abs().square().sum(-3).sqrt()


def phasemap(y, phase_map=None):
    """y [C,PE,RO] complex -> spenpy result (notebook-09 quadratic PhaseMap + InvA + RSS)."""
    return reconstruct_even_odd_inva(y.permute(1, 2, 0), G["inva"], G["odd"], G["even"], estimator="quadratic",
                                     coil_combination="rss", phase_map_rad=phase_map)


def corrected(y, poly_map, common):
    out = y.clone()
    if common is not None:
        out = out * torch.exp(-1j * common)
    out[:, 1::2] = out[:, 1::2] * torch.exp(-1j * poly_map)[None]
    return out


def tikhonov_calibration(mean, with_common):
    """Run-wide magnitude scale and coil amplitudes, as run_calibration() but with polynomial phase."""
    res = phasemap(mean)
    common = common_scanner_phase(res.corrected_ro_image.permute(2, 0, 1)[None], G["inva"]) if with_common else None
    corr = corrected(mean, res.phase_map_rad, common)[None]
    _, z, _ = inva_carrier(corr, G["encoding"], G["inva"])
    total = rss(z)
    scale = float(torch.quantile(total.flatten(), .995))
    amplitudes = z.abs() / total.clamp_min(scale * 1e-8)[:, None]
    return dict(scale=scale, amplitudes=amplitudes)


def tikhonov(corr, cal):
    meas = (corr / (cal["scale"] * G["smax"]))[None]
    carrier, _, _ = inva_carrier(meas, G["enc_n"], G["inva"])
    op = SpenMagnitudeOperator(G["enc_n"], cal["amplitudes"] * carrier)
    x = op.proximal(torch.full((1, 1, *corr.shape[-2:]), -1.), meas, RHO)
    return ((x[0, 0] + 1) / 2 * cal["scale"])


def init(run):
    torch.set_num_threads(1)
    key, _ = RUNS[run]
    folder = r.WORK / key / "echo1_coils12"
    G["obs"] = np.load(folder / "observation.npy", mmap_mode="r")
    with np.load(folder / "physics.npz") as p:
        for k in ("encoding", "inva", "odd", "even"):
            G[k] = torch.as_tensor(p[k]).to(torch.complex64)
    G["smax"] = float(torch.linalg.svdvals(G["encoding"]).max())
    G["enc_n"] = G["encoding"] / G["smax"]
    cal = torch.load(OUT / run / "run_calibration.pt", weights_only=False)
    G.update(cal)


@torch.no_grad()
def frame(f):
    y = torch.as_tensor(np.array(G["obs"][f - 1]))  # [C,PE,RO]
    res = phasemap(y)
    poly_map = res.phase_map_rad
    u = res.coil_images.permute(2, 0, 1)
    yc = res.corrected_ro_image.permute(2, 0, 1)
    pred = torch.einsum("ij,cjw->ciw", G["encoding"], u)
    gain = (pred.conj() * yc).sum() / pred.abs().square().sum()
    common = common_scanner_phase(yc[None], G["inva"])
    corr_c = corrected(y, poly_map, common)
    out = dict(poly_inva=res.magnitude,
               poly_inva_gain=gain.abs() * res.magnitude,
               poly_inva_run=phasemap(y, G["run_map"]).magnitude,
               poly_common_inva=rss(torch.einsum("ij,cjw->ciw", G["inva"], corr_c)),
               poly_tikhonov=tikhonov(corr_c, G["cal_common"]),
               poly_tikhonov_nc=tikhonov(yc, G["cal_nc"]))
    out = {k: v.float().numpy() for k, v in out.items()}
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(f"frame {f} {k}")
    diag = dict(frame=f, coeffs=res.coefficients.tolist(), mask_fraction=res.metadata["phase_mask_fraction"],
                gain_abs=float(gain.abs()), gain_angle=float(gain.angle()),
                phase_rms_rad=float(poly_map.square().mean().sqrt()))
    return f, out, diag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=RUNS)
    p.add_argument("--frames", help="comma list (smoke test); default = all frames of the run")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    key, frames = RUNS[a.run]
    if a.frames:
        frames = [int(x) for x in a.frames.split(",")]
    dest = OUT / a.run
    dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    # Run-wide quantities from the complex temporal mean of every acquired frame (calibration scope
    # identical to the neural pipeline: 700 Neutral39 / 600 TMT frames). No stimulus timing is used.
    G.clear()
    torch.set_num_threads(8)
    folder = r.WORK / key / "echo1_coils12"
    obs = np.load(folder / "observation.npy", mmap_mode="r")
    with np.load(folder / "physics.npz") as ph:
        for k in ("encoding", "inva", "odd", "even"):
            G[k] = torch.as_tensor(ph[k]).to(torch.complex64)
    G["smax"] = float(torch.linalg.svdvals(G["encoding"]).max())
    G["enc_n"] = G["encoding"] / G["smax"]
    mean = torch.as_tensor(obs.mean(axis=0, dtype=np.complex128).astype(np.complex64))
    run_map = phasemap(mean).phase_map_rad
    cal = dict(run_map=run_map, cal_common=tikhonov_calibration(mean, True), cal_nc=tikhonov_calibration(mean, False))
    torch.save(cal, dest / "run_calibration.pt")
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(a.run,)) as pool:
        results = sorted(pool.map(frame, frames, chunksize=4))
    series = {v: np.stack([o[v] for _, o, _ in results]).astype(np.float32) for v in VARIANTS}
    diags = [d for _, _, d in results]
    suffix = "" if not a.frames else "_smoke"
    np.savez(dest / f"series{suffix}.npz", frames=np.array(frames), **series)
    manifest = dict(run=a.run, frames=[frames[0], frames[-1], len(frames)], variants=VARIANTS, rho=RHO,
                    observation_sha256=json.loads((folder / "preparation.json").read_text())["observation_sha256"],
                    code_sha256=sha(__file__), seconds=time.monotonic() - start, torch=torch.__version__,
                    run_map_rms_rad=float(run_map.square().mean().sqrt()),
                    scale_common=cal["cal_common"]["scale"], scale_nc=cal["cal_nc"]["scale"],
                    gain_abs_cv=float(np.std([d["gain_abs"] for d in diags]) / np.mean([d["gain_abs"] for d in diags])),
                    phase_rms_rad_median=float(np.median([d["phase_rms_rad"] for d in diags])),
                    neural_network_used=False, diffusion_prior_used=False, stimulus_timing_used=False)
    (dest / f"manifest{suffix}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    with open(dest / f"diagnostics{suffix}.jsonl", "w") as fh:
        for d in diags:
            fh.write(json.dumps(d) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
