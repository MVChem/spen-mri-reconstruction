"""Table I check: Tikhonov with traditional polynomial PhaseMap phase (classical) vs Tikhonov with our
measured neural phase (paper's 'Tikhonov control', i.e. ours w/o prior), 30 simulations, same scoring.
Neural arm reproduces the paper's TikhPSNR to validate the solver chain; polynomial arm is the fair
classical Tikhonov. rho = 0.003, InvA carriers, known real coil amplitudes, as in the paper."""
import json, os, sys
import multiprocessing as mp
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
CODE = Path(os.environ.get("SPEN_CODE", "."))
sys.path[:0] = [str(CODE), os.path.join(os.environ.get("SPEN_DATA", "spen_data"), "code_legacy/spenpy")]
import numpy as np, torch
from src.pipeline import calibrate_hybrid_phase, inva_carrier
from src.operators import SpenMagnitudeOperator
from src.initialization import AcquiredPhaseInitConfig
from src.refinement import IterativePhaseConfig
from spenpy.recon.even_odd import reconstruct_even_odd_inva
from verify import score

Z = np.load(CODE / "inputs/simulation.npz"); MAN = json.loads((CODE / "inputs/manifest.json").read_text())
REF = np.load(CODE / "results/reconstructions.npz")["simulation_reference"]


def one(i):
    torch.set_num_threads(1)
    t = {k: torch.as_tensor(Z[k]) for k in ("encoding", "inva", "odd", "even", "amplitudes")}
    y = torch.as_tensor(Z["observation"][i:i + 1])
    out = {}
    cal = calibrate_hybrid_phase(y, t["encoding"], t["inva"], t["odd"], t["even"], t["amplitudes"], common_phase_enabled=False,
                                 initialization=AcquiredPhaseInitConfig(**MAN["initialization"]),
                                 refinement=IterativePhaseConfig(**MAN["refinement"]))
    x = cal["operator"].proximal(torch.full((1, 1, 96, 96), -1.), cal["corrected"], .003)
    out["neural_tikhonov"] = ((x[0, 0] + 1) / 2).numpy().clip(0, 1)
    res = reconstruct_even_odd_inva(y[0].permute(1, 2, 0), t["inva"], t["odd"], t["even"], estimator="quadratic", coil_combination="rss")
    corr = res.corrected_ro_image.permute(2, 0, 1)[None]
    carrier, _, _ = inva_carrier(corr, t["encoding"], t["inva"])
    op = SpenMagnitudeOperator(t["encoding"], t["amplitudes"] * carrier)
    x = op.proximal(torch.full((1, 1, 96, 96), -1.), corr, .003)
    out["poly_tikhonov"] = ((x[0, 0] + 1) / 2).numpy().clip(0, 1)
    return i, {k: score(v, REF[i]) for k, v in out.items()}


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(12) as pool:
        res = sorted(pool.map(one, range(30)))
    subj = [c["subject"] for c in MAN["cases"][:30]]
    summary = {}
    for arm in ("neural_tikhonov", "poly_tikhonov"):
        summary[arm] = {}
        for metric in ("psnr", "ssim", "nrmse"):
            per = {}
            for (i, r), s in zip(res, subj): per.setdefault(s, []).append(r[arm][metric])
            m = np.array([np.mean(v) for v in per.values()])
            summary[arm][metric] = dict(mean=float(m.mean()), sd=float(m.std(ddof=1)), n=len(m))
        print(arm, {k: f"{v['mean']:.4f} ± {v['sd']:.4f}" for k, v in summary[arm].items()}, flush=True)
    out = Path(__file__).resolve().parent / "out/sim_tikhonov.json"
    out.write_text(json.dumps(dict(summary=summary, per_case=res), indent=1) + "\n")
