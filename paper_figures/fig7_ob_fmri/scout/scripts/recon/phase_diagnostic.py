"""Trace backend sensitivity with one controlled thread-count contrast on frame 350."""
import sys
sys.dont_write_bytecode = True
import runner as r
import numpy as np
import torch
import json
from src.phase_networks import correct_even_rows


def main():
    path = r.WORK/"Neutral39/echo1_coils12"
    model = path/"cpu"
    d = {k:torch.as_tensor(v) for k,v in np.load(model/"calibration.npz").items()}
    meta = json.loads((model/"calibration.json").read_text())
    y = torch.tensor(np.load(path/"observation.npy",mmap_mode="r")[349:350])/(meta["magnitude_scale"]*meta["encoding_smax"])
    fields = {}
    summaries = {}
    for threads in [8,1]:
        torch.set_num_threads(threads)
        cal = r.phase_fit(y, d, d["amplitudes"])
        native = correct_even_rows(y, cal["correction"])
        _, pre, _ = r.inva_carrier(native,d["encoding"],d["inva"])
        _, post, _ = r.inva_carrier(cal["corrected"],d["encoding"],d["inva"])
        fields[threads] = [pre.abs().square().sum(1).sqrt(), post.abs().square().sum(1).sqrt()]
        report = cal["report"]
        summaries[str(threads)] = dict(phase_rms_rad=report["neural_initialization"]["phase_rms_rad"],
                                       selected_start=report["neural_initialization"]["selected_start"],
                                       gain_real=report["gain_real"], gain_imag=report["gain_imag"])
    summary = dict(fixed_frame=350, hardware="same CPU", controlled_variable="torch thread count",
        relative_l2_pre_common_phase=float((fields[8][0]-fields[1][0]).norm()/fields[8][0].norm()),
        relative_l2_post_common_phase=float((fields[8][1]-fields[1][1]).norm()/fields[8][1].norm()), fits=summaries)
    torch.set_num_threads(1)
    prior = r.load_prior("cpu")
    x = torch.zeros(1,1,70,96)
    try:
        prior(x, 1.)
    except RuntimeError as exc:
        summary["native_70x96_error"] = str(exc)
    ext = r.ReflectedPrior(prior)(x, 1.)
    summary["reflected_70x96_test"] = dict(shape=list(ext.shape),finite=bool(torch.isfinite(ext).all()))
    r.write(r.WORK/"phase_backend_audit.json",summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
